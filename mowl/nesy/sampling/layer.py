"""A drop-in replacement of the exact WMC layer that estimates by sampling.

:class:`SamplingWmc` has the call shape of
:class:`~mowl.nesy.circuits.wmc_layer.WmcLayer` (``layer(probs)``, ``semantic_loss``,
``wmc_with_evidence``, ``conditional_log_likelihood``), so a training loop, or a loss
object that holds a layer (:class:`mowl.nesy.moose.SemanticLoss`,
:class:`~mowl.nesy.moose.RsAwareLoss`, :func:`mowl.nesy.baobab.semantic_loss`), can use it
in place of the exact layer. It is assembled from three independent choices:

* an **oracle** (:mod:`mowl.nesy.sampling.oracles`,
  :mod:`mowl.nesy.sampling.reasoner`): what decides a sampled world;
* a **sampling scheme**: which atoms are sampled (``sampled``; the others are left
  open, that is existentially quantified) and whether a sampled "false" is asserted or
  just not asserted (``open_world``);
* an **estimator** (:mod:`mowl.nesy.sampling.estimators`).

The returned tensors carry the estimated value and, through a surrogate term, the
estimated gradient: ``backward()`` puts the estimator's gradient on the atom
probabilities and from there into the network.

Two differences from the exact layer in corner cases.

*No satisfying sample.* When none of the ``n`` sampled worlds satisfies the theory, an
estimator that samples worlds reports 0. By default the layer then does what the exact
layer does at a count of 0: the loss is minus the log of the smallest positive float and
nothing gets a gradient, in a joint loss ``-log(WMC · P(evidence))`` not even the observed
atoms. :attr:`SamplingWmc.no_signal` counts these estimates. An example can stay in this
state for the whole training: this is the known limit of sampling worlds, and the reason
for estimators that sample models (WeightME), which report 0 only when the theory has no
model with the given probabilities. With ``floor="laplace"`` the 0 is replaced by
``1 / (n + 2)`` (Laplace's rule of succession for no success in ``n`` trials): the loss is
``log(n + 2)``, the observed atoms of a joint loss keep their gradient, and a gradient of
the WMC that the estimator still has (IndeCateR) is divided by this value.

*Probabilities of exactly 0 or 1.* The exact layer returns a zero gradient at such an
atom (it clamps the probability into the open interval); the score function and
IndeCateR return the partial derivative ``WMC(x=1) − WMC(x=0)``, WeightME returns 0.
Atoms clamped by evidence get no gradient, as in the exact layer.
"""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np
import torch

from .distribution import AtomDistribution
from .estimators import (ISED, Estimate, Estimator, ExactEnumeration, ExplanationBound,
                         IndeCateR, ScoreFunction, WeightME)
from .oracles import UNASSIGNED, CircuitOracle, ClauseOracle, Oracle, SatOracle
from .samplers import CircuitModelSampler, RejectionModelSampler, SequentialModelSampler


class _AtomTable:
    """The part of a :class:`~mowl.nesy.circuits.circuit.Circuit` that code around a WMC
    layer reads: the atom order."""

    def __init__(self, atom_order: Sequence[str]):
        self.atom_order = list(atom_order)
        self.atom_to_lit = {name: i + 1 for i, name in enumerate(self.atom_order)}

    def num_atoms(self) -> int:
        return len(self.atom_order)


class SamplingWmc:
    """Estimate the weighted model count and its gradient by sampling.

    :param oracle: An :class:`~mowl.nesy.sampling.oracles.Oracle`.
    :param estimator: An :class:`~mowl.nesy.sampling.estimators.Estimator`.
    :param atom_order: The atoms of the probability vectors, in order (default: the
        oracle's atoms). Use the order of the circuit the layer replaces.
    :param sampled: The atoms that are sampled (default: all atoms of the oracle that
        are in ``atom_order``). Other atoms of the oracle are left open; the estimated
        probability is then that of the theory projected on ``sampled``. Their
        probabilities are ignored and get no gradient.
    :param open_world: A sampled atom that comes out false is not asserted instead of
        asserted false (see :mod:`mowl.nesy.sampling.oracles` for the quantity this
        estimates).
    :param groups: Lists of atom names that are one categorical variable each
        (probabilities sum to 1, exactly one is true).
    :param seed: Seed of the layer's random generator, or a
        :class:`numpy.random.Generator`.
    :param floor: What replaces an estimate of 0 from an estimator that samples worlds:
        0 (default) keeps it, as the exact layer would; ``"laplace"`` gives
        ``1 / (n + 2)`` with ``n`` the number of samples; or a positive number. See the
        module documentation.

    :ivar last: The :class:`~mowl.nesy.sampling.estimators.Estimate` objects of the most
        recent call, one per row of the batch (for the conditional likelihood: numerator
        rows, then denominator rows). They hold the standard errors.
    """

    def __init__(self, oracle: Oracle, estimator: Estimator,
                 atom_order: Sequence[str] | None = None,
                 sampled: Sequence[str] | None = None, open_world: bool = False,
                 groups: Sequence[Sequence[str]] | None = None, seed=None,
                 floor=0.0):
        if not (floor == "laplace" or (isinstance(floor, (int, float)) and floor >= 0)):
            raise ValueError("floor must be 'laplace' or a number >= 0.")
        self.floor = floor
        self.oracle = oracle
        self.estimator = estimator
        self.circuit = _AtomTable(oracle.atoms if atom_order is None else atom_order)
        column = {a: i for i, a in enumerate(self.circuit.atom_order)}
        if sampled is None:
            sampled = [a for a in oracle.atoms if a in column]
        self.sampled = list(sampled)
        missing = [a for a in self.sampled if a not in column or a not in oracle.index]
        if missing:
            raise ValueError(f"Sampled atoms unknown to the oracle or the atom order: "
                             f"{missing[:5]}")
        if len(self.sampled) < len(oracle.atoms) and not oracle.partial:
            raise ValueError(f"{type(oracle).__name__} needs every atom to be sampled.")
        if open_world and not oracle.partial:
            raise ValueError(f"open_world needs an oracle for partial worlds, not "
                             f"{type(oracle).__name__}.")
        self.open_world = bool(open_world)
        self._columns = np.array([column[a] for a in self.sampled], dtype=np.int64)
        self._positions = np.array([oracle.index[a] for a in self.sampled], dtype=np.int64)
        self._slot = {a: i for i, a in enumerate(self.sampled)}
        self._groups = [[self._slot[a] for a in g] for g in (groups or [])]
        if self._groups and not estimator.supports_groups:
            raise ValueError(f"{type(estimator).__name__} does not support categorical "
                             f"groups.")
        if self.open_world and not getattr(estimator, "uses_function", True):
            raise ValueError(f"{type(estimator).__name__} samples models of the theory; "
                             f"it cannot be combined with open_world.")
        estimator.bind(self.sampled)
        self.rng = seed if isinstance(seed, np.random.Generator) \
            else np.random.default_rng(seed)
        self.last: list[Estimate] = []
        self.n_estimates = 0
        self.n_samples = 0
        self.n_evaluations = 0
        self.no_signal = 0
        self.seconds = 0.0

    # ------------------------------------------------------------------ worlds

    def worlds(self, sampled_worlds: np.ndarray,
               fixed: Mapping[str, bool] | None = None) -> np.ndarray:
        """Worlds of the oracle for worlds over :attr:`sampled`."""
        sampled_worlds = np.asarray(sampled_worlds, dtype=np.int8)
        full = np.full((sampled_worlds.shape[0], len(self.oracle.atoms)), UNASSIGNED,
                       dtype=np.int8)
        values = sampled_worlds
        if self.open_world:
            values = np.where(sampled_worlds == 1, 1, UNASSIGNED).astype(np.int8)
        full[:, self._positions] = values
        for name, value in (fixed or {}).items():
            full[:, self.oracle.index[name]] = 1 if value else 0
        return full

    def _function(self, fixed, query):
        def f(sampled_worlds):
            worlds = self.worlds(sampled_worlds, fixed)
            ok = self.oracle.consistent(worlds)
            if query:
                ok = ok & self.oracle.entails(worlds, query)
            return ok.astype(np.float64)
        return f

    # ------------------------------------------------------------------ estimation

    def _estimate(self, atom_probs: torch.Tensor, evidence=None, query=None):
        """Estimates for every row of ``atom_probs``: ``(values, grads, log_grads)`` as
        float64 arrays over the full atom order, and the Estimate objects."""
        n_atoms = self.circuit.num_atoms()
        if atom_probs.shape[-1] != n_atoms:
            raise ValueError(f"expected {n_atoms} atom probabilities, got "
                             f"{atom_probs.shape[-1]}")
        if query and not getattr(self.estimator, "uses_function", True):
            raise ValueError(f"{type(self.estimator).__name__} samples models of the "
                             f"theory and cannot estimate the probability of a query.")
        probs = atom_probs.detach().to(torch.float64).cpu().numpy().reshape(-1, n_atoms)
        probs = np.clip(probs, 0.0, 1.0)
        clamp, fixed = {}, {}
        for name, value in (evidence or {}).items():
            if name in self._slot:
                clamp[self._slot[name]] = bool(value)
            elif name in self.oracle.index:
                fixed[name] = bool(value)
            else:
                raise KeyError(f"Evidence on atom {name!r}, which the oracle does not "
                               f"know.")
        if fixed and not getattr(self.estimator, "uses_function", True):
            raise ValueError(
                f"Evidence on atoms that are not sampled ({sorted(fixed)[:3]}) cannot be "
                f"used with {type(self.estimator).__name__}: its model sampler does not "
                f"see it. Sample these atoms, or use an estimator that samples worlds.")
        mask = np.ones(len(self.sampled), dtype=bool)
        mask[list(clamp)] = False
        f = self._function(fixed, query)
        rows = probs.shape[0]
        values = np.zeros(rows)
        log_values = np.zeros(rows)
        grads = np.zeros((rows, n_atoms))
        log_grads = np.zeros((rows, n_atoms))
        estimates = []
        start = time.perf_counter()
        for r in range(rows):
            p = probs[r, self._columns].copy()
            for slot, value in clamp.items():
                self._clamp(p, slot, value)
            est = self.estimator.estimate(f, AtomDistribution(p, self._groups), self.rng,
                                          grad_mask=mask)
            estimates.append(est)
            if not np.isfinite(est.value):
                raise ValueError(
                    f"{type(self.estimator).__name__} returned no value of the "
                    f"probability (its model sampler has none); give it a `value` "
                    f"estimator.")
            values[r] = est.value
            log_values[r] = est.log_of_value()
            grads[r, self._columns] = est.gradient()
            log_grads[r, self._columns] = est.log_gradient()
            if not np.isfinite(log_values[r]):            # the estimate is 0
                floor = self._floor(est)
                if floor > 0.0:
                    values[r] = floor
                    log_values[r] = np.log(floor)
                    log_grads[r, self._columns] = est.gradient() / floor
                self.no_signal += 1
            self.n_samples += est.n_samples
            self.n_evaluations += est.n_evaluations
        self.seconds += time.perf_counter() - start
        self.n_estimates += rows
        return values, grads, (log_values, log_grads), estimates

    def _floor(self, est: Estimate) -> float:
        """The value that replaces an estimate of 0 (0: keep it)."""
        if not getattr(self.estimator, "uses_function", True):
            return 0.0                       # a model sampler found that there is no model
        if self.floor == "laplace":
            return 1.0 / (est.n_samples + 2)
        return float(self.floor)

    def _clamp(self, p: np.ndarray, slot: int, value: bool) -> None:
        for group in self._groups:
            if slot in group:
                if value:
                    p[group] = 0.0
                else:
                    rest = [s for s in group if s != slot]
                    total = p[rest].sum()
                    p[rest] = p[rest] / total if total > 0 else 1.0 / max(len(rest), 1)
        p[slot] = 1.0 if value else 0.0

    @staticmethod
    def _surrogate(atom_probs: torch.Tensor, constant: np.ndarray, slope: np.ndarray):
        """A tensor of shape ``atom_probs.shape[:-1]`` with value ``constant`` and
        gradient ``slope`` with respect to ``atom_probs``."""
        shape = atom_probs.shape[:-1]
        c = torch.as_tensor(constant, dtype=atom_probs.dtype,
                            device=atom_probs.device).reshape(shape)
        s = torch.as_tensor(slope, dtype=atom_probs.dtype,
                            device=atom_probs.device).reshape(atom_probs.shape)
        return c + (s * (atom_probs - atom_probs.detach())).sum(dim=-1)

    # ------------------------------------------------------------------ WmcLayer shape

    def __call__(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """Estimate of the WMC for ``atom_probs`` of shape ``(..., n_atoms)``; shape
        ``(...,)``. Its gradient is the estimate of ``∂WMC/∂p``."""
        return self.wmc_with_evidence(atom_probs, {})

    def wmc_with_evidence(self, atom_probs: torch.Tensor,
                          evidence: Mapping[str, bool]) -> torch.Tensor:
        """As :meth:`WmcLayer.wmc_with_evidence`: the estimate with the evidence atoms
        clamped (probability 1 or 0, no gradient to them). Evidence on an atom that is
        not sampled is added to every world as a literal."""
        values, grads, _, estimates = self._estimate(atom_probs, evidence)
        self.last = estimates
        return self._surrogate(atom_probs, values, grads)

    def _log(self, atom_probs, evidence=None, query=None):
        _, _, (log_values, log_grads), estimates = self._estimate(atom_probs, evidence,
                                                                  query)
        lowest = float(np.log(torch.finfo(atom_probs.dtype).tiny))
        return self._surrogate(atom_probs, np.maximum(log_values, lowest),
                               log_grads), estimates

    def log_wmc(self, atom_probs: torch.Tensor,
                evidence: Mapping[str, bool] | None = None) -> torch.Tensor:
        """Estimate of ``log WMC`` whose gradient is the estimator's ``∇ log WMC``
        (direct for WeightME, the ratio ``∇WMC / WMC`` for the others). For the case
        that no sampled world satisfied the theory see the module documentation (the
        ``floor``); :attr:`no_signal` counts these estimates. A value of 0 that is kept
        gives the log of the smallest positive float, as the exact layer clamps."""
        out, self.last = self._log(atom_probs, evidence)
        return out

    def semantic_loss(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """``-log WMC``, estimated (see :meth:`log_wmc`)."""
        return -self.log_wmc(atom_probs)

    def conditional_log_likelihood(self, atom_probs: torch.Tensor,
                                   evidence: Mapping[str, bool]) -> torch.Tensor:
        """``log WMC(theory ∧ evidence clamped) − log WMC(theory)``, both estimated
        (independent samples)."""
        num, first = self._log(atom_probs, dict(evidence))
        den, second = self._log(atom_probs)
        self.last = first + second
        return num - den

    # ------------------------------------------------------------------ queries

    def entailment_probability(self, atom_probs: torch.Tensor, query: Mapping[str, bool],
                               evidence: Mapping[str, bool] | None = None) -> torch.Tensor:
        """Estimate of ``P(the sampled world is consistent and, with the theory, entails
        the query literals)``. Divide by the WMC for the conditional probability. Needs
        an estimator that evaluates the oracle (not WeightME)."""
        values, grads, _, estimates = self._estimate(atom_probs, evidence, dict(query))
        self.last = estimates
        return self._surrogate(atom_probs, values, grads)

    # ------------------------------------------------------------------ reporting

    def standard_errors(self) -> dict:
        """Standard errors of the last call: ``value`` ``(rows,)``, ``grad`` and
        ``log_grad`` ``(rows, n_atoms)``, in the atom order (``nan`` where the estimator
        gives none, 0 for atoms that are not sampled)."""
        rows, n_atoms = len(self.last), self.circuit.num_atoms()
        out = {"value": np.array([e.value_se for e in self.last]),
               "grad": np.zeros((rows, n_atoms)), "log_grad": np.zeros((rows, n_atoms))}
        for r, e in enumerate(self.last):
            if e.grad_se is not None:
                out["grad"][r, self._columns] = e.grad_se
            else:
                out["grad"][r, self._columns] = np.nan
            out["log_grad"][r, self._columns] = e.log_gradient_se()
        return out

    def stats(self) -> dict:
        """Cumulative cost: estimates, samples, evaluations requested by the estimator,
        estimates without any satisfying sample, wall time, and the oracle's own
        counters (``oracle_calls`` are the calls that were not answered from its cache)."""
        o = self.oracle.stats()
        return {"estimates": self.n_estimates, "samples": self.n_samples,
                "evaluations": self.n_evaluations, "no_signal": self.no_signal,
                "seconds": self.seconds, "oracle_queries": o["queries"],
                "oracle_calls": o["calls"], "oracle_cache_hits": o["cache_hits"],
                "oracle_seconds": o["seconds"]}


# ---------------------------------------------------------------------------
# Assembly by name
# ---------------------------------------------------------------------------


def _make_oracle(oracle, theory, circuit):
    if isinstance(oracle, Oracle):
        return oracle
    if oracle == "clauses":
        return ClauseOracle(theory)
    if oracle == "sat":
        return SatOracle(theory)
    if oracle == "circuit":
        if circuit is None:
            raise ValueError("oracle='circuit' needs the compiled `circuit`.")
        return CircuitOracle(circuit)
    raise ValueError(f"Unknown oracle {oracle!r}: 'clauses', 'sat', 'circuit' or an "
                     f"Oracle (for a reasoner, build a ReasonerOracle).")


def _make_sampler(sampler, oracle, sampled, circuit):
    if not isinstance(sampler, str):
        return sampler
    if sampler == "auto":
        sampler = "sequential" if oracle.partial else "rejection"
    if sampler == "sequential":
        return SequentialModelSampler(oracle, sampled)
    if sampler == "rejection":
        return RejectionModelSampler(oracle, sampled)
    if sampler == "circuit":
        circuit = circuit if circuit is not None else getattr(oracle, "circuit", None)
        if circuit is None:
            raise ValueError("sampler='circuit' needs the compiled `circuit`.")
        return CircuitModelSampler(circuit, sampled)
    raise ValueError(f"Unknown sampler {sampler!r}: 'auto', 'sequential', 'rejection' or "
                     f"'circuit'.")


def sampling_layer(theory=None, oracle="sat", estimator="weightme", n_samples: int = 100,
                   sampler="auto", sampled: Sequence[str] | None = None,
                   open_world: bool = False, atom_order: Sequence[str] | None = None,
                   groups: Sequence[Sequence[str]] | None = None, circuit=None,
                   seed=None, floor=0.0) -> SamplingWmc:
    """Assemble a :class:`SamplingWmc` from names.

    :param theory: A ground theory (``atoms``, ``clauses``) or a
        :class:`~mowl.nesy.sampling.theories.GroundOntology`; for the latter the
        auxiliary atoms are left open by default when the oracle allows it. Not needed
        when ``oracle`` is an oracle object.
    :param oracle: ``"sat"`` (default), ``"clauses"``, ``"circuit"`` or an
        :class:`~mowl.nesy.sampling.oracles.Oracle`, for example a
        :class:`~mowl.nesy.sampling.reasoner.ReasonerOracle`.
    :param estimator: ``"weightme"`` (default), ``"weightme-rb"`` (with
        Rao-Blackwellised terms), ``"score"``, ``"indecater"``, ``"ised"``,
        ``"explanation"``, ``"exact"`` or an
        :class:`~mowl.nesy.sampling.estimators.Estimator`.
    :param n_samples: Samples per estimate (for a named estimator).
    :param sampler: Model sampler of the WeightME variants and ``"explanation"``: ``"auto"``
        (sequential if the oracle judges partial worlds, else rejection),
        ``"sequential"``, ``"rejection"``, ``"circuit"`` or a sampler object.
    :param sampled, open_world, atom_order, groups, seed, floor: As in
        :class:`SamplingWmc`.
    :param circuit: The compiled circuit, for ``oracle="circuit"`` or
        ``sampler="circuit"``.
    """
    ground = theory
    inner = getattr(theory, "theory", theory)
    oracle = _make_oracle(oracle, inner, circuit)
    if atom_order is None and inner is not None:
        atom_order = list(inner.atoms)
    if sampled is None and getattr(ground, "auxiliary", None) and oracle.partial:
        sampled = [a for a in ground.observable if a in oracle.index]
    if sampled is None:
        order = set(atom_order) if atom_order is not None else None
        sampled = [a for a in oracle.atoms if order is None or a in order]
    if isinstance(estimator, str):
        if estimator == "score":
            estimator = ScoreFunction(n_samples)
        elif estimator == "indecater":
            estimator = IndeCateR(n_samples)
        elif estimator == "ised":
            estimator = ISED(n_samples)
        elif estimator == "exact":
            estimator = ExactEnumeration()
        elif estimator in ("weightme", "weightme-rb", "explanation"):
            model_sampler = _make_sampler(sampler, oracle, sampled, circuit)
            if estimator == "explanation":
                estimator = ExplanationBound(model_sampler, n_samples)
            else:
                estimator = WeightME(model_sampler, n_samples,
                                     rao_blackwell=estimator == "weightme-rb")
        else:
            raise ValueError(f"Unknown estimator {estimator!r}.")
    return SamplingWmc(oracle, estimator, atom_order=atom_order, sampled=sampled,
                       open_world=open_world, groups=groups, seed=seed, floor=floor)
