"""Differentiable weighted model counting on a compiled SDD.

The compiled :class:`mowl.nesy.circuits.circuit.Circuit` already lets us
compute WMC under fixed numerical weights via PySDD's own propagator
(``Circuit.wmc``). For training a perception network we need WMC as a
*differentiable function* of per-atom probabilities, so PyTorch can
backpropagate through it. We therefore re-implement the WMC pass in
PyTorch by traversing the SDD bottom-up:

* literal node ``ℓ`` with positive polarity contributes ``p[atom(ℓ)]``;
* literal node ``ℓ`` with negative polarity contributes ``1 - p[atom(ℓ)]``;
* the constant ``true`` contributes ``1``;
* the constant ``false`` contributes ``0``;
* a decision node, which PySDD presents as a list of ``(prime, sub)``
  pairs, contributes ``∑_i WMC(prime_i) · WMC(sub_i)``; the elements
  are guaranteed to form a partition of the truth-space, so the sum
  computes a disjoint union and the product computes a conjunction.

We memoise by SDD node id so each node is visited once per forward
pass. The result is exactly the same number PySDD's native WMC
propagator would compute, but as a torch tensor with gradients.

Two related quantities are exposed alongside the bare WMC:

* :func:`semantic_loss` returns ``-log WMC(formula)`` — the standard
  Semantic Loss (Xu et al., ICML 2018) when the formula is the
  symbolic constraint set;
* :func:`wmc_with_evidence` lets the caller clamp a subset of atoms
  by overriding their per-literal weights, which is how we condition
  on observed ABox axioms during training.

The layer is independent of the encoder network; it operates on a
``(B, n_atoms)`` tensor of per-atom probabilities and returns a
``(B,)`` tensor of WMC values (or losses). The encoder is responsible
for emitting these probabilities from the input.

How the pass is carried out is a choice of three independent parts:

* the **circuit** (any :class:`~mowl.nesy.circuits.circuit.Circuit`, however compiled);
* the **engine** (:mod:`mowl.nesy.circuits.engines`): ``"layered"`` (default), a
  vectorised pass over the SDD rewritten as layers, batched and on the device of the
  input, or ``"recursive"``, the node-by-node walk described above;
* the **algebra** (:mod:`mowl.nesy.circuits.semiring`): probability, log-probability,
  max-product, fuzzy, or one defined by the user.

Losses are computed in log space (logsumexp and sum), which does not underflow on large
circuits. :meth:`WmcLayer.legacy` is the layer as it was ported.

Provenance: ported from the Baobab repository (``baobab/nesy/wmc_layer.py``, commit
fcd9846196b56a5b66ef3da4eda7641940751625). Changed since: the evaluation engine and the
algebra are parameters, the default engine is the layered one, and the semantic loss and
the conditional log-likelihood are computed in log space (the original computed the
probability-space WMC and took its logarithm, which is ``-log(tiny)`` for every circuit
whose WMC underflows), and probabilities are no longer clamped to ``[tiny, 1 - tiny]``
in probability space (with the clamp, an assignment that violates the theory had a weight
of 0 or of a denormal number depending on the shape of the circuit).
:meth:`WmcLayer.legacy` restores all three.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import torch

from .circuit import Circuit
from .engines import _wmc_node, make_engine  # noqa: F401  (_wmc_node: original recursion)
from .semiring import LOG, MAX_PLUS, PROBABILITY_CLAMPED, Semiring, get_semiring


@dataclass
class WmcLayer:
    """Differentiable WMC over a fixed :class:`Circuit`.

    The layer is *not* a torch ``nn.Module`` because it has no learned
    parameters; it is a thin functional wrapper that owns a reference
    to the compiled circuit and exposes ``__call__``.

    :param circuit: The compiled circuit.
    :param engine: Evaluation engine: ``"layered"`` (default) or ``"recursive"``, an
        engine class, or an engine object (see :mod:`mowl.nesy.circuits.engines`).
    :param semiring: Algebra of ``__call__`` and :meth:`wmc_with_evidence`: a name or a
        :class:`~mowl.nesy.circuits.semiring.Semiring`. The default, ``"probability"``,
        makes them the weighted model count.
    :param log_space: Compute :meth:`semantic_loss`, :meth:`log_wmc` and
        :meth:`conditional_log_likelihood` in the log-probability semiring (default).
        ``False`` takes the logarithm of the value in the layer's own semiring, as the
        original layer did; in probability space that underflows on large circuits.
    """

    circuit: Circuit
    engine: object = "layered"
    semiring: "str | Semiring" = "probability"
    log_space: bool = True
    _engine: object = field(init=False, repr=False, compare=False, default=None)

    def __post_init__(self) -> None:
        self.semiring = get_semiring(self.semiring)
        self._engine = make_engine(self.engine, self.circuit)

    @classmethod
    def legacy(cls, circuit: Circuit) -> "WmcLayer":
        """The layer as it was before engines and algebras were parameters: recursive
        walk, probabilities clamped to ``[tiny, 1 - tiny]``, losses as the logarithm of
        the probability-space WMC. The reference in the tests."""
        return cls(circuit, engine="recursive", semiring=PROBABILITY_CLAMPED, log_space=False)

    # -- helpers --------------------------------------------------------------
    def _check(self, atom_probs: torch.Tensor) -> None:
        if atom_probs.shape[-1] != self.circuit.num_atoms():
            raise ValueError(
                f"expected {self.circuit.num_atoms()} atom probabilities, "
                f"got {atom_probs.shape[-1]}"
            )

    def _clamped(self, atom_probs: torch.Tensor, evidence: Mapping[str, bool] | None):
        if not evidence:
            return atom_probs
        probs = atom_probs.clone()
        for name, value in evidence.items():
            idx = self.circuit.atom_to_lit[name] - 1
            probs[..., idx] = 1.0 if value else 0.0
        return probs

    # -- evaluation -----------------------------------------------------------
    def __call__(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """Compute WMC of the circuit under the given atom probabilities.

        Parameters
        ----------
        atom_probs
            Tensor of shape ``(..., n_atoms)`` containing the
            probability that each atom is *true*. Atom indices follow
            :attr:`Circuit.atom_order`.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(...,)`` (the leading batch dimensions
            of ``atom_probs``) with the WMC value (the value in the layer's
            ``semiring``, if another one was chosen).
        """
        self._check(atom_probs)
        return self._engine(atom_probs, self.semiring)

    def evaluate(
        self,
        atom_probs: torch.Tensor,
        semiring: "str | Semiring | None" = None,
        evidence: Mapping[str, bool] | None = None,
        smooth: bool | None = None,
    ) -> torch.Tensor:
        """Value of the circuit in any algebra.

        :param semiring: Name or :class:`~mowl.nesy.circuits.semiring.Semiring`; the
            layer's own by default.
        :param evidence: Atoms clamped to true or false, as in :meth:`wmc_with_evidence`.
        :param smooth: Smooth during evaluation; by default as the algebra requires.
        :returns: Tensor ``(...,)`` in the algebra (``real_value`` and ``log_value`` of the
            semiring convert it).
        """
        self._check(atom_probs)
        sr = self.semiring if semiring is None else get_semiring(semiring)
        return self._engine(self._clamped(atom_probs, evidence), sr, smooth)

    def log_wmc(self, atom_probs: torch.Tensor,
                evidence: Mapping[str, bool] | None = None) -> torch.Tensor:
        """``log WMC`` (with optional hard evidence). Finite and with finite gradients
        also where the WMC itself underflows."""
        if self.log_space:
            return self.evaluate(atom_probs, LOG, evidence)
        self._check(atom_probs)
        value = self._engine(self._clamped(atom_probs, evidence), self.semiring)
        return self.semiring.log_value(value)

    def log_wmc_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """``log WMC`` from the logits of the atom probabilities (``logsigmoid`` labels:
        nothing is lost for probabilities very close to 0 or 1)."""
        self._check(logits)
        pos, neg = LOG.labels_from_logits(logits)
        return self._engine.evaluate(pos, neg, LOG)

    def semantic_loss(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """``-log WMC`` — the Semantic Loss of Xu et al. (2018)."""
        return -self.log_wmc(atom_probs)

    def wmc_with_evidence(
        self,
        atom_probs: torch.Tensor,
        evidence: dict[str, bool],
    ) -> torch.Tensor:
        """WMC under hard evidence on a subset of atoms.

        ``evidence`` maps atom names to True or False. Atoms set to
        True have their probability overridden to 1 (and the negative
        weight to 0); atoms set to False have it overridden to 0.
        Atoms not in ``evidence`` keep their continuous probabilities
        from ``atom_probs``. The result is a tensor of shape ``(...,)``
        whose value is ``WMC(circuit ∧ evidence)`` under the
        probabilistic interpretation of ``atom_probs``.

        For training under observation-supervised ABox axioms,
        ``evidence`` is the set of observed axiom labels for the
        current example.
        """
        # Materialise an overridden probability tensor.
        probs = atom_probs.clone()
        for name, value in evidence.items():
            idx = self.circuit.atom_to_lit[name] - 1
            probs[..., idx] = 1.0 if value else 0.0
        return self(probs)

    def conditional_log_likelihood(
        self,
        atom_probs: torch.Tensor,
        evidence: dict[str, bool],
    ) -> torch.Tensor:
        """``log(WMC(formula ∧ evidence) / WMC(formula))``.

        This is the natural training loss for observation-supervised
        learning: maximise the log-probability that the symbolic
        theory together with the observed axioms holds, divided by the
        marginal probability that the symbolic theory holds at all.
        Maximising this is equivalent to minimising
        ``semantic_loss(probs ∧ evidence) - semantic_loss(probs)``.
        """
        return self.log_wmc(atom_probs, evidence) - self.log_wmc(atom_probs)

    def most_probable_world(
        self,
        atom_probs: torch.Tensor,
        evidence: Mapping[str, bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The most probable assignment of the atoms that satisfies the circuit (and the
        evidence), by the max-plus semiring: its value is the log-probability of that
        world, and its gradient with respect to the literal labels is the world.

        :returns: ``(log_probability, world)`` with shapes ``(...,)`` and
            ``(..., n_atoms)`` (boolean). Neither carries gradients; for a differentiable
            value use ``evaluate(atom_probs, "max-plus")``. If two worlds tie exactly, the
            returned assignment need not be one of them. An unsatisfiable circuit gives
            ``-inf`` and an all-false assignment.
        """
        self._check(atom_probs)
        probs = self._clamped(atom_probs.detach(), evidence)
        pos, neg = MAX_PLUS.labels(probs)
        with torch.enable_grad():
            pos = pos.clone().requires_grad_(True)
            value = self._engine.evaluate(pos, neg, MAX_PLUS, True)
            if not value.requires_grad:             # unsatisfiable: no world
                return value, torch.zeros_like(pos, dtype=torch.bool)
            (grad,) = torch.autograd.grad(value.sum(), pos)
        return value.detach(), grad > 0.5
