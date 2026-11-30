"""Samplers of *satisfying* worlds (weighted model sampling).

Weighted model sampling draws a model ``M`` of the theory with probability
``P(M) / WMC``, where ``P`` is the product distribution of the atom probabilities. The
WeightME gradient estimator and the explanation bound need such samples. Three samplers,
with different guarantees:

:class:`CircuitModelSampler`
    Exact, from the compiled SDD (top-down, each branch chosen in proportion to its
    weighted count). It needs the circuit, so it is a reference, not a way to scale.
:class:`RejectionModelSampler`
    Exact, with any oracle: sample worlds, keep the consistent ones. The expected number
    of oracle calls per model is ``1 / WMC``.
:class:`SequentialModelSampler`
    With any oracle that judges partial worlds (SAT solver, reasoner, circuit): assign
    the atoms one after the other, never choosing a value the oracle rules out. Every
    draw ends in a model, at most one oracle call per atom. The models are *not* drawn
    from ``P(M) / WMC`` but from a known proposal ``q``, and each comes with its exact
    importance weight ``u = P(M) / q(M)`` (at most 1). Consequences: the mean of ``u`` is an unbiased estimate of the
    WMC, the mean of ``u · g(M)`` is unbiased for ``Σ_M P(M) g(M)``, and the
    self-normalised average ``Σ u g / Σ u`` is a consistent (bias ``O(1/n)``), not an
    unbiased, estimate of the expectation under ``P(M) / WMC``.

A sampler returns a :class:`ModelSample`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .oracles import UNASSIGNED, Oracle


@dataclass
class ModelSample:
    """Models drawn by a sampler.

    :ivar models: ``int8`` array ``(m, k)`` over the sampler's atoms.
    :ivar weights: Importance weight of each model, or ``None`` when the models are
        exact draws from ``P(M) / WMC`` (all weights equal).
    :ivar draws: Number of draws made to obtain them (for a weighted sampler this
        includes draws that died with weight 0, which have no row in ``models``).
    :ivar value: The sampler's estimate of the WMC (``nan`` if it has none).
    :ivar value_se: Its standard error (0 when the value is exact).
    :ivar exact: Whether the models are exact draws from the weighted model
        distribution.
    :ivar log_weights: Logarithms of ``weights``. On large theories the weights
        underflow; the logarithms do not, and the estimators use them.
    :ivar log_value: Logarithm of ``value`` (``None``: take the log of ``value``).
    """

    models: np.ndarray
    weights: np.ndarray | None
    draws: int
    value: float
    value_se: float
    exact: bool
    info: dict = field(default_factory=dict)
    log_weights: np.ndarray | None = None
    log_value: float | None = None


def _se(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return float("nan")
    return float(values.std(ddof=1) / np.sqrt(n))


# ---------------------------------------------------------------------------
# Exact, from the compiled circuit
# ---------------------------------------------------------------------------


class CircuitModelSampler:
    """Exact weighted model sampling from a compiled SDD.

    For given atom probabilities the weighted count of every node is computed bottom-up
    (as the WMC layer does); a model is drawn top-down: at a decision node one element
    ``(prime, sub)`` is chosen with probability proportional to
    ``WMC(prime) · WMC(sub)``, then both are descended; a literal fixes its atom; atoms
    that no chosen node mentions are free and are drawn from their own probability. The
    elements of a decision node are mutually exclusive, so the result is an exact draw
    from ``P(M) / WMC``. The WMC itself comes out of the bottom-up pass.

    Uses only :attr:`Circuit.root` and :attr:`Circuit.atom_order` and the node interface
    of PySDD. On a circuit with atoms quantified out (Baobab's default), those atoms are
    free and the others follow the projected distribution.

    :param circuit: A :class:`~mowl.nesy.circuits.circuit.Circuit`.
    :param atoms: The atoms to report, and the atoms of the probability vectors passed
        to :meth:`sample` (default: all atoms of the circuit). The other atoms must be
        quantified out of the circuit; they are given probability 1/2 and dropped.
    """

    def __init__(self, circuit, atoms: Sequence[str] | None = None):
        self.circuit = circuit
        self.atoms = list(circuit.atom_order) if atoms is None else list(atoms)
        self._columns = np.array([circuit.atom_to_lit[a] - 1 for a in self.atoms],
                                 dtype=np.int64)
        self._n = circuit.num_atoms()
        self._nodes: list[tuple] = []          # (kind, payload) in bottom-up order
        self._position: dict[int, int] = {}
        self._index(circuit.root)
        self._root = self._position[circuit.root.id]

    def _index(self, root) -> None:
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node.id in self._position:
                continue
            if node.is_true():
                self._add(node, ("true", None))
            elif node.is_false():
                self._add(node, ("false", None))
            elif node.is_literal():
                self._add(node, ("lit", int(node.literal)))
            elif expanded:
                self._add(node, ("dec", [(self._position[p.id], self._position[s.id])
                                         for p, s in node.elements()]))
            else:
                stack.append((node, True))
                for prime, sub in node.elements():
                    stack.append((prime, False))
                    stack.append((sub, False))

    def _add(self, node, entry) -> None:
        self._position[node.id] = len(self._nodes)
        self._nodes.append(entry)

    def _counts(self, probs: np.ndarray) -> list[float]:
        counts = [0.0] * len(self._nodes)
        for i, (kind, payload) in enumerate(self._nodes):
            if kind == "true":
                counts[i] = 1.0
            elif kind == "lit":
                p = float(probs[abs(payload) - 1])
                counts[i] = p if payload > 0 else 1.0 - p
            elif kind == "dec":
                counts[i] = sum(counts[p] * counts[s] for p, s in payload)
        return counts

    def _full(self, probs) -> np.ndarray:
        full = np.full(self._n, 0.5)
        full[self._columns] = np.asarray(probs, dtype=np.float64)
        return full

    def wmc(self, probs) -> float:
        """The exact weighted model count (plain floats, for reference)."""
        return self._counts(self._full(probs))[self._root]

    def sample(self, probs, n: int, rng: np.random.Generator) -> ModelSample:
        probs = self._full(probs)
        counts = self._counts(probs)
        total = counts[self._root]
        k = self._n
        if not total > 0.0:
            return ModelSample(np.zeros((0, len(self.atoms)), dtype=np.int8), None, n,
                               0.0, 0.0, True)
        models = (rng.random((n, k)) < probs).astype(np.int8)     # the free atoms
        cumulative: dict[int, tuple] = {}
        for row in range(n):
            stack = [self._root]
            while stack:
                node = stack.pop()
                kind, payload = self._nodes[node]
                if kind == "lit":
                    models[row, abs(payload) - 1] = 1 if payload > 0 else 0
                elif kind == "dec":
                    if node not in cumulative:
                        masses = np.array([counts[p] * counts[s] for p, s in payload])
                        cumulative[node] = (masses, np.cumsum(masses))
                    masses, cum = cumulative[node]
                    choice = int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))
                    choice = min(choice, len(payload) - 1)
                    if masses[choice] <= 0.0:                       # guard a rounding edge
                        choice = int(np.argmax(masses))
                    stack.extend(payload[choice])
        return ModelSample(models[:, self._columns], None, n, float(total), 0.0, True)


# ---------------------------------------------------------------------------
# Exact, by rejection with any oracle
# ---------------------------------------------------------------------------


class _OracleAtoms:
    """Shared handling of the sampled subset of an oracle's atoms."""

    def _set_atoms(self, oracle: Oracle, atoms: Sequence[str] | None):
        self.oracle = oracle
        self.atoms = list(oracle.atoms) if atoms is None else list(atoms)
        self._positions = np.array([oracle.index[a] for a in self.atoms], dtype=np.int64)
        if len(self.atoms) < len(oracle.atoms) and not oracle.partial:
            raise ValueError(f"{type(oracle).__name__} needs full worlds: all its atoms "
                             f"must be sampled.")

    def _embed(self, worlds: np.ndarray) -> np.ndarray:
        full = np.full((worlds.shape[0], len(self.oracle.atoms)), UNASSIGNED, dtype=np.int8)
        full[:, self._positions] = worlds
        return full


class RejectionModelSampler(_OracleAtoms):
    """Exact weighted model sampling by rejection: sample worlds, keep the consistent.

    :param oracle: Any :class:`~mowl.nesy.sampling.oracles.Oracle`.
    :param atoms: The atoms to sample (default: all atoms of the oracle); the others are
        left open, which needs an oracle for partial worlds.
    :param max_tries: Stop after this many worlds even if fewer than the requested
        models were found (then fewer, possibly none, are returned).
    :param batch: Worlds per oracle call.

    The WMC estimate it reports is ``(m − 1) / (tries − 1)`` when the ``m`` requested
    models were found at the ``tries``-th world (unbiased for this stopping rule), else
    the accepted fraction.
    """

    def __init__(self, oracle: Oracle, atoms: Sequence[str] | None = None,
                 max_tries: int = 100000, batch: int = 256):
        self._set_atoms(oracle, atoms)
        self.max_tries = int(max_tries)
        self.batch = int(batch)

    def sample(self, probs, n: int, rng: np.random.Generator) -> ModelSample:
        probs = np.asarray(probs, dtype=np.float64)
        k = len(self.atoms)
        kept: list[np.ndarray] = []
        found = tries = 0
        while found < n and tries < self.max_tries:
            size = min(self.batch, self.max_tries - tries)
            worlds = (rng.random((size, k)) < probs).astype(np.int8)
            ok = np.flatnonzero(self.oracle.consistent(self._embed(worlds)))
            if found + len(ok) >= n:
                ok = ok[:n - found]
                tries += int(ok[-1]) + 1
            else:
                tries += size
            found += len(ok)
            kept.append(worlds[ok])
        models = np.concatenate(kept) if kept else np.zeros((0, k), dtype=np.int8)
        if found >= n and n >= 2:
            value = (n - 1) / (tries - 1) if tries > 1 else 1.0
        else:
            value = found / tries if tries else float("nan")
        se = float(np.sqrt(max(value * (1.0 - value), 0.0) / tries)) if tries else float("nan")
        return ModelSample(models, None, tries, float(value), se, True,
                           info={"tries": tries, "complete": found >= n})


# ---------------------------------------------------------------------------
# Sequential importance sampling with an oracle for partial worlds
# ---------------------------------------------------------------------------


class SequentialModelSampler(_OracleAtoms):
    """Draw models atom by atom, asking the oracle which values are still possible.

    For each atom in turn that is still open, both values are tried: the value is set and
    the oracle propagates what follows (unit propagation of the SAT solver; other oracles
    propagate nothing). A value is *possible* if the world is still consistent; its
    *mass* is the probability of everything the step assigns, the atom itself and the
    propagated atoms. The value is chosen in proportion to its mass among the possible
    ones, and the propagated atoms are assigned with it. The importance weight of the
    finished model is the product, over the choices, of the total mass of the possible
    values (times the mass of what follows from the theory alone). Without propagation
    this is: choose true with probability ``p / Z``, where ``Z`` is the total probability
    of the possible values, and multiply the ``Z``. Propagation looks one step ahead: a
    value that forces many unlikely atoms is chosen less often, which keeps the weights
    more even. Atoms with probability 0 or 1 are fixed to their only value before
    anything is drawn; if that contradicts the theory no model has positive probability
    and the sample is empty. Otherwise every draw ends in a model.

    Oracle calls per draw: at most one per chosen atom when the oracle returns witnesses
    (the SAT oracle: the witness model shows one possible value, only the other is
    asked), at most two otherwise; propagated atoms need none. Calls on the same prefix
    are answered from the oracle's cache.

    **Guarantee, compared with the WeightME paper.** The paper assumes an exact weighted
    model sampler, or an ``(ε, δ)``-approximate one built from hashing with a logarithmic
    number of SAT calls. This sampler is neither: its draws follow the proposal described
    above, and exactness is restored by the importance weights, which are exact. Hence
    the unbiased and consistent estimates listed in the module documentation, with a
    variance that grows when the weights are uneven (reported as the effective sample
    size); there is no ``(ε, δ)`` bound, and the number of oracle calls per draw is linear
    in the number of atoms.

    :param oracle: An oracle with :attr:`~mowl.nesy.sampling.oracles.Oracle.partial`.
    :param atoms: The atoms to sample (default: all); the others stay open, so the
        models are models of the theory projected on ``atoms``.
    :param order: Optional order in which ``atoms`` are assigned (positions in ``atoms``).
    """

    def __init__(self, oracle: Oracle, atoms: Sequence[str] | None = None,
                 order: Sequence[int] | None = None):
        if not oracle.partial:
            raise ValueError(f"{type(oracle).__name__} cannot judge partial worlds; use "
                             f"SatOracle, CircuitOracle or ReasonerOracle.")
        self._set_atoms(oracle, atoms)
        self.order = list(range(len(self.atoms))) if order is None else list(order)
        if sorted(self.order) != list(range(len(self.atoms))):
            raise ValueError("`order` must be a permutation of the atom positions.")

    def _log_mass(self, old: np.ndarray, new: np.ndarray) -> float:
        """Log-probability of the sampled atoms that ``new`` assigns and ``old`` does not."""
        changed = np.flatnonzero(new != old)
        p = self._prob_at[changed]
        changed, p = changed[~np.isnan(p)], p[~np.isnan(p)]
        with np.errstate(divide="ignore"):
            return float(np.log(np.where(new[changed] == 1, p, 1.0 - p)).sum())

    def _branch(self, world: np.ndarray, position: int, value: int, known: bool):
        """The world after setting the atom to ``value`` and propagating, with the log
        mass of what that assigns; ``None`` if the value is impossible. ``known``: the
        value is already known to be possible."""
        trial = world.copy()
        trial[position] = value
        extended = self.oracle.propagate(trial)
        if extended is None:
            return None
        if not known and not self.oracle.consistent(trial):
            return None
        mass = self._log_mass(world, extended)
        return (mass, extended, trial) if np.isfinite(mass) else None

    def _draw(self, rng: np.random.Generator, base, base_log_mass, start_witness, free):
        world = base.copy()
        witness = start_witness
        log_weight = base_log_mass
        for j in free:
            position = int(self._positions[j])
            if world[position] != UNASSIGNED:
                continue                                  # already implied
            if witness is not None:
                # the witness shows one possible value; only the other one is asked
                shown = int(witness[position])
                branches = {shown: self._branch(world, position, shown, True),
                            1 - shown: self._branch(world, position, 1 - shown, False)}
            else:
                branches = {1: self._branch(world, position, 1, False)}
                # the prefix is consistent: if 1 is impossible, 0 is possible
                branches[0] = self._branch(world, position, 0, branches[1] is None)
            options = [v for v in (1, 0) if branches[v] is not None]
            if not options:
                return None, 0.0
            masses = np.array([branches[v][0] for v in options])
            top = masses.max()
            share = np.exp(masses - top)
            log_weight += top + np.log(share.sum())
            value = options[0] if rng.random() * share.sum() < share[0] else options[-1]
            _, world, trial = branches[value]
            if witness is not None and witness[position] != value:
                witness = self.oracle.witness(trial)
        return world[self._positions].copy(), float(log_weight)

    def sample(self, probs, n: int, rng: np.random.Generator) -> ModelSample:
        probs = np.asarray(probs, dtype=np.float64)
        k = len(self.atoms)
        none = ModelSample(np.zeros((0, k), dtype=np.int8), np.zeros(0), n, 0.0, 0.0,
                           False, info={"ess": 0.0}, log_weights=np.zeros(0),
                           log_value=-np.inf)
        self._prob_at = np.full(len(self.oracle.atoms), np.nan)
        self._prob_at[self._positions] = probs
        # Atoms with probability 0 or 1 have one value of positive probability: fix them
        # first. Afterwards every open atom has two values of positive probability and at
        # least one of them is possible, so no draw can die.
        start = np.full(len(self.oracle.atoms), UNASSIGNED, dtype=np.int8)
        fixed = (probs <= 0.0) | (probs >= 1.0)
        start[self._positions[fixed]] = (probs[fixed] >= 1.0).astype(np.int8)
        if not self.oracle.consistent(start):
            return none
        base = self.oracle.propagate(start)
        base_log_mass = self._log_mass(start, base) if base is not None else -np.inf
        if not np.isfinite(base_log_mass):
            return none
        witness = self.oracle.witness(start)
        free = [j for j in self.order if not fixed[j]]
        models, log_weights = [], []
        for _ in range(n):
            model, log_weight = self._draw(rng, base, base_log_mass, witness, free)
            if model is not None and np.isfinite(log_weight):
                models.append(model)
                log_weights.append(log_weight)
        if not models:
            return none
        log_weights = np.array(log_weights)
        top = log_weights.max()
        relative = np.zeros(n)                       # weights / exp(top); dead draws are 0
        relative[:len(models)] = np.exp(log_weights - top)
        log_value = float(top + np.log(relative.mean()))
        value = float(np.exp(log_value))
        alive = relative[:len(models)]
        return ModelSample(np.array(models, dtype=np.int8).reshape(-1, k),
                           np.exp(log_weights), n, value,
                           value * float(_se(relative) / relative.mean()), False,
                           info={"ess": float(alive.sum() ** 2 / (alive ** 2).sum())},
                           log_weights=log_weights, log_value=log_value)
