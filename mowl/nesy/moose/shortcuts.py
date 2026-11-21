"""Reasoning shortcuts on a compiled circuit: definition, witness enumeration, metrics.

Provenance: ported from the Moose repository (``moose/shortcuts/definitions.py``,
``detect.py`` and ``metrics.py``, commit d431c593b91643754626622baaf7752896fec88b); only
imports and docstrings changed.

A reasoning shortcut (RS) of an example is a total assignment that satisfies the theory
and the observed evidence but gives at least one *target* atom a value different from the
ground truth. Witnesses are enumerated exactly on the SDD
(:func:`enumerate_witnesses`); the metrics measure how much probability a model gives to the
truth against its witnesses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable

import torch

from mowl.nesy.circuits.circuit import Circuit
from mowl.nesy.circuits.wmc_layer import WmcLayer


@dataclass(frozen=True)
class RsContext:
    """Per-example context fed to the RS enumerator.

    Attributes
    ----------
    evidence
        Map from atom name to True/False — the observed axioms for
        the example. The enumerator clamps these in the SDD before
        searching for consistent latent assignments.
    ground_truth
        Map from atom name to True/False — the *true* latent
        assignment on the target concept atoms. A witness is a
        consistent latent assignment that disagrees with this on
        at least one entry.
    target_atoms
        The set of atom names that count as "target concepts"; only
        disagreement on these atoms makes a candidate a reasoning
        shortcut.
    """

    evidence: dict[str, bool]
    ground_truth: dict[str, bool]
    target_atoms: frozenset[str] = field(default_factory=frozenset)

    def is_witness(self, candidate: dict[str, bool]) -> bool:
        """``True`` iff ``candidate`` disagrees with the ground truth
        on at least one target atom."""
        for atom in self.target_atoms:
            if atom not in self.ground_truth:
                continue
            if candidate.get(atom) != self.ground_truth[atom]:
                return True
        return False


def _candidates(target_atoms: list[str]) -> Iterable[dict[str, bool]]:
    for bits in product((False, True), repeat=len(target_atoms)):
        yield dict(zip(target_atoms, bits))


def one_hot_groups(
    groups: list[list[str]],
) -> Callable[[list[str]], Iterable[dict[str, bool]]]:
    """Build a structured candidate generator: one-hot per atom group.

    Each group is a list of mutually-exclusive atoms (e.g. the 10
    digit atoms for one individual). The generator yields every
    Cartesian product of "exactly one True per group" assignments.
    Use this when the target space is large but the supervised
    concepts naturally partition into mutually-exclusive groups —
    100 candidates for two 10-element groups vs. 2^20 for the
    unstructured enumeration.
    """

    def gen(_target_atoms: list[str]) -> Iterable[dict[str, bool]]:
        choices_per_group = [list(range(len(g))) for g in groups]
        for picks in product(*choices_per_group):
            assignment: dict[str, bool] = {}
            for group_idx, pick in enumerate(picks):
                for atom_idx, atom in enumerate(groups[group_idx]):
                    assignment[atom] = (atom_idx == pick)
            yield assignment

    return gen


def _hard_weights(
    circuit: Circuit, *, true_atoms: Iterable[str] = (), false_atoms: Iterable[str] = ()
) -> dict[str, tuple[float, float]]:
    weights: dict[str, tuple[float, float]] = {}
    for a in true_atoms:
        weights[a] = (1.0, 0.0)
    for a in false_atoms:
        weights[a] = (0.0, 1.0)
    return weights


def is_realisable(
    circuit: Circuit, *, evidence: dict[str, bool], candidate: dict[str, bool]
) -> bool:
    """Return ``True`` iff ``evidence ∧ candidate`` has a satisfying extension.

    A candidate that contradicts the evidence on any atom is rejected
    immediately — without this check the conflicting hard clamps would
    silently override each other in the weight dict and produce a
    spurious "realisable" verdict on an inconsistent assignment.
    """
    for atom, value in candidate.items():
        if atom in evidence and evidence[atom] != value:
            return False

    merged = dict(evidence)
    merged.update(candidate)
    weights = _hard_weights(
        circuit,
        true_atoms=[a for a, v in merged.items() if v],
        false_atoms=[a for a, v in merged.items() if not v],
    )
    return circuit.wmc(weights) > 0


def enumerate_witnesses(
    circuit: Circuit,
    context: RsContext,
    *,
    max_witnesses: int | None = None,
    candidate_generator: Callable[[list[str]], Iterable[dict[str, bool]]] | None = None,
) -> list[dict[str, bool]]:
    """Return RS witnesses for ``context``, capped at ``max_witnesses``.

    A witness is returned as a dict ready to be used as ``evidence``
    in a follow-up WMC call (e.g. inside :class:`mowl.nesy.moose.training.RsAwareLoss`).
    The dict combines the context's evidence with the candidate
    target assignment, so the WMC layer treats the witness as a
    fully clamped state.

    ``candidate_generator`` lets the caller restrict the search to a
    structured candidate set (e.g. one-hot per concept group via
    :func:`one_hot_groups`). The default is exhaustive 2^|target|
    enumeration, which is fine for ≤ 16 target atoms but blows up
    for the relational benchmarks.
    """
    target_atoms = sorted(context.target_atoms)
    gen = candidate_generator or _candidates
    out: list[dict[str, bool]] = []
    for candidate in gen(target_atoms):
        if not context.is_witness(candidate):
            continue
        if not is_realisable(circuit, evidence=context.evidence, candidate=candidate):
            continue
        full = dict(context.evidence)
        full.update(candidate)
        out.append(full)
        if max_witnesses is not None and len(out) >= max_witnesses:
            break
    return out


def count_witnesses(circuit: Circuit, context: RsContext) -> int:
    """Number of distinct realisable RS witnesses for ``context``."""
    return len(enumerate_witnesses(circuit, context))


def witness_count(circuit: Circuit, context: RsContext) -> int:
    """Mean number of distinct realisable RS witnesses (one example)."""
    return count_witnesses(circuit, context)


def _model_score(
    layer: WmcLayer,
    atom_probs: torch.Tensor,
    assignment: dict[str, bool],
) -> float:
    """``P(assignment ∧ theory)`` under the independent perception model.

    Equal to the product of:

    * the per-atom Bernoulli probabilities of the *clamped* atoms in
      ``assignment``, evaluated against the perception output
      ``atom_probs`` (this term measures how much the encoder
      *agrees* with the candidate);
    * the WMC of the symbolic theory under the clamped assignment,
      with all unclamped atoms left at their continuous perception
      probabilities (this term measures how much *probability mass*
      the theory leaves around the candidate after summing out the
      free atoms).

    A candidate inconsistent with the theory has a WMC of 0 and
    therefore score 0; a candidate fully consistent with both the
    theory and a confident perception output has score close to 1.
    """
    # Bernoulli factor for the clamped atoms, taken from the
    # perception probabilities themselves (NOT from the hard clamp).
    bernoulli = 1.0
    for atom, value in assignment.items():
        idx = layer.circuit.atom_to_lit[atom] - 1
        p = float(atom_probs[idx])
        bernoulli *= p if value else (1.0 - p)

    # WMC factor under the clamp, integrating out the unclamped atoms
    # against their perception probabilities.
    wmc = layer.wmc_with_evidence(atom_probs, assignment).item()
    return bernoulli * wmc


def witness_coverage(
    layer: WmcLayer,
    atom_probs: torch.Tensor,
    context: RsContext,
    witnesses: Iterable[dict[str, bool]],
) -> float:
    """Posterior mass on the ground truth, normalised by truth + RS witnesses.

    A *soft* version of the rank-based metric: instead of asking
    whether the truth ranks above each witness, we form the
    normalised model score

    .. math::
        \\frac{s(\\text{truth})}{s(\\text{truth}) + \\sum_{w} s(w)}

    where ``s`` is :func:`_model_score`. This separates methods that
    place sharply different posterior masses on the same rank order
    — exactly the regime in which RS-awareness matters but a hard
    rank metric is invariant.
    """
    truth_assignment = dict(context.evidence)
    truth_assignment.update(context.ground_truth)
    truth_score = _model_score(layer, atom_probs, truth_assignment)
    witnesses = list(witnesses)
    if not witnesses:
        return 1.0
    witness_mass = sum(_model_score(layer, atom_probs, w) for w in witnesses)
    denom = truth_score + witness_mass
    if denom <= 0:
        return 0.0
    return truth_score / denom


def implicant_collapse(
    atom_probs: torch.Tensor, target_atoms: Iterable[int]
) -> float:
    """``1 - mean Bernoulli entropy`` over the target atoms.

    A value near 1 means each target atom is near 0 or 1 in the
    model's marginal — the independent factorisation has collapsed
    to a delta.
    """
    target_atoms = list(target_atoms)
    if not target_atoms:
        return 0.0
    eps = 1e-12
    p = atom_probs[..., target_atoms].clamp(eps, 1 - eps)
    entropy = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    # Normalise to [0, 1]: max entropy of one Bernoulli is log 2.
    mean_norm_entropy = (entropy / math.log(2)).mean().item()
    return 1.0 - mean_norm_entropy
