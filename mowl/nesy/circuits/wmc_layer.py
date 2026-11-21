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

Provenance: ported from ``baobab/nesy/wmc_layer.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
This file is part of the circuit back end shared by the neuro-symbolic methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mowl.nesy.circuits.circuit import Circuit

if TYPE_CHECKING:  # pragma: no cover
    from pysdd.sdd import SddNode


# ---------------------------------------------------------------------------
# Bottom-up WMC traversal
# ---------------------------------------------------------------------------


def _wmc_node(
    node: "SddNode",
    pos_weights: torch.Tensor,
    neg_weights: torch.Tensor,
    cache: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Recursive WMC of an SDD node.

    Parameters
    ----------
    node
        A PySDD ``SddNode``.
    pos_weights
        Tensor of shape ``(B, n_atoms)`` whose ``[:, i-1]`` entry is the
        probability of the positive literal of variable ``i``.
    neg_weights
        Tensor of shape ``(B, n_atoms)`` whose ``[:, i-1]`` entry is
        ``1 - pos_weights[:, i-1]``. We pass it pre-computed because
        the same negative weight is read by every literal node and
        we want to share the subtraction across the recursion.
    cache
        Memoisation map keyed by SDD node id, valued by the WMC tensor
        for that node.
    """
    nid = node.id
    if nid in cache:
        return cache[nid]

    if node.is_true():
        result = torch.ones((), dtype=pos_weights.dtype, device=pos_weights.device)
    elif node.is_false():
        result = torch.zeros((), dtype=pos_weights.dtype, device=pos_weights.device)
    elif node.is_literal():
        lit = node.literal
        idx = abs(lit) - 1
        if lit > 0:
            result = pos_weights[..., idx]
        else:
            result = neg_weights[..., idx]
    else:
        # Decision node: a partition of (prime_i, sub_i) pairs.
        terms = []
        for prime, sub in node.elements():
            wp = _wmc_node(prime, pos_weights, neg_weights, cache)
            ws = _wmc_node(sub, pos_weights, neg_weights, cache)
            terms.append(wp * ws)
        result = torch.stack(terms, dim=-1).sum(dim=-1)

    cache[nid] = result
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class WmcLayer:
    """Differentiable WMC over a fixed :class:`Circuit`.

    The layer is *not* a torch ``nn.Module`` because it has no learned
    parameters; it is a thin functional wrapper that owns a reference
    to the compiled circuit and exposes ``__call__``.
    """

    circuit: Circuit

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
            of ``atom_probs``) with the WMC value.
        """
        if atom_probs.shape[-1] != self.circuit.num_atoms():
            raise ValueError(
                f"expected {self.circuit.num_atoms()} atom probabilities, "
                f"got {atom_probs.shape[-1]}"
            )
        # Clamp to a numerically safe range so log(WMC) is finite.
        eps = torch.finfo(atom_probs.dtype).tiny
        pos = atom_probs.clamp(min=eps, max=1.0 - eps)
        neg = 1.0 - pos
        cache: dict[int, torch.Tensor] = {}
        return _wmc_node(self.circuit.root, pos, neg, cache)

    def semantic_loss(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """``-log WMC`` — the Semantic Loss of Xu et al. (2018)."""
        wmc = self(atom_probs)
        return -torch.log(wmc.clamp_min(torch.finfo(atom_probs.dtype).tiny))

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
        eps = torch.finfo(atom_probs.dtype).tiny
        num = self.wmc_with_evidence(atom_probs, evidence)
        den = self(atom_probs)
        return torch.log(num.clamp_min(eps)) - torch.log(den.clamp_min(eps))
