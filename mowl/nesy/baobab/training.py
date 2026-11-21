"""Semantic-loss training component for compiled ontologies.

This is a training regime, separate from the compiler and the WMC layer: it turns the
probabilities that any network produces for the atoms of a
:class:`~mowl.nesy.baobab.compiler.BaobabCircuit` into a loss. It follows the
partial-supervision setting of the Baobab paper: a batch of examples, each with
probabilities for all atoms and (possibly) hard evidence on some of them.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch


def semantic_loss(compiled, atom_probs: torch.Tensor,
                  evidence: Mapping[str, bool] | Sequence[Mapping[str, bool]] | None = None,
                  reduction: str = "mean") -> torch.Tensor:
    """Negative log-likelihood that the ontology holds, given evidence.

    * Without ``evidence``: ``-log P(ontology holds)``, the semantic loss of Xu et al.
      (2018).
    * With ``evidence`` (a dict of observed atoms, or one dict per row of the batch):
      ``-log P(evidence ∧ ontology) / P(ontology)``, the conditional likelihood of the
      observations under the ontology.

    :param compiled: A :class:`~mowl.nesy.baobab.compiler.BaobabCircuit`.
    :param atom_probs: ``(n_atoms,)`` or ``(batch, n_atoms)`` probabilities, e.g. the
        sigmoid of a network output (see :meth:`BaobabCircuit.atom_probs` for the order).
    :param evidence: Atom name to bool.
    :param reduction: ``"mean"``, ``"sum"`` or ``"none"``.
    """
    if evidence is None:
        loss = compiled.semantic_loss(atom_probs)
    elif isinstance(evidence, Mapping):
        loss = -compiled.conditional_log_likelihood(atom_probs, evidence)
    else:
        if atom_probs.dim() != 2 or len(evidence) != atom_probs.shape[0]:
            raise ValueError("Per-example evidence needs a (batch, n_atoms) tensor and "
                             "one dict per row.")
        loss = torch.stack([-compiled.conditional_log_likelihood(atom_probs[i], e)
                            for i, e in enumerate(evidence)])
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError("reduction must be 'mean', 'sum' or 'none'.")
