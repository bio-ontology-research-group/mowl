"""Likelihood of observed atoms under the independent perception model.

The WMC layer's ``wmc_with_evidence`` *clamps* observed atoms (probability 1 for an observed
true atom, 0 for an observed false one). That gives the probability of the theory
*conditional on* the observations; the probability of the observations themselves
(``p`` or ``1 - p`` of every observed atom) is dropped, so a network gets no gradient on its
observed atoms from it. The functions here restore that factor to give the joint
``P(theory ∧ evidence)`` (the quantity the Moose paper writes as the semantic loss); the
clamped-only value is available with ``joint=False`` for results that follow the source
repository literally.
"""

from __future__ import annotations

from typing import Mapping

import torch

from mowl.nesy.circuits.wmc_layer import WmcLayer


def evidence_factor(layer: WmcLayer, atom_probs: torch.Tensor,
                    evidence: Mapping[str, bool]) -> torch.Tensor:
    """``∏ p(atom)`` over observed-true atoms and ``∏ (1 - p(atom))`` over observed-false
    ones, for ``atom_probs`` of shape ``(..., n_atoms)``."""
    eps = torch.finfo(atom_probs.dtype).tiny
    factor = torch.ones(atom_probs.shape[:-1], dtype=atom_probs.dtype,
                        device=atom_probs.device)
    for name, value in evidence.items():
        p = atom_probs[..., layer.circuit.atom_to_lit[name] - 1].clamp(min=eps, max=1.0 - eps)
        factor = factor * (p if value else 1.0 - p)
    return factor


def joint_wmc(layer: WmcLayer, atom_probs: torch.Tensor, evidence: Mapping[str, bool],
              joint: bool = True) -> torch.Tensor:
    """``P(theory ∧ evidence)`` (``joint=True``) or the clamped ``P(theory | evidence)``
    (``joint=False``, the source behaviour)."""
    evidence = dict(evidence)
    wmc = layer.wmc_with_evidence(atom_probs, evidence)
    return wmc * evidence_factor(layer, atom_probs, evidence) if joint else wmc
