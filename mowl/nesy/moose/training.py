"""Training objectives on a compiled Moose circuit.

Provenance: ported from the Moose repository (``moose/nesy/methods.py``, commit
d431c593b91643754626622baaf7752896fec88b): ``SemanticLossWmc`` and the RS-aware objective
(``RsAware``, described in section 6 of the paper in ``paper-neurips-old/`` of that
repository). In the source ``RsAware`` is commented out of ``methods.py`` at this commit
while ``tests/test_methods.py`` still imports it; it is restored here from that block,
unchanged in its arithmetic.

These are small reusable training components: they map per-atom probabilities (from any
network) and per-example evidence to a scalar loss, and know nothing about perception
networks, datasets or optimisers. Perception networks, the MNIST / Pizzaiolo drivers and
the baselines (DeepProbLog, BEARS, NeSy-Diffusion, LTN) stay in the source repository.

Evidence is a dict from atom name to bool: the observed axioms of one example, for example
``{"Cat(img1)": True}``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

from mowl.nesy.circuits.wmc_layer import WmcLayer

from .evidence import joint_wmc


@dataclass
class SemanticLoss:
    """``-log P(theory ∧ evidence)`` per example, averaged over the batch.

    :param layer: The :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer` of the circuit
        (``MooseCircuit.layer``).
    :param joint: Include the probability of the observed atoms (``P(theory ∧ evidence)``,
        the default). ``False`` clamps the observed atoms and drops that factor, which is
        what the source repository's ``SemanticLossWmc`` computes (the network then gets no
        gradient from its own observed atoms); see :mod:`mowl.nesy.moose.evidence`.
    """

    layer: WmcLayer
    joint: bool = True

    def __call__(self, atom_probs: torch.Tensor,
                 evidence_per_example: Sequence[Mapping[str, bool]]) -> torch.Tensor:
        """:param atom_probs: Tensor ``(B, n_atoms)``.
        :param evidence_per_example: ``B`` evidence dicts."""
        eps = torch.finfo(atom_probs.dtype).tiny
        losses = []
        for i, ev in enumerate(evidence_per_example):
            wmc = joint_wmc(self.layer, atom_probs[i], ev, self.joint)
            losses.append(-torch.log(wmc.clamp_min(eps)))
        return torch.stack(losses).mean()


@dataclass
class RsAwareLoss:
    """Semantic loss plus a counterfactual margin against reasoning-shortcut witnesses.

    .. math::
        L = SL(\\Phi \\wedge e) + \\lambda \\sum_{w} \\max(0, m + SL(\\Phi \\wedge e)
        - SL(\\Phi \\wedge w))

    where ``SL`` is the semantic loss and ``w`` ranges over the witnesses of the example
    (assignments that satisfy the theory and the evidence but give a target atom a wrong
    value; see :func:`mowl.nesy.moose.shortcuts.enumerate_witnesses`). The hinge asks the
    truth to have a lower loss than every witness by at least the margin ``m``. Without
    witnesses it is the plain semantic loss.

    :param layer: The WMC layer of the circuit.
    :param margin: The margin ``m``.
    :param rs_weight: The weight ``λ``.
    :param joint: As in :class:`SemanticLoss`. With ``joint=True`` (default) a witness is
        scored with the probability of its own atoms, so the hinge pulls the probability of
        the shortcut atoms down and of the true ones up; with ``False`` (source behaviour)
        the witness atoms are clamped and only the free atoms carry gradient.
    """

    layer: WmcLayer
    margin: float = 1.0
    rs_weight: float = 0.5
    joint: bool = True

    def __call__(self, atom_probs: torch.Tensor,
                 evidence_per_example: Sequence[Mapping[str, bool]],
                 rs_witnesses: Sequence[Sequence[Mapping[str, bool]]] | None = None
                 ) -> torch.Tensor:
        """:param rs_witnesses: For each example, its witnesses (evidence dicts)."""
        eps = torch.finfo(atom_probs.dtype).tiny
        if rs_witnesses is None:
            rs_witnesses = [() for _ in evidence_per_example]
        per_example = []
        for i, ev in enumerate(evidence_per_example):
            wmc_truth = joint_wmc(self.layer, atom_probs[i], ev, self.joint)
            sl_truth = -torch.log(wmc_truth.clamp_min(eps))
            margin_term = atom_probs.new_zeros(())
            for w in rs_witnesses[i]:
                wmc_w = joint_wmc(self.layer, atom_probs[i], w, self.joint)
                sl_w = -torch.log(wmc_w.clamp_min(eps))
                margin_term = margin_term + F.relu(self.margin + sl_truth - sl_w)
            per_example.append(sl_truth + self.rs_weight * margin_term)
        return torch.stack(per_example).mean()
