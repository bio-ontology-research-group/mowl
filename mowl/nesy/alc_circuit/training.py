"""A semantic-loss training step for any network that outputs atom probabilities.

Provenance: the training loop of ``test_pipeline.py::test_synthetic_training`` in the DL-NeSy
repository (commit 9e3e9014929c42eeac2fa5824a77a7e6750758d4): binary cross-entropy on the
supervised atoms plus ``weight`` times the semantic loss ``-log WMC``. It is independent of
the circuit (anything with a ``semantic_loss`` method works, e.g. :class:`ALCCircuit` or
:class:`mowl.nesy.circuits.WmcLayer`) and of the network. Perception networks and datasets
(MNIST, CIFAR) live in the source repository and are not part of mOWL.
"""

from __future__ import annotations

import torch


def semantic_loss_step(model, optimizer, inputs, targets, circuit, weight: float = 0.5,
                       supervised: torch.Tensor | None = None) -> dict:
    """One optimisation step on ``BCE(supervised atoms) + weight * mean(-log WMC)``.

    :param model: Module mapping ``inputs`` to atom probabilities of shape ``(B, n_atoms)``.
    :param optimizer: A torch optimizer over the parameters of ``model``.
    :param inputs: Network input.
    :param targets: Labels, ``(B, n_atoms)`` in {0, 1} (entries outside ``supervised`` are
        ignored).
    :param circuit: Object with ``semantic_loss(probs) -> (B,)``.
    :param weight: Weight of the semantic loss.
    :param supervised: Optional index tensor or boolean mask over the atoms that have labels;
        by default all.
    :returns: ``{"loss", "supervised", "semantic"}`` as floats.
    """
    probs = model(inputs)
    if supervised is None:
        sup = torch.nn.functional.binary_cross_entropy(probs, targets)
    else:
        sup = torch.nn.functional.binary_cross_entropy(probs[:, supervised],
                                                       targets[:, supervised])
    sem = circuit.semantic_loss(probs).mean()
    loss = sup + weight * sem
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return {"loss": loss.item(), "supervised": sup.item(), "semantic": sem.item()}
