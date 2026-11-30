"""Credal-set training loss for SROIQ-OWL2DL-NeSy.

Implements the loss formulation from the Baobab paper: per-example
ground truth is no longer a single latent assignment but the **consistent
set** ``K_e``, defined as the set of latent assignments that satisfy the
ontology together with the observed evidence. The training objective is

    L = SemanticLoss(perception, K_e)
        + λ · KL( perception_posterior_over_K_e ‖ Uniform(K_e) )

The first term is the standard Semantic Loss restricted to ``K_e``
(implemented via WMC under evidence + per-model masking). The second
term — the *credal-spread regulariser* — pushes the perception toward
uniformity over ``K_e``, preventing collapse onto any single arbitrary
member when the evidence underdetermines the latent identity.

This is the right formulation for the partial-supervision regime of
SROIQ (§11.4 of the plan): in the *genuinely-ambiguous* case the
ground truth *is* the credal set, and a per-atom-independent predictor
cannot represent uniform mass over a structured set. The KL term is
what lets the perception escape that collapse.

Engineering note: ``K_e`` is computed by enumerating SDD models under
the evidence; the enumeration is exact and the cost is proportional to
``|K_e|``. For benchmarks where ``|K_e|`` is small (the typical
RS-suspect inputs in the literature), this is cheap. For larger sets a
sampling-based approximation should replace the exhaustive enumeration
— that is the natural follow-up.

Provenance: ported from ``baobab/sroiq/credal_loss.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch

from mowl.nesy.circuits.circuit import Circuit
from mowl.nesy.circuits.wmc_layer import WmcLayer


@dataclass
class CredalLoss:
    """Credal-set partial-supervision loss over a fixed circuit.

    The loss is intentionally split into the two summands so callers can
    inspect them separately and anneal the regulariser weight ``λ``.
    """

    circuit: Circuit
    lambda_spread: float = 1.0

    def __post_init__(self) -> None:
        self.wmc = WmcLayer(circuit=self.circuit)

    # ------------------------------------------------------------------
    # Consistent-set enumeration
    # ------------------------------------------------------------------

    def consistent_set(
        self,
        evidence: dict[str, bool],
        target_atoms: Iterable[str],
    ) -> list[dict[str, bool]]:
        """Enumerate every latent assignment to ``target_atoms`` that is
        compatible with the evidence + the ontology.

        Implementation: walk every model of the circuit, drop models
        contradicting ``evidence``, project onto ``target_atoms``, and
        deduplicate. For the small benchmarks of the Baobab paper this is
        cheap; for larger circuits the caller should swap in a
        sampling-based approximation.
        """
        targets = set(target_atoms)
        seen: set[frozenset[tuple[str, bool]]] = set()
        out: list[dict[str, bool]] = []
        for model in self.circuit.models():
            # Filter by evidence.
            if any(model.get(name) != val for name, val in evidence.items()):
                continue
            projection = {atom: model[atom] for atom in targets if atom in model}
            key = frozenset(projection.items())
            if key in seen:
                continue
            seen.add(key)
            out.append(projection)
        return out

    # ------------------------------------------------------------------
    # Loss components
    # ------------------------------------------------------------------

    def semantic_loss(
        self,
        atom_probs: torch.Tensor,
        evidence: dict[str, bool],
    ) -> torch.Tensor:
        """``-log WMC(theory ∧ evidence)`` under the perception's per-atom
        probabilities. This is the standard Semantic Loss restricted by
        evidence; it pushes the perception toward configurations that
        the ontology + evidence admit, without saying which one.
        """
        eps = torch.finfo(atom_probs.dtype).tiny
        w = self.wmc.wmc_with_evidence(atom_probs, evidence)
        return -torch.log(w.clamp_min(eps))

    def spread_kl(
        self,
        atom_probs: torch.Tensor,
        consistent_set: list[dict[str, bool]],
    ) -> torch.Tensor:
        """``KL( q ‖ Uniform(K_e) )`` where ``q[k]`` is the perception's
        marginal probability of assignment ``k ∈ K_e``.

        Computing ``q[k]`` exactly requires WMC with each target atom
        clamped. We use the product of per-atom marginals on the target
        atoms — exactly correct only under the (per-atom) independence
        assumption that this loss is designed to *combat*. The mismatch
        is precisely what the regulariser is fighting: the per-atom-
        independent ``q`` is forced toward uniformity over ``K_e``,
        which requires the perception to put mass on multiple atoms
        simultaneously in a way no per-atom-independent predictor can
        natively express.

        The atom_probs argument is the perception's posterior; we read
        per-atom probabilities directly from it without an additional
        WMC pass.
        """
        if not consistent_set:
            # Empty consistent set → ontology unsatisfiable under
            # evidence → return 0 (the semantic-loss term will be
            # large enough on its own; we don't want NaN from log 0).
            return torch.zeros((), dtype=atom_probs.dtype, device=atom_probs.device)

        eps = torch.finfo(atom_probs.dtype).tiny
        # q[k] = ∏_{atom ∈ k} (p[atom] if k[atom] else 1 - p[atom])
        log_q_list: list[torch.Tensor] = []
        for k in consistent_set:
            terms = []
            for atom, val in k.items():
                idx = self.circuit.atom_to_lit[atom] - 1
                p = atom_probs[..., idx].clamp(min=eps, max=1.0 - eps)
                terms.append(torch.log(p) if val else torch.log(1.0 - p))
            log_q_list.append(torch.stack(terms, dim=-1).sum(dim=-1))
        log_q = torch.stack(log_q_list, dim=-1)
        # Normalise within K_e: log_q_norm[k] = log_q[k] - logsumexp_k(log_q)
        log_z = torch.logsumexp(log_q, dim=-1, keepdim=True)
        log_q_norm = log_q - log_z

        log_uniform = -torch.log(
            torch.tensor(float(len(consistent_set)), dtype=atom_probs.dtype)
        )
        # KL(q ‖ uniform) = Σ_k q[k] · (log q[k] - log uniform)
        q = torch.exp(log_q_norm)
        return (q * (log_q_norm - log_uniform)).sum(dim=-1)

    def __call__(
        self,
        atom_probs: torch.Tensor,
        evidence: dict[str, bool],
        target_atoms: Iterable[str],
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, bool]]]:
        """Total credal loss + the two component terms for inspection.

        Returns ``(total, semloss, K_e)`` where ``total = semloss +
        λ · spread`` and ``K_e`` is the enumerated consistent set.
        """
        K_e = self.consistent_set(evidence, target_atoms)
        semloss = self.semantic_loss(atom_probs, evidence)
        spread = self.spread_kl(atom_probs, K_e)
        total = semloss + self.lambda_spread * spread
        return total, semloss, K_e
