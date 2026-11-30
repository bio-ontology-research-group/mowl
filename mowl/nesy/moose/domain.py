"""Finite domains and the naming of ground atoms.

Provenance: ported from the Moose repository (``moose/grounding/domain.py``, commit
d431c593b91643754626622baaf7752896fec88b); the equality atom of the source (used only by
the SROIQ grounder of Baobab) is not ported.

Concept atoms are written ``"C(a)"`` and role atoms ``"r(a,b)"``. In mOWL the names are
IRIs, so an atom reads ``"http://x#Cat(http://x#tom)"``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    """A finite list of named individuals."""
    individuals: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.individuals)) != len(self.individuals):
            raise ValueError(f"duplicate individual names: {self.individuals}")

    def __iter__(self):
        return iter(self.individuals)

    def __len__(self) -> int:
        return len(self.individuals)


def concept_atom(concept: str, individual: str) -> str:
    """Canonical name of the propositional atom ``concept(individual)``."""
    return f"{concept}({individual})"


def role_atom(role: str, source: str, target: str) -> str:
    """Canonical name of the propositional atom ``role(source,target)``."""
    return f"{role}({source},{target})"
