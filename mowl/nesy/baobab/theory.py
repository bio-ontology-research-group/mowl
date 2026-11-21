"""Finite domains and grounded propositional theories.

Provenance: ``Domain`` and the atom-naming helpers are ported from
``baobab/grounding/domain.py`` and ``GroundTheory`` from
``baobab/grounding/ground_horn.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625). The Horn-program grounder that shares
``ground_horn.py`` in the source belongs to the EL++ pipeline (Moose) and is not part
of this package.

A domain is a list of named individuals plus a naming convention for ground
propositional atoms:

* concept atoms are written ``"C(a)"`` for concept ``C`` and individual ``a``;
* role atoms are written ``"r(a,b)"``;
* equality atoms are written ``"≈(a,b)"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mowl.nesy.circuits.formula import Formula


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
    """Canonical name for the propositional atom ``concept(individual)``."""
    return f"{concept}({individual})"


def role_atom(role: str, source: str, target: str) -> str:
    """Canonical name for the propositional atom ``role(source, target)``."""
    return f"{role}({source},{target})"


def eq_atom(a: str, b: str) -> str:
    """Canonical name for the propositional equality atom ``a ≈ b``."""
    return f"≈({a},{b})"


@dataclass
class GroundTheory:
    """A grounded propositional theory ready for SDD compilation."""

    atoms: list[str] = field(default_factory=list)
    """Ordered list of propositional atom names. The position in this
    list is the canonical 0-based index used by the WMC layer when it
    binds per-atom probabilities to SDD literals."""

    atom_index: dict[str, int] = field(default_factory=dict)
    """Reverse map from atom name to index in :attr:`atoms`."""

    clauses: list[Formula] = field(default_factory=list)
    """One formula per ground clause schema. The whole theory is the
    conjunction of these formulas."""

    domain: Domain = field(default_factory=lambda: Domain(()))

    concept_atoms: dict[tuple[str, str], str] = field(default_factory=dict)
    """Map ``(concept, individual) → atom name``."""

    role_atoms: dict[tuple[str, str, str], str] = field(default_factory=dict)
    """Map ``(role, source, target) → atom name``."""

    eq_atoms: dict[tuple[str, str], str] = field(default_factory=dict)
    """Map ``(a, b) → atom name`` for the equality predicate. Populated
    only when the SROIQ grounder enables equality reasoning."""

    role_typing: dict[str, tuple[frozenset[str], frozenset[str]]] = field(default_factory=dict)
    """Optional per-role ``(allowed sources, allowed targets)`` derived from
    the role's declared domain/range. When a role is present here, the
    grounder allocates ``R(a,b)`` only for ``a`` in the sources and ``b`` in
    the targets, and treats every other ``R(a,b)`` as the false constant
    (it is provably false -- ``a`` or ``b`` violates the declared domain/range
    -- so the model set is unchanged). Roles absent here are grounded over the
    full domain square."""

    def add_atom(self, name: str) -> None:
        if name not in self.atom_index:
            self.atom_index[name] = len(self.atoms)
            self.atoms.append(name)

    def index_of(self, name: str) -> int:
        return self.atom_index[name]
