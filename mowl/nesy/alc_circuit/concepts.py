"""ALC concept expressions, general concept inclusions and negation normal form.

Provenance: ported from the DL-NeSy repository (``dl_nesy/concepts.py`` and the AST of
``dl_nesy/alc_tableau.py``, commit 9e3e9014929c42eeac2fa5824a77a7e6750758d4). Only the ALC
part is ported: the SROIQ constructors (number restrictions, ``Self``, nominals, inverse
roles) and the RBox axioms belong to the SROIQ method of :mod:`mowl.nesy`. The AST is
unchanged; atomic concept and role names are strings (IRIs when the expressions come from an
OWL ontology, see :mod:`mowl.nesy.alc_circuit.owl`). ``conjoin``/``disjoin`` are new: OWL
class expressions are n-ary, the AST is binary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Top:
    def __repr__(self):
        return "⊤"


@dataclass(frozen=True)
class Bot:
    def __repr__(self):
        return "⊥"


@dataclass(frozen=True)
class Atom:
    name: str

    def __repr__(self):
        return self.name


@dataclass(frozen=True)
class Neg:
    concept: "Concept"

    def __repr__(self):
        return f"¬{self.concept}"


@dataclass(frozen=True)
class And:
    left: "Concept"
    right: "Concept"

    def __repr__(self):
        return f"({self.left} ⊓ {self.right})"


@dataclass(frozen=True)
class Or:
    left: "Concept"
    right: "Concept"

    def __repr__(self):
        return f"({self.left} ⊔ {self.right})"


@dataclass(frozen=True)
class Exists:
    role: str
    filler: "Concept"

    def __repr__(self):
        return f"∃{self.role}.{self.filler}"


@dataclass(frozen=True)
class ForAll:
    role: str
    filler: "Concept"

    def __repr__(self):
        return f"∀{self.role}.{self.filler}"


Concept = Top | Bot | Atom | Neg | And | Or | Exists | ForAll


@dataclass(frozen=True)
class GCI:
    """General concept inclusion ``lhs ⊑ rhs``."""

    lhs: Concept
    rhs: Concept

    def __repr__(self):
        return f"{self.lhs} ⊑ {self.rhs}"


def conjoin(parts: Iterable[Concept]) -> Concept:
    """Left-nested binary conjunction of ``parts`` (``⊤`` for no part)."""
    parts = list(parts)
    if not parts:
        return Top()
    out = parts[0]
    for p in parts[1:]:
        out = And(out, p)
    return out


def disjoin(parts: Iterable[Concept]) -> Concept:
    """Left-nested binary disjunction of ``parts`` (``⊥`` for no part)."""
    parts = list(parts)
    if not parts:
        return Bot()
    out = parts[0]
    for p in parts[1:]:
        out = Or(out, p)
    return out


def nnf(c: Concept) -> Concept:
    """Negation normal form: negation only in front of atomic concepts."""
    if isinstance(c, (Top, Bot, Atom)):
        return c
    if isinstance(c, Neg):
        return _nnf_neg(c.concept)
    if isinstance(c, And):
        return And(nnf(c.left), nnf(c.right))
    if isinstance(c, Or):
        return Or(nnf(c.left), nnf(c.right))
    if isinstance(c, Exists):
        return Exists(c.role, nnf(c.filler))
    if isinstance(c, ForAll):
        return ForAll(c.role, nnf(c.filler))
    raise ValueError(f"Unknown concept type: {type(c)}")


def _nnf_neg(c: Concept) -> Concept:
    """NNF of ``¬c``."""
    if isinstance(c, Top):
        return Bot()
    if isinstance(c, Bot):
        return Top()
    if isinstance(c, Atom):
        return Neg(c)
    if isinstance(c, Neg):
        return nnf(c.concept)
    if isinstance(c, And):
        return Or(_nnf_neg(c.left), _nnf_neg(c.right))
    if isinstance(c, Or):
        return And(_nnf_neg(c.left), _nnf_neg(c.right))
    if isinstance(c, Exists):
        return ForAll(c.role, _nnf_neg(c.filler))
    if isinstance(c, ForAll):
        return Exists(c.role, _nnf_neg(c.filler))
    raise ValueError(f"Unknown concept type: {type(c)}")


def gci_to_nnf(gci: GCI) -> Concept:
    """``C ⊑ D`` as the universal concept ``nnf(¬C ⊔ D)``."""
    return nnf(Or(Neg(gci.lhs), gci.rhs))


def atoms_of(c: Concept) -> set[str]:
    """Names of the atomic concepts occurring in ``c``."""
    if isinstance(c, Atom):
        return {c.name}
    if isinstance(c, (Top, Bot)):
        return set()
    if isinstance(c, Neg):
        return atoms_of(c.concept)
    if isinstance(c, (And, Or)):
        return atoms_of(c.left) | atoms_of(c.right)
    return atoms_of(c.filler)


def roles_of(c: Concept) -> set[str]:
    """Names of the roles occurring in ``c``."""
    if isinstance(c, (Atom, Top, Bot)):
        return set()
    if isinstance(c, Neg):
        return roles_of(c.concept)
    if isinstance(c, (And, Or)):
        return roles_of(c.left) | roles_of(c.right)
    return {c.role} | roles_of(c.filler)
