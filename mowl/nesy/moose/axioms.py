"""Normalised EL++ axioms of the Moose pipeline.

Provenance: ported from the Moose repository (``moose/elpp/axioms.py``, commit
d431c593b91643754626622baaf7752896fec88b). Nominal normal forms of the source (``NFnomR``,
``NFnomL``) are not ported: the source indexes them but its saturation and grounding do not
use them, and mOWL's EL normaliser drops nominals.

Every TBox axiom takes one of the forms below (Kazakov, Kroetzsch and Simancik, *The
Incredible ELK*, JAR 2014, Sec. 3). Top and bottom are the strings ``"⊤"`` and ``"⊥"``;
concept and role names are strings (in mOWL: IRIs).

================  ===================================
NF1   ``A ⊑ B``                  concept inclusion
NF2   ``A₁ ⊓ A₂ ⊑ B``           conjunction on the left
NF3   ``A ⊑ ∃R.B``              existential on the right
NF4   ``∃R.A ⊑ B``              existential on the left
NF5   ``A ⊑ ⊥``                 unsatisfiability
NF6   ``R ⊑ S``                 role inclusion
NF7   ``R₁ ∘ R₂ ⊑ S``           role composition
================  ===================================

Disjointness ``A ⊓ B ⊑ ⊥`` is an :class:`NF2` with ``sup = "⊥"``; ``∃R.A ⊑ ⊥`` is an
:class:`NF4` with ``sup = "⊥"``.
"""

from __future__ import annotations

from dataclasses import dataclass

TOP = "⊤"
BOTTOM = "⊥"


@dataclass(frozen=True)
class NF1:
    """``A ⊑ B``."""
    sub: str
    sup: str


@dataclass(frozen=True)
class NF2:
    """``A₁ ⊓ A₂ ⊑ B``."""
    sub1: str
    sub2: str
    sup: str


@dataclass(frozen=True)
class NF3:
    """``A ⊑ ∃R.B``."""
    sub: str
    role: str
    filler: str


@dataclass(frozen=True)
class NF4:
    """``∃R.A ⊑ B``."""
    role: str
    filler: str
    sup: str


@dataclass(frozen=True)
class NF5:
    """``A ⊑ ⊥``."""
    sub: str


@dataclass(frozen=True)
class NF6:
    """``R ⊑ S``."""
    sub: str
    sup: str


@dataclass(frozen=True)
class NF7:
    """``R₁ ∘ R₂ ⊑ S``."""
    r1: str
    r2: str
    sup: str


Axiom = NF1 | NF2 | NF3 | NF4 | NF5 | NF6 | NF7


def is_disjointness(ax: Axiom) -> bool:
    """``A ⊓ B ⊑ ⊥``, the EL++ way of writing disjointness."""
    return isinstance(ax, NF2) and ax.sup == BOTTOM


def is_unsat(ax: Axiom) -> bool:
    """An axiom whose right-hand side is ⊥."""
    return isinstance(ax, NF5) or is_disjointness(ax) or (
        isinstance(ax, (NF1, NF4)) and ax.sup == BOTTOM)
