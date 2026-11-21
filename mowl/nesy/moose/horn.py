"""Translate a saturated EL++ TBox into a schematic Horn program.

Provenance: ported from the Moose repository (``moose/elpp/horn.py``, commit
d431c593b91643754626622baaf7752896fec88b).

The program has a *definite* part (``B(x) ← A₁(x), …, Aₙ(x)``) and an *integrity* part
(headless clauses ``← A₁(x), …, Aₙ(x)``, from ``⊑ ⊥`` and disjointness). Both are Horn;
only the definite part is a definite program.

Differences from the source, all of them fixes of clauses the source lost:

* ``to_horn`` takes the original normalised axioms (they are needed for the multi-body
  clauses of NF2) and stores in the program everything the grounder needs: the NF4 axioms
  (propositional closure of existentials on the left), role inclusions and role
  compositions. In the source, the grounder had to be handed the axioms a second time and
  never grounded role inclusions or compositions, although its docstring said so.
* Axioms with ``⊤`` on the left (``⊤ ⊑ B``) become facts (a definite clause with an empty
  body, true for every individual); ``⊤ ⊑ ⊥`` becomes an empty integrity clause (the
  theory is unsatisfiable). The source skipped ``⊤`` and lost them.
* ``∃R.A ⊑ ⊥`` is kept as a goal clause over the role atom (the source grounder raised a
  ``KeyError`` on it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .axioms import BOTTOM, NF2, NF4, NF6, NF7, TOP
from .completion import CompletionResult


@dataclass(frozen=True)
class DefiniteClause:
    """``head(x) ← body₁(x), …, bodyₙ(x)`` over one individual (empty body: a fact)."""
    head: str
    body: frozenset[str]


@dataclass(frozen=True)
class IntegrityClause:
    """``← body₁(x), …, bodyₙ(x)``, a goal (headless) Horn clause."""
    body: frozenset[str]


@dataclass(frozen=True)
class RoleClause:
    """``r(x, y) ← body(x)``: a saturated existential edge from ``body`` to ``filler``.

    Kept for inspection; it is not grounded (existentials are open world, see
    :mod:`mowl.nesy.moose.ground_horn`).
    """
    role: str
    body: str
    filler: str


@dataclass(frozen=True)
class RoleExistsClause:
    """``C(x) ← R(x, y), B(y)`` (``C`` is ``⊥`` for a goal clause): an NF4 axiom
    ``∃R.B ⊑ C``, grounded to every ordered pair of individuals."""
    role: str
    filler: str
    sup: str


@dataclass
class HornProgram:
    """Schematic Horn program produced by :func:`to_horn`."""
    definite: set[DefiniteClause] = field(default_factory=set)
    integrity: set[IntegrityClause] = field(default_factory=set)
    role: set[RoleClause] = field(default_factory=set)
    exists_left: set[RoleExistsClause] = field(default_factory=set)
    role_inclusions: set[tuple[str, str]] = field(default_factory=set)
    role_chains: set[tuple[str, str, str]] = field(default_factory=set)
    concept_names: set[str] = field(default_factory=set)
    role_names: set[str] = field(default_factory=set)

    def is_definite(self) -> bool:
        """``True`` iff the program has no integrity clauses (and no ``∃R.B ⊑ ⊥``)."""
        return not self.integrity and not any(c.sup == BOTTOM for c in self.exists_left)


def to_horn(result: CompletionResult, axioms: Iterable) -> HornProgram:
    """Translate a saturated TBox into a schematic Horn program.

    :param result: The :class:`CompletionResult` of :class:`Completion` run on ``axioms``.
    :param axioms: The normalised axioms that were saturated.
    """
    axioms = list(axioms)
    program = HornProgram()
    program.concept_names = {c for c in result.concept_names if c not in (TOP, BOTTOM)}
    program.role_names = set(result.role_names)

    for c, sups in result.sub_super.items():
        if c == BOTTOM:
            continue
        for d in sups:
            if d == c or d == TOP:
                continue
            if d == BOTTOM:
                program.integrity.add(
                    IntegrityClause(frozenset() if c == TOP else frozenset({c})))
            elif c == TOP:
                program.definite.add(DefiniteClause(head=d, body=frozenset()))
            else:
                program.definite.add(DefiniteClause(head=d, body=frozenset({c})))

    for c, edge_set in result.edges.items():
        if c in (TOP, BOTTOM):
            continue
        for (role, filler) in edge_set:
            if filler == BOTTOM:
                program.integrity.add(IntegrityClause(frozenset({c})))
            else:
                program.role.add(RoleClause(role=role, body=c, filler=filler))

    for ax in axioms:
        if isinstance(ax, NF2):
            body = frozenset(b for b in (ax.sub1, ax.sub2) if b != TOP)
            if ax.sup == BOTTOM:
                program.integrity.add(IntegrityClause(body))
            elif ax.sup != TOP:
                program.definite.add(DefiniteClause(head=ax.sup, body=body))
        elif isinstance(ax, NF4):
            program.exists_left.add(RoleExistsClause(ax.role, ax.filler, ax.sup))
        elif isinstance(ax, NF6):
            program.role_inclusions.add((ax.sub, ax.sup))
        elif isinstance(ax, NF7):
            program.role_chains.add((ax.r1, ax.r2, ax.sup))

    return program
