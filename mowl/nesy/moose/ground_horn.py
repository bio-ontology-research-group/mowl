"""Ground a schematic Horn program over a finite domain.

Provenance: ported from the Moose repository (``moose/grounding/ground_horn.py``, commit
d431c593b91643754626622baaf7752896fec88b); see :mod:`mowl.nesy.moose.horn` for the
differences.

Encoding
--------
Atoms: ``C(a)`` for every concept name ``C`` and individual ``a``; ``r(a,b)`` for every
role name ``r`` and ordered pair ``(a, b)``. The theory is the conjunction of:

* definite clauses ``A₁(a) ∧ … ∧ Aₙ(a) → B(a)`` for every individual ``a`` (an empty body
  gives the fact ``B(a)``);
* integrity clauses ``¬(A₁(a) ∧ … ∧ Aₙ(a))``;
* NF4 closures ``R(a,b) ∧ B(b) → C(a)`` (or ``¬(R(a,b) ∧ B(b))`` when ``C`` is ``⊥``) for
  every ordered pair, so that an observed role assertion reaches a concept atom;
* role inclusions ``R(a,b) → S(a,b)`` and compositions ``R(a,b) ∧ S(b,c) → T(a,c)`` over
  the domain.

Existentials on the right (NF3) are deliberately not grounded: EL++ is open world, the
witness of ``A ⊑ ∃R.B`` need not be in the finite domain (forcing it would make every
cyclic ontology unsatisfiable on a small domain). Their content enters through the
saturated subsumptions of :class:`mowl.nesy.moose.completion.Completion`.

Consequence, stated honestly: the grounded theory is sound (every model of the ontology
over the domain satisfies it) and complete for reasoning that uses named individuals,
their saturated subsumptions, NF4 and role axioms. It does not derive consequences that
need an anonymous witness *between* two named individuals' roles (for example a role chain
``r ∘ s ⊑ t`` where ``r(a,b)`` is asserted and the ``s``-successor of ``b`` exists only
through ``B ⊑ ∃s.C``).

Observed axioms (evidence) are not part of the theory; they are clamped by the WMC layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mowl.nesy.circuits.formula import Atom, Formula, Not, conj, implies

from .domain import Domain, concept_atom, role_atom
from .horn import HornProgram
from .axioms import BOTTOM, TOP


@dataclass
class GroundTheory:
    """A grounded propositional theory ready for SDD compilation."""

    atoms: list[str] = field(default_factory=list)
    """Ordered atom names; the position is the 0-based index used by the WMC layer."""

    atom_index: dict[str, int] = field(default_factory=dict)
    """Reverse map from atom name to index in :attr:`atoms`."""

    clauses: list[Formula] = field(default_factory=list)
    """The theory is the conjunction of these formulas."""

    domain: Domain = field(default_factory=lambda: Domain(()))

    concept_atoms: dict[tuple[str, str], str] = field(default_factory=dict)
    """Map ``(concept, individual) -> atom name``."""

    role_atoms: dict[tuple[str, str, str], str] = field(default_factory=dict)
    """Map ``(role, source, target) -> atom name``."""

    def add_atom(self, name: str) -> None:
        if name not in self.atom_index:
            self.atom_index[name] = len(self.atoms)
            self.atoms.append(name)

    def index_of(self, name: str) -> int:
        return self.atom_index[name]


def ground(program: HornProgram, domain: Domain, extra_concepts=(),
           extra_roles=()) -> GroundTheory:
    """Ground ``program`` over ``domain``.

    :param extra_concepts: Further concept names that get atoms but occur in no clause
        (for example classes that only occur in ABox assertions).
    :param extra_roles: Likewise for role names.

    The order of atoms is deterministic: concept atoms sorted by (concept, individual
    order), then role atoms sorted by (role, source, target).
    """
    if len(domain) == 0:
        raise ValueError("the domain needs at least one individual")
    theory = GroundTheory(domain=domain)

    for c in sorted(set(program.concept_names) | set(extra_concepts)):
        for a in domain:
            name = concept_atom(c, a)
            theory.add_atom(name)
            theory.concept_atoms[(c, a)] = name

    for r in sorted(set(program.role_names) | set(extra_roles)):
        for a in domain:
            for b in domain:
                name = role_atom(r, a, b)
                theory.add_atom(name)
                theory.role_atoms[(r, a, b)] = name

    def c_atom(c: str, a: str) -> Atom:
        return Atom(theory.concept_atoms[(c, a)])

    def r_atom(r: str, a: str, b: str) -> Atom:
        return Atom(theory.role_atoms[(r, a, b)])

    def body(concepts, a: str):
        return conj(c_atom(b, a) for b in sorted(concepts) if b != TOP)

    for clause in sorted(program.definite, key=lambda c: (c.head, sorted(c.body))):
        for a in domain:
            if clause.body:
                theory.clauses.append(implies(body(clause.body, a), c_atom(clause.head, a)))
            else:
                theory.clauses.append(c_atom(clause.head, a))

    for clause in sorted(program.integrity, key=lambda c: sorted(c.body)):
        for a in domain:
            theory.clauses.append(Not(body(clause.body, a)))

    for ex in sorted(program.exists_left, key=lambda e: (e.role, e.filler, e.sup)):
        for src in domain:
            for tgt in domain:
                parts = [r_atom(ex.role, src, tgt)]
                if ex.filler != TOP:
                    parts.append(c_atom(ex.filler, tgt))
                ant = conj(parts)
                if ex.sup == BOTTOM:
                    theory.clauses.append(Not(ant))
                else:
                    theory.clauses.append(implies(ant, c_atom(ex.sup, src)))

    for sub, sup in sorted(program.role_inclusions):
        for a in domain:
            for b in domain:
                theory.clauses.append(implies(r_atom(sub, a, b), r_atom(sup, a, b)))

    for r1, r2, sup in sorted(program.role_chains):
        for a in domain:
            for b in domain:
                for c in domain:
                    theory.clauses.append(
                        implies(conj((r_atom(r1, a, b), r_atom(r2, b, c))), r_atom(sup, a, c)))

    return theory
