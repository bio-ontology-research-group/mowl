"""Grounding of an ALC TBox (and optionally ABox) to propositional formulas.

Provenance: replaces ``ground_alc_tbox`` / ``_ground_gci`` of the DL-NeSy repository
(``dl_nesy/alc_tableau.py``, commit 9e3e9014929c42eeac2fa5824a77a7e6750758d4), which handled a
few hand-picked axiom shapes (atomic subsumptions, binary conjunctions, ``A ⊑ ∀r.B`` over
the asserted role edges) and left ``A ⊑ B ⊔ C`` and ``A ⊑ ∃r.B`` as ``pass``; the
experiment scripts added the disjunctive clauses by hand. This module grounds *every* ALC
axiom, with the same variable convention (one Boolean variable per concept name and
individual) and the role assertions as variables as well.

Semantics (finite domain). The domain ``Δ`` is the individuals plus ``n_witnesses`` anonymous
elements. Atoms: ``A(a)`` for each concept name ``A`` and ``a ∈ Δ`` and ``r(a, b)`` for each
role name and ``a, b ∈ Δ``. Every GCI ``C ⊑ D`` is grounded for every ``x ∈ Δ`` as the
formula of ``nnf(¬C ⊔ D)`` at ``x``, with ``⊓`` and ``⊔`` as ``∧`` and ``∨``,
``(∃r.C)(x) = ⋁_y (r(x, y) ∧ C(y))`` and ``(∀r.C)(x) = ⋀_y (¬r(x, y) ∨ C(y))``. A model of
the formula is exactly an interpretation over ``Δ`` that satisfies the TBox. Consequences:

* Soundness: if the formula is satisfied by an assignment, the ontology (with the
  corresponding assertions) has a model, so a reasoner finds it consistent.
* Not complete in general: an ontology that needs more fresh individuals than ``Δ`` has
  (for example a cycle of existential restrictions that cannot be folded back into ``Δ``)
  has no model over ``Δ``. Increase ``n_witnesses``. For TBoxes without ``∃`` the
  witnesses are not needed. The size is ``O(|T| · |Δ|^(d+1))`` for role depth ``d`` and
  ``O(|R| · |Δ|^2)`` role atoms, so this is for small domains.
* Distinct domain elements are distinct individuals (no equality reasoning).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mowl.nesy.circuits.formula import And, Atom as FAtom, Formula, Not, Or

from .concepts import (And as CAnd, Atom, Bot, Concept, Exists, ForAll, Neg, Or as COr, Top,
                       atoms_of, gci_to_nnf, nnf, roles_of)

WITNESS_PREFIX = "urn:mowl:nesy:witness:"

_TRUE = And(())
_FALSE = Or(())


def _is_true(f) -> bool:
    return isinstance(f, And) and not f.args


def _is_false(f) -> bool:
    return isinstance(f, Or) and not f.args


def _and(parts) -> Formula:
    out = []
    for p in parts:
        if _is_false(p):
            return _FALSE
        if not _is_true(p):
            out.append(p)
    if not out:
        return _TRUE
    return out[0] if len(out) == 1 else And(tuple(out))


def _or(parts) -> Formula:
    out = []
    for p in parts:
        if _is_true(p):
            return _TRUE
        if not _is_false(p):
            out.append(p)
    if not out:
        return _FALSE
    return out[0] if len(out) == 1 else Or(tuple(out))


@dataclass
class GroundALC:
    """A grounded ALC theory: ``atoms`` and ``clauses`` make it compilable by
    :func:`mowl.nesy.circuits.compile_theory`.

    :param atoms: Atom names, in the order of the circuit's variables.
    :param clauses: Formulas whose conjunction is the theory.
    :param domain: Domain elements (individuals, then witnesses).
    :param witnesses: The anonymous domain elements.
    :param concept_atoms: ``(concept IRI, element) -> atom name``.
    :param role_atoms: ``(role IRI, subject, object) -> atom name``.
    """

    atoms: list = field(default_factory=list)
    clauses: list = field(default_factory=list)
    domain: list = field(default_factory=list)
    witnesses: list = field(default_factory=list)
    concept_atoms: dict = field(default_factory=dict)
    role_atoms: dict = field(default_factory=dict)

    @property
    def atom_index(self) -> dict:
        return {a: i for i, a in enumerate(self.atoms)}

    def concept_atom(self, concept: str, individual: str) -> str:
        return self.concept_atoms[(concept, individual)]

    def role_atom(self, role: str, subject: str, obj: str) -> str:
        return self.role_atoms[(role, subject, obj)]

    def ground_concept(self, concept: Concept, element: str) -> Formula:
        """The formula saying that ``element`` is an instance of ``concept``."""
        return _ground(nnf(concept), element, self)


def _ground(c: Concept, x: str, g: GroundALC) -> Formula:
    if isinstance(c, Top):
        return _TRUE
    if isinstance(c, Bot):
        return _FALSE
    if isinstance(c, Atom):
        return FAtom(g.concept_atoms[(c.name, x)])
    if isinstance(c, Neg):  # NNF: only atoms are negated
        return Not(FAtom(g.concept_atoms[(c.concept.name, x)]))
    if isinstance(c, CAnd):
        return _and([_ground(c.left, x, g), _ground(c.right, x, g)])
    if isinstance(c, COr):
        return _or([_ground(c.left, x, g), _ground(c.right, x, g)])
    if isinstance(c, Exists):
        return _or([_and([FAtom(g.role_atoms[(c.role, x, y)]), _ground(c.filler, y, g)])
                    for y in g.domain])
    if isinstance(c, ForAll):
        return _and([_or([Not(FAtom(g.role_atoms[(c.role, x, y)])), _ground(c.filler, y, g)])
                     for y in g.domain])
    raise ValueError(f"Unknown concept type: {type(c)}")


def ground_alc(tbox, individuals=(), concept_names=(), role_names=(), n_witnesses: int = 0,
               abox=None) -> GroundALC:
    """Ground an ALC TBox over a finite domain (see the module docstring).

    :param tbox: List of :class:`~mowl.nesy.alc_circuit.concepts.GCI`.
    :param individuals: IRIs of the individuals of the domain.
    :param concept_names: Concept names that get atoms in addition to those of the TBox.
    :param role_names: Role names that get atoms in addition to those of the TBox.
    :param n_witnesses: Number of anonymous domain elements.
    :param abox: Optional :class:`~mowl.nesy.alc_circuit.owl.ALCOntology`. If given, its
        concept assertions, role assertions and negative role assertions are added as hard
        constraints and its individuals join the domain. Without it the assertions are
        left to the (uncertain) atoms.
    """
    individuals = list(dict.fromkeys(individuals))
    if abox is not None:
        for a in abox.individuals:
            if a not in individuals:
                individuals.append(a)
    witnesses = [f"{WITNESS_PREFIX}{i}" for i in range(n_witnesses)]
    domain = individuals + witnesses
    if not domain:
        raise ValueError("The domain is empty: give individuals or n_witnesses > 0.")

    names, roles = set(concept_names), set(role_names)
    for gci in tbox:
        names |= atoms_of(gci.lhs) | atoms_of(gci.rhs)
        roles |= roles_of(gci.lhs) | roles_of(gci.rhs)
    if abox is not None:
        names |= set(abox.concept_names)
        roles |= set(abox.role_names)

    g = GroundALC(domain=domain, witnesses=witnesses)
    # Individual-major variable order: the concept atoms of an element, then the role atoms
    # whose later element it is. This keeps the atoms of one element together, which gives
    # smaller SDDs than concept-major order.
    for i, a in enumerate(domain):
        for c in sorted(names):
            g.concept_atoms[(c, a)] = f"{c}({a})"
            g.atoms.append(g.concept_atoms[(c, a)])
        for b in domain[:i + 1]:
            for r in sorted(roles):
                for s_, o_ in ((b, a), (a, b)) if a != b else ((a, a),):
                    g.role_atoms[(r, s_, o_)] = f"{r}({s_},{o_})"
                    g.atoms.append(g.role_atoms[(r, s_, o_)])

    seen = set()
    for gci in tbox:
        universal = gci_to_nnf(gci)
        for x in domain:
            f = _ground(universal, x, g)
            if not _is_true(f) and f not in seen:
                seen.add(f)
                g.clauses.append(f)
    if abox is not None:
        for c, a in abox.concept_assertions:
            g.clauses.append(_ground(nnf(c), a, g))
        for r, a, b in abox.role_assertions:
            g.clauses.append(FAtom(g.role_atoms[(r, a, b)]))
        for r, a, b in abox.negative_role_assertions:
            g.clauses.append(Not(FAtom(g.role_atoms[(r, a, b)])))
    return g
