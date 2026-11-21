"""Reading ALC ontologies from the OWL API.

The class expressions of an OWL API ontology are translated into the AST of
:mod:`mowl.nesy.alc_circuit.concepts`, in the way :mod:`mowl.geometric.cones` and the
ALC embedding models read them. This replaces the hand-written toy ontologies of the
DL-NeSy repository (``dl_nesy/alc_tableau.py``, commit
9e3e9014929c42eeac2fa5824a77a7e6750758d4).

Handled: ``SubClassOf``, ``EquivalentClasses`` (pairwise, both directions),
``DisjointClasses`` (pairwise ``C ⊓ D ⊑ ⊥``), ``ObjectPropertyDomain`` (``∃r.⊤ ⊑ C``),
``ObjectPropertyRange`` (``⊤ ⊑ ∀r.C``), ``ClassAssertion``, ``ObjectPropertyAssertion`` and
``NegativeObjectPropertyAssertion``. Class expressions: named classes, ``owl:Thing``,
``owl:Nothing``, complement, intersection, union, some/all values from. Everything else
(inverse roles, number restrictions, nominals, role axioms, data properties) is not ALC and is
reported in ``skipped`` (or raises with ``strict=True``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .concepts import (GCI, And, Atom, Bot, Concept, Exists, ForAll, Neg, Top, atoms_of,
                       conjoin, disjoin, roles_of)

OWL_THING = "http://www.w3.org/2002/07/owl#Thing"
OWL_NOTHING = "http://www.w3.org/2002/07/owl#Nothing"


class UnsupportedAxiom(ValueError):
    """An axiom or class expression outside ALC."""


def concept_from_owl(expr) -> Concept:
    """Translate an OWL API class expression into an ALC concept.

    :raises UnsupportedAxiom: For constructors outside ALC.
    """
    from mowl.owlapi import ClassExpressionType as T

    t = expr.getClassExpressionType()
    if t == T.OWL_CLASS:
        iri = str(expr.asOWLClass().toStringID())
        if iri == OWL_THING:
            return Top()
        if iri == OWL_NOTHING:
            return Bot()
        return Atom(iri)
    if t == T.OBJECT_COMPLEMENT_OF:
        return Neg(concept_from_owl(expr.getOperand()))
    if t == T.OBJECT_INTERSECTION_OF:
        return conjoin(concept_from_owl(e) for e in expr.getOperandsAsList())
    if t == T.OBJECT_UNION_OF:
        return disjoin(concept_from_owl(e) for e in expr.getOperandsAsList())
    if t in (T.OBJECT_SOME_VALUES_FROM, T.OBJECT_ALL_VALUES_FROM):
        prop = expr.getProperty()
        if prop.isAnonymous():
            raise UnsupportedAxiom(f"Inverse roles are not in ALC: {expr}")
        role = str(prop.asOWLObjectProperty().toStringID())
        filler = concept_from_owl(expr.getFiller())
        return Exists(role, filler) if t == T.OBJECT_SOME_VALUES_FROM else ForAll(role, filler)
    raise UnsupportedAxiom(f"Class expression outside ALC: {expr}")


@dataclass
class ALCOntology:
    """The ALC content of an ontology.

    :param tbox: General concept inclusions.
    :param concept_assertions: ``(concept, individual IRI)``.
    :param role_assertions: ``(role IRI, subject IRI, object IRI)``.
    :param negative_role_assertions: Same shape, for negative object property assertions.
    :param skipped: String form of the logical axioms that were not translated.
    """

    tbox: list = field(default_factory=list)
    concept_assertions: list = field(default_factory=list)
    role_assertions: list = field(default_factory=list)
    negative_role_assertions: list = field(default_factory=list)
    skipped: list = field(default_factory=list)

    @property
    def individuals(self) -> list[str]:
        """Individuals of the ABox, in order of first occurrence."""
        seen: dict[str, None] = {}
        for _, a in self.concept_assertions:
            seen.setdefault(a)
        for r in (self.role_assertions, self.negative_role_assertions):
            for _, a, b in r:
                seen.setdefault(a)
                seen.setdefault(b)
        return list(seen)

    @property
    def concept_names(self) -> list[str]:
        """Atomic concept names of TBox and ABox, sorted."""
        names: set[str] = set()
        for g in self.tbox:
            names |= atoms_of(g.lhs) | atoms_of(g.rhs)
        for c, _ in self.concept_assertions:
            names |= atoms_of(c)
        return sorted(names)

    @property
    def role_names(self) -> list[str]:
        """Role names of TBox and ABox, sorted."""
        names: set[str] = set()
        for g in self.tbox:
            names |= roles_of(g.lhs) | roles_of(g.rhs)
        for c, _ in self.concept_assertions:
            names |= roles_of(c)
        for r in (self.role_assertions, self.negative_role_assertions):
            names |= {role for role, _, _ in r}
        return sorted(names)


def alc_from_ontology(ontology, strict: bool = False) -> ALCOntology:
    """Read the ALC axioms of an OWL API ontology (imports included).

    :param ontology: An ``OWLOntology``.
    :param strict: Raise :class:`UnsupportedAxiom` on the first logical axiom outside ALC
        instead of collecting it in ``skipped``.
    """
    from mowl.owlapi import (Imports, OWLClassAssertionAxiom, OWLDisjointClassesAxiom,
                             OWLEquivalentClassesAxiom, OWLObjectPropertyAssertionAxiom,
                             OWLSubClassOfAxiom)

    out = ALCOntology()

    def role_of(prop):
        if prop.isAnonymous():
            raise UnsupportedAxiom(f"Inverse role: {prop}")
        return str(prop.asOWLObjectProperty().toStringID())

    def individual(ind):
        if ind.isAnonymous():
            raise UnsupportedAxiom(f"Anonymous individual: {ind}")
        return str(ind.toStringID())

    for ax in ontology.getAxioms(Imports.INCLUDED):
        try:
            kind = str(ax.getAxiomType().getName())
            if isinstance(ax, OWLSubClassOfAxiom):
                out.tbox.append(GCI(concept_from_owl(ax.getSubClass()),
                                    concept_from_owl(ax.getSuperClass())))
            elif isinstance(ax, OWLEquivalentClassesAxiom):
                ces = [concept_from_owl(c) for c in ax.getClassExpressionsAsList()]
                for c, d in itertools.combinations(ces, 2):
                    out.tbox.append(GCI(c, d))
                    out.tbox.append(GCI(d, c))
            elif isinstance(ax, OWLDisjointClassesAxiom):
                ces = [concept_from_owl(c) for c in ax.getClassExpressionsAsList()]
                for c, d in itertools.combinations(ces, 2):
                    out.tbox.append(GCI(And(c, d), Bot()))
            elif kind == "ObjectPropertyDomain":
                out.tbox.append(GCI(Exists(role_of(ax.getProperty()), Top()),
                                    concept_from_owl(ax.getDomain())))
            elif kind == "ObjectPropertyRange":
                out.tbox.append(GCI(Top(), ForAll(role_of(ax.getProperty()),
                                                  concept_from_owl(ax.getRange()))))
            elif isinstance(ax, OWLClassAssertionAxiom):
                out.concept_assertions.append((concept_from_owl(ax.getClassExpression()),
                                               individual(ax.getIndividual())))
            elif isinstance(ax, OWLObjectPropertyAssertionAxiom):
                out.role_assertions.append((role_of(ax.getProperty()),
                                            individual(ax.getSubject()),
                                            individual(ax.getObject())))
            elif kind == "NegativeObjectPropertyAssertion":
                out.negative_role_assertions.append((role_of(ax.getProperty()),
                                                     individual(ax.getSubject()),
                                                     individual(ax.getObject())))
            elif ax.isLogicalAxiom():
                raise UnsupportedAxiom(f"Axiom outside the ALC reader: {ax}")
        except UnsupportedAxiom:
            if strict:
                raise
            out.skipped.append(str(ax))
    return out
