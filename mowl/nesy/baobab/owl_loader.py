"""Translate an OWL API ontology into the SROIQ syntax of :mod:`mowl.nesy.baobab.syntax`.

Provenance: replaces ``baobab/sroiq/owl_loader.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625), which reads OWL through py-horned-owl. This
version reads the objects of the OWL API (the ontologies of :mod:`mowl.owlapi` and
:mod:`mowl.datasets`) and covers the same constructors and axioms.

Class expressions translated:

* named classes, ``owl:Thing`` and ``owl:Nothing``;
* ``ObjectIntersectionOf``, ``ObjectUnionOf``, ``ObjectComplementOf``;
* ``ObjectSomeValuesFrom``, ``ObjectAllValuesFrom``;
* ``ObjectHasValue`` (desugared to ``∃R.{a}``), ``ObjectHasSelf``;
* ``ObjectOneOf`` (desugared to ``{a1} ⊔ … ⊔ {an}``);
* ``ObjectMinCardinality`` and ``ObjectMaxCardinality``, qualified and unqualified (the
  filler of an unqualified restriction is ``⊤``), and ``ObjectExactCardinality``
  (``≥n R.C ⊓ ≤n R.C``);
* inverse properties in any role position of a class expression (``ObjectInverseOf``),
  and ``owl:topObjectProperty`` as the universal role.

Axioms translated:

* ``SubClassOf``, ``EquivalentClasses``, ``DisjointClasses``, ``DisjointUnion``;
* ``SubObjectPropertyOf`` between named properties, ``SubPropertyChainOf``,
  ``EquivalentObjectProperties``, ``DisjointObjectProperties``,
  ``InverseObjectProperties``;
* ``FunctionalObjectProperty``, ``InverseFunctionalObjectProperty``,
  ``TransitiveObjectProperty``, ``SymmetricObjectProperty``,
  ``AsymmetricObjectProperty``, ``ReflexiveObjectProperty``,
  ``IrreflexiveObjectProperty``;
* ``ObjectPropertyDomain`` (``∃R.⊤ ⊑ C``) and ``ObjectPropertyRange`` (``⊤ ⊑ ∀R.C``);
* ``ClassAssertion``, ``ObjectPropertyAssertion``, ``NegativeObjectPropertyAssertion``
  (``{a} ⊓ ∃R.{b} ⊑ ⊥``), ``SameIndividual``, ``DifferentIndividuals``.

Everything else (data properties and datatypes, ``HasKey``, SWRL rules, anonymous
individuals, an inverse property in an RBox axiom) is not part of the SROIQ syntax of
this package. Such axioms are not translated and are counted in
:attr:`LoadResult.skipped`. Annotations and declarations are not logical axioms and are
not counted.

Names. The package identifies classes, properties and individuals by strings. By default
the local part of the IRI is used (``naming="short"``); two different IRIs with the same
local part raise an error, and ``naming="iri"`` uses the full IRI instead.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from mowl.nesy.baobab import syntax as sx


class UnsupportedConstruct(NotImplementedError):
    """A construct outside the SROIQ syntax of this package. Caught at the axiom level:
    the axiom is counted in :attr:`LoadResult.skipped` and skipped."""


@dataclass
class LoadResult:
    """The product of :func:`from_owlapi`.

    :ivar ontology: The translated axioms.
    :ivar skipped: Number of logical axioms that were not translated, per OWL axiom type
        (and reason).
    :ivar names: Map from the string names used in :attr:`ontology` to the IRI string of
        the entity they stand for.
    """

    ontology: sx.Ontology
    skipped: Counter = field(default_factory=Counter)
    names: dict = field(default_factory=dict)


def iri_short(iri: str) -> str:
    """The local part of an IRI string (after ``#``, else after the last ``/``)."""
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    if "/" in iri:
        return iri.rsplit("/", 1)[1]
    return iri


class _Translator:
    def __init__(self, naming: str) -> None:
        if naming not in ("short", "iri"):
            raise ValueError("naming must be 'short' or 'iri'.")
        self.naming = naming
        self.names: dict[str, str] = {}

    # ---- names ---------------------------------------------------------------------

    def name(self, entity) -> str:
        iri = str(entity.getIRI().toString())
        name = iri_short(iri) if self.naming == "short" else iri
        known = self.names.setdefault(name, iri)
        if known != iri:
            raise ValueError(
                f"The IRIs {known!r} and {iri!r} have the same local name {name!r}; "
                f"use naming='iri'.")
        return name

    def individual(self, ind) -> str:
        if ind.isAnonymous():
            raise UnsupportedConstruct("anonymous individual")
        return self.name(ind.asOWLNamedIndividual())

    # ---- roles ---------------------------------------------------------------------

    def role(self, prop):
        """A role of a class expression: a name, an inverse or the universal role."""
        if prop.isAnonymous():
            return sx.InverseRole(self.name(prop.getNamedProperty()))
        if prop.isOWLTopObjectProperty():
            return sx.UniversalRole()
        if prop.isOWLBottomObjectProperty():
            raise UnsupportedConstruct("owl:bottomObjectProperty")
        return self.name(prop.asOWLObjectProperty())

    def role_name(self, prop) -> str:
        """A named role of an RBox axiom or an assertion."""
        r = self.role(prop)
        if isinstance(r, str):
            return r
        raise UnsupportedConstruct("named role expected, got an inverse or the universal "
                                   "role")

    # ---- class expressions ---------------------------------------------------------

    def concept(self, ce) -> sx.Concept:
        kind = str(ce.getClassExpressionType().getName())
        if kind == "Class":
            if ce.isOWLThing():
                return sx.Top()
            if ce.isOWLNothing():
                return sx.Bottom()
            return sx.ConceptName(self.name(ce.asOWLClass()))
        if kind == "ObjectIntersectionOf":
            return sx.mkAnd(*(self.concept(x) for x in ce.getOperands()))
        if kind == "ObjectUnionOf":
            return sx.mkOr(*(self.concept(x) for x in ce.getOperands()))
        if kind == "ObjectComplementOf":
            return sx.Not(self.concept(ce.getOperand()))
        if kind == "ObjectSomeValuesFrom":
            return sx.Exists(self.role(ce.getProperty()), self.concept(ce.getFiller()))
        if kind == "ObjectAllValuesFrom":
            return sx.Forall(self.role(ce.getProperty()), self.concept(ce.getFiller()))
        if kind == "ObjectHasValue":
            return sx.Exists(self.role(ce.getProperty()),
                             sx.Nominal(self.individual(ce.getFiller())))
        if kind == "ObjectHasSelf":
            return sx.HasSelf(self.role(ce.getProperty()))
        if kind == "ObjectOneOf":
            inds = sorted(self.individual(i) for i in ce.getIndividuals())
            if len(inds) == 1:
                return sx.Nominal(inds[0])
            return sx.mkOr(*(sx.Nominal(a) for a in inds))
        if kind in ("ObjectMinCardinality", "ObjectMaxCardinality",
                    "ObjectExactCardinality"):
            n = int(ce.getCardinality())
            r = self.role(ce.getProperty())
            f = self.concept(ce.getFiller())
            if kind == "ObjectMinCardinality":
                return sx.AtLeast(n, r, f)
            if kind == "ObjectMaxCardinality":
                return sx.AtMost(n, r, f)
            return sx.mkAnd(sx.AtLeast(n, r, f), sx.AtMost(n, r, f))
        raise UnsupportedConstruct(f"class expression {kind}")

    # ---- axioms --------------------------------------------------------------------

    def axiom(self, ax, out: sx.Ontology) -> None:
        kind = str(ax.getAxiomType().getName())
        if kind == "SubClassOf":
            out.add(sx.SubClassOf(self.concept(ax.getSubClass()),
                                  self.concept(ax.getSuperClass())))
        elif kind == "EquivalentClasses":
            ces = sorted((self.concept(c) for c in ax.getClassExpressions()),
                         key=sx.pretty)
            for i in range(len(ces) - 1):
                out.add(sx.EquivalentClasses(ces[i], ces[i + 1]))
        elif kind == "DisjointClasses":
            ces = sorted((self.concept(c) for c in ax.getClassExpressions()),
                         key=sx.pretty)
            for i in range(len(ces)):
                for j in range(i + 1, len(ces)):
                    out.add(sx.DisjointClasses(ces[i], ces[j]))
        elif kind == "DisjointUnion":
            head = sx.ConceptName(self.name(ax.getOWLClass()))
            ces = sorted((self.concept(c) for c in ax.getClassExpressions()),
                         key=sx.pretty)
            out.add(sx.EquivalentClasses(head, sx.mkOr(*ces)))
            for i in range(len(ces)):
                for j in range(i + 1, len(ces)):
                    out.add(sx.DisjointClasses(ces[i], ces[j]))
        elif kind == "SubObjectPropertyOf":
            out.add(sx.RoleInclusion(self.role_name(ax.getSubProperty()),
                                     self.role_name(ax.getSuperProperty())))
        elif kind == "SubPropertyChainOf":
            chain = tuple(self.role_name(p) for p in ax.getPropertyChain())
            out.add(sx.RoleChain(chain, self.role_name(ax.getSuperProperty())))
        elif kind == "EquivalentObjectProperties":
            roles = sorted(self.role_name(p) for p in ax.getProperties())
            for i in range(len(roles) - 1):
                out.add(sx.RoleInclusion(roles[i], roles[i + 1]))
                out.add(sx.RoleInclusion(roles[i + 1], roles[i]))
        elif kind == "DisjointObjectProperties":
            roles = sorted(self.role_name(p) for p in ax.getProperties())
            for i in range(len(roles)):
                for j in range(i + 1, len(roles)):
                    out.add(sx.DisjointRoles(roles[i], roles[j]))
        elif kind == "InverseObjectProperties":
            out.add(sx.InverseRoles(self.role_name(ax.getFirstProperty()),
                                    self.role_name(ax.getSecondProperty())))
        elif kind in _ROLE_CHARACTERISTICS:
            out.add(_ROLE_CHARACTERISTICS[kind](self.role_name(ax.getProperty())))
        elif kind == "ObjectPropertyDomain":
            out.add(sx.SubClassOf(sx.Exists(self.role(ax.getProperty()), sx.Top()),
                                  self.concept(ax.getDomain())))
        elif kind == "ObjectPropertyRange":
            out.add(sx.SubClassOf(sx.Top(),
                                  sx.Forall(self.role(ax.getProperty()),
                                            self.concept(ax.getRange()))))
        elif kind == "ClassAssertion":
            out.add(sx.ConceptAssertion(self.concept(ax.getClassExpression()),
                                        self.individual(ax.getIndividual())))
        elif kind == "ObjectPropertyAssertion":
            out.add(sx.RoleAssertion(self.role_name(ax.getProperty()),
                                     self.individual(ax.getSubject()),
                                     self.individual(ax.getObject())))
        elif kind == "NegativeObjectPropertyAssertion":
            a = self.individual(ax.getSubject())
            b = self.individual(ax.getObject())
            r = self.role(ax.getProperty())
            out.add(sx.SubClassOf(sx.mkAnd(sx.Nominal(a), sx.Exists(r, sx.Nominal(b))),
                                  sx.Bottom()))
        elif kind == "SameIndividual":
            inds = sorted(self.individual(i) for i in ax.getIndividuals())
            for i in range(len(inds) - 1):
                out.add(sx.SameIndividual(inds[i], inds[i + 1]))
        elif kind == "DifferentIndividuals":
            inds = sorted(self.individual(i) for i in ax.getIndividuals())
            for i in range(len(inds)):
                for j in range(i + 1, len(inds)):
                    out.add(sx.DifferentIndividuals(inds[i], inds[j]))
        else:
            raise UnsupportedConstruct("axiom type")


_ROLE_CHARACTERISTICS = {
    "FunctionalObjectProperty": sx.FunctionalRole,
    "InverseFunctionalObjectProperty": sx.InverseFunctionalRole,
    "TransitiveObjectProperty": sx.TransitiveRole,
    "SymmetricObjectProperty": sx.SymmetricRole,
    "AsymmetricObjectProperty": sx.AsymmetricRole,
    "ReflexiveObjectProperty": sx.ReflexiveRole,
    "IrreflexiveObjectProperty": sx.IrreflexiveRole,
    # The OWL API spells the axiom type name of irreflexive properties with a typo.
    "IrrefexiveObjectProperty": sx.IrreflexiveRole,
}


def from_owlapi(ontology, imports: bool = True, naming: str = "short") -> LoadResult:
    """Translate an OWL API ontology into SROIQ syntax.

    :param ontology: An ``org.semanticweb.owlapi.model.OWLOntology`` (needs the JVM).
    :param imports: Include the imports closure.
    :param naming: ``"short"`` (local names) or ``"iri"`` (full IRIs).
    :rtype: LoadResult
    """
    from org.semanticweb.owlapi.model.parameters import Imports
    which = Imports.INCLUDED if imports else Imports.EXCLUDED
    translator = _Translator(naming)
    out = sx.Ontology()
    skipped: Counter = Counter()
    for axiom in ontology.getLogicalAxioms(which):
        kind = str(axiom.getAxiomType().getName())
        try:
            translator.axiom(axiom, out)
        except UnsupportedConstruct as exc:
            skipped[f"{kind}/{exc}"] += 1
    return LoadResult(ontology=out, skipped=skipped, names=dict(translator.names))
