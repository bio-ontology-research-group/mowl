"""An OWL reasoner as the oracle: sampled assertions become an ABox.

:class:`ReasonerOracle` uses mOWL's reasoner backends (:mod:`mowl.reasoning`: ELK for
the EL family, HermiT or another registered reasoner beyond it). A world is turned into
assertions about named individuals, added to the ontology, and the reasoner is asked
whether the ontology is still consistent. Nothing is grounded and nothing is compiled, so
this is the oracle for ontologies whose ground theory cannot be compiled, or cannot even
be written down faithfully (SROIQ).

**What it decides.** For a world with literals ``L`` it answers whether ``O ∪ L`` has a
model in the first-order semantics of OWL: individuals outside the named ones may exist,
and nothing is assumed about atoms the world leaves open. A true atom becomes a class or
property assertion. A false atom becomes a negative assertion; an open atom (-1)
contributes nothing. So sampling every atom and asserting both truth values estimates
``P(the sampled literals have a model)``, and sampling under the open world (false is
mapped to "not asserted" by the loss, ``open_world=True``) estimates ``P(the sampled
positive assertions are consistent with O)``.

The ABox of the ontology is part of what the reasoner sees. (Moose keeps ABox assertions
out of its ground theory and treats them as evidence; to compare, or to get the same
probability, give those atoms probability 1 or pass them as evidence.)

**When it agrees with a ground theory.** The oracles on a ground theory
(:class:`~mowl.nesy.sampling.oracles.SatOracle` and the others) decide whether the
literals extend to a model *of the ground theory*. The two answers coincide on every
world exactly when the grounding is sound and complete for literal ABoxes over the
domain. For Moose's grounding that is the fragment for which the Moose documentation
claims completeness: :math:`\\mathcal{ELH}_\\bot` with role inclusions, without role
chains that pass through an unnamed individual. The tests check this agreement on random
small EL ontologies (with ELK under the open world and for class atoms, with HermiT when
false role assertions are involved). For Baobab's default, unsaturated grounding the two
differ whenever a consequence needs an existential witness; there the reasoner is the
one that is right about the ontology.

**Negative assertions.** ``¬C(a)`` is outside EL. With ELK it is expressed inside EL by
a fresh class ``N_C`` declared disjoint with ``C`` and the assertion ``N_C(a)``
(``class_negation="disjoint"``, equivalent for consistency). A false *role* assertion
cannot be expressed in EL and ELK would silently ignore it, so with ELK a world that
makes a role atom false raises an error: sample roles under the open world or use a DL
reasoner (``reasoner="hermit"``), which gets ``¬C(a)`` and negative property assertions
directly.

Every call that reaches the reasoner is counted (:meth:`Oracle.stats`); answers are
cached per world.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .oracles import TRUE, UNASSIGNED, Oracle

NEGATION_NS = "http://mowl.borg/nesy/sampling/not#"


class ReasonerOracle(Oracle):
    """Consistency of an ontology with sampled assertions, decided by an OWL reasoner.

    :param ontology: An OWL API ``OWLOntology``. Assertions are added only during a
        call; the helper axioms of ``class_negation="disjoint"`` stay until
        :meth:`dispose`.
    :param assertions: Atom name to what it asserts: ``("class", class IRI, individual
        IRI)``, ``("role", property IRI, subject IRI, object IRI)`` or ``("same",
        individual IRI, individual IRI)``. Use
        :func:`mowl.nesy.sampling.theories.moose_assertions` or
        :func:`~mowl.nesy.sampling.theories.baobab_assertions` for the atoms of a ground
        theory. The order of the mapping is the order of the world vectors.
    :param reasoner: A backend name of :mod:`mowl.reasoning` (``"elk"``, ``"hermit"``,
        ...) or ``"auto"``: the cheapest backend that is complete for the ontology.
    :param class_negation: ``"disjoint"``, ``"complement"`` or ``"auto"`` (disjoint with
        ELK, complement otherwise).
    """

    partial = True

    def __init__(self, ontology, assertions: Mapping[str, tuple], reasoner: str = "auto",
                 class_negation: str = "auto", cache: bool = True):
        from mowl.reasoning import create_reasoner
        super().__init__(list(assertions), cache=cache)
        self.assertions = dict(assertions)
        self.ontology = ontology
        self.manager = ontology.getOWLOntologyManager()
        self.factory = self.manager.getOWLDataFactory()
        self.reasoner, self.backend = create_reasoner(ontology, reasoner)
        self.el = self.backend.name == "elk"
        if class_negation == "auto":
            class_negation = "disjoint" if self.el else "complement"
        if class_negation not in ("disjoint", "complement"):
            raise ValueError("class_negation must be 'auto', 'disjoint' or 'complement'.")
        self.class_negation = class_negation
        self._positive: dict[int, object] = {}
        self._negative: dict[int, object] = {}
        self._helpers: list = []
        self._negated_class: dict[str, object] = {}

    # ------------------------------------------------------------ OWL API objects

    def _iri(self, text):
        from org.semanticweb.owlapi.model import IRI
        return IRI.create(text)

    def _individual(self, iri):
        return self.factory.getOWLNamedIndividual(self._iri(iri))

    def _axiom(self, i: int, value: bool):
        store = self._positive if value else self._negative
        if i in store:
            return store[i]
        spec = self.assertions[self.atoms[i]]
        f = self.factory
        kind = spec[0]
        if kind == "class":
            cls, ind = f.getOWLClass(self._iri(spec[1])), self._individual(spec[2])
            if value:
                axiom = f.getOWLClassAssertionAxiom(cls, ind)
            elif self.class_negation == "complement":
                axiom = f.getOWLClassAssertionAxiom(f.getOWLObjectComplementOf(cls), ind)
            else:
                axiom = f.getOWLClassAssertionAxiom(self._not_class(spec[1], cls), ind)
        elif kind == "role":
            prop = f.getOWLObjectProperty(self._iri(spec[1]))
            a, b = self._individual(spec[2]), self._individual(spec[3])
            if value:
                axiom = f.getOWLObjectPropertyAssertionAxiom(prop, a, b)
            elif self.el:
                raise NotImplementedError(
                    f"The world makes the role atom {self.atoms[i]!r} false. A false role "
                    f"assertion is outside EL and ELK would ignore it: sample role atoms "
                    f"under the open world (open_world=True) or use reasoner='hermit'.")
            else:
                axiom = f.getOWLNegativeObjectPropertyAssertionAxiom(prop, a, b)
        elif kind == "same":
            from java.util import HashSet
            pair = HashSet()
            pair.add(self._individual(spec[1]))
            pair.add(self._individual(spec[2]))
            axiom = (f.getOWLSameIndividualAxiom(pair) if value
                     else f.getOWLDifferentIndividualsAxiom(pair))
        else:
            raise ValueError(f"Unknown assertion kind {kind!r} for atom {self.atoms[i]!r}.")
        store[i] = axiom
        return axiom

    def _not_class(self, iri: str, cls):
        """A fresh class disjoint with ``cls`` (added to the ontology once)."""
        if iri not in self._negated_class:
            from java.util import HashSet
            fresh = self.factory.getOWLClass(
                self._iri(f"{NEGATION_NS}{len(self._negated_class)}"))
            pair = HashSet()
            pair.add(cls)
            pair.add(fresh)
            helper = self.factory.getOWLDisjointClassesAxiom(pair)
            self.manager.addAxiom(self.ontology, helper)
            self._helpers.append(helper)
            self._negated_class[iri] = fresh
        return self._negated_class[iri]

    # ------------------------------------------------------------ the oracle

    def _consistent(self, world: np.ndarray) -> bool:
        axioms = [self._axiom(int(i), world[i] == TRUE)
                  for i in np.flatnonzero(world != UNASSIGNED)]
        # An assertion the ontology already contains must not be removed afterwards.
        axioms = [a for a in axioms if not self.ontology.containsAxiom(a)]
        for axiom in axioms:
            self.manager.addAxiom(self.ontology, axiom)
        try:
            self.reasoner.flush()
            return bool(self.reasoner.isConsistent())
        finally:
            for axiom in axioms:
                self.manager.removeAxiom(self.ontology, axiom)

    def dispose(self) -> None:
        """Remove the helper axioms and dispose of the reasoner."""
        for helper in self._helpers:
            self.manager.removeAxiom(self.ontology, helper)
        self._helpers = []
        self._negated_class = {}
        self._negative = {}
        if self.reasoner is not None:
            self.reasoner.dispose()
            self.reasoner = None
