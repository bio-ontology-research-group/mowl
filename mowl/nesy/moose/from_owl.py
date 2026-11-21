"""Read an OWL API ontology into the normalised axioms of the Moose pipeline.

This replaces the source's OWL loader (``moose/elpp/owl_loader.py``, a Groovy subprocess)
by mOWL's own machinery: :class:`mowl.ontology.normalize.ELNormalizer` (jcel) for the TBox,
:func:`mowl.ontology.normalize.extract_role_axioms` for role inclusions, role chains and
transitivity, and the ABox assertions of the normaliser. Needs the JVM
(:func:`mowl.init_jvm`).

Supported input: the EL++ fragment without nominals, concrete domains and inverse roles,
that is :math:`\\mathcal{ELH}(\\circ)_\\bot` with ABox. Axioms that the normaliser cannot
read (unions, universals, cardinalities, nominals, inverses, ...) are dropped by it, with a
warning; their number is in :attr:`OntologyInput.num_dropped_axioms`. Role chains longer
than two roles are split with fresh role names (a conservative extension).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .axioms import BOTTOM, NF1, NF2, NF3, NF4, NF5, NF6, NF7, TOP, Axiom
from .domain import concept_atom, role_atom

THING = "http://www.w3.org/2002/07/owl#Thing"
NOTHING = "http://www.w3.org/2002/07/owl#Nothing"
CHAIN_ROLE_PREFIX = "http://mowl.borg/nesy/moose/chain#"


def _concept(name: str) -> str:
    if name == THING:
        return TOP
    if name == NOTHING:
        return BOTTOM
    return name


@dataclass
class OntologyInput:
    """The Moose view of an ontology.

    :param axioms: Normalised TBox and RBox axioms (:mod:`mowl.nesy.moose.axioms`).
    :param class_assertions: Pairs ``(class IRI, individual IRI)`` of the ABox.
    :param role_assertions: Triples ``(role IRI, subject IRI, object IRI)`` of the ABox.
    :param individuals: The named individuals of the signature, in sorted order.
    :param concepts: All named classes of the signature (also those no axiom mentions).
    :param roles: All object properties of the signature.
    :param num_dropped_axioms: TBox axioms the EL normaliser could not read.
    """

    axioms: list[Axiom] = field(default_factory=list)
    class_assertions: list[tuple[str, str]] = field(default_factory=list)
    role_assertions: list[tuple[str, str, str]] = field(default_factory=list)
    individuals: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    num_dropped_axioms: int = 0

    def evidence(self) -> dict[str, bool]:
        """The ABox as hard evidence: atom name -> ``True``."""
        out = {concept_atom(_concept(c), a): True for c, a in self.class_assertions
               if _concept(c) not in (TOP, BOTTOM)}
        out.update({role_atom(r, a, b): True for r, a, b in self.role_assertions})
        return out


def _split_chain(chain, sup, counter):
    """``r1 ∘ ... ∘ rn ⊑ s`` as binary NF7 axioms with fresh roles."""
    chain = list(chain)
    if len(chain) == 1:
        return [NF6(chain[0], sup)]
    out = []
    left = chain[0]
    for i, right in enumerate(chain[1:], start=1):
        last = i == len(chain) - 1
        target = sup if last else f"{CHAIN_ROLE_PREFIX}{counter[0]}"
        if not last:
            counter[0] += 1
        out.append(NF7(left, right, target))
        left = target
    return out


def read_ontology(ontology) -> OntologyInput:
    """Normalise ``ontology`` (an OWL API ``OWLOntology``, imports included).

    :rtype: :class:`OntologyInput`
    """
    from mowl.ontology.normalize import ELNormalizer, extract_role_axioms

    normalizer = ELNormalizer()
    normalised = normalizer.normalize(ontology)
    axioms: list[Axiom] = []
    for g in normalised["gci0"]:
        axioms.append(NF1(_concept(g.subclass), _concept(g.superclass)))
    for g in normalised["gci0_bot"]:
        axioms.append(NF5(_concept(g.subclass)))
    for g in normalised["gci1"]:
        axioms.append(NF2(_concept(g.left_subclass), _concept(g.right_subclass),
                          _concept(g.superclass)))
    for g in normalised["gci1_bot"]:
        axioms.append(NF2(_concept(g.left_subclass), _concept(g.right_subclass), BOTTOM))
    for g in normalised["gci2"]:
        axioms.append(NF3(_concept(g.subclass), g.object_property, _concept(g.filler)))
    for g in normalised["gci3"]:
        axioms.append(NF4(g.object_property, _concept(g.filler), _concept(g.superclass)))
    for g in normalised["gci3_bot"]:
        axioms.append(NF4(g.object_property, _concept(g.filler), BOTTOM))

    inclusions, chains = extract_role_axioms(ontology)
    for ri in inclusions:
        axioms.append(NF6(ri.sub_property, ri.super_property))
    counter = [0]
    for rc in chains:
        axioms.extend(_split_chain(rc.sub_chain, rc.super_property, counter))

    from org.semanticweb.owlapi.model.parameters import Imports
    class_assertions = sorted({(c.class_, c.individual) for c in normalised["class_assertion"]})
    role_assertions = sorted({(p.object_property, p.subject, p.object_)
                              for p in normalised["object_property_assertion"]})
    individuals = sorted({a for _, a in class_assertions}.union(
        x for _, s, o in role_assertions for x in (s, o)).union(
        str(i.toStringID()) for i in ontology.getIndividualsInSignature(Imports.INCLUDED)))
    concepts = sorted({str(c.toStringID()) for c in
                       ontology.getClassesInSignature(Imports.INCLUDED)} - {THING, NOTHING})
    roles = sorted({str(r.toStringID()) for r in
                    ontology.getObjectPropertiesInSignature(Imports.INCLUDED)})
    return OntologyInput(axioms=axioms, concepts=concepts, roles=roles,
                         class_assertions=class_assertions,
                         role_assertions=role_assertions, individuals=individuals,
                         num_dropped_axioms=normalizer.num_dropped_axioms)
