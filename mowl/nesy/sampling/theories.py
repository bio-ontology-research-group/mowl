"""Ground theories of Moose and Baobab *without* compiling them, and the mapping from
their atoms to OWL assertions.

``compile_ontology`` of both methods grounds and then compiles to an SDD. Sampling needs
only the first half. The functions here run the same steps up to the ground theory, with
the public functions of the two packages, and stop before the compiler; PySDD is not
needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


@dataclass
class GroundOntology:
    """A ground theory and what the sampling parts need to know about it.

    :ivar theory: The ground theory (``atoms``, ``clauses``, atom tables).
    :ivar observable: The atoms of the signature of the ontology: the ones a network can
        be asked about, and the ones to sample.
    :ivar auxiliary: Atoms introduced by a normalisation (Baobab). Leave them open
        (existentially quantified) to get the probability Baobab computes by default.
    :ivar abox: Hard evidence read from the ABox (atom name to ``True``); Moose only.
    :ivar names: Map from the names used in atoms to IRIs, where they differ (Baobab
        with ``naming="short"``).
    """

    theory: object
    observable: list
    auxiliary: list = field(default_factory=list)
    abox: dict = field(default_factory=dict)
    names: dict = field(default_factory=dict)

    @property
    def atoms(self) -> list:
        return self.theory.atoms


def ground_moose_axioms(axioms: Iterable, individuals: Sequence[str], *,
                        extra_concepts: Iterable[str] = (), extra_roles: Iterable[str] = (),
                        abox: Mapping[str, bool] | None = None) -> GroundOntology:
    """The ground theory :func:`mowl.nesy.moose.compile_axioms` would compile."""
    from mowl.nesy.moose.completion import Completion
    from mowl.nesy.moose.domain import Domain
    from mowl.nesy.moose.ground_horn import ground
    from mowl.nesy.moose.horn import to_horn
    axioms = list(axioms)
    program = to_horn(Completion(axioms).saturate(), axioms)
    theory = ground(program, Domain(tuple(individuals)), extra_concepts=extra_concepts,
                    extra_roles=extra_roles)
    return GroundOntology(theory=theory, observable=list(theory.atoms),
                          abox=dict(abox or {}))


def ground_moose(ontology, individuals: Sequence[str] | None = None) -> GroundOntology:
    """The ground theory :func:`mowl.nesy.moose.compile_ontology` would compile, for an
    OWL API ontology (EL++). Needs the JVM, not PySDD."""
    from mowl.nesy.moose.axioms import BOTTOM, TOP
    from mowl.nesy.moose.from_owl import read_ontology
    data = read_ontology(ontology)
    domain = list(data.individuals)
    for ind in individuals or ():
        if ind not in domain:
            domain.append(ind)
    if not domain:
        raise ValueError("The ontology has no individuals: pass `individuals`.")
    extra_concepts = set(data.concepts) | {c for c, _ in data.class_assertions
                                           if c not in (TOP, BOTTOM)}
    extra_roles = set(data.roles) | {r for r, _, _ in data.role_assertions}
    return ground_moose_axioms(data.axioms, domain, extra_concepts=extra_concepts,
                               extra_roles=extra_roles, abox=data.evidence())


def ground_baobab(ontology, individuals: Iterable | None = None, *, saturate: bool = False,
                  with_equality: bool | None = None, role_typing: Mapping | None = None,
                  closed_qexists: list | None = None, imports: bool = True,
                  naming: str = "short") -> GroundOntology:
    """The ground theory :func:`mowl.nesy.baobab.compile_ontology` would compile (same
    parameters, without ``project_auxiliary``: sample :attr:`GroundOntology.observable`
    and leave :attr:`~GroundOntology.auxiliary` open for the projected count)."""
    from mowl.nesy.baobab import dlclauses as dlc
    from mowl.nesy.baobab.cb_saturation import saturate as cb_saturate
    from mowl.nesy.baobab.compiler import _uses_equality
    from mowl.nesy.baobab.dlclauses import pretty_clause
    from mowl.nesy.baobab.grounding import ground
    from mowl.nesy.baobab.normalisation import normalise
    from mowl.nesy.baobab.owl_loader import from_owlapi, iri_short
    from mowl.nesy.baobab.theory import Domain

    load = from_owlapi(ontology, imports=imports, naming=naming)
    o = load.ontology
    names = dict(load.names)
    if individuals is None:
        domain_names = sorted(o.individual_names())
    else:
        domain_names = []
        for i in individuals:
            if isinstance(i, str):
                domain_names.append(i)
            else:
                iri = str(i.getIRI().toString())
                name = iri_short(iri) if naming == "short" else iri
                names.setdefault(name, iri)
                domain_names.append(name)
    if not domain_names:
        raise ValueError("The ontology has no named individuals; pass `individuals`.")
    domain = Domain(tuple(domain_names))
    tbox, abox, hooks = normalise(o)
    if saturate:
        context = sorted(cb_saturate(tbox).clauses, key=pretty_clause)
    else:
        context = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]
    if with_equality is None:
        with_equality = _uses_equality(o, tbox, abox, hooks)
    theory = ground(context, abox, domain, hooks=hooks, role_typing=role_typing,
                    with_equality=with_equality, closed_qexists=closed_qexists)
    if not theory.atoms:
        raise ValueError("The grounded theory has no atoms.")
    concepts, roles = o.concept_names(), o.role_names()
    observable, auxiliary = [], []
    for name in theory.atoms:
        if name.startswith("≈("):
            observable.append(name)
            continue
        head = name.split("(", 1)[0]
        (observable if head in concepts or head in roles else auxiliary).append(name)
    return GroundOntology(theory=theory, observable=observable, auxiliary=auxiliary,
                          names=names)


# ---------------------------------------------------------------------------
# Atoms as OWL assertions (for the reasoner oracle)
# ---------------------------------------------------------------------------


def _signature(ontology):
    from org.semanticweb.owlapi.model.parameters import Imports
    classes = {str(c.toStringID()) for c in ontology.getClassesInSignature(Imports.INCLUDED)}
    roles = {str(r.toStringID())
             for r in ontology.getObjectPropertiesInSignature(Imports.INCLUDED)}
    return classes, roles


def _table_assertions(theory, classes, roles, names, atoms) -> dict:
    wanted = None if atoms is None else set(atoms)
    resolve = lambda n: names.get(n, n)  # noqa: E731
    found = {}
    for (concept, individual), atom in theory.concept_atoms.items():
        if resolve(concept) in classes:
            found[atom] = ("class", resolve(concept), resolve(individual))
    for (role, source, target), atom in theory.role_atoms.items():
        if resolve(role) in roles:
            found[atom] = ("role", resolve(role), resolve(source), resolve(target))
    for (a, b), atom in getattr(theory, "eq_atoms", {}).items():
        found[atom] = ("same", resolve(a), resolve(b))
    return {a: found[a] for a in theory.atoms
            if a in found and (wanted is None or a in wanted)}


def moose_assertions(ground: GroundOntology, ontology, atoms: Sequence[str] | None = None
                     ) -> dict:
    """Atom name to assertion for :class:`~mowl.nesy.sampling.reasoner.ReasonerOracle`,
    for the atoms of a Moose ground theory, in the order of the theory.

    Only atoms over classes and properties of the ontology's signature are included: the
    auxiliary names of the EL normaliser and of split role chains mean nothing to a
    reasoner on the original ontology.

    :param ground: The result of :func:`ground_moose` (or any object with ``theory``).
    :param atoms: Restrict to these atoms.
    """
    classes, roles = _signature(ontology)
    theory = getattr(ground, "theory", ground)
    return _table_assertions(theory, classes, roles, {}, atoms)


def baobab_assertions(ground: GroundOntology, ontology, atoms: Sequence[str] | None = None
                      ) -> dict:
    """As :func:`moose_assertions` for a Baobab ground theory (:func:`ground_baobab`):
    the observable atoms as class, property and equality assertions. Short names are
    resolved through the name table of the translation."""
    classes, roles = _signature(ontology)
    names = dict(getattr(ground, "names", {}) or {})
    theory = getattr(ground, "theory", ground)
    observable = set(getattr(ground, "observable", theory.atoms))
    wanted = observable if atoms is None else observable & set(atoms)
    return _table_assertions(theory, classes, roles, names, wanted)
