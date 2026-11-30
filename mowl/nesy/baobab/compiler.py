"""Compile an OWL API ontology into a differentiable circuit (the Baobab pipeline).

The pipeline is the one of the Baobab repository
(commit fcd9846196b56a5b66ef3da4eda7641940751625):

1. the OWL API ontology is translated into the SROIQ syntax
   (:mod:`mowl.nesy.baobab.owl_loader`);
2. the syntax is normalised into DL-clauses (:mod:`mowl.nesy.baobab.normalisation`);
3. optionally, the ALCHOQ core is saturated by consequence-based hyperresolution
   (:mod:`mowl.nesy.baobab.cb_saturation`);
4. the saturated clauses and the SROIQ extensions (nominals, number restrictions, role
   characteristics, role chains, equality) are grounded over a finite set of named
   individuals (:mod:`mowl.nesy.baobab.grounding`);
5. the propositional theory is compiled to an SDD (PySDD) and wrapped in a differentiable
   weighted-model-counting layer (:mod:`mowl.nesy.circuits`).

Atoms. Every ground atom ``C(a)`` (class), ``r(a,b)`` (object property) and ``≈(a,b)``
(equality) is a propositional variable. The user supplies, for the atoms that are
uncertain (for example the output of a neural network), the probability that the atom is
true; the atoms are treated as independent. The normalisation introduces auxiliary
concept and role names (fresh names for complex class expressions, nominals, inverse
roles). Their atoms are *not* uncertain: by default they are existentially quantified in
the circuit (``project_auxiliary=True``), so that the weighted model count is exactly the
probability that the ontology has a model given the probabilities of the signature atoms.
With ``project_auxiliary=False`` the auxiliary atoms are ordinary atoms of the circuit, as
in the source repository.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from mowl.nesy.baobab import dlclauses as dlc
from mowl.nesy.baobab import syntax as sx
from mowl.nesy.baobab.cb_saturation import saturate as cb_saturate
from mowl.nesy.baobab.compile_sdd import compile_to_sdd
from mowl.nesy.baobab.dlclauses import pretty_clause
from mowl.nesy.baobab.grounding import ground
from mowl.nesy.baobab.normalisation import normalise
from mowl.nesy.baobab.owl_loader import LoadResult, from_owlapi, iri_short
from mowl.nesy.baobab.theory import Domain, GroundTheory, concept_atom, eq_atom, role_atom
from mowl.nesy.circuits import formula as fm
from mowl.nesy.circuits.circuit import Circuit
from mowl.nesy.circuits.wmc_layer import WmcLayer


def _check_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The Baobab WMC layer needs PyTorch.") from exc
    return torch


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _boolean_formula(ce, individual: str, compiled: "BaobabCircuit") -> fm.Formula:
    """The value of a Boolean combination of named classes at ``individual``."""
    kind = str(ce.getClassExpressionType().getName())
    if kind == "Class":
        if ce.isOWLThing():
            return fm.And(())
        if ce.isOWLNothing():
            return fm.Or(())
        return fm.Atom(compiled.concept_atom(ce, individual))
    if kind == "ObjectIntersectionOf":
        return fm.conj(_boolean_formula(x, individual, compiled) for x in ce.getOperands())
    if kind == "ObjectUnionOf":
        return fm.disj(_boolean_formula(x, individual, compiled) for x in ce.getOperands())
    if kind == "ObjectComplementOf":
        return fm.Not(_boolean_formula(ce.getOperand(), individual, compiled))
    raise ValueError(
        f"Queries may use named classes, ⊤, ⊥, ⊓, ⊔ and ¬ only, not {kind}.")


@dataclass
class BaobabCircuit:
    """A compiled ontology: grounded theory, SDD circuit and WMC layer.

    Use :func:`compile_ontology` to create one.

    :ivar domain: The individuals the theory is grounded over.
    :ivar theory: The grounded propositional theory.
    :ivar full_circuit: The SDD over all atoms (signature and auxiliary).
    :ivar circuit: The circuit used for counting: ``full_circuit`` with the auxiliary
        atoms existentially quantified (or ``full_circuit`` itself).
    :ivar layer: The differentiable WMC layer over :attr:`circuit`.
    :ivar observable: The atoms of the signature of the ontology (and equality atoms).
    :ivar auxiliary: The atoms introduced by the normalisation.
    :ivar load: The translation of the ontology (:class:`~mowl.nesy.baobab.owl_loader.LoadResult`).
    """

    domain: Domain
    theory: GroundTheory
    full_circuit: Circuit
    circuit: Circuit
    layer: WmcLayer
    observable: list
    auxiliary: list
    load: LoadResult
    saturated: bool = False
    naming: str = "short"
    _query_cache: dict = field(default_factory=dict, repr=False)

    # ---- atoms ---------------------------------------------------------------------

    @property
    def atom_names(self) -> list:
        """All atom names, in the order of the probability vectors."""
        return list(self.circuit.atom_order)

    @property
    def n_atoms(self) -> int:
        return self.circuit.num_atoms()

    def atom_index(self, name: str) -> int:
        """0-based position of an atom in a probability vector."""
        return self.circuit.atom_to_lit[name] - 1

    def _entity_name(self, entity) -> str:
        if isinstance(entity, str):
            return entity
        iri = str(entity.getIRI().toString())
        return iri_short(iri) if self.naming == "short" else iri

    def concept_atom(self, concept, individual) -> str:
        """Name of the atom ``concept(individual)``.

        Both arguments are names or OWL API entities (``OWLClass``, ``OWLNamedIndividual``).
        """
        name = concept_atom(self._entity_name(concept), self._entity_name(individual))
        if name not in self.circuit.atom_to_lit:
            raise KeyError(f"No atom {name!r}: the class or individual is not in the "
                           f"compiled signature.")
        return name

    def role_atom(self, role, source, target) -> str:
        """Name of the atom ``role(source, target)`` (same conventions)."""
        name = role_atom(self._entity_name(role), self._entity_name(source),
                         self._entity_name(target))
        if name not in self.circuit.atom_to_lit:
            raise KeyError(f"No atom {name!r}: the property or individuals are not in the "
                           f"compiled signature (or the pair is excluded by role typing).")
        return name

    def equality_atom(self, a, b) -> str:
        """Name of the equality atom ``a ≈ b``."""
        name = eq_atom(self._entity_name(a), self._entity_name(b))
        if name not in self.circuit.atom_to_lit:
            raise KeyError(f"No equality atom {name!r} (compiled with_equality=False?).")
        return name

    def atom_probs(self, values: Mapping[str, float] | None = None, default: float = 0.5,
                   dtype=None):
        """A probability vector over all atoms.

        :param values: Probability of being true, by atom name; atoms not listed get
            ``default``. Auxiliary atoms are ignored by the counting when they are
            projected out.
        """
        torch = _check_torch()
        out = torch.full((self.n_atoms,), float(default), dtype=dtype or torch.float32)
        for name, p in (values or {}).items():
            out[self.atom_index(name)] = float(p)
        return out

    # ---- counting ------------------------------------------------------------------

    def model_count(self) -> int:
        """Number of satisfying assignments of the *signature* atoms (the auxiliary atoms
        are existentially quantified when they are projected out)."""
        count = self.circuit.model_count()
        return count // (2 ** len(self._projected()))

    def _projected(self) -> list:
        return self.auxiliary if self.circuit is not self.full_circuit else []

    def consistency_probability(self, atom_probs):
        """Probability that the ontology has a model: the weighted model count of the
        circuit under independent atom probabilities.

        :param atom_probs: Tensor ``(..., n_atoms)`` of probabilities (see
            :meth:`atom_probs`). Differentiable.
        """
        return self.layer(atom_probs)

    def semantic_loss(self, atom_probs):
        """``-log`` of :meth:`consistency_probability` (Xu et al., 2018)."""
        return self.layer.semantic_loss(atom_probs)

    def conditional_log_likelihood(self, atom_probs, evidence: Mapping[str, bool]):
        """``log P(evidence, consistent) - log P(consistent)``."""
        return self.layer.conditional_log_likelihood(atom_probs, dict(evidence))

    # ---- query axioms --------------------------------------------------------------

    def query_formula(self, query) -> fm.Formula:
        """The propositional formula of a query.

        ``query`` is an OWL API axiom over named classes, ⊤, ⊥, ⊓, ⊔ and ¬
        (``ClassAssertion``, ``ObjectPropertyAssertion``, ``SubClassOf``,
        ``EquivalentClasses``, ``DisjointClasses``), a formula of
        :mod:`mowl.nesy.circuits.formula`, or an atom name. Class axioms are read over the
        finite domain: ``C ⊑ D`` stands for ``C(a) → D(a)`` for every individual ``a``.
        """
        if isinstance(query, fm.Formula.__args__):
            return query
        if isinstance(query, str):
            return fm.Atom(query)
        kind = str(query.getAxiomType().getName())
        if kind == "ClassAssertion":
            return _boolean_formula(query.getClassExpression(),
                                    self._entity_name(query.getIndividual()), self)
        if kind == "ObjectPropertyAssertion":
            return fm.Atom(self.role_atom(query.getProperty().asOWLObjectProperty(),
                                          query.getSubject(), query.getObject()))
        individuals = list(self.domain)
        if kind == "SubClassOf":
            return fm.conj(
                fm.implies(_boolean_formula(query.getSubClass(), a, self),
                           _boolean_formula(query.getSuperClass(), a, self))
                for a in individuals)
        if kind == "EquivalentClasses":
            ces = list(query.getClassExpressions())
            parts = []
            for i in range(len(ces) - 1):
                for a in individuals:
                    x = _boolean_formula(ces[i], a, self)
                    y = _boolean_formula(ces[i + 1], a, self)
                    parts += [fm.implies(x, y), fm.implies(y, x)]
            return fm.conj(parts)
        if kind == "DisjointClasses":
            ces = list(query.getClassExpressions())
            parts = []
            for i in range(len(ces)):
                for j in range(i + 1, len(ces)):
                    for a in individuals:
                        parts.append(fm.Not(fm.conj([_boolean_formula(ces[i], a, self),
                                                     _boolean_formula(ces[j], a, self)])))
            return fm.conj(parts)
        raise ValueError(f"Unsupported query axiom type {kind}.")

    def query_circuit(self, query) -> Circuit:
        """The circuit of ``ontology ∧ query`` (sharing the SDD manager of the ontology)."""
        formula = self.query_formula(query)
        key = repr(formula)
        if key not in self._query_cache:
            circuit = self.circuit
            node = circuit.root & _to_sdd(formula, circuit)
            node.ref()
            self._query_cache[key] = Circuit(manager=circuit.manager, root=node,
                                             atom_order=circuit.atom_order,
                                             atom_to_lit=circuit.atom_to_lit)
        return self._query_cache[key]

    def query_probability(self, atom_probs, query):
        """Probability of ``query`` given that the ontology has a model:
        ``P(ontology ∧ query) / P(ontology)`` under independent atom probabilities.

        With 0/1 probabilities for some atoms and 0.5 for the others, a value of 1 means
        that the query holds in every model compatible with those atoms.
        """
        torch = _check_torch()
        num = WmcLayer(circuit=self.query_circuit(query))(atom_probs)
        den = self.layer(atom_probs)
        return num / den.clamp_min(torch.finfo(num.dtype).tiny)


def _to_sdd(f: fm.Formula, circuit: Circuit):
    manager = circuit.manager
    if isinstance(f, fm.Atom):
        return manager.literal(circuit.atom_to_lit[f.name])
    if isinstance(f, fm.Not):
        return -_to_sdd(f.arg, circuit)
    if isinstance(f, fm.And):
        node = manager.true()
        for sub in f.args:
            node = node & _to_sdd(sub, circuit)
        return node
    if isinstance(f, fm.Or):
        node = manager.false()
        for sub in f.args:
            node = node | _to_sdd(sub, circuit)
        return node
    raise TypeError(f"unknown formula type: {type(f).__name__}")


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------


def _uses_equality(o: sx.Ontology, tbox, abox, hooks) -> bool:
    """Whether the theory needs the equality predicate (nominals, number restrictions,
    functional roles, identity axioms)."""
    if hooks.nominal_to_individual or hooks.at_least or hooks.at_most:
        return True
    if any(isinstance(a, (sx.SameIndividual, sx.DifferentIndividuals)) for a in o.axioms):
        return True
    for c in list(tbox) + list(abox):
        if any(isinstance(a, dlc.EqAtom) for a in c.body | c.head):
            return True
    return False


def _project(circuit: Circuit, auxiliary: Iterable[str]) -> Circuit:
    """Existentially quantify the auxiliary atoms."""
    aux = [circuit.atom_to_lit[a] for a in auxiliary]
    if not aux:
        return circuit
    exists_map = array("i", [0] * (circuit.num_atoms() + 1))
    for lit in aux:
        exists_map[lit] = 1
    root = circuit.manager.exists_multiple(exists_map, circuit.root)
    root.ref()
    return Circuit(manager=circuit.manager, root=root, atom_order=circuit.atom_order,
                   atom_to_lit=circuit.atom_to_lit)


def compile_ontology(ontology, individuals: Iterable | None = None, *,
                     saturate: bool = False, with_equality: bool | None = None,
                     role_typing: Mapping | None = None,
                     closed_qexists: list | None = None,
                     project_auxiliary: bool = True, imports: bool = True,
                     naming: str = "short") -> BaobabCircuit:
    """Compile an OWL API ontology (TBox, RBox and optionally ABox) over a finite domain.

    :param ontology: An ``org.semanticweb.owlapi.model.OWLOntology``.
    :param individuals: The individuals to ground over (names or OWL API individuals).
        Default: every named individual of the ontology. ABox assertions about
        individuals outside the domain are ignored.
    :param saturate: Saturate the TBox by consequence-based hyperresolution before
        grounding (default: no). Without saturation the grounder drops the clauses that
        mention existential witnesses (``A ⊑ ∃r.B`` contributes only its backward
        direction ``r(x,y) ∧ B(y) → A(x)``), which is what the image experiments of the
        source repository do; consequences that need an unnamed witness (for example
        ``A ⊑ ∃r.B`` with ``B ⊑ ⊥``) are then not derived. The saturation derives them. It
        is a clause closure, exponential in the worst case: it is practical for small
        TBoxes and does not finish in reasonable time for larger ones.
    :param with_equality: Emit the equality predicate and its congruence axioms
        (cubic in the domain size). ``None`` (default): only when the ontology uses
        nominals, number restrictions, functional roles or identity axioms.
    :param role_typing: Optional ``{role: (allowed sources, allowed targets)}``: other
        pairs of the role are the false constant (smaller circuits).
    :param closed_qexists: Optional list of ``(X, R, C)``: the exact biconditional
        ``X(a) ⟺ ∃R.C`` over the named individuals (sound when the fillers of ``R`` are
        closed to the domain).
    :param project_auxiliary: Existentially quantify the auxiliary atoms of the
        normalisation (see the module docstring).
    :param imports: Include the imports closure.
    :param naming: ``"short"`` (local names) or ``"iri"`` (full IRIs) for atoms.
    :rtype: BaobabCircuit
    """
    load = from_owlapi(ontology, imports=imports, naming=naming)
    o = load.ontology

    if individuals is None:
        names = sorted(o.individual_names())
    else:
        names = [i if isinstance(i, str) else
                 (iri_short(str(i.getIRI().toString())) if naming == "short"
                  else str(i.getIRI().toString())) for i in individuals]
    if not names:
        raise ValueError("The ontology has no named individuals; pass `individuals`.")
    domain = Domain(tuple(names))

    tbox, abox, hooks = normalise(o)
    if saturate:
        sat = cb_saturate(tbox)
        context = sorted(sat.clauses, key=pretty_clause)
    else:
        context = [dlc.ContextClause(body=c.body, head=c.head) for c in tbox]

    if with_equality is None:
        with_equality = _uses_equality(o, tbox, abox, hooks)

    theory = ground(context, abox, domain, hooks=hooks, role_typing=role_typing,
                    with_equality=with_equality, closed_qexists=closed_qexists)
    if not theory.atoms:
        raise ValueError("The grounded theory has no atoms.")
    full = compile_to_sdd(theory)

    concepts, roles = o.concept_names(), o.role_names()
    observable, auxiliary = [], []
    for name in theory.atoms:
        if name.startswith("≈("):
            observable.append(name)
            continue
        head = name.split("(", 1)[0]
        (observable if head in concepts or head in roles else auxiliary).append(name)

    circuit = _project(full, auxiliary) if project_auxiliary else full
    return BaobabCircuit(domain=domain, theory=theory, full_circuit=full, circuit=circuit,
                         layer=WmcLayer(circuit=circuit), observable=observable,
                         auxiliary=auxiliary, load=load, saturated=saturate,
                         naming=naming)
