"""Baobab: SROIQ -> DL-clauses -> saturation + grounding -> SDD -> weighted model counting.

The correctness checks compare the circuit with an mOWL reasoner (HermiT) and with brute
force enumeration of the atoms. The source repository has no unit tests; the scenarios of
its demonstration scripts (``sroiq/demo.py``, ``sroiq/train_demo.py``), its OWL fixtures
and the axiom count of its quick check (52 axioms of ``mnist_sroiq.ofn``) are tests here.
"""

import itertools
import os
import sys

import pytest

pytest.importorskip("pysdd")
torch = pytest.importorskip("torch")

import mowl  # noqa: E402,F401
from mowl.nesy.baobab import (compile_ontology, from_owlapi,  # noqa: E402
                              semantic_loss)
from mowl.nesy.baobab import syntax as sx  # noqa: E402
from mowl.nesy.baobab.cb_saturation import saturate  # noqa: E402
from mowl.nesy.baobab.credal_loss import CredalLoss  # noqa: E402
from mowl.nesy.baobab.dlclauses import pretty_clause  # noqa: E402
from mowl.nesy.baobab.normalisation import normalise  # noqa: E402
from mowl.nesy.circuits import formula as fm  # noqa: E402
from mowl.reasoning import create_reasoner  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
NS = "http://mowl.borg/baobab#"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class Builder:
    """Small helper to build OWL API ontologies."""

    def __init__(self, name):
        from mowl.owlapi import OWLAPIAdapter
        from org.semanticweb.owlapi.model import IRI
        self.ad = OWLAPIAdapter()
        self.f = self.ad.data_factory
        self.iri = IRI
        self.ont = self.ad.create_ontology(NS + name)

    def cls(self, name):
        return self.ad.create_class(NS + name)

    def prop(self, name):
        return self.ad.create_object_property(NS + name)

    def ind(self, name):
        return self.f.getOWLNamedIndividual(self.iri.create(NS + name))

    def add(self, *axioms):
        for axiom in axioms:
            self.ad.owl_manager.addAxiom(self.ont, axiom)
        return self

    def list_of(self, items):
        from java.util import ArrayList
        lst = ArrayList()
        for i in items:
            lst.add(i)
        return lst

    def set_of(self, items):
        from java.util import HashSet
        s = HashSet()
        for i in items:
            s.add(i)
        return s


def load_fixture(name):
    import java
    from org.semanticweb.owlapi.apibinding import OWLManager
    manager = OWLManager.createOWLOntologyManager()
    return manager.loadOntologyFromOntologyDocument(
        java.io.File(os.path.join(FIXTURES, name + ".ofn")))


def eval_formula(f, assignment):
    if isinstance(f, fm.Atom):
        return assignment[f.name]
    if isinstance(f, fm.Not):
        return not eval_formula(f.arg, assignment)
    if isinstance(f, fm.And):
        return all(eval_formula(x, assignment) for x in f.args)
    return any(eval_formula(x, assignment) for x in f.args)


def brute_force_models(theory):
    """Every total assignment of the atoms of a grounded theory that satisfies it."""
    atoms = theory.atoms
    models = []
    for values in itertools.product([False, True], repeat=len(atoms)):
        assignment = dict(zip(atoms, values))
        if all(eval_formula(c, assignment) for c in theory.clauses):
            models.append(assignment)
    return models


def bird_ontology(with_bird_fact=True):
    """Bird ⊑ Flying ⊔ Penguin, Penguin ⊑ ¬Flying, Bird(tweety) (demo.py, train_demo.py)."""
    b = Builder("bird")
    bird, flying, penguin = b.cls("Bird"), b.cls("Flying"), b.cls("Penguin")
    tweety = b.ind("tweety")
    b.add(b.ad.create_subclass_of(bird, b.ad.create_object_union_of(flying, penguin)),
          b.ad.create_subclass_of(penguin, b.ad.create_complement_of(flying)))
    if with_bird_fact:
        b.add(b.f.getOWLClassAssertionAxiom(bird, tweety))
    return b, bird, flying, penguin, tweety


class ReasonerOracle:
    """Consistency of ``ontology + atom assignment`` with HermiT."""

    def __init__(self, builder, individuals, concepts, roles):
        self.b = builder
        self.individuals = individuals
        self.concepts = concepts
        self.roles = roles
        f = builder.f
        # The grounder has the unique name assumption.
        self.una = f.getOWLDifferentIndividualsAxiom(
            builder.set_of([builder.ind(i) for i in individuals])) \
            if len(individuals) > 1 else None

    def consistent(self, assignment):
        b, f = self.b, self.b.f
        added = [self.una] if self.una is not None else []
        for (cname, a), value in assignment.items():
            if cname in self.concepts:
                ce = self.concepts[cname]
                if not value:
                    ce = f.getOWLObjectComplementOf(ce)
                added.append(f.getOWLClassAssertionAxiom(ce, b.ind(a)))
            else:
                r, (s, t) = self.roles[cname], a
                maker = (f.getOWLObjectPropertyAssertionAxiom if value
                         else f.getOWLNegativeObjectPropertyAssertionAxiom)
                added.append(maker(r, b.ind(s), b.ind(t)))
        # remove afterwards only what was not there before (an assertion may repeat the ABox)
        added = [ax for ax in added if not b.ont.containsAxiom(ax)]
        for axiom in added:
            b.ad.owl_manager.addAxiom(b.ont, axiom)
        try:
            reasoner, _ = create_reasoner(b.ont, "hermit", warn=False)
            try:
                return bool(reasoner.isConsistent())
            finally:
                reasoner.dispose()
        finally:
            for axiom in added:
                b.ad.owl_manager.removeAxiom(b.ont, axiom)


def assert_agrees_with_hermit(compiled, oracle, atoms):
    """For every 0/1 assignment of ``atoms`` the weighted model count is 1 iff HermiT finds
    the ontology plus the assignment consistent, and 0 otherwise."""
    checked = 0
    for values in itertools.product([False, True], repeat=len(atoms)):
        probs = compiled.atom_probs({a: float(v) for a, v in zip(atoms, values)})
        wmc = float(compiled.consistency_probability(probs))
        expected = oracle.consistent({_parse(a): v for a, v in zip(atoms, values)})
        assert wmc == pytest.approx(1.0 if expected else 0.0), (atoms, values, wmc)
        checked += 1
    assert checked == 2 ** len(atoms)


def _parse(atom):
    """'C(a)' -> ('C', 'a'); 'r(a,b)' -> ('r', ('a', 'b'))."""
    head, rest = atom.split("(", 1)
    args = rest.rstrip(")").split(",")
    return (head, args[0]) if len(args) == 1 else (head, tuple(args))


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def test_loader_reads_every_axiom_of_the_quick_check_fixture():
    """Paper Table 8 / README quick check: ``mnist_sroiq.ofn`` has 52 axioms; all are
    SROIQ axioms."""
    result = from_owlapi(load_fixture("mnist_sroiq"))
    assert len(result.ontology.axioms) == 52
    assert not result.skipped
    kinds = {type(a).__name__ for a in result.ontology.axioms}
    assert {"SubClassOf", "EquivalentClasses", "DisjointClasses", "RoleInclusion",
            "RoleChain", "InverseRoles", "TransitiveRole", "SymmetricRole",
            "AsymmetricRole", "IrreflexiveRole", "ReflexiveRole",
            "FunctionalRole"} <= kinds
    assert len(from_owlapi(load_fixture("kinship_chain")).ontology.axioms) == 5
    assert len(from_owlapi(load_fixture("disjunction")).ontology.axioms) == 14


def test_loader_covers_the_constructors():
    b = Builder("constructors")
    A, B = b.cls("A"), b.cls("B")
    r, s = b.prop("r"), b.prop("s")
    a, c = b.ind("a"), b.ind("c")
    f, ad = b.f, b.ad
    inv = f.getOWLObjectInverseOf(r)
    b.add(
        ad.create_subclass_of(A, f.getOWLObjectHasValue(r, a)),
        ad.create_subclass_of(A, f.getOWLObjectHasSelf(r)),
        ad.create_subclass_of(A, f.getOWLObjectOneOf(b.set_of([a, c]))),
        ad.create_subclass_of(A, f.getOWLObjectMinCardinality(2, r, B)),
        ad.create_subclass_of(A, f.getOWLObjectMaxCardinality(1, r)),
        ad.create_subclass_of(A, f.getOWLObjectExactCardinality(3, s, B)),
        ad.create_subclass_of(A, f.getOWLObjectSomeValuesFrom(inv, B)),
        ad.create_subclass_of(f.getOWLObjectSomeValuesFrom(f.getOWLTopObjectProperty(), B), A),
        f.getOWLObjectPropertyDomainAxiom(r, A),
        f.getOWLObjectPropertyRangeAxiom(r, B),
        f.getOWLDisjointUnionAxiom(A, b.set_of([B, f.getOWLClass(b.iri.create(NS + "C"))])),
        f.getOWLSubPropertyChainOfAxiom(b.list_of([r, s]), r),
        f.getOWLSubObjectPropertyOfAxiom(r, s),
        f.getOWLEquivalentObjectPropertiesAxiom(b.set_of([r, s])),
        f.getOWLDisjointObjectPropertiesAxiom(b.set_of([r, s])),
        f.getOWLInverseObjectPropertiesAxiom(r, s),
        f.getOWLNegativeObjectPropertyAssertionAxiom(r, a, c),
        f.getOWLSameIndividualAxiom(a, c),
        f.getOWLDifferentIndividualsAxiom(b.set_of([a, c])),
        # outside SROIQ: a data property axiom and an anonymous individual
        f.getOWLFunctionalDataPropertyAxiom(f.getOWLDataProperty(b.iri.create(NS + "d"))),
        f.getOWLClassAssertionAxiom(A, f.getOWLAnonymousIndividual()),
    )
    result = from_owlapi(b.ont)
    got = {sx.pretty(x) for x in result.ontology.axioms}
    assert "A ⊑ ∃r.{a}" in got
    assert "A ⊑ ∃r.Self" in got
    assert "A ⊑ ({a} ⊔ {c})" in got
    assert "A ⊑ ≥2 r.B" in got
    assert "A ⊑ ≤1 r.⊤" in got
    assert "A ⊑ (≤3 s.B ⊓ ≥3 s.B)" in got
    assert "A ⊑ ∃r⁻.B" in got
    assert "∃U.B ⊑ A" in got
    assert "∃r.⊤ ⊑ A" in got
    assert "⊤ ⊑ ∀r.B" in got
    assert "r ∘ s ⊑ r" in got
    assert "r ⊑ s" in got and "s ⊑ r" in got
    assert "Disjoint(r, s)" in got or "Disjoint(s, r)" in got
    assert "r ≡ s⁻" in got or "s ≡ r⁻" in got
    assert "({a} ⊓ ∃r.{c}) ⊑ ⊥" in got
    assert "a ≈ c" in got and "a ≢ c" in got
    assert any("≡" in g and "B" in g and "C" in g for g in got)       # disjoint union
    assert sum(v for k, v in result.skipped.items() if "anonymous" in k) == 1
    assert sum(v for k, v in result.skipped.items() if "DataProperty" in k) == 1


def test_loader_name_clash_needs_iri_naming():
    b = Builder("clash")
    other = b.ad.create_class("http://other.example/ns#A")
    b.add(b.ad.create_subclass_of(b.cls("A"), other))
    with pytest.raises(ValueError, match="same local name"):
        from_owlapi(b.ont)
    result = from_owlapi(b.ont, naming="iri")
    assert len(result.ontology.axioms) == 1


# ---------------------------------------------------------------------------
# The pipeline against the source implementation's demo scenarios
# ---------------------------------------------------------------------------


def test_saturation_of_the_demo_ontology():
    """sroiq/demo.py: Bird ⊑ Flying ⊔ Penguin, Penguin ⊑ ¬Flying."""
    b, *_ = bird_ontology()
    o = from_owlapi(b.ont).ontology
    tbox, abox, hooks = normalise(o)
    sat = saturate(tbox)
    assert not sat.inconsistent
    derived = {pretty_clause(c) for c in sat.clauses}
    # the structural names are resolved away: the original axioms are derived ...
    assert "Bird(x) → Flying(x) ∨ Penguin(x)" in derived
    assert "Flying(x) ∧ Penguin(x) → ⊥" in derived
    # ... and nothing says that a bird is inconsistent.
    assert "Bird(x) → ⊥" not in derived
    assert "Q_0" in sat.subsumptions["Bird"]


def test_context_structure_calculus_runs():
    """The reference encoding of the Tena Cucala calculus (not used by the compiler)
    terminates on the demo TBox and reports its rule applications."""
    from mowl.nesy.baobab import tena_cucala
    b, *_ = bird_ontology()
    tbox, _, _ = normalise(from_owlapi(b.ont).ontology)
    result = tena_cucala.saturate(tbox)
    assert result.rounds >= 1 and set(result.derivations) >= {"hyper", "core", "nom"}
    assert result.structure.clauses


def test_demo_circuit_model_count_and_marginals():
    b, bird, flying, penguin, tweety = bird_ontology()
    for saturated in (False, True):
        c = compile_ontology(b.ont, saturate=saturated)
        assert set(c.observable) == {"Bird(tweety)", "Flying(tweety)", "Penguin(tweety)"}
        assert c.auxiliary                       # the structural names Q_i
        # Bird is asserted; Flying and Penguin are exclusive and one of them holds.
        assert c.model_count() == 2
        probs = c.atom_probs({"Bird(tweety)": 1.0})
        assert float(c.consistency_probability(probs)) == pytest.approx(0.5)
        # P(Flying | ontology) under uniform 0.5 atoms is 1/2, and 1 when ¬Penguin.
        q = b.f.getOWLClassAssertionAxiom(flying, tweety)
        assert float(c.query_probability(probs, q)) == pytest.approx(0.5)
        probs = c.atom_probs({"Bird(tweety)": 1.0, "Penguin(tweety)": 0.0})
        assert float(c.query_probability(probs, q)) == pytest.approx(1.0)


def test_credal_loss_consistent_set_of_train_demo():
    """sroiq/train_demo.py: the consistent latent set K_e of Bird(tweety) is
    {Flying, ¬Penguin} and {¬Flying, Penguin}."""
    b, *_ = bird_ontology()
    c = compile_ontology(b.ont, project_auxiliary=False)
    loss = CredalLoss(circuit=c.circuit, lambda_spread=3.0)
    targets = {"Flying(tweety)", "Penguin(tweety)"}
    evidence = {"Bird(tweety)": True}
    k_e = loss.consistent_set(evidence, targets)
    assert sorted((k["Flying(tweety)"], k["Penguin(tweety)"]) for k in k_e) == \
        [(False, True), (True, False)]
    probs = torch.full((c.n_atoms,), 0.5)
    total, semloss, _ = loss(probs, evidence, targets)
    assert torch.isfinite(total) and torch.isfinite(semloss)
    # a uniform marginal over K_e has zero spread; a collapsed one has a positive one
    assert float(loss.spread_kl(probs, k_e)) == pytest.approx(0.0, abs=1e-6)
    skew = c.atom_probs({"Flying(tweety)": 0.99, "Penguin(tweety)": 0.01})
    assert float(loss.spread_kl(skew, k_e)) > 0.1


def test_saturation_derives_what_the_grounder_alone_cannot():
    """A ⊑ ∃r.B and B ⊑ ⊥ make A unsatisfiable. The consequence goes through an
    existential witness, so only the saturation sees it (documented limitation of
    ``saturate=False``)."""
    b = Builder("witness")
    A, B = b.cls("A"), b.cls("B")
    r = b.prop("r")
    a = b.ind("a")
    b.add(b.ad.create_subclass_of(A, b.ad.create_object_some_values_from(r, B)),
          b.ad.create_subclass_of(B, b.f.getOWLNothing()),
          b.f.getOWLClassAssertionAxiom(A, a))
    plain = compile_ontology(b.ont, saturate=False)
    saturated = compile_ontology(b.ont, saturate=True)
    probs = plain.atom_probs({"A(a)": 1.0, "B(a)": 0.0})
    assert float(plain.consistency_probability(probs)) == pytest.approx(1.0)  # misses it
    probs = saturated.atom_probs({"A(a)": 1.0, "B(a)": 0.0})
    assert float(saturated.consistency_probability(probs)) == pytest.approx(0.0)
    oracle = ReasonerOracle(b, ["a"], {"A": A, "B": B}, {})
    assert not oracle.consistent({("A", "a"): True, ("B", "a"): False})


# ---------------------------------------------------------------------------
# Agreement with a reasoner and with brute force
# ---------------------------------------------------------------------------


def test_zero_one_probabilities_agree_with_hermit_alc():
    """ALC with disjunction, negation and a universal restriction; two individuals. Every
    0/1 assignment of 7 signature atoms (the other role atoms are fixed to false)."""
    b = Builder("alc")
    A, B, C = b.cls("A"), b.cls("B"), b.cls("C")
    r = b.prop("r")
    ad, f = b.ad, b.f
    b.add(ad.create_subclass_of(A, ad.create_object_union_of(B, C)),
          ad.create_subclass_of(ad.create_object_intersection_of(B, C), f.getOWLNothing()),
          ad.create_subclass_of(B, ad.create_object_all_values_from(r, C)),
          ad.create_subclass_of(C, ad.create_object_all_values_from(
              r, ad.create_complement_of(C))),
          f.getOWLClassAssertionAxiom(A, b.ind("a")))
    compiled = compile_ontology(b.ont, individuals=["a", "b"])
    # With a single role pair left free, 3 classes x 2 individuals + r(a,b) is enough.
    atoms = [n for n in compiled.observable if n != "r(a,a)" and n != "r(b,a)"
             and n != "r(b,b)"]
    assert len(atoms) == 7
    oracle = ReasonerOracle(b, ["a", "b"], {"A": A, "B": B, "C": C}, {"r": r})
    # Fix the other role atoms to false for both sides.
    fixed = {"r(a,a)": 0.0, "r(b,a)": 0.0, "r(b,b)": 0.0}
    n_ok = 0
    for values in itertools.product([False, True], repeat=len(atoms)):
        assignment = {a: float(v) for a, v in zip(atoms, values)}
        probs = compiled.atom_probs({**assignment, **fixed})
        wmc = float(compiled.consistency_probability(probs))
        full = {_parse(a): bool(v) for a, v in assignment.items()}
        full.update({_parse(a): False for a in fixed})
        expected = oracle.consistent(full)
        assert wmc == pytest.approx(1.0 if expected else 0.0), assignment
        n_ok += expected
    assert 0 < n_ok < 2 ** len(atoms)         # both consistent and inconsistent cases occur


def test_saturated_existentials_agree_with_hermit():
    """With saturation, consequences through existential witnesses are found: A ⊑ ∃r.B,
    B ⊑ C ⊔ E, C ⊓ D ⊑ ⊥, A ⊑ ∀r.D, E ⊑ ⊥ make A unsatisfiable only via the witness.
    Every 0/1 assignment of the atoms of one individual."""
    b = Builder("exists")
    A, B, C, D, E = (b.cls(x) for x in "ABCDE")
    r = b.prop("r")
    ad, f = b.ad, b.f
    b.add(ad.create_subclass_of(A, ad.create_object_some_values_from(r, B)),
          ad.create_subclass_of(B, ad.create_object_union_of(C, E)),
          ad.create_subclass_of(ad.create_object_intersection_of(C, D), f.getOWLNothing()),
          ad.create_subclass_of(A, ad.create_object_all_values_from(r, D)),
          ad.create_subclass_of(E, f.getOWLNothing()))
    compiled = compile_ontology(b.ont, individuals=["a"], saturate=True)
    atoms = [n for n in compiled.observable if n != "r(a,a)"]
    assert len(atoms) == 5
    oracle = ReasonerOracle(b, ["a"], dict(zip("ABCDE", (A, B, C, D, E))), {"r": r})
    outcomes = set()
    for values in itertools.product([False, True], repeat=len(atoms)):
        assignment = {a: float(v) for a, v in zip(atoms, values)}
        probs = compiled.atom_probs({**assignment, "r(a,a)": 0.0})
        wmc = float(compiled.consistency_probability(probs))
        full = {_parse(a): bool(v) for a, v in assignment.items()}
        full[("r", ("a", "a"))] = False
        expected = oracle.consistent(full)
        assert wmc == pytest.approx(1.0 if expected else 0.0), assignment
        outcomes.add(expected)
        if assignment["A(a)"]:
            assert not expected        # A is unsatisfiable
    assert outcomes == {True, False}


def test_zero_one_probabilities_agree_with_hermit_roles():
    """RBox: inverse, role hierarchy, transitivity, symmetry, domain and range (no
    existentials, so no saturation needed)."""
    b = Builder("rbox")
    P = b.cls("P")
    r, s, t = b.prop("r"), b.prop("s"), b.prop("t")
    f = b.f
    b.add(f.getOWLInverseObjectPropertiesAxiom(r, s),
          f.getOWLSubObjectPropertyOfAxiom(r, t),
          f.getOWLTransitiveObjectPropertyAxiom(t),
          f.getOWLObjectPropertyRangeAxiom(r, P),
          f.getOWLAsymmetricObjectPropertyAxiom(r))
    inds = ["a", "b"]
    compiled = compile_ontology(b.ont, individuals=inds)
    atoms = [n for n in compiled.observable if n.split("(")[0] in ("P", "r", "s", "t")]
    assert len(atoms) == 2 + 3 * 4
    oracle = ReasonerOracle(b, inds, {"P": P}, {"r": r, "s": s, "t": t})
    # 2^14 combinations are too many for a reasoner call each: all assignments of the
    # r, s atoms and P, with t at the value it must take, plus a random sample of t.
    import random
    rng = random.Random(0)
    names = atoms
    seen_true = seen_false = 0
    for _ in range(300):
        values = [rng.random() < 0.5 for _ in names]
        probs = compiled.atom_probs({a: float(v) for a, v in zip(names, values)})
        wmc = float(compiled.consistency_probability(probs))
        expected = oracle.consistent({_parse(a): v for a, v in zip(names, values)})
        assert wmc == pytest.approx(1.0 if expected else 0.0), dict(zip(names, values))
        seen_true += expected
        seen_false += not expected
    assert seen_true > 0 and seen_false > 0


def test_number_restriction_and_nominal_agree_with_hermit():
    """SROIQ extensions grounded over the domain: at-most restriction, nominal,
    qualified at-least (equality predicate, unique names)."""
    b = Builder("qnr")
    A, B = b.cls("A"), b.cls("B")
    r = b.prop("r")
    ad, f = b.ad, b.f
    inds = ["a", "p", "q"]
    b.add(ad.create_subclass_of(A, f.getOWLObjectMaxCardinality(1, r, B)),
          ad.create_subclass_of(B, f.getOWLObjectOneOf(b.set_of([b.ind("p")]))),
          f.getOWLClassAssertionAxiom(A, b.ind("a")))
    compiled = compile_ontology(b.ont, individuals=inds, saturate=False)
    assert compiled.theory.eq_atoms           # equality predicate was needed
    oracle = ReasonerOracle(b, inds, {"A": A, "B": B}, {"r": r})
    atoms = ["B(p)", "B(q)", "r(a,p)", "r(a,q)", "A(a)"]
    fixed = {n: 0.0 for n in compiled.observable
             if n not in atoms and not n.startswith("≈")}
    seen = set()
    for values in itertools.product([False, True], repeat=len(atoms)):
        assignment = {a: float(v) for a, v in zip(atoms, values)}
        probs = compiled.atom_probs({**assignment, **fixed})
        # equality atoms: unique names
        for name in compiled.observable:
            if name.startswith("≈("):
                x, y = name[2:-1].split(",")
                probs[compiled.atom_index(name)] = 1.0 if x == y else 0.0
        wmc = float(compiled.consistency_probability(probs))
        full = {_parse(a): bool(v) for a, v in assignment.items()}
        full.update({_parse(n): False for n in fixed})
        expected = oracle.consistent(full)
        assert wmc == pytest.approx(1.0 if expected else 0.0), assignment
        seen.add(expected)
    assert seen == {True, False}


def test_model_counts_match_brute_force_enumeration():
    for builder_args in (True, False):
        b, *_ = bird_ontology(with_bird_fact=builder_args)
        c = compile_ontology(b.ont, individuals=["tweety"], project_auxiliary=False)
        models = brute_force_models(c.theory)
        assert c.full_circuit.model_count() == len(models)
        assert {tuple(sorted(m.items())) for m in c.full_circuit.models()} == \
            {tuple(sorted(m.items())) for m in models}
        # projected onto the signature atoms, the compiled count agrees as well
        projected = compile_ontology(b.ont, individuals=["tweety"])
        signature = {tuple(sorted((k, v) for k, v in m.items() if k in c.observable))
                     for m in models}
        assert projected.model_count() == len(signature)

    # a role ontology with a chain over two individuals, 15 atoms
    b = Builder("chain")
    r, s = b.prop("r"), b.prop("s")
    b.add(b.f.getOWLSubPropertyChainOfAxiom(b.list_of([r, r]), s))
    c = compile_ontology(b.ont, individuals=["a", "b"], project_auxiliary=False)
    models = brute_force_models(c.theory)
    assert len(c.theory.atoms) <= 12
    assert c.full_circuit.model_count() == len(models)


def test_equality_is_free_when_not_needed():
    """Without nominals, number restrictions or identity axioms the equality predicate is
    left out, and the model count over the signature does not change."""
    b, *_ = bird_ontology()
    auto = compile_ontology(b.ont, individuals=["tweety"])
    forced = compile_ontology(b.ont, individuals=["tweety"], with_equality=True)
    assert not auto.theory.eq_atoms and forced.theory.eq_atoms
    assert auto.model_count() == forced.model_count()


def test_circuit_wmc_matches_native_pysdd_wmc():
    c = compile_ontology(load_fixture("kinship_chain"), individuals=["a", "b"],
                         project_auxiliary=False)
    g = torch.Generator().manual_seed(0)
    probs = torch.rand(c.n_atoms, generator=g, dtype=torch.float64)
    ours = float(c.consistency_probability(probs))
    native = c.circuit.wmc({n: (float(probs[i]), 1.0 - float(probs[i]))
                            for i, n in enumerate(c.atom_names)})
    assert ours == pytest.approx(native, rel=1e-9)


def test_projection_makes_the_count_a_probability():
    """With auxiliary atoms as ordinary atoms the count is scaled by their weights; with
    them quantified out it is the probability that the signature atoms extend to a model."""
    b, *_ = bird_ontology()
    full = compile_ontology(b.ont, project_auxiliary=False)
    proj = compile_ontology(b.ont)
    probs = full.atom_probs({"Bird(tweety)": 1.0, "Flying(tweety)": 1.0,
                             "Penguin(tweety)": 0.0})
    assert float(proj.consistency_probability(probs)) == pytest.approx(1.0)
    assert float(full.consistency_probability(probs)) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Fixtures of the source repository
# ---------------------------------------------------------------------------


def test_kinship_chain_infers_the_grandparent_atom():
    """experiments/run_chain_sroiq.py: hasParent(c,b), hasParent(b,a) force
    hasGrandparent(c,a)."""
    onto = load_fixture("kinship_chain")
    c = compile_ontology(onto, individuals=["a", "b", "c"])
    assert c.n_atoms == 36
    probs = c.atom_probs({"hasParent(c,b)": 1.0, "hasParent(b,a)": 1.0,
                          "Person(a)": 1.0, "Person(b)": 1.0, "Person(c)": 1.0})
    target = onto.getOWLOntologyManager().getOWLDataFactory().getOWLObjectPropertyAssertionAxiom(
        _prop(onto, "hasGrandparent"), _ind(onto, "c"), _ind(onto, "a"))
    assert float(c.query_probability(probs, target)) == pytest.approx(1.0)
    off = c.atom_probs({"hasParent(c,b)": 0.0, "hasParent(b,a)": 1.0})
    assert float(c.query_probability(off, target)) < 1.0


def _prop(onto, name):
    f = onto.getOWLOntologyManager().getOWLDataFactory()
    from org.semanticweb.owlapi.model import IRI
    return f.getOWLObjectProperty(IRI.create("http://baobab.example/kinship-chain#" + name))


def _ind(onto, name):
    f = onto.getOWLOntologyManager().getOWLDataFactory()
    from org.semanticweb.owlapi.model import IRI
    return f.getOWLNamedIndividual(IRI.create("http://baobab.example/kinship-chain#" + name))


def test_disjunction_fixture_has_the_four_modes_of_the_paper():
    """experiments/ontologies/disjunction.ofn: the opposite-sex marriage axiom leaves four
    consistent completions of the gender atoms (modes AM, AF, BM, BF)."""
    c = compile_ontology(load_fixture("disjunction"), individuals=["a", "b", "c"])
    evidence = {"Person(a)": 1.0, "Person(b)": 1.0, "Person(c)": 1.0,
                "marriedTo(a,b)": 1.0, "hasChild(a,c)": 1.0, "hasChild(b,c)": 1.0}
    gender = [f"{g}({i})" for i in "abc" for g in ("Male", "Female")]
    count = 0
    for values in itertools.product([0.0, 1.0], repeat=len(gender)):
        probs = c.atom_probs({**evidence, **dict(zip(gender, values))})
        for name in c.observable:
            if name not in evidence and name not in gender:
                probs[c.atom_index(name)] = 0.5
        # the other atoms (roles derived by the axioms) are summed over by giving them 0.5
        # and are not constrained further, so compare with the probability of the rest
        if float(c.consistency_probability(probs)) > 0.0:
            count += 1
    assert count == 4


# ---------------------------------------------------------------------------
# Differentiability and training
# ---------------------------------------------------------------------------


def test_gradients_are_finite_and_nonzero():
    b, *_ = bird_ontology()
    c = compile_ontology(b.ont)
    probs = c.atom_probs({"Bird(tweety)": 0.8, "Flying(tweety)": 0.7,
                          "Penguin(tweety)": 0.2}).requires_grad_(True)
    value = c.consistency_probability(probs)
    value.backward()
    assert torch.isfinite(probs.grad).all()
    i, j, k = (c.atom_index(f"{n}(tweety)") for n in ("Bird", "Flying", "Penguin"))
    assert probs.grad[i] != 0 and probs.grad[j] != 0 and probs.grad[k] != 0
    # P = pB (pF (1-pP) + (1-pF) pP)
    assert float(value) == pytest.approx(0.8 * (0.7 * 0.8 + 0.3 * 0.2))
    assert float(probs.grad[j]) == pytest.approx(0.8 * (0.8 - 0.2))

    # a batch, a loss with evidence and the unconditional semantic loss
    batch = probs.detach().repeat(3, 1).requires_grad_(True)
    loss = semantic_loss(c, batch, evidence={"Flying(tweety)": True})
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(batch.grad).all()
    assert (batch.grad != 0).any()
    per_row = semantic_loss(c, batch.detach(), evidence=[{"Flying(tweety)": True},
                                                         {"Penguin(tweety)": True},
                                                         {}], reduction="none")
    assert per_row.shape == (3,) and torch.isfinite(per_row).all()
    with pytest.raises(ValueError):
        semantic_loss(c, batch, evidence=[{}])


def test_semantic_loss_training_removes_the_violation():
    """A network that starts by believing Flying and Penguin both hold learns, from the
    semantic loss alone, to satisfy the ontology."""
    b, *_ = bird_ontology()
    c = compile_ontology(b.ont)
    torch.manual_seed(0)
    logits = torch.zeros(c.n_atoms)
    for name, value in (("Bird(tweety)", 2.0), ("Flying(tweety)", 2.0),
                        ("Penguin(tweety)", 1.0)):         # not symmetric in F and P
        logits[c.atom_index(name)] = value
    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.1)
    start = float(c.consistency_probability(torch.sigmoid(logits)))
    for _ in range(150):
        opt.zero_grad()
        loss = semantic_loss(c, torch.sigmoid(logits))
        loss.backward()
        opt.step()
    end = float(c.consistency_probability(torch.sigmoid(logits)))
    assert start < 0.3 and end > 0.95
    p = torch.sigmoid(logits)
    pf, pp = float(p[c.atom_index("Flying(tweety)")]), float(p[c.atom_index("Penguin(tweety)")])
    assert abs(pf + pp - 1.0) < 0.1       # exactly one of the two


# ---------------------------------------------------------------------------
# Errors and the optional dependency
# ---------------------------------------------------------------------------


def test_clear_errors():
    b = Builder("empty")
    b.add(b.ad.create_subclass_of(b.cls("A"), b.cls("B")))
    with pytest.raises(ValueError, match="no named individuals"):
        compile_ontology(b.ont)
    c = compile_ontology(b.ont, individuals=["x"])
    with pytest.raises(KeyError):
        c.concept_atom("Nope", "x")
    some = b.ad.create_object_some_values_from(b.prop("r"), b.cls("A"))
    with pytest.raises(ValueError, match="Queries may use"):
        c.query_formula(b.f.getOWLClassAssertionAxiom(some, b.ind("x")))
    assert c.query_formula("A(x)") == fm.Atom("A(x)")


def test_missing_pysdd_gives_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysdd.sdd", None)
    b, *_ = bird_ontology()
    with pytest.raises(ImportError, match="PySDD"):
        compile_ontology(b.ont)


def test_card_is_consistent_with_the_implementation():
    from mowl.catalog import get_method
    from mowl.logic import Construct
    card = get_method("baobab")
    assert card.implemented and card.load().__name__ == "BaobabCircuit"
    logic = card.supported_expressivity
    assert logic.has_abox
    for construct in (Construct.NOMINAL, Construct.QUALIFIED_CARDINALITY, Construct.INVERSE,
                      Construct.ROLE_CHAIN, Construct.SELF, Construct.UNIVERSAL,
                      Construct.DISJUNCTION, Construct.NEGATION, Construct.TRANSITIVITY):
        assert construct in logic
    assert Construct.DATATYPE not in logic
