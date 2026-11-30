"""Tests of the Moose port (mowl.nesy.moose).

Parts: (1) calculus and grounding unit tests ported from the Moose repository (commit
d431c593b91643754626622baaf7752896fec88b: tests/test_completion.py, test_grounding.py,
test_wmc_layer.py, test_shortcuts.py, test_methods.py), on hand-written normal-form axioms;
(2) counts and weighted counts against brute-force enumeration over the atoms; (3) the
compiled circuit against an mOWL reasoner (ELK) on small OWL ontologies, with 0/1
probabilities and hard queries.
"""

import itertools
import math
import random

import pytest
import torch

pytest.importorskip("pysdd")

from mowl.nesy.circuits.circuit import compile_theory
from mowl.nesy.circuits.formula import And, Atom, Not, Or
from mowl.nesy.circuits.wmc_layer import WmcLayer
from mowl.nesy.moose import (BOTTOM, NF1, NF2, NF3, NF4, NF5, NF6, NF7, TOP, Completion, Domain,
                             RsAwareLoss, RsContext, SemanticLoss, compile_axioms,
                             enumerate_witnesses, ground, to_horn)
from mowl.nesy.moose.modular import (boundary_summary, partition_by_atom_partition,
                                     partition_by_groups)
from mowl.nesy.moose.shortcuts import (count_witnesses, implicant_collapse, is_realisable,
                                       witness_coverage)


def _build(axioms, individuals):
    axioms = list(axioms)
    program = to_horn(Completion(axioms).saturate(), axioms)
    theory = ground(program, Domain(tuple(individuals)))
    return theory, compile_theory(theory)


def _evaluate(formula, assignment):
    if isinstance(formula, Atom):
        return assignment[formula.name]
    if isinstance(formula, Not):
        return not _evaluate(formula.arg, assignment)
    if isinstance(formula, And):
        return all(_evaluate(f, assignment) for f in formula.args)
    if isinstance(formula, Or):
        return any(_evaluate(f, assignment) for f in formula.args)
    raise TypeError(formula)


def _models(theory):
    """All models of the theory by brute-force enumeration over its atoms."""
    for bits in itertools.product((False, True), repeat=len(theory.atoms)):
        assignment = dict(zip(theory.atoms, bits))
        if all(_evaluate(c, assignment) for c in theory.clauses):
            yield assignment


# ---------------------------------------------------------------------------
# Completion (ELK calculus)
# ---------------------------------------------------------------------------


def test_nf1_transitive_chain():
    r = Completion([NF1("Kinase", "Transferase"), NF1("Transferase", "Enzyme"),
                    NF1("Enzyme", "Protein")]).saturate()
    assert r.entails("Kinase", "Protein") and r.entails("Transferase", "Protein")
    assert not r.entails("Protein", "Kinase")


def test_nf2_conjunction_fires_in_both_orderings():
    r = Completion([NF1("Apex", "Predator"), NF1("Apex", "Carnivore"),
                    NF2("Predator", "Carnivore", "TopOfChain")]).saturate()
    assert r.entails("Apex", "TopOfChain")


def test_disjointness_makes_concept_unsatisfiable():
    r = Completion([NF2("Kinase", "Phosphatase", BOTTOM), NF1("Bi", "Kinase"),
                    NF1("Bi", "Phosphatase")]).saturate()
    assert r.is_unsatisfiable("Bi")
    assert not r.is_unsatisfiable("Kinase")


def test_existential_closure():
    r = Completion([NF4("phosphorylates", "Protein", "Kinase"),
                    NF3("Mystery", "phosphorylates", "Protein")]).saturate()
    assert r.entails("Mystery", "Kinase")


def test_existential_closure_via_role_hierarchy():
    r = Completion([NF6("phosphorylates", "interactsWith"),
                    NF4("interactsWith", "Protein", "Interactor"),
                    NF3("Kinase", "phosphorylates", "Protein")]).saturate()
    assert r.entails("Kinase", "Interactor")


def test_role_hierarchy_is_transitive_whatever_the_order():
    # r1 ⊑ r2 ⊑ r3 ⊑ r4: the source's closure loop could miss r1 ⊑ r4 depending on the
    # iteration order of a set.
    axioms = [NF6("r1", "r2"), NF6("r2", "r3"), NF6("r3", "r4"),
              NF3("A", "r1", "B"), NF4("r4", "B", "C")]
    assert Completion(axioms).saturate().entails("A", "C")
    assert Completion(axioms[::-1]).saturate().entails("A", "C")


def test_role_composition():
    r = Completion([NF7("phosphorylates", "dephosphorylates", "regulates"),
                    NF3("Kinase", "phosphorylates", "Substrate"),
                    NF3("Substrate", "dephosphorylates", "Target"),
                    NF4("regulates", "Target", "Regulator")]).saturate()
    assert r.entails("Kinase", "Regulator")


def test_unsatisfiability_propagates_back_along_edges():
    r = Completion([NF3("A", "r", "B"), NF5("B")]).saturate()
    assert r.is_unsatisfiable("A")


def test_horn_translation_separates_definite_and_integrity():
    axioms = [NF1("Digit2", "Even"), NF1("Digit2", "Prime"), NF2("Even", "Odd", BOTTOM)]
    program = to_horn(Completion(axioms).saturate(), axioms)
    assert not program.is_definite()
    assert {"Even", "Prime"} <= {c.head for c in program.definite}
    assert any(c.body == frozenset({"Even", "Odd"}) for c in program.integrity)


# ---------------------------------------------------------------------------
# Grounding and exact counts
# ---------------------------------------------------------------------------


def test_single_definite_clause_model_count():
    theory, circuit = _build([NF1("A", "B")], ("a",))
    assert circuit.num_atoms() == 2
    assert circuit.model_count() == 3


def test_disjointness_model_count():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    assert circuit.model_count() == 3


def test_nf4_closure_couples_role_to_concept():
    theory, circuit = _build([NF4("R", "B", "C")], ("a", "b"))
    assert circuit.num_atoms() == 8
    R_ab, B_b, C_a = (theory.role_atoms[("R", "a", "b")], theory.concept_atoms[("B", "b")],
                      theory.concept_atoms[("C", "a")])
    assert circuit.wmc({R_ab: (1.0, 0.0), B_b: (1.0, 0.0), C_a: (0.0, 1.0)}) == 0
    assert circuit.wmc({R_ab: (1.0, 0.0), B_b: (1.0, 0.0), C_a: (1.0, 0.0)}) > 0


def test_nf3_is_not_ground_skolemised():
    theory, circuit = _build([NF3("A", "R", "B")], ("a",))
    assert circuit.num_atoms() == 3
    assert circuit.model_count() == 8


def test_role_inclusion_and_composition_are_grounded():
    # The source grounder documented these but did not emit them.
    theory, circuit = _build([NF6("r", "s")], ("a", "b"))
    assert circuit.wmc({theory.role_atoms[("r", "a", "b")]: (1.0, 0.0),
                        theory.role_atoms[("s", "a", "b")]: (0.0, 1.0)}) == 0
    theory, circuit = _build([NF7("r", "s", "t")], ("a", "b", "c"))
    assert circuit.wmc({theory.role_atoms[("r", "a", "b")]: (1.0, 0.0),
                        theory.role_atoms[("s", "b", "c")]: (1.0, 0.0),
                        theory.role_atoms[("t", "a", "c")]: (0.0, 1.0)}) == 0


def test_sub_role_observation_reaches_concept_through_nf4():
    theory, circuit = _build([NF6("r", "s"), NF4("s", "B", "C")], ("a", "b"))
    ev = {theory.role_atoms[("r", "a", "b")]: (1.0, 0.0),
          theory.concept_atoms[("B", "b")]: (1.0, 0.0),
          theory.concept_atoms[("C", "a")]: (0.0, 1.0)}
    assert circuit.wmc(ev) == 0


def test_top_and_bottom_axioms():
    # ⊤ ⊑ B is a fact for every individual; ∃r.⊤ ⊑ C and ∃r.A ⊑ ⊥ are grounded; the
    # source dropped the first and raised KeyError on the other two.
    theory, circuit = _build([NF1(TOP, "B"), NF4("r", TOP, "C"), NF4("r", "A", BOTTOM)],
                             ("a", "b"))
    base = {theory.concept_atoms[("B", i)]: (0.0, 1.0) for i in ("a",)}
    assert circuit.wmc(base) == 0                       # ¬B(a) contradicts ⊤ ⊑ B
    r_ab = theory.role_atoms[("r", "a", "b")]
    c_a = theory.concept_atoms[("C", "a")]
    assert circuit.wmc({r_ab: (1.0, 0.0), c_a: (0.0, 1.0)}) == 0
    assert circuit.wmc({r_ab: (1.0, 0.0), theory.concept_atoms[("A", "b")]: (1.0, 0.0)}) == 0
    # ⊤ ⊑ ⊥ makes the theory unsatisfiable
    _, unsat = _build([NF1(TOP, BOTTOM), NF1("A", "B")], ("a",))
    assert unsat.model_count() == 0


# ---------------------------------------------------------------------------
# Counts and weighted counts against brute force
# ---------------------------------------------------------------------------

BRUTE_FORCE_CASES = {
    "chain": ([NF1("A", "B"), NF1("B", "C")], ("a",)),
    "disjoint": ([NF2("A", "B", BOTTOM), NF1("C", "A")], ("a", "b")),
    "nf4": ([NF4("r", "B", "C"), NF1("C", "D")], ("a", "b")),
    "roles": ([NF6("r", "s"), NF4("s", "A", "B")], ("a", "b")),
    "unsat": ([NF3("A", "r", "B"), NF5("B"), NF1("C", "A")], ("a",)),
}


@pytest.mark.parametrize("name", sorted(BRUTE_FORCE_CASES))
def test_model_count_and_wmc_match_enumeration(name):
    axioms, individuals = BRUTE_FORCE_CASES[name]
    theory, circuit = _build(axioms, individuals)
    assert circuit.num_atoms() <= 14
    models = list(_models(theory))
    assert circuit.model_count() == len(models)

    torch.manual_seed(0)
    p = torch.rand(circuit.num_atoms(), dtype=torch.float64)
    expected = 0.0
    for m in models:
        w = 1.0
        for i, atom in enumerate(theory.atoms):
            w *= float(p[i]) if m[atom] else 1.0 - float(p[i])
        expected += w
    assert math.isclose(WmcLayer(circuit)(p).item(), expected, rel_tol=1e-10, abs_tol=1e-15)
    weights = {a: (float(p[i]), 1.0 - float(p[i])) for i, a in enumerate(theory.atoms)}
    assert math.isclose(circuit.wmc(weights), expected, rel_tol=1e-10, abs_tol=1e-15)


def test_wmc_layer_gradients_are_finite_and_nonzero():
    theory, circuit = _build([NF1("A", "B"), NF2("A", "C", BOTTOM)], ("a", "b"))
    layer = WmcLayer(circuit)
    p = torch.full((circuit.num_atoms(),), 0.5, dtype=torch.float64, requires_grad=True)
    loss = layer.semantic_loss(p)
    loss.backward()
    assert torch.isfinite(p.grad).all() and (p.grad.abs() > 0).any()


def test_batched_wmc():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    n = circuit.num_atoms()
    p = torch.tensor([[0.5] * n, [0.9, 0.1], [0.1, 0.9]], dtype=torch.float64)
    out = WmcLayer(circuit)(p)
    assert out.shape == (3,)
    assert math.isclose(out[0].item(), 0.75) and math.isclose(out[1].item(), 1 - 0.09)


# ---------------------------------------------------------------------------
# MooseCircuit API
# ---------------------------------------------------------------------------


def test_circuit_api_consistency_posterior_and_subsumption():
    moose = compile_axioms([NF1("A", "B"), NF2("B", "C", BOTTOM)], ["a"])
    A, B, C = (moose.atom(c, "a") for c in "ABC")
    p = moose.probabilities({A: 0.9}, dtype=torch.float64)
    assert math.isclose(moose.consistency(p).item(), 0.3)          # computed by hand
    assert moose.is_consistent({A: True}) and not moose.is_consistent({A: True, C: True})
    assert moose.entails(B, True, {A: True}) and moose.entails(C, False, {A: True})
    assert not moose.entails(B, True)
    # P(B | theory, A) = 1, P(C | theory, A) = 0
    p1 = moose.probabilities(dtype=torch.float64)
    assert math.isclose(moose.posterior(p1, {B: True}, {A: True}).item(), 1.0)
    assert math.isclose(moose.posterior(p1, {C: True}, {A: True}).item(), 0.0, abs_tol=1e-12)
    # the query axiom A ⊑ B is implied by the theory
    q = moose.subsumption("A", "B")
    assert math.isclose(moose.formula_probability(p1, q).item(), 1.0)
    assert moose.formula_probability(p1, moose.subsumption("B", "A")).item() < 1.0
    assert moose.stats()["atoms"] == 3


def test_probabilities_keep_gradients_of_network_outputs():
    moose = compile_axioms([NF1("A", "B")], ["a"])
    logit = torch.tensor(0.2, requires_grad=True)
    p = moose.probabilities({moose.atom("A", "a"): torch.sigmoid(logit)})
    loss = moose.semantic_loss(p, {moose.atom("A", "a"): True})
    loss.backward()
    assert logit.grad is not None and torch.isfinite(logit.grad) and logit.grad != 0


# ---------------------------------------------------------------------------
# Reasoning shortcuts, training components, modular partitions
# ---------------------------------------------------------------------------


def _digits():
    axioms = [NF2("Even", "Odd", BOTTOM)]
    for i in range(6):
        axioms.append(NF1(f"Digit{i}", "Even" if i % 2 == 0 else "Odd"))
    return axioms


def test_disjointness_admits_a_shortcut_under_partial_supervision():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    ctx = RsContext(evidence={}, ground_truth={A_a: True, B_a: False},
                    target_atoms=frozenset({A_a, B_a}))
    witnesses = enumerate_witnesses(circuit, ctx)
    assert len(witnesses) == 2
    for w in witnesses:
        assert (w[A_a], w[B_a]) != (True, False)
        assert is_realisable(circuit, evidence={}, candidate=w)


def test_no_shortcut_when_supervision_is_full():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    ctx = RsContext(evidence={A_a: True, B_a: False}, ground_truth={A_a: True, B_a: False},
                    target_atoms=frozenset({A_a, B_a}))
    assert count_witnesses(circuit, ctx) == 0


def test_parity_supervision_leaves_the_other_even_digits_as_shortcuts():
    theory, circuit = _build(_digits(), ("a",))
    digits = [theory.concept_atoms[(f"Digit{i}", "a")] for i in range(6)]
    even = theory.concept_atoms[("Even", "a")]
    ctx = RsContext(evidence={even: True}, ground_truth={d: i == 2 for i, d in enumerate(digits)},
                    target_atoms=frozenset(digits))
    from mowl.nesy.moose.shortcuts import one_hot_groups
    witnesses = enumerate_witnesses(circuit, ctx, candidate_generator=one_hot_groups([digits]))
    found = {i for w in witnesses for i, d in enumerate(digits) if w[d]}
    assert found == {0, 4}                                   # the other even digits


def test_witness_coverage_and_implicant_collapse():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    layer = WmcLayer(circuit)
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    ctx = RsContext(evidence={}, ground_truth={A_a: True, B_a: False},
                    target_atoms=frozenset({A_a, B_a}))
    witnesses = enumerate_witnesses(circuit, ctx)
    p = torch.full((circuit.num_atoms(),), 0.5, dtype=torch.float64)
    p[theory.index_of(A_a)], p[theory.index_of(B_a)] = 0.99, 0.01
    assert witness_coverage(layer, p, ctx, witnesses) > 0.95
    p[theory.index_of(A_a)], p[theory.index_of(B_a)] = 0.01, 0.99
    assert witness_coverage(layer, p, ctx, witnesses) < 0.5
    assert abs(implicant_collapse(torch.tensor([0.5, 0.5]), [0, 1])) < 1e-9
    assert implicant_collapse(torch.tensor([1 - 1e-6, 1e-6]), [0, 1]) > 0.99


def test_semantic_loss_decreases_when_probabilities_match_evidence():
    theory, circuit = _build([NF1("A", "B")], ("a",))
    loss = SemanticLoss(WmcLayer(circuit))
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    ev = [{A_a: True, B_a: True}]
    bad = torch.tensor([[0.1, 0.1]], dtype=torch.float64)
    good = torch.tensor([[0.9, 0.9]], dtype=torch.float64)
    assert loss(good, ev) < loss(bad, ev)


def test_rs_aware_without_witnesses_equals_semantic_loss():
    theory, circuit = _build([NF1("A", "B")], ("a",))
    layer = WmcLayer(circuit)
    p = torch.full((1, 2), 0.5, dtype=torch.float64)
    ev = [{theory.concept_atoms[("A", "a")]: True}]
    assert abs(SemanticLoss(layer)(p, ev).item() - RsAwareLoss(layer)(p, ev).item()) < 1e-12


def test_rs_aware_margin_fires_on_a_satisfiable_witness():
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    layer = WmcLayer(circuit)
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    p = torch.full((1, 2), 0.5, dtype=torch.float64, requires_grad=True)
    sl = SemanticLoss(layer)(p.detach(), [{A_a: True}]).item()
    loss = RsAwareLoss(layer, margin=1.0, rs_weight=1.0)(p, [{A_a: True}], [[{B_a: True}]])
    loss.backward()
    assert abs(loss.item() - sl - 1.0) < 1e-9                # margin * rs_weight
    assert torch.isfinite(p.grad).all() and (p.grad.abs() > 0).any()


def test_rs_aware_training_moves_probability_away_from_the_shortcut():
    # Both witnesses and truth satisfy the theory; the margin makes the truth win.
    theory, circuit = _build([NF2("A", "B", BOTTOM)], ("a",))
    layer = WmcLayer(circuit)
    A_a, B_a = theory.concept_atoms[("A", "a")], theory.concept_atoms[("B", "a")]
    logits = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.1)
    objective = RsAwareLoss(layer, margin=1.0, rs_weight=1.0)
    for _ in range(100):
        opt.zero_grad()
        objective(torch.sigmoid(logits), [{A_a: True}], [[{B_a: True}]]).backward()
        opt.step()
    p = torch.sigmoid(logits)[0]
    assert p[theory.index_of(A_a)] > 0.9 and p[theory.index_of(B_a)] < 0.5


def test_modular_partitions():
    a, b, c = Atom("a"), Atom("b"), Atom("c")
    clauses = [Or((Not(a), b)), Or((Not(b), c)), Not(c)]
    modules = partition_by_groups(clauses, [[0, 1], [2]], names=["M1", "M2"])
    assert modules[0].boundary_atoms == ["c"] and modules[0].interior_atoms == ["a", "b"]
    assert modules[1].boundary_atoms == ["c"] and modules[1].num_atoms() == 1
    assert boundary_summary(modules) == {"c": ["M1", "M2"]}
    by_atoms = partition_by_atom_partition(clauses, [["a", "b"], ["c"]])
    assert sorted(len(m.clauses) for m in by_atoms) == [1, 2]
    with pytest.raises(ValueError):
        partition_by_groups(clauses, [[0, 1]])


# ---------------------------------------------------------------------------
# Against an mOWL reasoner (needs the JVM; tests/__init__.py starts it)
# ---------------------------------------------------------------------------

NS = "http://mowl.borg/moose-test#"


class _Onto:
    """A small random EL++ ontology built with the OWL API, plus the same axioms in the
    form ``compile_ontology`` should read them."""

    def __init__(self, seed, n_classes=5, n_axioms=7, individuals=0, chains=True):
        from mowl.owlapi import OWLAPIAdapter
        rng = random.Random(seed)
        self.adapter = ad = OWLAPIAdapter()
        f = self.factory = ad.data_factory
        self.ontology = ad.create_ontology(f"http://mowl.borg/moose-test/{seed}-{individuals}")
        self.classes = [ad.create_class(NS + c) for c in "ABCDEFG"[:n_classes]]
        self.roles = [ad.create_object_property(NS + r) for r in ("r", "s", "t")]
        self.inds = [ad.create_individual(NS + n) for n in ("a", "b", "c")[:individuals]]
        axioms = []
        for _ in range(n_axioms):
            kind = rng.choice(["sub", "sub", "conj", "exr", "exl", "dis", "rinc", "chain"])
            c1, c2, c3 = rng.sample(self.classes, 3)
            r1, r2 = rng.sample(self.roles, 2)
            if kind == "sub":
                axioms.append(ad.create_subclass_of(c1, c2))
            elif kind == "conj":
                axioms.append(ad.create_subclass_of(ad.create_object_intersection_of(c1, c2), c3))
            elif kind == "exr":
                axioms.append(ad.create_subclass_of(c1, ad.create_object_some_values_from(r1, c2)))
            elif kind == "exl":
                axioms.append(ad.create_subclass_of(ad.create_object_some_values_from(r1, c1), c2))
            elif kind == "dis":
                axioms.append(ad.create_subclass_of(
                    ad.create_object_intersection_of(c1, c2), f.getOWLNothing()))
            elif kind == "rinc":
                axioms.append(f.getOWLSubObjectPropertyOfAxiom(r1, r2))
            elif chains:
                from java.util import ArrayList
                chain = ArrayList()
                chain.add(r1)
                chain.add(r2)
                axioms.append(f.getOWLSubPropertyChainOfAxiom(chain, rng.choice(self.roles)))
        for ind in self.inds:
            axioms.append(f.getOWLClassAssertionAxiom(rng.choice(self.classes), ind))
        for _ in range(len(self.inds)):
            if len(self.inds) > 1:
                s, o = rng.sample(self.inds, 2)
                axioms.append(f.getOWLObjectPropertyAssertionAxiom(rng.choice(self.roles), s, o))
        for entity in self.classes + self.roles + self.inds:
            axioms.append(f.getOWLDeclarationAxiom(entity))
        for ax in axioms:
            ad.owl_manager.addAxiom(self.ontology, ax)


def _oracle(onto):
    from mowl.reasoning import SubsumptionOracle
    return SubsumptionOracle(onto.ontology, "elk")


def test_read_ontology_normal_forms():
    from mowl.nesy.moose.from_owl import read_ontology
    o = _Onto(0, n_axioms=0)
    ad, f = o.adapter, o.factory
    A, B, C, D = o.classes[:4]
    r, s, t = o.roles
    for ax in [ad.create_subclass_of(A, B),
               ad.create_subclass_of(ad.create_object_intersection_of(A, B), C),
               ad.create_subclass_of(A, ad.create_object_some_values_from(r, B)),
               ad.create_subclass_of(ad.create_object_some_values_from(r, A), B),
               ad.create_subclass_of(ad.create_object_intersection_of(A, B), f.getOWLNothing()),
               ad.create_subclass_of(C, f.getOWLNothing()),
               f.getOWLSubObjectPropertyOfAxiom(r, s), f.getOWLTransitiveObjectPropertyAxiom(t),
               ad.create_class_assertion(A, ad.create_individual(NS + "i"))]:
        ad.owl_manager.addAxiom(o.ontology, ax)
    data = read_ontology(o.ontology)
    n = lambda x: NS + x  # noqa: E731
    assert NF1(n("A"), n("B")) in data.axioms
    assert NF2(n("A"), n("B"), n("C")) in data.axioms
    assert NF3(n("A"), n("r"), n("B")) in data.axioms
    assert NF4(n("r"), n("A"), n("B")) in data.axioms
    assert NF2(n("A"), n("B"), BOTTOM) in data.axioms
    assert NF5(n("C")) in data.axioms
    assert NF6(n("r"), n("s")) in data.axioms
    assert NF7(n("t"), n("t"), n("t")) in data.axioms
    assert data.class_assertions == [(n("A"), n("i"))] and data.individuals == [n("i")]


@pytest.mark.parametrize("seed", range(25))
def test_tbox_satisfiability_and_subsumption_agree_with_elk(seed):
    from mowl.nesy.moose import compile_ontology
    onto = _Onto(seed, n_axioms=8)
    x = NS + "x"
    moose = compile_ontology(onto.ontology, individuals=[x])
    oracle = _oracle(onto)
    names = [str(c.getIRI()) for c in onto.classes]
    for c, name in zip(onto.classes, names):
        sat = oracle.is_satisfiable(c)
        assert moose.is_consistent({moose.atom(name, x): True}) == sat, (seed, name)
    for (c, cn), (d, dn) in itertools.permutations(list(zip(onto.classes, names)), 2):
        expected = oracle.entails_subsumption(c, d)
        got = moose.entails(moose.atom(dn, x), True, {moose.atom(cn, x): True})
        assert got == expected, (seed, cn, dn)
    oracle.dispose()


@pytest.mark.parametrize("seed", range(20))
def test_abox_consistency_and_instances_agree_with_elk(seed):
    from mowl.nesy.moose import compile_ontology
    # No role chains: with chains the grounded theory is incomplete (see ground_horn).
    onto = _Onto(seed, n_axioms=6, individuals=3, chains=False)
    moose = compile_ontology(onto.ontology)
    oracle = _oracle(onto)
    consistent = oracle.is_consistent()
    assert moose.is_consistent() == consistent, seed
    if consistent:
        for ind in onto.inds:
            iri = str(ind.getIRI())
            for c in onto.classes:
                name = str(c.getIRI())
                assert moose.entails(moose.atom(name, iri)) == oracle.entails_instance(ind, c), \
                    (seed, iri, name)
    oracle.dispose()


@pytest.mark.parametrize("seed", range(10))
def test_wmc_with_hard_probabilities_agrees_with_the_materialisation(seed):
    """With 0/1 probabilities, the WMC is 1 exactly for models: the set of atoms ELK
    entails is a model, dropping an entailed non-asserted atom is not."""
    from mowl.nesy.moose import compile_ontology
    onto = _Onto(seed, n_axioms=6, individuals=3, chains=False)
    oracle = _oracle(onto)
    if not oracle.is_consistent():
        pytest.skip("inconsistent ontology")
    moose = compile_ontology(onto.ontology)
    entailed = {moose.atom(str(c.getIRI()), str(i.getIRI()))
                for c in onto.classes for i in onto.inds if oracle.entails_instance(i, c)}
    probs = torch.zeros(len(moose.atoms), dtype=torch.float64)
    for atom in entailed | set(moose.abox):
        probs[moose.index(atom)] = 1.0
    # role atoms of the ABox are true as well; roles entailed through role inclusions are
    # derived by the clauses, so add the atoms the theory forces
    for atom in moose.atoms:
        if probs[moose.index(atom)] == 0 and moose.entails(atom):
            probs[moose.index(atom)] = 1.0
    assert moose.consistency(probs).item() == pytest.approx(1.0)
    derived = [a for a in entailed if a not in moose.abox]
    if derived:
        broken = probs.clone()
        # a derived atom that the theory forces from the ABox: dropping it breaks a clause
        # unless it is forced by another one, so test the weaker statement that the WMC of
        # the all-false assignment of the entailed atoms is 0 whenever one is forced
        for a in derived:
            broken[moose.index(a)] = 0.0
        assert moose.consistency(broken).item() == pytest.approx(0.0, abs=1e-12)
    oracle.dispose()


@pytest.mark.xfail(strict=True, reason="role chain through an anonymous successor: the "
                   "grounded theory is incomplete (documented limitation)")
def test_chain_through_an_anonymous_successor_is_not_derived():
    # r(a,b), B(b), B ⊑ ∃s.C, r ∘ s ⊑ t, ∃t.C ⊑ D entail D(a); ELK derives it.
    moose = compile_axioms([NF3("B", "s", "C"), NF7("r", "s", "t"), NF4("t", "C", "D")],
                           ["a", "b"])
    evidence = {moose.role_atom("r", "a", "b"): True, moose.atom("B", "b"): True}
    assert moose.entails(moose.atom("D", "a"), True, evidence, abox=False)


def test_wmc_gradient_is_finite_on_an_ontology():
    from mowl.nesy.moose import compile_ontology
    onto = _Onto(3, n_axioms=6, individuals=2, chains=False)
    moose = compile_ontology(onto.ontology)
    p = moose.probabilities(dtype=torch.float64, abox=False).requires_grad_(True)
    loss = moose.semantic_loss(p)
    loss.backward()
    assert torch.isfinite(p.grad).all()
