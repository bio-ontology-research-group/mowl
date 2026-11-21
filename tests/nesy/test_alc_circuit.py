"""Tests of the ALC-to-circuit method (mowl.nesy.alc_circuit) and the shared circuit back end.

The grounding is checked against an independent evaluator of ALC semantics over finite
interpretations and against the HermiT reasoner; the weighted model count against brute-force
enumeration; the tableau against HermiT. The unit tests of the source repository
(``test_pipeline.py``: tiny ontology, existential, SDD compilation and WMC, gradient flow,
synthetic training; ``tests/test_wmc_torch.py``: gradient against finite differences) are
ported to the ALC pipeline.
"""
import itertools
import random

import pytest
import torch
from java.util import HashSet

pytest.importorskip("pysdd")

from mowl.nesy.alc_circuit import (ALCCircuit, ALCTableau, GCI, And, Atom, Bot, Exists,
                                   ForAll, Neg, Or, Top, alc_from_ontology, concept_from_owl,
                                   ground_alc, nnf, semantic_loss_step)
from mowl.nesy.circuits import (Atom as FAtom, GroundTheory, Not, Or as FOr,
                                And as FAnd, WmcLayer, compile_theory, implies)
from mowl.nesy.alc_circuit.concepts import conjoin
from mowl.owlapi import OWLAPIAdapter
from mowl.reasoning import SubsumptionOracle, create_reasoner

NS = "http://mowl/nesy#"


def n(x):
    return NS + x


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def owl_ontology(build):
    """An OWL API ontology; ``build(ad, cls, role, ind)`` returns the axioms."""
    ad = OWLAPIAdapter()
    ont = ad.create_ontology(f"http://mowl/nesy/o{random.randrange(10**9)}")
    axs = HashSet()
    for ax in build(ad, lambda x: ad.create_class(n(x)),
                    lambda x: ad.create_object_property(n(x)),
                    lambda x: ad.create_individual(n(x))):
        axs.add(ax)
    ad.owl_manager.addAxioms(ont, axs)
    return ad, ont


def small_tbox(ad, C, R, ind):
    """A ⊑ B ⊔ C, B ⊓ C ⊑ ⊥, A ⊑ ∃r.¬A, ¬A ⊑ ∀r.A."""
    A, B, Cc, r = C("A"), C("B"), C("C"), R("r")
    return [ad.create_subclass_of(A, ad.create_object_union_of(B, Cc)),
            ad.create_disjoint_classes(B, Cc),
            ad.create_subclass_of(A, ad.create_object_some_values_from(
                r, ad.create_complement_of(A))),
            ad.create_subclass_of(ad.create_complement_of(A),
                                  ad.create_object_all_values_from(r, A))]


def eval_concept(c, interp, x):
    """ALC semantics over a finite interpretation, independent of the grounding code.
    ``interp = (domain, {concept: set}, {role: set of pairs})``."""
    dom, ext, rol = interp
    if isinstance(c, Top):
        return True
    if isinstance(c, Bot):
        return False
    if isinstance(c, Atom):
        return x in ext.get(c.name, set())
    if isinstance(c, Neg):
        return not eval_concept(c.concept, interp, x)
    if isinstance(c, And):
        return eval_concept(c.left, interp, x) and eval_concept(c.right, interp, x)
    if isinstance(c, Or):
        return eval_concept(c.left, interp, x) or eval_concept(c.right, interp, x)
    if isinstance(c, Exists):
        return any((x, y) in rol.get(c.role, set()) and eval_concept(c.filler, interp, y)
                   for y in dom)
    if isinstance(c, ForAll):
        return all((x, y) not in rol.get(c.role, set()) or eval_concept(c.filler, interp, y)
                   for y in dom)
    raise TypeError(c)


def holds(f, assignment):
    """Truth of a formula of mowl.nesy.circuits under ``{atom name: bool}``."""
    if isinstance(f, FAtom):
        return assignment[f.name]
    if isinstance(f, Not):
        return not holds(f.arg, assignment)
    if isinstance(f, FAnd):
        return all(holds(a, assignment) for a in f.args)
    return any(holds(a, assignment) for a in f.args)


def interpretation(ground, assignment):
    dom = ground.domain
    ext, rol = {}, {}
    for (c, a), name in ground.concept_atoms.items():
        if assignment[name]:
            ext.setdefault(c, set()).add(a)
    for (r, a, b), name in ground.role_atoms.items():
        if assignment[name]:
            rol.setdefault(r, set()).add((a, b))
    return dom, ext, rol


def all_assignments(atoms):
    for bits in itertools.product([False, True], repeat=len(atoms)):
        yield dict(zip(atoms, bits))


# ---------------------------------------------------------------------------
# shared back end
# ---------------------------------------------------------------------------

class TestSharedBackend:
    """mowl.nesy.circuits: formulas -> SDD -> WMC, against brute force."""

    def theory(self):
        a, b, c = FAtom("a"), FAtom("b"), FAtom("c")
        return GroundTheory(["a", "b", "c"], [implies(a, FOr((b, c))), FOr((Not(a), Not(b)))])

    def test_model_count_and_wmc_match_brute_force(self):
        th = self.theory()
        circ = compile_theory(th)
        models = [m for m in all_assignments(th.atoms)
                  if all(holds(f, m) for f in th.clauses)]
        assert circ.model_count() == len(models) == 5
        p = {"a": 0.3, "b": 0.5, "c": 0.2}
        brute = sum(
            torch.prod(torch.tensor([p[k] if m[k] else 1 - p[k] for k in th.atoms],
                                    dtype=torch.float64)).item()
            for m in models)
        layer = WmcLayer(circ)
        got = layer(torch.tensor([p[k] for k in th.atoms], dtype=torch.float64))
        assert got.item() == pytest.approx(brute, abs=1e-12)
        assert circ.wmc({k: (p[k], 1 - p[k]) for k in th.atoms}) == pytest.approx(brute)

    def test_gradient_matches_finite_difference(self):
        circ = compile_theory(self.theory())
        layer = WmcLayer(circ)
        p = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64, requires_grad=True)
        layer(p).backward()
        eps = 1e-6
        for i in range(3):
            hi, lo = p.detach().clone(), p.detach().clone()
            hi[i] += eps
            lo[i] -= eps
            fd = (layer(hi) - layer(lo)).item() / (2 * eps)
            assert p.grad[i].item() == pytest.approx(fd, abs=1e-6)

    def test_evidence_and_batch(self):
        circ = compile_theory(self.theory())
        layer = WmcLayer(circ)
        p = torch.tensor([[0.3, 0.5, 0.2], [0.1, 0.9, 0.4]], dtype=torch.float64)
        assert layer(p).shape == (2,)
        # evidence a=True forces b=False, c=True: weight is p_c
        got = layer.wmc_with_evidence(p, {"a": True})
        assert got[0].item() == pytest.approx(0.5 * 0 + (1 - 0.5) * 0.2, abs=1e-12)

    def test_missing_pysdd_message(self, monkeypatch):
        import builtins
        real = builtins.__import__

        def fake(name, *a, **k):
            if name.startswith("pysdd"):
                raise ImportError("no pysdd")
            return real(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", fake)
        with pytest.raises(ImportError, match="optional dependency"):
            compile_theory(self.theory())


# ---------------------------------------------------------------------------
# concepts and OWL reader
# ---------------------------------------------------------------------------

class TestConceptsAndReader:
    def test_nnf(self):
        A, B = Atom("A"), Atom("B")
        assert nnf(Neg(And(A, Exists("r", B)))) == Or(Neg(A), ForAll("r", Neg(B)))
        assert nnf(Neg(Neg(A))) == A
        assert nnf(Neg(Top())) == Bot()
        assert nnf(Neg(ForAll("r", Or(A, B)))) == Exists("r", And(Neg(A), Neg(B)))

    def test_reader(self):
        def build(ad, C, R, ind):
            A, B, Cc, D, r = C("A"), C("B"), C("C"), C("D"), R("r")
            a, b = ind("a"), ind("b")
            return (small_tbox(ad, C, R, ind) + [
                ad.create_equivalent_classes(D, ad.create_object_intersection_of(A, B, Cc)),
                ad.create_class_assertion(ad.create_complement_of(B), a),
                ad.create_object_property_assertion(r, a, b),
                # outside ALC: inverse role
                ad.create_subclass_of(A, ad.create_object_some_values_from(
                    ad.data_factory.getOWLObjectInverseOf(r), B))])
        _, ont = owl_ontology(build)
        alc = alc_from_ontology(ont)
        # small_tbox: 4 axioms (DisjointClasses gives one GCI); D ≡ A ⊓ B ⊓ C gives two
        assert len(alc.tbox) == 6
        assert set(alc.individuals) == {n("a"), n("b")}
        assert alc.role_assertions == [(n("r"), n("a"), n("b"))]
        assert alc.concept_assertions == [(Neg(Atom(n("B"))), n("a"))]
        assert len(alc.skipped) == 1
        with pytest.raises(Exception):
            alc_from_ontology(ont, strict=True)

    def test_class_expression_translation(self):
        ad, _ = owl_ontology(lambda ad, C, R, ind: [])
        e = ad.create_object_intersection_of(
            C := ad.create_class(n("A")), ad.create_object_all_values_from(
                ad.create_object_property(n("r")), ad.create_complement_of(C)),
            ad.create_class(n("B")))
        got = concept_from_owl(e)
        a = Atom(n("A"))

        def conjuncts(c):
            return conjuncts(c.left) | conjuncts(c.right) if isinstance(c, And) else {c}
        assert conjuncts(got) == {a, ForAll(n("r"), Neg(a)), Atom(n("B"))}


# ---------------------------------------------------------------------------
# grounding
# ---------------------------------------------------------------------------

def tbox_of(build):
    _, ont = owl_ontology(build)
    return alc_from_ontology(ont).tbox


class TestGrounding:
    def test_grounding_equals_semantics_exhaustively(self):
        """For every assignment of every atom over the domain {a, w}: the grounded formulas
        hold iff the interpretation satisfies every GCI (independent evaluator)."""
        tbox = tbox_of(small_tbox)
        g = ground_alc(tbox, [n("a")], n_witnesses=1)
        assert len(g.atoms) == 2 * 3 + 4
        n_sat = 0
        for m in all_assignments(g.atoms):
            interp = interpretation(g, m)
            sem = all(eval_concept(gci.lhs, interp, x) <= eval_concept(gci.rhs, interp, x)
                      for gci in tbox for x in g.domain)
            assert sem == all(holds(f, m) for f in g.clauses)
            n_sat += sem
        assert n_sat > 0

    def test_compiled_model_count_is_the_brute_force_count(self):
        tbox = tbox_of(small_tbox)
        circ = ALCCircuit.from_axioms(tbox, [n("a")], n_witnesses=1)
        assert circ.model_count() == sum(
            all(holds(f, m) for f in circ.ground.clauses)
            for m in all_assignments(circ.atoms))

    def test_ecology_example(self):
        """The ALC ecology ontology of the source (all four constructors): the ground truth
        food web satisfies the TBox, flipping one concept does not."""
        # five of the eight entities of the source (the circuit grows steeply with the domain)
        spec = {"wolf": {"Animal", "Carnivore", "Predator", "Apex"},
                "rabbit": {"Animal", "Herbivore", "Prey"},
                "deer": {"Animal", "Herbivore", "Prey"},
                "grass": {"Plant"}, "oak": {"Plant"}}
        eats = [("wolf", "rabbit"), ("wolf", "deer"), ("rabbit", "grass"), ("deer", "grass"),
                ("deer", "oak")]

        def build(ad, C, R, ind):
            An, Pl, He, Ca, Pr, Py, Ap = (C(x) for x in
                                          "Animal Plant Herbivore Carnivore Predator Prey "
                                          "Apex".split())
            r = R("eats")
            sub, some, only = (ad.create_subclass_of, ad.create_object_some_values_from,
                               ad.create_object_all_values_from)
            return [sub(He, An), sub(Ca, An), sub(Pr, Ca), sub(Py, He),
                    ad.create_disjoint_classes(An, Pl), ad.create_disjoint_classes(He, Ca),
                    sub(An, ad.create_object_union_of(He, Ca)),
                    sub(Ap, ad.create_object_intersection_of(Pr, ad.create_complement_of(Py))),
                    sub(Pr, some(r, An)), sub(He, some(r, Pl)), sub(He, only(r, Pl)),
                    sub(Ca, only(r, An))] + [ad.create_class_assertion(C("Animal"), ind(x))
                                             for x in spec]
        _, ont = owl_ontology(build)
        circ = ALCCircuit.from_ontology(ont)
        assert len(circ.ground.domain) == 5
        truth = {name: 0.0 for name in circ.atoms}
        for ent, cs in spec.items():
            for c in cs:
                truth[f"{n(c)}({n(ent)})"] = 1.0
        for a, b in eats:
            truth[f"{n('eats')}({n(a)},{n(b)})"] = 1.0
        p = circ.probabilities(truth)
        assert circ(p).item() == pytest.approx(1.0)
        bad = dict(truth)
        bad[f"{n('Carnivore')}({n('rabbit')})"] = 1.0  # Herbivore ⊓ Carnivore ⊑ ⊥
        assert circ(circ.probabilities(bad)).item() < 1e-6
        bad = dict(truth)
        bad[f"{n('eats')}({n('rabbit')},{n('wolf')})"] = 1.0  # a herbivore eating an animal
        assert circ(circ.probabilities(bad)).item() < 1e-6
        # Animal ⊑ Herbivore ⊔ Carnivore: an animal that is neither is inconsistent
        bad = dict(truth)
        for c in ("Herbivore", "Prey"):
            bad[f"{n(c)}({n('rabbit')})"] = 0.0
        assert circ(circ.probabilities(bad)).item() < 1e-6


class TestGroundingAgainstReasoner:
    """With 0/1 probabilities for all atoms of the named individuals the model count agrees
    with the consistency check of HermiT on the ontology plus the (negated) assertions."""

    def _hermit_consistent(self, build_tbox, atoms_true, names, roles, inds):
        def build(ad, C, R, ind):
            axs = list(build_tbox(ad, C, R, ind))
            for c, a in names:
                cls = C(c)
                axs.append(ad.create_class_assertion(
                    cls if (c, a) in atoms_true else ad.create_complement_of(cls), ind(a)))
            for r, a, b in roles:
                if (r, a, b) in atoms_true:
                    axs.append(ad.create_object_property_assertion(R(r), ind(a), ind(b)))
                else:
                    axs.append(ad.data_factory.getOWLNegativeObjectPropertyAssertionAxiom(
                        R(r), ind(a), ind(b)))
            return axs
        ad, ont = owl_ontology(build)
        reasoner, _ = create_reasoner(ont, "hermit", warn=False)
        try:
            return bool(reasoner.isConsistent())
        finally:
            reasoner.dispose()

    def _compare(self, tbox_builder, individuals, assignments, n_witnesses):
        tbox = tbox_of(tbox_builder)
        circ = ALCCircuit.from_axioms(tbox, [n(i) for i in individuals],
                                      n_witnesses=n_witnesses)
        g = circ.ground
        named_c = [(c, a) for (c, a) in g.concept_atoms if a in map(n, individuals)]
        named_r = [(r, a, b) for (r, a, b) in g.role_atoms
                   if a in map(n, individuals) and b in map(n, individuals)]

        def strip(s):
            return s.replace(NS, "")
        for assign in assignments(named_c, named_r):
            weights = {g.concept_atoms[k]: (1.0, 0.0) if k in assign else (0.0, 1.0)
                       for k in named_c}
            weights.update({g.role_atoms[k]: (1.0, 0.0) if k in assign else (0.0, 1.0)
                            for k in named_r})
            mc = circ.circuit.wmc(weights)  # number of witness extensions that are models
            true = {k for k in assign}
            expected = self._hermit_consistent(
                tbox_builder, {(strip(k[0]), strip(k[1])) if len(k) == 2 else
                               (strip(k[0]), strip(k[1]), strip(k[2])) for k in true},
                [(strip(c), strip(a)) for c, a in named_c],
                [(strip(r), strip(a), strip(b)) for r, a, b in named_r],
                [strip(i) for i in individuals])
            assert (mc > 0) == expected, assign

    def test_one_individual_exhaustive(self):
        def every(c, r):
            for bits in itertools.product([False, True], repeat=len(c) + len(r)):
                yield {k for k, b in zip(c + r, bits) if b}
        self._compare(small_tbox, ["a"], every, n_witnesses=1)

    def test_two_individuals_sampled_without_existentials(self):
        def tbox(ad, C, R, ind):
            A, B, Cc, r = C("A"), C("B"), C("C"), R("r")
            return [ad.create_subclass_of(A, ad.create_object_union_of(B, Cc)),
                    ad.create_disjoint_classes(B, Cc),
                    ad.create_subclass_of(B, ad.create_object_all_values_from(r, A))]
        rng = random.Random(0)

        def sampled(c, r):
            for _ in range(24):
                yield {k for k in c + r if rng.random() < 0.5}
        self._compare(tbox, ["a", "b"], sampled, n_witnesses=0)


# ---------------------------------------------------------------------------
# circuit API and learning
# ---------------------------------------------------------------------------

def two_class_circuit():
    """Animal ⊑ Herbivore ⊔ Carnivore, Herbivore ⊓ Carnivore ⊑ ⊥, one individual."""
    A, H, C = Atom("A"), Atom("H"), Atom("C")
    return ALCCircuit.from_axioms([GCI(A, Or(H, C)), GCI(And(H, C), Bot())], ["x"])


class TestCircuitApi:
    def test_wmc_equals_brute_force_for_random_probabilities(self):
        circ = two_class_circuit()
        torch.manual_seed(0)
        p = torch.rand(5, circ.n_atoms, dtype=torch.float64)
        brute = []
        for row in p:
            tot = 0.0
            for m in all_assignments(circ.atoms):
                if all(holds(f, m) for f in circ.ground.clauses):
                    w = 1.0
                    for i, a in enumerate(circ.atoms):
                        w *= row[i].item() if m[a] else 1 - row[i].item()
                    tot += w
            brute.append(tot)
        assert circ(p).tolist() == pytest.approx(brute, abs=1e-12)

    def test_gradients_finite_nonzero_and_match_finite_difference(self):
        circ = two_class_circuit()
        p = torch.tensor([[0.2, 0.7, 0.4], [0.9, 0.1, 0.5]], dtype=torch.float64,
                         requires_grad=True)
        loss = circ.semantic_loss(p).sum()
        loss.backward()
        assert torch.isfinite(p.grad).all() and (p.grad != 0).any()
        eps = 1e-6
        base = p.detach()
        for j in range(3):
            hi, lo = base.clone(), base.clone()
            hi[0, j] += eps
            lo[0, j] -= eps
            fd = (circ.semantic_loss(hi)[0] - circ.semantic_loss(lo)[0]).item() / (2 * eps)
            assert p.grad[0, j].item() == pytest.approx(fd, abs=1e-5)

    def test_zero_one_probabilities_give_consistency(self):
        circ = two_class_circuit()
        a, h, c = (circ.atom(x, "x") for x in "AHC")
        for bits in itertools.product([0.0, 1.0], repeat=3):
            p = torch.tensor(bits, dtype=torch.float64)
            ok = not (bits[a] and not (bits[h] or bits[c])) and not (bits[h] and bits[c])
            assert circ(p).item() == pytest.approx(1.0 if ok else 0.0, abs=1e-9)

    def test_query_probability(self):
        circ = two_class_circuit()
        p = circ.probabilities({"A(x)": 1.0, "H(x)": 0.3, "C(x)": 0.3}, dtype=torch.float64)
        # given the TBox and A: exactly one of H, C; P(H | ...) = .3*.7 / (.3*.7 + .7*.3)
        q = circ.query_probability(p, Atom("H"), "x")
        assert q.item() == pytest.approx(0.5)
        sub = circ.query_probability(p, Or(Neg(Atom("A")), Atom("H")), "x")
        assert sub.item() == pytest.approx(0.5)

    def test_evidence(self):
        circ = two_class_circuit()
        p = circ.probabilities({}, default=0.5, dtype=torch.float64)
        assert circ.wmc_with_evidence(p, {"H(x)": True}).item() == pytest.approx(
            0.5)  # H true: C false (0.5), A free
        assert circ.model_count() == 5

    def test_semantic_loss_training_raises_consistency(self):
        """Port of test_synthetic_training: semantic loss on a small network."""
        circ = two_class_circuit()
        torch.manual_seed(0)
        x = torch.randn(64, 4)
        model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(),
                                    torch.nn.Linear(16, 3), torch.nn.Sigmoid())
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        targets = torch.zeros(64, 3)
        a, h = circ.atom("A", "x"), circ.atom("H", "x")
        targets[:, a] = 1.0
        before = circ(model(x)).mean().item()
        for _ in range(150):
            semantic_loss_step(model, opt, x, targets, circ, weight=1.0,
                               supervised=torch.tensor([a]))
        after = circ(model(x)).mean().item()
        assert after > max(before, 0.8)
        pred = (model(x) > 0.5).float()
        assert pred[:, a].mean() > 0.9
        # A is supervised: the constraint pushes exactly one of H, C on
        assert ((pred[:, h] + pred[:, circ.atom("C", "x")]) == 1).float().mean() > 0.8

    def test_from_ontology_abox_as_constraints(self):
        def build(ad, C, R, ind):
            return small_tbox(ad, C, R, ind)[:2] + [
                ad.create_class_assertion(C("A"), ind("a")),
                ad.create_class_assertion(ad.create_complement_of(C("B")), ind("a"))]
        _, ont = owl_ontology(build)
        circ = ALCCircuit.from_ontology(ont, abox_as_constraints=True)
        free = ALCCircuit.from_ontology(ont)
        p = circ.probabilities({}, dtype=torch.float64)
        assert circ.model_count() < free.model_count()
        # A(a) and ¬B(a) force C(a)
        assert circ.query_probability(p, Atom(n("C")), n("a")).item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# tableau
# ---------------------------------------------------------------------------

class TestTableau:
    def test_tiny_ontology_subsumptions(self):
        """Port of test_tiny_ontology and test_existential, answered by the tableau and
        compared with HermiT."""
        def build(ad, C, R, ind):
            cat, dog, animal, pet, wild, person, dom = (C(x) for x in
                                                        "Cat Dog Animal Pet Wild Person "
                                                        "Domestic".split())
            owner = R("hasOwner")
            sub = ad.create_subclass_of
            return [sub(cat, animal), sub(dog, animal), sub(cat, pet), sub(dog, pet),
                    ad.create_disjoint_classes(pet, wild),
                    sub(cat, ad.create_object_some_values_from(owner, person)),
                    sub(ad.create_object_some_values_from(owner, person), dom)]
        ad, ont = owl_ontology(build)
        tab = ALCTableau(alc_from_ontology(ont).tbox)
        oracle = SubsumptionOracle(ont, "hermit")
        names = {x: ad.create_class(n(x)) for x in
                 "Cat Dog Animal Pet Wild Person Domestic".split()}
        try:
            for s, t in itertools.product(names, repeat=2):
                assert tab.entails_subsumption(Atom(n(s)), Atom(n(t))) == \
                    oracle.entails_subsumption(names[s], names[t]), (s, t)
            assert tab.entails_subsumption(Atom(n("Cat")), Atom(n("Domestic")))
            assert not tab.entails_subsumption(Atom(n("Animal")), Atom(n("Cat")))
            assert not tab.is_satisfiable(And(Atom(n("Cat")), Atom(n("Wild"))))
        finally:
            oracle.dispose()

    def test_satisfiability_matches_hermit_on_complex_concepts(self):
        ad, ont = owl_ontology(small_tbox)
        tab = ALCTableau(alc_from_ontology(ont).tbox)
        oracle = SubsumptionOracle(ont, "hermit")
        A, B, C = (ad.create_class(n(x)) for x in "ABC")
        r = ad.create_object_property(n("r"))
        exprs = [A, ad.create_complement_of(A), ad.create_object_intersection_of(A, B),
                 ad.create_object_intersection_of(B, C),
                 ad.create_object_intersection_of(A, ad.create_complement_of(B)),
                 ad.create_object_intersection_of(
                     A, ad.create_complement_of(B), ad.create_complement_of(C)),
                 ad.create_object_all_values_from(r, ad.create_complement_of(A)),
                 ad.create_object_intersection_of(
                     ad.create_complement_of(A),
                     ad.create_object_some_values_from(r, ad.create_complement_of(A)))]
        try:
            for e in exprs:
                assert tab.is_satisfiable(concept_from_owl(e)) == oracle.is_satisfiable(e), e
        finally:
            oracle.dispose()

    def test_choice_variables_and_formula(self):
        """⊔-rule exploration: B ⊑ ∃r.⊥ closes the B branch, so ψ selects C."""
        B, C = Atom("B"), Atom("C")
        tab = ALCTableau([GCI(B, Exists("r", Bot()))])
        res = tab.build(Or(B, C))
        # d0: B ⊔ C; d1: the internalised axiom ¬B ⊔ ∃r.⊥ at the root
        assert res.is_satisfiable and len(res.choice_points) == 2
        assert res.n_branches == 3 and res.n_open_branches == 1
        d0, d1 = res.variables
        circ = res.circuit()
        assert circ.model_count() == 1
        # d0 = 1 selects C; d1 = 0 selects ¬B: the only open completion tree
        assert list(circ.models()) == [{d0: True, d1: False}]

    def test_formula_satisfiable_iff_concept_satisfiable(self):
        A, B, C = Atom("A"), Atom("B"), Atom("C")
        tbox = [GCI(A, Or(B, C)), GCI(And(B, C), Bot()), GCI(B, Exists("r", Bot())),
                GCI(C, Exists("r", And(A, Neg(A))))]
        tab = ALCTableau(tbox)
        res = tab.build(A)
        assert not res.is_satisfiable  # both ways of being an A end in a clash
        assert tab.is_satisfiable(Atom("D"))
        assert not tab.is_satisfiable(And(A, B))

    def test_limits_raise(self):
        from mowl.nesy.alc_circuit import TableauLimitError
        atoms = [Atom(f"P{i}") for i in range(6)]
        tbox = [GCI(Top(), Or(a, Neg(a))) for a in atoms]
        tab = ALCTableau(tbox, max_branches=3)
        with pytest.raises(TableauLimitError):
            tab.build(conjoin(Or(a, Atom("Z")) for a in atoms))
