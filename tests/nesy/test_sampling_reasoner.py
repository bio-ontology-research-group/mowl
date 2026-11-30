"""The reasoner oracle of mowl.nesy.sampling (ELK, HermiT) against the oracles on Moose's
ground theory, on random small EL ontologies.

The claim that is tested: for :math:`\\mathcal{ELH}_\\bot` ontologies without role chains,
"the ontology with the sampled assertions is consistent" (reasoner, first-order
semantics) and "the sampled literals extend to a model of the ground theory" (SAT oracle)
are the same answer on every world, in each of the three sampling schemes: open world
(only true atoms asserted), class atoms asserted with both truth values, and all atoms
asserted with both truth values (which needs a DL reasoner for the false role atoms).

Needs the JVM (started by ``tests/__init__.py``). The ontologies are tiny, a reasoner
call takes milliseconds; nothing here is marked slow.
"""

import random

import numpy as np
import pytest

pytest.importorskip("pysdd")
pytest.importorskip("pysat")
torch = pytest.importorskip("torch")

from mowl.nesy.sampling import (ExactEnumeration, ReasonerOracle, SamplingWmc,  # noqa: E402
                                SatOracle, ScoreFunction, SequentialModelSampler, WeightME,
                                ground_moose, moose_assertions)

NS = "http://mowl.borg/sampling-test#"


class Onto:
    """A random EL ontology (no role chains) over the classes A..E, the roles r, s and
    the individuals a, b, built with the OWL API."""

    def __init__(self, seed, n_axioms=6, n_classes=5, n_individuals=2, abox=False):
        from mowl.owlapi import OWLAPIAdapter
        rng = random.Random(seed)
        self.adapter = ad = OWLAPIAdapter()
        f = self.factory = ad.data_factory
        self.ontology = ad.create_ontology(f"http://mowl.borg/sampling-test/{seed}-{abox}")
        self.classes = [ad.create_class(NS + c) for c in "ABCDE"[:n_classes]]
        self.roles = [ad.create_object_property(NS + r) for r in ("r", "s")]
        self.inds = [ad.create_individual(NS + n) for n in "ab"[:n_individuals]]
        axioms = []
        for _ in range(n_axioms):
            kind = rng.choice(["sub", "sub", "conj", "exr", "exl", "exl", "dis", "dis",
                               "rinc"])
            c1, c2, c3 = rng.sample(self.classes, 3)
            r1, r2 = rng.sample(self.roles, 2)
            if kind == "sub":
                axioms.append(ad.create_subclass_of(c1, c2))
            elif kind == "conj":
                axioms.append(ad.create_subclass_of(ad.create_object_intersection_of(c1, c2),
                                                    c3))
            elif kind == "exr":
                axioms.append(ad.create_subclass_of(
                    c1, ad.create_object_some_values_from(r1, c2)))
            elif kind == "exl":
                axioms.append(ad.create_subclass_of(
                    ad.create_object_some_values_from(r1, c1), c2))
            elif kind == "dis":
                axioms.append(ad.create_subclass_of(
                    ad.create_object_intersection_of(c1, c2), f.getOWLNothing()))
            else:
                axioms.append(f.getOWLSubObjectPropertyOfAxiom(r1, r2))
        if abox:
            axioms.append(f.getOWLClassAssertionAxiom(self.classes[0], self.inds[0]))
        for entity in self.classes + self.roles + self.inds:
            axioms.append(f.getOWLDeclarationAxiom(entity))
        for ax in axioms:
            ad.owl_manager.addAxiom(self.ontology, ax)

    def setup(self, reasoner, **options):
        ground = ground_moose(self.ontology)
        assertions = moose_assertions(ground, self.ontology)
        oracle = ReasonerOracle(self.ontology, assertions, reasoner=reasoner, **options)
        sat = SatOracle(ground.theory)
        self.abox = dict(ground.abox)
        return ground, oracle, sat

    def expected(self, sat, oracle, worlds):
        """The SAT oracle's answer for worlds over the reasoner's atoms. Moose keeps the
        ABox out of the ground theory (it is evidence), the reasoner sees it in the
        ontology: the ABox atoms are therefore added as literals on the SAT side."""
        full = _embed(sat, oracle, worlds)
        contradicted = np.zeros(len(worlds), dtype=bool)
        for atom, value in self.abox.items():
            column = full[:, sat.index[atom]]
            contradicted |= (column >= 0) & (column != int(value))
            full[:, sat.index[atom]] = int(value)
        return sat.consistent(full) & ~contradicted

    def n_axioms(self):
        return int(self.ontology.getAxiomCount())


def _embed(sat, oracle, worlds):
    """Worlds over the reasoner's atoms as worlds of the SAT oracle (the atoms of the
    normaliser that the reasoner does not know stay open)."""
    full = np.full((len(worlds), len(sat.atoms)), -1, dtype=np.int8)
    full[:, [sat.index[a] for a in oracle.atoms]] = worlds
    return full


def _worlds(n, m, seed, p_true, p_false):
    """Random partial worlds: true with ``p_true``, false with ``p_false``, else open."""
    rng = np.random.default_rng(seed)
    u = rng.random((m, n))
    worlds = np.full((m, n), -1, dtype=np.int8)
    worlds[u < p_true] = 1
    worlds[(u >= p_true) & (u < p_true + p_false)] = 0
    return worlds


def test_assertions_cover_the_signature_atoms_in_theory_order():
    onto = Onto(0)
    ground, oracle, sat = onto.setup("elk")
    assert oracle.backend.name == "elk" and oracle.class_negation == "disjoint"
    assert set(oracle.atoms) <= set(ground.theory.atoms)
    assert len(oracle.atoms) == 5 * 2 + 2 * 4
    positions = [ground.theory.atoms.index(a) for a in oracle.atoms]
    assert positions == sorted(positions)
    assert oracle.assertions[f"{NS}A({NS}a)"] == ("class", NS + "A", NS + "a")
    assert oracle.assertions[f"{NS}r({NS}a,{NS}b)"] == ("role", NS + "r", NS + "a", NS + "b")
    oracle.dispose()


@pytest.mark.parametrize("seed", range(20))
def test_elk_agrees_with_the_ground_theory_under_the_open_world(seed):
    """Only true atoms are asserted (the rest is open): pure EL ABoxes, ELK."""
    onto = Onto(seed)
    _, oracle, sat = onto.setup("elk")
    worlds = np.concatenate([_worlds(len(oracle.atoms), 60, seed, p, 0.0)
                             for p in (0.1, 0.25, 0.5)])
    got = oracle.consistent(worlds)
    expected = sat.consistent(_embed(sat, oracle, worlds))
    assert (got == expected).all(), np.flatnonzero(got != expected)
    oracle.dispose()
    return expected


def test_the_open_world_comparison_sees_both_answers():
    answers = set()
    for seed in range(20):
        onto = Onto(seed)
        _, oracle, sat = onto.setup("elk")
        worlds = _worlds(len(oracle.atoms), 60, seed, 0.25, 0.0)
        answers.update(sat.consistent(_embed(sat, oracle, worlds)).tolist())
        oracle.dispose()
    assert answers == {True, False}


@pytest.mark.parametrize("seed", range(20))
def test_elk_agrees_when_class_atoms_are_asserted_true_or_false(seed):
    """Class atoms take both truth values (a false one becomes membership in a fresh
    class disjoint with the class, which keeps the ABox in EL); role atoms are true or
    open."""
    onto = Onto(seed, abox=seed % 2 == 0)
    before = onto.n_axioms()
    _, oracle, sat = onto.setup("elk")
    n = len(oracle.atoms)
    is_role = np.array([oracle.assertions[a][0] == "role" for a in oracle.atoms])
    worlds = np.concatenate([_worlds(n, 60, seed + 100, p, q)
                             for p, q in ((0.15, 0.15), (0.3, 0.3), (0.1, 0.5))])
    worlds[:, is_role] = np.where(worlds[:, is_role] == 0, -1, worlds[:, is_role])
    got = oracle.consistent(worlds)
    expected = onto.expected(sat, oracle, worlds)
    assert (got == expected).all(), np.flatnonzero(got != expected)
    assert expected.any() and not expected.all()
    # the ontology is as before, apart from the disjointness helpers, until dispose
    helpers = len(oracle._helpers)
    assert 0 < helpers <= 5 and onto.n_axioms() == before + helpers
    oracle.dispose()
    assert onto.n_axioms() == before


def test_elk_refuses_a_false_role_assertion():
    onto = Onto(1)
    _, oracle, _ = onto.setup("elk")
    world = np.full(len(oracle.atoms), -1, dtype=np.int8)
    world[[i for i, a in enumerate(oracle.atoms) if oracle.assertions[a][0] == "role"][0]] = 0
    with pytest.raises(NotImplementedError, match="hermit"):
        oracle.consistent(world)
    oracle.dispose()


@pytest.mark.parametrize("seed", range(8))
def test_hermit_agrees_on_full_literal_worlds(seed):
    """Every atom asserted true or false, with HermiT (negative class and property
    assertions): the reasoner's answer is the clause check of the ground theory. Worlds
    are drawn around models of the theory so that both answers occur."""
    onto = Onto(seed)
    before = onto.n_axioms()
    ground, oracle, sat = onto.setup("hermit")
    assert oracle.class_negation == "complement"
    rng = np.random.default_rng(seed + 200)
    probs = rng.uniform(0.2, 0.8, size=len(sat.atoms))
    models = SequentialModelSampler(sat).sample(probs, 40, rng).models
    columns = [sat.index[a] for a in oracle.atoms]
    worlds = models[:, columns].copy()
    flip = rng.random(worlds.shape) < 0.04
    worlds[20:] = np.where(flip[20:], 1 - worlds[20:], worlds[20:])
    got = oracle.consistent(worlds)
    expected = sat.consistent(_embed(sat, oracle, worlds))
    assert (got == expected).all(), np.flatnonzero(got != expected)
    assert got[:20].all()                                   # the unflipped ones are models
    assert onto.n_axioms() == before
    oracle.dispose()
    return expected


def test_the_hermit_comparison_sees_inconsistent_worlds():
    seen = set()
    for seed in range(8):
        seen.update(test_hermit_agrees_on_full_literal_worlds(seed).tolist())
    assert seen == {True, False}


def test_reasoner_calls_are_cached_and_counted_and_the_ontology_is_restored():
    onto = Onto(3, abox=True)
    before = onto.n_axioms()
    f = onto.factory
    asserted = f.getOWLClassAssertionAxiom(onto.classes[0], onto.inds[0])
    assert onto.ontology.containsAxiom(asserted)
    _, oracle, _ = onto.setup("elk")
    worlds = _worlds(len(oracle.atoms), 30, 5, 0.3, 0.0)
    worlds[:, oracle.index[f"{NS}A({NS}a)"]] = 1            # the assertion already there
    first = oracle.consistent(worlds)
    distinct = len({w.tobytes() for w in worlds})
    assert oracle.stats()["calls"] == distinct and oracle.stats()["queries"] == 30
    assert oracle.stats()["seconds"] > 0
    assert (oracle.consistent(worlds) == first).all()
    assert oracle.stats()["calls"] == distinct and oracle.stats()["cache_hits"] >= 30
    assert onto.n_axioms() == before and onto.ontology.containsAxiom(asserted)
    oracle.dispose()
    assert onto.n_axioms() == before and onto.ontology.containsAxiom(asserted)


@pytest.mark.parametrize("seed", range(6))
def test_entailment_by_the_reasoner_agrees_with_the_ground_theory(seed):
    onto = Onto(seed)
    _, oracle, sat = onto.setup("elk")
    worlds = _worlds(len(oracle.atoms), 40, seed + 300, 0.2, 0.0)
    class_atoms = [a for a in oracle.atoms if oracle.assertions[a][0] == "class"]
    rng = random.Random(seed)
    for atom in rng.sample(class_atoms, 4):
        got = oracle.entails(worlds, {atom: True})
        expected = sat.entails(_embed(sat, oracle, worlds), {atom: True})
        assert (got == expected).all(), atom
    oracle.dispose()


def test_instance_checking_agrees_with_mowl_subsumption_oracle():
    """Entailment of C(a) from asserted facts, against the reasoner's own instance query
    (an independent route through the OWL API)."""
    from mowl.reasoning import SubsumptionOracle
    checked = set()
    for seed in range(6):
        onto = Onto(seed)
        _, oracle, _ = onto.setup("elk")
        world = _worlds(len(oracle.atoms), 1, seed + 400, 0.25, 0.0)[0]
        if not oracle.consistent(world):
            oracle.dispose()
            continue
        axioms = [oracle._axiom(int(i), True) for i in np.flatnonzero(world == 1)]
        answers = {}
        for c in onto.classes:
            for ind in onto.inds:
                atom = f"{c.getIRI().toString()}({ind.getIRI().toString()})"
                answers[atom] = oracle.entails(world, {atom: True})
        oracle.dispose()
        for ax in axioms:
            onto.adapter.owl_manager.addAxiom(onto.ontology, ax)
        reference = SubsumptionOracle(onto.ontology, "elk")
        for c in onto.classes:
            for ind in onto.inds:
                atom = f"{c.getIRI().toString()}({ind.getIRI().toString()})"
                assert answers[atom] == reference.entails_instance(ind, c), (seed, atom)
                checked.add(bool(answers[atom]))
        reference.dispose()
    assert checked == {True, False}


def test_estimates_through_the_reasoner_converge_to_the_open_world_probability():
    """Score function on ELK under the open world, against the exact open-world
    probability from the SAT oracle by enumeration; and the number of reasoner calls is
    what the layer reports."""
    for seed in range(20):                  # the first ontology where it is not trivial
        onto = Onto(seed)
        ground, oracle, sat = onto.setup("elk")
        sampled = oracle.atoms[:12]         # the ten class atoms and two role atoms
        rng = np.random.default_rng(6)
        probs = torch.tensor(rng.uniform(0.4, 0.8, size=len(ground.theory.atoms)),
                             dtype=torch.float64)
        exact = SamplingWmc(sat, ExactEnumeration(), atom_order=ground.theory.atoms,
                            sampled=sampled, open_world=True)
        want = exact(probs).item()
        if 0.05 < want < 0.95:
            break
        oracle.dispose()
    assert 0.05 < want < 0.95
    layer = SamplingWmc(oracle, ScoreFunction(600), atom_order=ground.theory.atoms,
                        sampled=sampled, open_world=True, seed=7)
    p = probs.clone().requires_grad_(True)
    got = layer(p)
    got.backward()
    est = layer.last[0]
    assert abs(got.item() - want) < 4 * est.value_se
    q = probs.clone().requires_grad_(True)
    exact(q).backward()
    se = layer.standard_errors()["grad"][0]
    assert (np.abs(p.grad.numpy() - q.grad.numpy()) < 4.5 * se + 1e-12).all()
    stats = layer.stats()
    assert stats["oracle_calls"] == oracle.calls <= 600
    assert stats["oracle_calls"] == len(oracle._cache)
    oracle.dispose()


def test_sequential_sampler_and_weightme_with_the_reasoner_as_oracle():
    """Model sampling with ELK deciding the partial worlds (class atoms, both truth
    values): the mean importance weight estimates the projected count that the SAT
    oracle gives exactly."""
    onto = Onto(2)
    ground, oracle, sat = onto.setup("elk")
    sampled = [a for a in oracle.atoms if oracle.assertions[a][0] == "class"][:8]
    rng = np.random.default_rng(8)
    probs = rng.uniform(0.3, 0.7, size=len(ground.theory.atoms))
    exact = SamplingWmc(sat, ExactEnumeration(), atom_order=ground.theory.atoms,
                        sampled=sampled)
    p = torch.tensor(probs, dtype=torch.float64, requires_grad=True)
    want = exact.log_wmc(p)
    want.backward()
    layer = SamplingWmc(oracle, WeightME(SequentialModelSampler(oracle, sampled), 400),
                        atom_order=ground.theory.atoms, sampled=sampled, seed=9)
    q = torch.tensor(probs, dtype=torch.float64, requires_grad=True)
    got = layer.log_wmc(q)
    got.backward()
    est = layer.last[0]
    assert abs(est.value - np.exp(want.item())) < 4 * est.value_se
    se = layer.standard_errors()["log_grad"][0]
    assert (np.abs(q.grad.numpy() - p.grad.numpy()) < 4.5 * se + 1e-9).all()
    # at most two reasoner calls per atom and draw, far fewer thanks to the cache
    assert oracle.calls <= 3 ** len(sampled)
    assert oracle.stats()["cache_hits"] > oracle.calls
    oracle.dispose()
