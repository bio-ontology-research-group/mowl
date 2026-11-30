"""The sampling layer of mowl.nesy.sampling as a replacement of the exact WMC layer.

Part 1 checks the plumbing exactly: with the enumeration estimator the layer must return
the numbers and the gradients of :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer` (plain,
with evidence, conditional, batched, inside the Moose and Baobab losses). Part 2 checks
the sampling estimators through the layer, statistically. Part 3 trains a small network
with exact and with sampled counting and compares the accuracy.
"""

import numpy as np
import pytest

pytest.importorskip("pysdd")
pytest.importorskip("pysat")
torch = pytest.importorskip("torch")

from mowl.nesy.circuits.circuit import compile_theory  # noqa: E402
from mowl.nesy.circuits.wmc_layer import WmcLayer  # noqa: E402
from mowl.nesy.moose import (BOTTOM, NF1, NF2, RsAwareLoss, SemanticLoss,  # noqa: E402
                             compile_axioms)
from mowl.nesy.moose.training import wmc_layer as moose_wmc_layer  # noqa: E402
from mowl.nesy.sampling import (ClauseOracle, ExactEnumeration, IndeCateR,  # noqa: E402
                                SamplingWmc, ScoreFunction, WeightME,
                                CircuitModelSampler, ground_moose_axioms, sampling_layer)

from . import sampling_common as sc  # noqa: E402


def _exact_layer(theory):
    return WmcLayer(compile_theory(theory))


def _grad(fn, probs):
    p = probs.clone().requires_grad_(True)
    out = fn(p)
    out.sum().backward()
    return out.detach(), p.grad.clone()


def _batch(theory, rows, seed):
    return torch.tensor(np.stack([sc.probabilities(len(theory.atoms), seed + r)
                                  for r in range(rows)]), dtype=torch.float64)


# ---------------------------------------------------------------------------
# 1. Same call shape, same numbers (enumeration estimator)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(sc.THEORIES))
@pytest.mark.parametrize("oracle", ["clauses", "sat"])
def test_layer_with_enumeration_reproduces_the_exact_layer(name, oracle):
    theory = sc.THEORIES[name]()
    exact = _exact_layer(theory)
    layer = sampling_layer(theory, oracle=oracle, estimator="exact")
    assert layer.circuit.num_atoms() == len(theory.atoms)
    assert layer.circuit.atom_order == exact.circuit.atom_order
    assert layer.circuit.atom_to_lit == exact.circuit.atom_to_lit
    probs = _batch(theory, 3, seed=1)
    evidence = {theory.atoms[0]: True, theory.atoms[3]: False}
    calls = [
        lambda layer_, p: layer_(p),
        lambda layer_, p: layer_.semantic_loss(p),
        lambda layer_, p: layer_.wmc_with_evidence(p, evidence),
        lambda layer_, p: layer_.conditional_log_likelihood(p, evidence),
    ]
    for call in calls:
        for p in (probs, probs[0]):                       # batched and a single vector
            want, want_grad = _grad(lambda q: call(exact, q), p)
            got, got_grad = _grad(lambda q: call(layer, q), p)
            assert got.shape == want.shape and got.dtype == want.dtype
            assert got.numpy() == pytest.approx(want.numpy(), rel=1e-9)
            assert got_grad.numpy() == pytest.approx(want_grad.numpy(), rel=1e-8, abs=1e-12)
    # float32 in, float32 out
    out = layer.semantic_loss(probs.float())
    assert out.dtype == torch.float32 and out.shape == (3,)
    with pytest.raises(ValueError, match="atom probabilities"):
        layer(probs[:, :-1])
    with pytest.raises(KeyError):
        layer.wmc_with_evidence(probs, {"no such atom": True})


def test_moose_losses_accept_the_sampling_layer():
    axioms = [NF1("Cat", "Animal"), NF1("Dog", "Animal"), NF2("Cat", "Dog", BOTTOM)]
    moose = compile_axioms(axioms, ["a", "b"])
    assert moose_wmc_layer(moose) is moose.layer
    assert moose_wmc_layer(moose, "exact") is moose.layer
    with pytest.raises(ValueError):
        moose_wmc_layer(moose, "fuzzy")
    with pytest.raises(TypeError):
        moose_wmc_layer(moose, "exact", n_samples=3)
    # from the compiled circuit, and from the ground theory alone (nothing compiled)
    ground = ground_moose_axioms(axioms, ["a", "b"])
    assert ground.theory.atoms == moose.atoms
    with pytest.raises(ValueError, match="compiled"):
        moose_wmc_layer(ground, "exact")
    probs = _batch(moose.theory, 4, seed=2)
    evidence = [{"Cat(a)": True}, {"Dog(b)": True, "Cat(b)": False}, {}, {"Animal(a)": False}]
    witnesses = [[{"Dog(a)": True}], [], [{"Cat(a)": True, "Cat(b)": True}], []]
    for source in (moose, ground):
        layer = moose_wmc_layer(source, "sampling", oracle="sat", estimator="exact")
        assert isinstance(layer, SamplingWmc)
        for joint in (True, False):
            want, want_grad = _grad(lambda p: SemanticLoss(moose.layer, joint)(p, evidence),
                                    probs)
            got, got_grad = _grad(lambda p: SemanticLoss(layer, joint)(p, evidence), probs)
            assert got.item() == pytest.approx(want.item(), rel=1e-9)
            assert got_grad.numpy() == pytest.approx(want_grad.numpy(), rel=1e-8, abs=1e-12)
            want, want_grad = _grad(
                lambda p: RsAwareLoss(moose.layer, joint=joint)(p, evidence, witnesses), probs)
            got, got_grad = _grad(
                lambda p: RsAwareLoss(layer, joint=joint)(p, evidence, witnesses), probs)
            assert got.item() == pytest.approx(want.item(), rel=1e-9)
            assert got_grad.numpy() == pytest.approx(want_grad.numpy(), rel=1e-8, abs=1e-12)


def _bird_ontology(name="bird"):
    """Bird ⊑ Flying ⊔ Penguin, Penguin ⊑ ¬Flying, Bird(tweety): needs auxiliary atoms."""
    from java.util import HashSet
    from mowl.owlapi import OWLAPIAdapter
    ns = "http://mowl.borg/sampling-test#"
    ad = OWLAPIAdapter()
    f = ad.data_factory
    ont = ad.create_ontology(f"http://mowl.borg/sampling-test/{name}")
    bird, flying, penguin = (ad.create_class(ns + n) for n in ("Bird", "Flying", "Penguin"))
    tweety = ad.create_individual(ns + "tweety")
    union = HashSet()
    union.add(flying)
    union.add(penguin)
    for axiom in (ad.create_subclass_of(bird, f.getOWLObjectUnionOf(union)),
                  ad.create_subclass_of(penguin, f.getOWLObjectComplementOf(flying)),
                  f.getOWLClassAssertionAxiom(bird, tweety)):
        ad.owl_manager.addAxiom(ont, axiom)
    return ont


def test_baobab_semantic_loss_accepts_the_sampling_layer():
    """Baobab counts with its auxiliary atoms quantified out: sampling the observable
    atoms and leaving the auxiliary ones open estimates exactly that."""
    from mowl.nesy.baobab import compile_ontology, semantic_loss
    from mowl.nesy.baobab.training import wmc_layer
    from mowl.nesy.sampling import ground_baobab
    ont = _bird_ontology()
    compiled = compile_ontology(ont)
    assert compiled.auxiliary and len(compiled.observable) == 3
    assert wmc_layer(compiled) is compiled.layer
    ground = ground_baobab(ont)
    assert ground.atoms == compiled.atom_names
    assert ground.observable == compiled.observable
    assert ground.auxiliary == compiled.auxiliary
    probs = torch.tensor(np.stack([sc.probabilities(compiled.n_atoms, seed=3 + r)
                                   for r in range(3)]), dtype=torch.float64)
    evidence = {"Penguin(tweety)": True}
    per_row = [{"Penguin(tweety)": True}, {"Flying(tweety)": False}, {"Bird(tweety)": True}]
    for source in (compiled, ground):
        layer = wmc_layer(source, "sampling", estimator="exact")
        assert layer.sampled == compiled.observable
        for ev in (None, evidence, per_row):
            want, want_grad = _grad(lambda p: semantic_loss(compiled, p, ev), probs)
            got, got_grad = _grad(lambda p: semantic_loss(compiled, p, ev, wmc=layer), probs)
            assert got.item() == pytest.approx(want.item(), rel=1e-9)
            assert got_grad.numpy() == pytest.approx(want_grad.numpy(), rel=1e-8, abs=1e-12)
            also = semantic_loss(None, probs, ev, wmc=layer)        # no circuit at all
            assert also.item() == pytest.approx(want.item(), rel=1e-9)
    # with every atom sampled (and the clause oracle) it is the unprojected count
    unprojected = compile_ontology(ont, project_auxiliary=False)
    layer = wmc_layer(unprojected, "sampling", oracle="clauses", estimator="exact")
    assert len(layer.sampled) == unprojected.n_atoms
    assert semantic_loss(None, probs, wmc=layer).item() == \
        pytest.approx(semantic_loss(unprojected, probs).item(), rel=1e-9)
    assert semantic_loss(unprojected, probs).item() > semantic_loss(compiled, probs).item()


def test_baobab_atoms_as_assertions_and_hermit_as_the_oracle():
    """The observable atoms of a Baobab ground theory as OWL assertions (short names
    resolved to IRIs), and HermiT on them against the SAT oracle on the ground theory
    with the auxiliary atoms open: the same answer on all eight worlds, and the same
    probability as the compiled, projected circuit."""
    from mowl.nesy.baobab import compile_ontology
    from mowl.nesy.sampling import (ReasonerOracle, SatOracle, baobab_assertions,
                                    ground_baobab)
    ns = "http://mowl.borg/sampling-test#"
    ont = _bird_ontology("bird-reasoner")
    before = int(ont.getAxiomCount())
    ground = ground_baobab(ont)
    assertions = baobab_assertions(ground, ont)
    assert list(assertions) == ground.observable
    assert assertions["Penguin(tweety)"] == ("class", ns + "Penguin", ns + "tweety")
    oracle = ReasonerOracle(ont, assertions, reasoner="hermit")
    sat = SatOracle(ground.theory)
    worlds = sc.all_worlds(3)
    full = np.full((8, len(sat.atoms)), -1, dtype=np.int8)
    full[:, [sat.index[a] for a in oracle.atoms]] = worlds
    expected = sat.consistent(full)
    assert (oracle.consistent(worlds) == expected).all()
    assert 0 < expected.sum() < 8
    # Bird(tweety) is asserted: exactly one of Flying and Penguin, and Bird, must hold
    assert expected.sum() == 2
    compiled = compile_ontology(ont)
    probs = torch.tensor(sc.probabilities(compiled.n_atoms, seed=30), dtype=torch.float64)
    layer = SamplingWmc(oracle, ExactEnumeration(), atom_order=compiled.atom_names)
    assert layer(probs).item() == pytest.approx(
        compiled.consistency_probability(probs).item(), rel=1e-9)
    oracle.dispose()
    assert int(ont.getAxiomCount()) == before


def test_entailment_probability_against_enumeration():
    theory = sc.roles()
    n = len(theory.atoms)
    probs = sc.probabilities(n, seed=4)
    worlds = sc.all_worlds(n)
    weight = sc.world_probability(worlds, probs)
    sat = sc.truth(theory, worlds)
    i = theory.atoms.index("A(a)")
    # full worlds: "consistent and A(a) entailed" is "a model in which A(a) holds"
    expected = float(weight[sat & (worlds[:, i] == 1)].sum())
    layer = sampling_layer(theory, oracle="sat", estimator="exact")
    p = torch.tensor(probs, dtype=torch.float64)
    assert layer.entailment_probability(p, {"A(a)": True}).item() == \
        pytest.approx(expected, rel=1e-10)
    # open atoms: sample only the role atoms and B; A(a) is entailed when r(a,y) ∧ B(y)
    sampled = [a for a in theory.atoms if a.startswith(("r(", "s(", "B("))]
    idx = [theory.atoms.index(a) for a in sampled]
    all_models = sc.models(theory)
    sub = sc.all_worlds(len(idx))
    expected = 0.0
    for w, pw in zip(sub, sc.world_probability(sub, probs[idx])):
        partial = np.full(n, -1, dtype=np.int8)
        partial[idx] = w
        ext = all_models[(all_models[:, idx] == w).all(axis=1)]
        if len(ext) and (ext[:, i] == 1).all():
            expected += pw
    assert 0 < expected < 1
    layer = sampling_layer(theory, oracle="sat", estimator="exact", sampled=sampled)
    assert layer.entailment_probability(p, {"A(a)": True}).item() == \
        pytest.approx(expected, rel=1e-10)
    weightme = sampling_layer(theory, oracle="sat", estimator="weightme")
    with pytest.raises(ValueError, match="query"):
        weightme.entailment_probability(p, {"A(a)": True})
    # evidence on an atom that is not sampled is a literal of every world (here: A(a) is
    # false, which excludes the worlds with r(a,y) and B(y)); a model sampler would not
    # see it
    assert 0 < layer.wmc_with_evidence(p, {"A(a)": False}).item() < layer(p).item()
    partial = sampling_layer(theory, oracle="sat", estimator="weightme", sampled=sampled)
    with pytest.raises(ValueError, match="not sampled"):
        partial.wmc_with_evidence(p, {"A(a)": False})


def test_assembly_by_name_and_its_errors():
    theory = sc.pets()
    circuit = compile_theory(theory)
    for oracle in ("clauses", "sat", "circuit"):
        for estimator in ("score", "indecater", "ised", "weightme", "weightme-rb",
                          "explanation", "exact"):
            layer = sampling_layer(theory, oracle=oracle, estimator=estimator, n_samples=5,
                                   circuit=circuit, seed=0)
            out = layer.semantic_loss(torch.full((2, 6), 0.5, dtype=torch.float64))
            assert out.shape == (2,) and torch.isfinite(out).all()
    layer = sampling_layer(theory, oracle="clauses", estimator="weightme", sampler="circuit",
                           circuit=circuit)
    assert isinstance(layer.estimator.sampler, CircuitModelSampler)
    for bad in (dict(oracle="smt"), dict(estimator="magic"), dict(oracle="circuit"),
                dict(estimator="weightme", sampler="circuit"),
                dict(estimator="weightme", sampler="gibbs")):
        with pytest.raises(ValueError):
            sampling_layer(theory, **bad)
    with pytest.raises(ValueError, match="open_world"):
        sampling_layer(theory, oracle="sat", estimator="weightme", open_world=True)
    with pytest.raises(ValueError, match="groups"):
        sampling_layer(theory, estimator="weightme", groups=[["Cat(a)", "Dog(a)"]])


# ---------------------------------------------------------------------------
# 2. Sampling estimators through the layer
# ---------------------------------------------------------------------------


COMBINATIONS = [("clauses", "score", 20000), ("clauses", "indecater", 3000),
                ("sat", "score", 20000), ("sat", "weightme", 6000),
                ("sat", "weightme-rb", 6000),
                ("clauses", "weightme", 6000), ("circuit", "weightme", 3000)]


@pytest.mark.parametrize("oracle,estimator,n", COMBINATIONS)
def test_sampled_loss_and_gradient_agree_with_the_exact_layer(oracle, estimator, n):
    """Semantic loss and its gradient from one large sample, against the exact layer:
    within 4 (value) and 4.5 (each atom) reported standard errors. The standard error of
    ``-log WMC`` is that of the WMC divided by the WMC (delta method)."""
    theory = sc.roles()
    exact = _exact_layer(theory)
    probs = _batch(theory, 2, seed=5)
    want, want_grad = _grad(exact.semantic_loss, probs)
    layer = sampling_layer(theory, oracle=oracle, estimator=estimator, n_samples=n, seed=6,
                           circuit=exact.circuit)
    got, got_grad = _grad(layer.semantic_loss, probs)
    errors = layer.standard_errors()
    assert errors["value"].shape == (2,) and errors["log_grad"].shape == tuple(probs.shape)
    values = np.array([e.value for e in layer.last])
    loss_se = errors["value"] / values
    assert (np.abs(got.numpy() - want.numpy()) <= 4 * loss_se + 1e-12).all()
    # ratio estimators: add the relative error of the value to the gradient's error
    slack = np.abs(want_grad.numpy()) * loss_se[:, None]
    bound = 4.5 * errors["log_grad"] + 4.5 * slack
    assert (errors["log_grad"] > 0).all()
    assert (np.abs(got_grad.numpy() - want_grad.numpy()) < bound).all()
    # the test has power: the allowed error is below the size of the gradient entries
    assert bound.mean() < 0.75 * np.abs(want_grad.numpy()).mean()


def test_weightme_through_the_layer_is_unbiased_for_the_gradient_of_the_loss():
    """The gradient of the sampled semantic loss with WeightME and an exact sampler is an
    unbiased estimate of the gradient of the exact loss (2 models per estimate)."""
    theory = sc.pets()
    exact = _exact_layer(theory)
    probs = torch.tensor(sc.probabilities(6, seed=7), dtype=torch.float64)
    _, want = _grad(exact.semantic_loss, probs)
    layer = SamplingWmc(ClauseOracle(theory),
                        WeightME(CircuitModelSampler(exact.circuit), 2), seed=8)
    grads = np.array([_grad(layer.semantic_loss, probs)[1].numpy() for _ in range(3000)])
    se = grads.std(axis=0, ddof=1) / np.sqrt(len(grads))
    assert (np.abs(grads.mean(axis=0) - want.numpy()) < 4.5 * se).all()


def test_evidence_clamps_atoms_and_gives_them_no_gradient():
    theory = sc.roles()
    exact = _exact_layer(theory)
    probs = _batch(theory, 1, seed=9)[0]
    evidence = {"B(b)": True, "r(a,b)": True, "C(a)": False}
    clamped = [theory.atoms.index(a) for a in evidence]
    want, want_grad = _grad(lambda p: exact.wmc_with_evidence(p, evidence), probs)
    for oracle, estimator, n in (("clauses", "indecater", 2000), ("sat", "weightme", 6000)):
        layer = sampling_layer(theory, oracle=oracle, estimator=estimator, n_samples=n,
                               seed=10)
        got, got_grad = _grad(lambda p: layer.wmc_with_evidence(p, evidence), probs)
        est = layer.last[0]
        assert abs(got.item() - want.item()) < 4 * est.value_se
        assert (got_grad.numpy()[clamped] == 0).all()
        assert (want_grad.numpy()[clamped] == 0).all()
        free = np.ones(len(theory.atoms), dtype=bool)
        free[clamped] = False
        se = layer.standard_errors()["grad"][0]
        assert (np.abs(got_grad.numpy() - want_grad.numpy())[free] < 4.5 * se[free] + 1e-12
                ).all()
    # evidence that contradicts the theory: the probability is 0, there is no gradient
    impossible = {"A(a)": True, "C(a)": True}
    assert exact.wmc_with_evidence(probs, impossible).item() == pytest.approx(0.0, abs=1e-300)
    for oracle, estimator in (("clauses", "score"), ("sat", "weightme")):
        layer = sampling_layer(theory, oracle=oracle, estimator=estimator, n_samples=50,
                               seed=11)
        got, got_grad = _grad(lambda p: layer.wmc_with_evidence(p, impossible), probs)
        assert got.item() == 0.0 and (got_grad == 0).all()
        assert layer.no_signal == 1
    # With the Laplace floor the score function, which cannot tell 0 from "below 1/n",
    # reports 1/(n+2); the SAT-based sampler finds that there is no model: still 0.
    for oracle, estimator, value in (("clauses", "score", 1 / 52), ("sat", "weightme", 0.0)):
        layer = sampling_layer(theory, oracle=oracle, estimator=estimator, n_samples=50,
                               seed=11, floor="laplace")
        got, got_grad = _grad(lambda p: layer.wmc_with_evidence(p, impossible), probs)
        assert got.item() == pytest.approx(value) and (got_grad == 0).all()
        assert layer.last[0].value == 0.0 and layer.no_signal == 1


def test_no_satisfying_sample_gives_a_finite_loss_and_no_false_gradient():
    """A satisfiable theory whose WMC (about 2e-9) is far below 1/n. By default the layer
    behaves like the exact layer at a count of 0: a finite loss (minus the log of the
    smallest float) and no gradient. With the Laplace floor the loss is log(n+2), the
    score function still has no gradient, IndeCateR has one with the sign of the exact
    gradient. WeightME has a gradient of the right size in either case."""
    theory = sc.roles()
    probs = torch.tensor(sc.probabilities(len(theory.atoms), seed=12), dtype=torch.float64)
    a, c = theory.atoms.index("A(a)"), theory.atoms.index("C(a)")
    probs[a] = probs[c] = 1 - 1e-9
    for estimator in ("score", "indecater", "ised"):
        layer = sampling_layer(theory, oracle="clauses", estimator=estimator, n_samples=20,
                               seed=13)
        loss, grad = _grad(layer.semantic_loss, probs)
        assert torch.isfinite(loss) and loss.item() > 100
        assert torch.isfinite(grad).all() and (grad == 0).all()
        assert layer.no_signal == 1 and layer.stats()["no_signal"] == 1
        assert layer.last[0].value == 0.0
    layer = sampling_layer(theory, oracle="clauses", estimator="score", n_samples=20, seed=13,
                           floor="laplace")
    loss, grad = _grad(layer.semantic_loss, probs)
    assert loss.item() == pytest.approx(np.log(22)) and (grad == 0).all()
    assert layer.no_signal == 1
    layer = sampling_layer(theory, oracle="clauses", estimator="indecater", n_samples=20,
                           seed=13, floor="laplace")
    loss, grad = _grad(layer.semantic_loss, probs)
    assert loss.item() == pytest.approx(np.log(22)) and layer.no_signal == 1
    assert grad[a] > 0 and grad[c] > 0          # lowering either probability helps
    _, exact_grad = _grad(_exact_layer(theory).semantic_loss, probs)
    assert exact_grad[a] > 0 and exact_grad[c] > 0
    with pytest.raises(ValueError, match="floor"):
        sampling_layer(theory, oracle="clauses", estimator="score", floor=-1)
    layer = sampling_layer(theory, oracle="sat", estimator="weightme", n_samples=200, seed=14)
    loss, grad = _grad(layer.semantic_loss, probs)
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().max() > 1.0
    assert layer.no_signal == 0


def test_categorical_groups_through_a_softmax():
    """A softmax over three exclusive leaf classes: the gradient that reaches the logits
    through the sampled layer is unbiased for the exact gradient, computed by autograd on
    the closed form of the probability."""
    theory = ground_moose_axioms([NF1("D0", "Even"), NF1("D1", "Odd"), NF1("D2", "Even"),
                                  NF2("Even", "Odd", BOTTOM)], ["x"]).theory
    atoms = theory.atoms
    leaves = [f"D{i}(x)" for i in range(3)]
    logits = torch.tensor([0.3, -0.2, 0.1, 0.4, -0.6], dtype=torch.float64)

    def atom_probs(z):
        out = torch.zeros(5, dtype=torch.float64)
        index = torch.tensor([atoms.index(a) for a in leaves])
        out = out.index_put((index,), torch.softmax(z[:3], dim=0))
        out = out.index_put((torch.tensor([atoms.index("Even(x)")]),), torch.sigmoid(z[3:4]))
        return out.index_put((torch.tensor([atoms.index("Odd(x)")]),), torch.sigmoid(z[4:5]))

    def closed_form(z):
        d, even, odd = torch.softmax(z[:3], dim=0), torch.sigmoid(z[3]), torch.sigmoid(z[4])
        return (d[0] + d[2]) * even * (1 - odd) + d[1] * odd * (1 - even)

    want, want_grad = _grad(closed_form, logits)
    exact = SamplingWmc(ClauseOracle(theory), ExactEnumeration(), groups=[leaves])
    got, got_grad = _grad(lambda z: exact(atom_probs(z)), logits)
    assert got.item() == pytest.approx(want.item(), rel=1e-12)
    assert got_grad.numpy() == pytest.approx(want_grad.numpy(), rel=1e-9)
    for estimator in (ScoreFunction(8), IndeCateR(4)):
        layer = SamplingWmc(ClauseOracle(theory), estimator, groups=[leaves], seed=15)
        grads = np.array([_grad(lambda z: layer(atom_probs(z)), logits)[1].numpy()
                          for _ in range(3000)])
        se = grads.std(axis=0, ddof=1) / np.sqrt(len(grads))
        assert (np.abs(grads.mean(axis=0) - want_grad.numpy()) < 4.5 * se).all()


def test_seed_makes_the_layer_reproducible_and_stats_count_the_cost():
    theory = sc.roles()
    probs = _batch(theory, 3, seed=16)
    outs = []
    for _ in range(2):
        layer = sampling_layer(theory, oracle="sat", estimator="score", n_samples=40, seed=17)
        outs.append(_grad(layer.semantic_loss, probs))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
    other = sampling_layer(theory, oracle="sat", estimator="score", n_samples=40, seed=18)
    assert not torch.equal(_grad(other.semantic_loss, probs)[0], outs[0][0])
    stats = layer.stats()
    assert stats["estimates"] == 3 and stats["samples"] == 120
    assert stats["evaluations"] <= 120
    assert stats["oracle_queries"] == stats["evaluations"]
    assert stats["oracle_calls"] + stats["oracle_cache_hits"] == stats["oracle_queries"]
    assert 0 < stats["oracle_calls"] <= stats["oracle_queries"]
    assert stats["seconds"] > 0 and len(layer.last) == 3
    # the same worlds again are answered from the cache
    layer.rng = np.random.default_rng(17)
    before = layer.oracle.stats()["calls"]
    layer.semantic_loss(probs)
    assert layer.oracle.stats()["calls"] == before
    # the conditional likelihood keeps numerator and denominator estimates
    layer.conditional_log_likelihood(probs, {"B(a)": True})
    assert len(layer.last) == 6


# ---------------------------------------------------------------------------
# 3. End to end: train a network with exact and with sampled counting
# ---------------------------------------------------------------------------


LEAVES, SUPERS = ["L0", "L1", "L2", "L3"], ["S0", "S1"]


def _taxonomy():
    axioms = [NF1("L0", "S0"), NF1("L1", "S0"), NF1("L2", "S1"), NF1("L3", "S1"),
              NF2("S0", "S1", BOTTOM)]
    axioms += [NF2(a, b, BOTTOM) for i, a in enumerate(LEAVES) for b in LEAVES[i + 1:]]
    return axioms


def _data(n, seed):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(4, 8, generator=torch.Generator().manual_seed(100)) * 2.0
    labels = torch.randint(0, 4, (n,), generator=g)
    return means[labels] + torch.randn(n, 8, generator=g), labels


def _train(atoms, loss_fn, epochs=25, use_theory=True, zero_init=True):
    """A linear network from 8 features to the 6 atoms of one individual. Supervision is
    the leaf class only (evidence ``{leaf: True}``); the theory has to supply that the
    super class holds and that the other leaves and the other super class do not.

    ``zero_init``: start with all probabilities at 1/2. Otherwise the default random
    initialisation of torch, which on these features (not normalised) starts with
    confident, often wrong, probabilities."""
    torch.manual_seed(0)
    net = torch.nn.Linear(8, len(atoms)).double()
    if zero_init:
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.zeros_(net.bias)
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    x, y = _data(120, seed=1)
    x = x.double()
    for _ in range(epochs):
        for start in range(0, len(x), 30):
            xb, yb = x[start:start + 30], y[start:start + 30]
            probs = torch.sigmoid(net(xb))
            if use_theory:
                loss = loss_fn(probs, [{f"L{int(k)}(x)": True} for k in yb])
            else:
                cols = torch.tensor([atoms.index(f"L{int(k)}(x)") for k in yb])
                loss = -torch.log(probs[torch.arange(len(yb)), cols]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    xt, yt = _data(400, seed=2)
    predicted = (torch.sigmoid(net(xt.double())) > 0.5).int()
    truth = torch.zeros_like(predicted)
    for row, k in enumerate(yt.tolist()):
        truth[row, atoms.index(f"L{k}(x)")] = 1
        truth[row, atoms.index(f"S{k // 2}(x)")] = 1
    return (predicted == truth).all(dim=1).double().mean().item()


@pytest.fixture(scope="module")
def trained_exact():
    """The compiled circuit and the accuracy of exact WMC from both initialisations."""
    moose = compile_axioms(_taxonomy(), ["x"])
    return moose, {zero: _train(moose.atoms, SemanticLoss(moose.layer), zero_init=zero)
                   for zero in (True, False)}


def test_training_without_the_theory_does_not_learn_the_unsupervised_atoms(trained_exact):
    moose, exact_accuracy = trained_exact
    assert exact_accuracy[True] > 0.9 and exact_accuracy[False] > 0.9
    assert _train(moose.atoms, None, use_theory=False) < 0.5


SAMPLED_LOSSES = [
    dict(oracle="clauses", estimator="score", n_samples=64),
    dict(oracle="clauses", estimator="indecater", n_samples=8),
    dict(oracle="sat", estimator="ised", n_samples=64),
    dict(oracle="sat", estimator="weightme", n_samples=24),
    dict(oracle="sat", estimator="weightme-rb", n_samples=24),
    dict(oracle="sat", estimator="explanation", n_samples=24),
]


@pytest.mark.parametrize("options", SAMPLED_LOSSES,
                         ids=lambda o: f"{o['oracle']}-{o['estimator']}")
def test_training_with_a_sampled_loss_reaches_the_accuracy_of_exact_wmc(trained_exact,
                                                                         options):
    """All atoms of a test example must be right (leaf, super class, and the four that
    are false). Exact WMC reaches more than 0.9; every sampled loss must come within 0.05
    of it, from the ground theory alone (no circuit is compiled for them). The network
    starts at probability 1/2 for every atom, where a sampled world satisfies the theory
    and the observed leaf with probability 1/32."""
    moose, exact_accuracy = trained_exact
    ground = ground_moose_axioms(_taxonomy(), ["x"])
    layer = moose_wmc_layer(ground, "sampling", seed=3, **options)
    accuracy = _train(ground.theory.atoms, SemanticLoss(layer))
    assert accuracy >= exact_accuracy[True] - 0.05, (accuracy, exact_accuracy[True])
    stats = layer.stats()
    assert stats["estimates"] == 25 * 120 and stats["oracle_calls"] > 0


def test_training_from_a_confidently_wrong_start(trained_exact, record_property, capsys):
    """The limit of estimators that sample worlds, and what model sampling buys. From
    torch's default initialisation the network starts confident and often wrong: for a
    third of the examples no sampled world satisfies the theory, so the score function,
    IndeCateR and ISED have no gradient for them (the hardness result of Maene et al.,
    2024). WeightME and the explanation bound sample models and must reach the accuracy
    of exact WMC also here. For the other three the accuracy and the number of estimates
    without a satisfying sample are recorded, not asserted."""
    moose, exact_accuracy = trained_exact
    ground = ground_moose_axioms(_taxonomy(), ["x"])
    lines = [f"exact WMC: accuracy {exact_accuracy[False]:.3f}"]
    for options in SAMPLED_LOSSES:
        layer = moose_wmc_layer(ground, "sampling", seed=3, **options)
        accuracy = _train(ground.theory.atoms, SemanticLoss(layer), zero_init=False)
        without = layer.stats()["no_signal"]
        lines.append(f"{options['estimator']} ({options['n_samples']} samples, "
                     f"{options['oracle']} oracle): accuracy {accuracy:.3f}, "
                     f"{without} of 3000 estimates without a satisfying sample")
        record_property(options["estimator"], lines[-1])
        if options["estimator"] in ("weightme", "weightme-rb", "explanation"):
            assert without == 0
            assert accuracy >= exact_accuracy[False] - 0.05, (accuracy, exact_accuracy)
        else:
            assert without > 0
    with capsys.disabled():
        print("\ntraining from a confidently wrong start:")
        for line in lines:
            print("  " + line)
