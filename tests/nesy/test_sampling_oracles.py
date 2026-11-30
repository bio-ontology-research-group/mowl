"""Oracles and model samplers of mowl.nesy.sampling against brute-force truth.

Every oracle is compared with an independent enumeration of the models of small theories
(``sampling_common``): on all full worlds, on random partial worlds, and for entailment.
The model samplers are compared with the exact conditional distribution ``P(M) / WMC``.
The statistical tests use fixed seeds; their thresholds are quantiles of the reference
distribution (chi-square, normal), stated where they are used.
"""

import numpy as np
import pytest

pytest.importorskip("pysdd")
pytest.importorskip("pysat")
torch = pytest.importorskip("torch")

from scipy import stats  # noqa: E402

from mowl.nesy.circuits.circuit import compile_theory  # noqa: E402
from mowl.nesy.circuits.wmc_layer import WmcLayer  # noqa: E402
from mowl.nesy.sampling import (CircuitModelSampler, CircuitOracle, ClauseOracle,  # noqa: E402
                                ExactEnumeration, RejectionModelSampler, SamplingWmc,
                                SatOracle, SequentialModelSampler, theory_to_cnf)

from . import sampling_common as sc  # noqa: E402

THEORY_NAMES = sorted(sc.THEORIES)


def _partial_worlds(n, m, seed, open_fraction=0.5):
    rng = np.random.default_rng(seed)
    worlds = rng.integers(0, 2, size=(m, n)).astype(np.int8)
    worlds[rng.random((m, n)) < open_fraction] = -1
    return worlds


def _oracles(theory):
    return {"clauses": ClauseOracle(theory), "circuit": CircuitOracle(compile_theory(theory)),
            "sat": SatOracle(theory)}


# ---------------------------------------------------------------------------
# Oracles against brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_every_oracle_decides_all_full_worlds_like_brute_force(name):
    theory = sc.THEORIES[name]()
    worlds = sc.all_worlds(len(theory.atoms))
    expected = sc.truth(theory, worlds)
    assert 0 < expected.sum() < len(worlds)          # the theory is neither empty nor trivial
    for label, oracle in _oracles(theory).items():
        assert (oracle.consistent(worlds) == expected).all(), label


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_partial_worlds_are_consistent_iff_some_model_extends_them(name):
    theory = sc.THEORIES[name]()
    all_models = sc.models(theory)
    worlds = np.concatenate([_partial_worlds(len(theory.atoms), 300, seed=1, open_fraction=f)
                             for f in (0.2, 0.5, 0.8)])
    expected = np.array([sc.extends(all_models, w) for w in worlds])
    assert expected.any() and not expected.all()
    oracles = _oracles(theory)
    for label in ("circuit", "sat"):
        assert (oracles[label].consistent(worlds) == expected).all(), label
    with pytest.raises(ValueError, match="full assignments"):
        oracles["clauses"].consistent(worlds)


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_entailment_is_truth_in_every_model_that_extends_the_world(name):
    theory = sc.THEORIES[name]()
    all_models = sc.models(theory)
    n = len(theory.atoms)
    rng = np.random.default_rng(2)
    worlds = _partial_worlds(n, 200, seed=3, open_fraction=0.7)
    oracles = _oracles(theory)
    seen = set()
    for _ in range(12):
        i, value = int(rng.integers(n)), bool(rng.integers(2))
        query = {theory.atoms[i]: value}
        expected = []
        for w in worlds:
            assigned = w >= 0
            ext = all_models[(all_models[:, assigned] == w[assigned]).all(axis=1)]
            expected.append(bool((ext[:, i] == int(value)).all()))   # vacuous if none
        expected = np.array(expected)
        seen.update(expected.tolist())
        for label in ("circuit", "sat"):
            assert (oracles[label].entails(worlds, query) == expected).all(), (label, query)
    assert seen == {True, False}
    # On full worlds entailment is "inconsistent, or the literal holds", for every oracle.
    full = sc.all_worlds(n)
    truth = sc.truth(theory, full)
    query = {theory.atoms[0]: True, theory.atoms[-1]: False}
    expected = ~truth | ((full[:, 0] == 1) & (full[:, -1] == 0))
    for label, oracle in oracles.items():
        assert (oracle.entails(full, query) == expected).all(), label


def test_cnf_of_a_clausal_theory_has_no_auxiliary_variables_and_nested_one_does():
    clauses, n_vars = theory_to_cnf(sc.pets())
    assert n_vars == 6 and all(all(abs(l) <= 6 for l in c) for c in clauses)
    _, n_vars = theory_to_cnf(sc.nested())
    assert n_vars > 7


def test_unsatisfiable_theories():
    for theory in (sc.unsatisfiable(), sc.trivially_false()):
        worlds = sc.all_worlds(2)
        assert not ClauseOracle(theory).consistent(worlds).any()
        sat = SatOracle(theory)
        assert not sat.consistent(worlds).any()
        assert not sat.is_satisfiable()
        assert sat.witness(np.array([-1, -1], dtype=np.int8)) is None
        # everything is entailed by an inconsistent theory
        assert sat.entails(np.array([-1, -1], dtype=np.int8), {"x": True})
        assert sat.entails(np.array([-1, -1], dtype=np.int8), {"x": False})
    assert not CircuitOracle(compile_theory(sc.unsatisfiable())).is_satisfiable()
    with pytest.raises(NotImplementedError):
        ClauseOracle(sc.unsatisfiable()).is_satisfiable()


def test_sat_witness_is_a_model_that_extends_the_world():
    theory = sc.roles()
    oracle = SatOracle(theory)
    all_models = sc.models(theory)
    for world in _partial_worlds(len(theory.atoms), 100, seed=4, open_fraction=0.7):
        witness = oracle.witness(world)
        if sc.extends(all_models, world):
            assert witness is not None and set(np.unique(witness)) <= {0, 1}
            assert (witness[world >= 0] == world[world >= 0]).all()
            assert sc.truth(theory, witness[None, :])[0]
        else:
            assert witness is None


def test_atoms_that_occur_in_no_clause_are_free():
    from mowl.nesy.circuits.circuit import GroundTheory
    from mowl.nesy.circuits.formula import Atom, Or
    theory = GroundTheory(atoms=["x", "y", "z", "w"], clauses=[Or((Atom("x"), Atom("y")))])
    worlds = sc.all_worlds(4)
    expected = (worlds[:, 0] == 1) | (worlds[:, 1] == 1)
    sat = SatOracle(theory)
    assert (sat.consistent(worlds) == expected).all()
    assert (ClauseOracle(theory).consistent(worlds) == expected).all()
    witness = sat.witness(np.array([-1, -1, -1, 1], dtype=np.int8))
    assert witness.shape == (4,) and witness[3] == 1 and (witness[0] or witness[1])
    sample = SequentialModelSampler(sat).sample(np.array([0.5, 0.5, 0.3, 0.9]), 4000,
                                                np.random.default_rng(0))
    # x true (mass 1/2) or x false, which forces y (mass 1/4): every weight is 3/4
    assert sample.value == pytest.approx(0.75) and sample.value_se < 1e-12
    assert abs(sample.models[:, 3].mean() - 0.9) < 4 * np.sqrt(0.09 / 4000)


def test_wrong_shape_is_rejected_and_a_single_world_gives_a_bool():
    oracle = ClauseOracle(sc.pets())
    with pytest.raises(ValueError, match="one per atom"):
        oracle.consistent(np.zeros((2, 5), dtype=np.int8))
    assert oracle.consistent(np.zeros(6, dtype=np.int8)) is True      # single world -> bool


# ---------------------------------------------------------------------------
# Caching and call counting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["clauses", "sat", "circuit"])
def test_answers_are_cached_and_calls_counted(kind):
    theory = sc.pets()
    oracle = _oracles(theory)[kind]
    worlds = sc.all_worlds(6)
    first = oracle.consistent(worlds[:40])
    assert oracle.stats()["queries"] == 40 and oracle.stats()["calls"] == 40
    assert oracle.stats()["cache_hits"] == 0 and oracle.stats()["cached"] == 40
    again = oracle.consistent(worlds[:40])
    assert (again == first).all()
    assert oracle.stats()["queries"] == 80 and oracle.stats()["calls"] == 40
    assert oracle.stats()["cache_hits"] == 40
    # duplicates inside one batch reach the procedure once
    batch = np.concatenate([worlds[40:45]] * 3)
    oracle.consistent(batch)
    assert oracle.stats()["calls"] == 45 and oracle.stats()["queries"] == 95
    assert oracle.stats()["seconds"] > 0.0
    oracle.reset_stats()
    assert oracle.stats()["queries"] == 0 and oracle.stats()["cached"] == 45
    oracle.clear_cache()
    oracle.consistent(worlds[:10])
    assert oracle.stats()["calls"] == 10


def test_without_cache_every_distinct_world_of_a_call_is_decided_again():
    oracle = ClauseOracle(sc.pets(), cache=False)
    worlds = sc.all_worlds(6)[:8]
    oracle.consistent(worlds)
    oracle.consistent(worlds)
    assert oracle.stats()["calls"] == 16 and oracle.stats()["cached"] == 0


def test_entailment_goes_through_the_cache():
    theory = sc.pets()
    oracle = SatOracle(theory)
    worlds = _partial_worlds(6, 50, seed=5)
    oracle.entails(worlds, {theory.atoms[0]: True})
    calls = oracle.stats()["calls"]
    assert 0 < calls <= 50
    oracle.entails(worlds, {theory.atoms[0]: True})
    assert oracle.stats()["calls"] == calls


# ---------------------------------------------------------------------------
# Which probability each sampling scheme estimates (exact, by enumeration)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_full_sampling_is_the_weighted_model_count_of_the_circuit(name):
    theory = sc.THEORIES[name]()
    probs = sc.probabilities(len(theory.atoms), seed=6)
    exact = WmcLayer(compile_theory(theory))(torch.tensor(probs, dtype=torch.float64)).item()
    brute, _ = sc.exact_wmc(theory, probs)
    assert brute == pytest.approx(exact, rel=1e-10)
    for label, oracle in _oracles(theory).items():
        layer = SamplingWmc(oracle, ExactEnumeration())
        assert layer(torch.tensor(probs, dtype=torch.float64)).item() == \
            pytest.approx(exact, rel=1e-10), label


@pytest.mark.parametrize("name", ["pets", "roles"])
def test_projected_and_open_world_probabilities_are_what_the_documentation_says(name):
    theory = sc.THEORIES[name]()
    n = len(theory.atoms)
    all_models = sc.models(theory)
    probs = sc.probabilities(n, seed=7)
    sampled_idx = list(range(0, n, 2))
    sampled = [theory.atoms[i] for i in sampled_idx]
    sub = sc.all_worlds(len(sampled_idx))
    weight = sc.world_probability(sub, probs[sampled_idx])
    projected = open_world = 0.0
    for w, pw in zip(sub, weight):
        partial = np.full(n, -1, dtype=np.int8)
        partial[sampled_idx] = w
        projected += pw * sc.extends(all_models, partial)
        partial[partial == 0] = -1
        open_world += pw * sc.extends(all_models, partial)
    full, _ = sc.exact_wmc(theory, probs)
    assert full < projected < open_world <= 1.0
    p = torch.tensor(probs, dtype=torch.float64)
    for make in (SatOracle, lambda t: CircuitOracle(compile_theory(t))):
        oracle = make(theory)
        got = SamplingWmc(oracle, ExactEnumeration(), atom_order=theory.atoms,
                          sampled=sampled)(p).item()
        assert got == pytest.approx(projected, rel=1e-10)
        got = SamplingWmc(oracle, ExactEnumeration(), atom_order=theory.atoms,
                          sampled=sampled, open_world=True)(p).item()
        assert got == pytest.approx(open_world, rel=1e-10)
    with pytest.raises(ValueError, match="every atom"):
        SamplingWmc(ClauseOracle(theory), ExactEnumeration(), atom_order=theory.atoms,
                    sampled=sampled)
    with pytest.raises(ValueError, match="open_world"):
        SamplingWmc(ClauseOracle(theory), ExactEnumeration(), open_world=True)


# ---------------------------------------------------------------------------
# Model samplers against the exact conditional distribution
# ---------------------------------------------------------------------------


def _model_distribution(theory, probs):
    all_models = sc.models(theory)
    weight = sc.world_probability(all_models, probs)
    return all_models, weight / weight.sum(), weight.sum()


def _counts(all_models, sample):
    index = {m.tobytes(): i for i, m in enumerate(all_models)}
    counts = np.zeros(len(all_models))
    for row in sample:
        counts[index[row.astype(np.int8).tobytes()]] += 1     # KeyError: not a model
    return counts


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", ["circuit", "rejection"])
def test_exact_samplers_follow_the_conditional_distribution(name, kind):
    """Chi-square goodness of fit of 20000 draws against P(M)/WMC. Cells with an expected
    count below 5 are pooled. The test fails if the statistic exceeds the 99.99 % quantile
    of the chi-square distribution (false alarm rate 1e-4 for a correct sampler)."""
    theory = sc.THEORIES[name]()
    probs = sc.probabilities(len(theory.atoms), seed=8)
    all_models, target, wmc = _model_distribution(theory, probs)
    if kind == "circuit":
        sampler = CircuitModelSampler(compile_theory(theory))
    else:
        sampler = RejectionModelSampler(ClauseOracle(theory), max_tries=10 ** 7)
    n = 20000
    sample = sampler.sample(probs, n, np.random.default_rng(9))
    assert sample.exact and sample.weights is None and len(sample.models) == n
    counts = _counts(all_models, sample.models)
    expected = target * n
    small = expected < 5
    obs = np.append(counts[~small], counts[small].sum())
    exp = np.append(expected[~small], expected[small].sum())
    keep = exp > 0
    statistic = ((obs[keep] - exp[keep]) ** 2 / exp[keep]).sum()
    assert statistic < stats.chi2.ppf(1 - 1e-4, df=keep.sum() - 1)
    if kind == "circuit":
        assert sample.value == pytest.approx(wmc, rel=1e-10) and sample.value_se == 0.0
        assert sampler.wmc(probs) == pytest.approx(wmc, rel=1e-10)
    else:
        assert abs(sample.value - wmc) < 4 * sample.value_se
        assert sample.draws == sample.info["tries"] > n


def _weighted_frequencies_match(which, weights, target, z=4.5, min_count=30):
    """z-tests of the weighted frequency of each outcome against its target probability.

    For an outcome that always comes with the same weight ``u`` (the usual case: the
    path to a model is unique) the number of hits is binomial with success probability
    ``target / u`` under the hypothesis that the sampler is right, and that exact
    variance is used. Otherwise the standard error is estimated from the sample.
    Outcomes drawn fewer than ``min_count`` times are pooled into one cell, because the
    normal approximation does not hold for a handful of hits. Returns the number of
    cells tested."""
    n = len(which)
    counts = np.bincount(which, minlength=len(target))
    cells = [np.array([i]) for i in np.flatnonzero(counts >= min_count)]
    rare = np.flatnonzero(counts < min_count)
    if counts[rare].sum() >= min_count:
        cells.append(rare)
    for cell in cells:
        hit = np.isin(which, cell)
        terms = np.where(hit, weights, 0.0)
        expected = target[cell].sum()
        own = weights[hit]
        if len(cell) == 1 and np.ptp(own) <= 1e-9 * own.mean():
            rate = min(expected / own.mean(), 1.0)
            se = own.mean() * np.sqrt(rate * (1.0 - rate) / n)
        else:
            se = terms.std(ddof=1) / np.sqrt(n)
        assert abs(terms.mean() - expected) <= z * se + 1e-12, (cell, terms.mean(), se)
    return len(cells)


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", ["sat", "circuit"])
def test_sequential_sampler_draws_models_with_exact_importance_weights(name, kind):
    """Every draw is a model; the weights are at most 1; the mean weight is an unbiased
    estimate of the WMC and the weighted frequency of each model an unbiased estimate of
    its probability. Checked with z-tests: 4 standard errors for the WMC (two-sided false
    alarm 6e-5) and 4.5 for each model drawn at least 30 times (7e-6 each)."""
    theory = sc.THEORIES[name]()
    probs = sc.probabilities(len(theory.atoms), seed=10)
    all_models, _, wmc = _model_distribution(theory, probs)
    oracle = SatOracle(theory) if kind == "sat" else CircuitOracle(compile_theory(theory))
    n = 6000 if kind == "sat" else 1500
    sample = SequentialModelSampler(oracle).sample(probs, n, np.random.default_rng(11))
    assert not sample.exact and sample.draws == n and len(sample.models) == n
    assert (sample.weights > 0).all() and (sample.weights <= 1 + 1e-12).all()
    assert sc.truth(theory, sample.models).all()
    assert sample.value == pytest.approx(sample.weights.mean())
    assert abs(sample.value - wmc) < 4 * sample.value_se
    index = {m.tobytes(): i for i, m in enumerate(all_models)}
    which = np.array([index[m.tobytes()] for m in sample.models])
    exact_p = sc.world_probability(all_models, probs)
    assert _weighted_frequencies_match(which, sample.weights, exact_p) >= 3
    assert 1.0 <= sample.info["ess"] <= n


def test_sequential_sampler_with_witnesses_needs_at_most_one_call_per_atom():
    theory = sc.roles()
    k = len(theory.atoms)
    oracle = SatOracle(theory, cache=False)
    n = 50
    SequentialModelSampler(oracle).sample(sc.probabilities(k, seed=12), n,
                                          np.random.default_rng(13))
    # one call for the empty world, one for its witness, then per draw at most one
    # consistency call per atom, whose model also serves as the next witness
    assert oracle.stats()["calls"] <= 2 + n * k
    cached = SatOracle(theory)
    SequentialModelSampler(cached).sample(sc.probabilities(k, seed=12), n,
                                          np.random.default_rng(13))
    assert cached.stats()["cache_hits"] > 0
    with pytest.raises(ValueError, match="partial"):
        SequentialModelSampler(ClauseOracle(theory))
    with pytest.raises(ValueError, match="permutation"):
        SequentialModelSampler(cached, order=[0, 0, 1])


def test_sequential_sampler_on_a_subset_samples_the_projected_theory():
    theory = sc.roles()
    n_atoms = len(theory.atoms)
    all_models = sc.models(theory)
    idx = list(range(0, n_atoms, 2))
    atoms = [theory.atoms[i] for i in idx]
    probs = sc.probabilities(len(idx), seed=14)
    sub = sc.all_worlds(len(idx))
    ok = []
    for w in sub:
        partial = np.full(n_atoms, -1, dtype=np.int8)
        partial[idx] = w
        ok.append(sc.extends(all_models, partial))
    ok = np.array(ok)
    target = sc.world_probability(sub, probs) * ok
    n = 6000
    sample = SequentialModelSampler(SatOracle(theory), atoms).sample(
        probs, n, np.random.default_rng(15))
    assert sample.models.shape == (n, len(idx))
    assert abs(sample.value - target.sum()) < 4 * sample.value_se
    index = {w.tobytes(): i for i, w in enumerate(sub)}
    which = np.array([index[m.tobytes()] for m in sample.models])
    assert ok[which].all()                               # only extendable worlds are drawn
    assert _weighted_frequencies_match(which, sample.weights, target) >= 3
    with pytest.raises(ValueError, match="full worlds"):
        RejectionModelSampler(ClauseOracle(theory), atoms)


def test_a_different_atom_order_changes_the_proposal_not_the_target():
    theory = sc.pets()
    probs = sc.probabilities(6, seed=16)
    _, _, wmc = _model_distribution(theory, probs)
    order = [5, 3, 1, 0, 2, 4]
    sample = SequentialModelSampler(SatOracle(theory), order=order).sample(
        probs, 4000, np.random.default_rng(17))
    assert sc.truth(theory, sample.models).all()
    assert abs(sample.value - wmc) < 4 * sample.value_se


# ---------------------------------------------------------------------------
# Degenerate cases of the samplers
# ---------------------------------------------------------------------------


def test_samplers_on_an_unsatisfiable_theory_return_no_model():
    theory = sc.unsatisfiable()
    probs = np.array([0.5, 0.5])
    rng = np.random.default_rng(18)
    for sampler in (CircuitModelSampler(compile_theory(theory)),
                    SequentialModelSampler(SatOracle(theory)),
                    RejectionModelSampler(ClauseOracle(theory), max_tries=500)):
        sample = sampler.sample(probs, 10, rng)
        assert len(sample.models) == 0 and sample.models.shape[1] == 2
        assert sample.value == 0.0


def test_samplers_respect_probabilities_of_zero_and_one():
    theory = sc.pets()
    atoms = theory.atoms
    probs = sc.probabilities(6, seed=19)
    cat_a, dog_a = atoms.index("Cat(a)"), atoms.index("Dog(a)")
    probs[cat_a], probs[dog_a] = 1.0, 0.0
    exact, _ = sc.exact_wmc(theory, probs)
    rng = np.random.default_rng(20)
    for sampler in (CircuitModelSampler(compile_theory(theory)),
                    SequentialModelSampler(SatOracle(theory)),
                    RejectionModelSampler(ClauseOracle(theory))):
        sample = sampler.sample(probs, 500, rng)
        assert len(sample.models) == 500
        assert (sample.models[:, cat_a] == 1).all() and (sample.models[:, dog_a] == 0).all()
        assert sc.truth(theory, sample.models).all()
        if sample.value_se > 0:
            assert abs(sample.value - exact) < 4 * sample.value_se
        else:
            assert sample.value == pytest.approx(exact, rel=1e-10)
    # Cat(a) and Dog(a) both certain: no model has positive probability
    probs[dog_a] = 1.0
    for sampler in (CircuitModelSampler(compile_theory(theory)),
                    SequentialModelSampler(SatOracle(theory)),
                    RejectionModelSampler(ClauseOracle(theory), max_tries=300)):
        sample = sampler.sample(probs, 20, rng)
        assert len(sample.models) == 0 and sample.value == 0.0


def test_rejection_sampler_gives_up_after_max_tries():
    theory = sc.roles()
    probs = np.full(len(theory.atoms), 0.5)
    sampler = RejectionModelSampler(ClauseOracle(theory), max_tries=64, batch=16)
    sample = sampler.sample(probs, 10 ** 6, np.random.default_rng(21))
    assert sample.draws == 64 and not sample.info["complete"]
    assert len(sample.models) < 64
    assert sample.value == pytest.approx(len(sample.models) / 64)


def test_circuit_sampler_restricted_to_atoms_of_a_projected_circuit():
    """On a circuit with atoms quantified out, the sampler reports the other atoms and
    follows the projected distribution (chi-square as above)."""
    from array import array
    from mowl.nesy.circuits.circuit import Circuit
    theory = sc.roles()
    circuit = compile_theory(theory)
    n_atoms = len(theory.atoms)
    idx = list(range(0, n_atoms, 2))
    hidden = [i for i in range(n_atoms) if i not in idx]
    exists = array("i", [0] * (n_atoms + 1))
    for i in hidden:
        exists[i + 1] = 1
    root = circuit.manager.exists_multiple(exists, circuit.root)
    root.ref()
    projected = Circuit(manager=circuit.manager, root=root, atom_order=circuit.atom_order,
                        atom_to_lit=circuit.atom_to_lit)
    atoms = [theory.atoms[i] for i in idx]
    probs = sc.probabilities(len(idx), seed=22)
    all_models = sc.models(theory)
    sub = sc.all_worlds(len(idx))
    target = []
    for w in sub:
        partial = np.full(n_atoms, -1, dtype=np.int8)
        partial[idx] = w
        target.append(sc.extends(all_models, partial))
    target = sc.world_probability(sub, probs) * np.array(target)
    sampler = CircuitModelSampler(projected, atoms)
    n = 20000
    sample = sampler.sample(probs, n, np.random.default_rng(23))
    assert sample.models.shape == (n, len(idx))
    assert sample.value == pytest.approx(target.sum(), rel=1e-10)
    index = {w.tobytes(): i for i, w in enumerate(sub)}
    counts = np.zeros(len(sub))
    for m in sample.models:
        counts[index[m.tobytes()]] += 1
    assert counts[target == 0].sum() == 0
    expected = target / target.sum() * n
    small = expected < 5
    obs = np.append(counts[~small], counts[small].sum())
    exp = np.append(expected[~small], expected[small].sum())
    keep = exp > 0
    statistic = ((obs[keep] - exp[keep]) ** 2 / exp[keep]).sum()
    assert statistic < stats.chi2.ppf(1 - 1e-4, df=keep.sum() - 1)
