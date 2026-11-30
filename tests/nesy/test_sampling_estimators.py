"""Estimators of mowl.nesy.sampling against exact weighted model counting.

The reference is the exact :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer` on the
compiled circuit (value, and gradient by autograd), cross-checked against enumeration.

How the statistical tests are set up (all with fixed seeds):

* *Convergence*: one estimate from many samples must lie within ``z`` reported standard
  errors of the exact number, and the reported standard error must shrink like
  ``1/sqrt(n)``. ``z = 4`` for a single number (two-sided false alarm 6e-5 under
  normality), ``z = 4.5`` when all atoms are tested at once (at most 14 atoms: 1e-4).
* *Unbiasedness*: the mean of ``R`` independent small-sample estimates must lie within
  ``z`` standard errors of the exact number, where the standard error is the standard
  deviation of the ``R`` estimates over ``sqrt(R)`` (it does not rely on the estimator's
  own error report).
* *Honest error report*: the estimator's reported standard error must match the standard
  deviation of repeated estimates, within the sampling error of that comparison.
"""

import numpy as np
import pytest

pytest.importorskip("pysdd")
pytest.importorskip("pysat")
torch = pytest.importorskip("torch")

from mowl.nesy.circuits.circuit import compile_theory  # noqa: E402
from mowl.nesy.circuits.wmc_layer import WmcLayer  # noqa: E402
from mowl.nesy.sampling import (ISED, AtomDistribution, CircuitModelSampler,  # noqa: E402
                                ClauseOracle, ExactEnumeration, ExplanationBound,
                                IndeCateR, RejectionModelSampler, SatOracle,
                                ScoreFunction, SequentialModelSampler, WeightME)

from . import sampling_common as sc  # noqa: E402

THEORY_NAMES = sorted(sc.THEORIES)


class Problem:
    """A theory, probabilities, the exact value and gradients, and the oracle function."""

    def __init__(self, name, seed=0, probs=None):
        self.theory = sc.THEORIES[name]() if isinstance(name, str) else name
        self.k = len(self.theory.atoms)
        self.probs = sc.probabilities(self.k, seed) if probs is None else np.asarray(probs)
        self.circuit = compile_theory(self.theory)
        p = torch.tensor(self.probs, dtype=torch.float64, requires_grad=True)
        wmc = WmcLayer(self.circuit)(p)
        self.value = wmc.item()
        if wmc.requires_grad:
            wmc.backward()
            self.grad = p.grad.numpy().copy()
        else:                                            # a constant circuit
            self.grad = np.zeros(self.k)
        if ((self.probs <= 0) | (self.probs >= 1)).any():
            # The exact layer clamps probabilities into the open interval, which cuts the
            # gradient at an atom that sits exactly at 0 or 1. The partial derivative
            # WMC(x=1) − WMC(x=0) exists there; enumeration gives it.
            value, self.grad = sc.exact_wmc(self.theory, self.probs)
            assert value == pytest.approx(self.value, rel=1e-9, abs=1e-300)
        self.log_grad = self.grad / self.value if self.value > 0 else np.zeros(self.k)
        self.oracle = ClauseOracle(self.theory)
        self.dist = AtomDistribution(self.probs)

    def f(self, worlds):
        return self.oracle.consistent(worlds).astype(float)

    def estimator(self, kind, n):
        if kind == "score-loo":
            return ScoreFunction(n, baseline="loo")
        if kind == "score-none":
            return ScoreFunction(n, baseline="none")
        if kind == "score-const":
            return ScoreFunction(n, baseline=0.3)
        if kind == "indecater":
            return IndeCateR(n)
        if kind == "weightme-circuit":
            return WeightME(CircuitModelSampler(self.circuit), n)
        if kind == "weightme-rejection":
            return WeightME(RejectionModelSampler(self.oracle, max_tries=10 ** 7), n)
        if kind == "weightme-sat":
            return WeightME(SequentialModelSampler(SatOracle(self.theory)), n)
        if kind == "weightme-rb-circuit":
            return WeightME(CircuitModelSampler(self.circuit), n, rao_blackwell=True)
        if kind == "weightme-rb-sat":
            return WeightME(SequentialModelSampler(SatOracle(self.theory)), n,
                            rao_blackwell=True)
        if kind == "ised":
            return ISED(n)
        raise KeyError(kind)


VALUE_AND_GRAD = ["score-loo", "score-none", "score-const", "indecater"]
WEIGHTME = ["weightme-circuit", "weightme-rejection", "weightme-sat"]
WEIGHTME_RB = ["weightme-rb-circuit", "weightme-rb-sat"]


# ---------------------------------------------------------------------------
# The exact reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_enumeration_equals_the_exact_layer(name):
    problem = Problem(name, seed=1)
    value, grad = sc.exact_wmc(problem.theory, problem.probs)
    assert value == pytest.approx(problem.value, rel=1e-10)
    assert grad == pytest.approx(problem.grad, rel=1e-9, abs=1e-12)
    est = ExactEnumeration().estimate(problem.f, problem.dist, None)
    assert est.value == pytest.approx(problem.value, rel=1e-10)
    assert est.gradient() == pytest.approx(problem.grad, rel=1e-9, abs=1e-12)
    assert est.log_gradient() == pytest.approx(problem.log_grad, rel=1e-9, abs=1e-12)
    assert est.value_se == 0.0 and est.estimable.all()
    with pytest.raises(ValueError, match="too many"):
        ExactEnumeration(max_atoms=3).estimate(problem.f, problem.dist, None)


# ---------------------------------------------------------------------------
# Convergence of value and gradient to the exact ones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", VALUE_AND_GRAD)
def test_value_and_gradient_converge_to_exact_wmc(name, kind):
    problem = Problem(name, seed=2)
    n = 40000 if kind != "indecater" else 6000
    est = problem.estimator(kind, n).estimate(problem.f, problem.dist,
                                              np.random.default_rng(3))
    assert est.n_samples == n and est.estimable.all()
    assert 0 < est.value_se < 0.01
    assert abs(est.value - problem.value) < 4 * est.value_se
    assert (est.grad_se > 0).all()
    assert (np.abs(est.grad - problem.grad) < 4.5 * est.grad_se).all()
    # the ratio estimate of the gradient of log WMC converges as well
    # (delta method: the error of the gradient plus the relative error of the value)
    bound = 5 * est.log_gradient_se() + 5 * np.abs(problem.log_grad) * est.value_se / est.value
    assert (np.abs(est.log_gradient() - problem.log_grad) < bound).all()
    # 16 times fewer samples: a 4 times larger standard error (within 25 %)
    small = problem.estimator(kind, n // 16).estimate(problem.f, problem.dist,
                                                      np.random.default_rng(4))
    ratio = np.sqrt((small.grad_se ** 2).mean() / (est.grad_se ** 2).mean())
    assert 3.0 < ratio < 5.0
    assert 3.0 < small.value_se / est.value_se < 5.0


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", WEIGHTME + WEIGHTME_RB)
def test_weightme_gradient_of_log_wmc_converges(name, kind):
    problem = Problem(name, seed=5)
    n = 20000 if kind in ("weightme-circuit", "weightme-rejection") else 8000
    est = problem.estimator(kind, n).estimate(problem.f, problem.dist,
                                              np.random.default_rng(6))
    assert est.estimable.all()
    if kind in WEIGHTME_RB:
        assert 0 < est.n_evaluations <= n * problem.k and est.info["rao_blackwell"]
    else:
        assert est.n_evaluations == 0
    if kind not in WEIGHTME_RB:          # (an atom that is never forced has error 0)
        assert (est.log_grad_se > 0).all()
    assert (np.abs(est.log_grad - problem.log_grad) <= 4.5 * est.log_grad_se + 1e-12).all()
    if kind.endswith("circuit"):
        assert est.value == pytest.approx(problem.value, rel=1e-10) and est.value_se == 0
    else:
        assert abs(est.value - problem.value) < 4 * est.value_se
    # ∇WMC: value times ∇log WMC for exact samplers, the weighted mean for the SAT one
    assert (np.abs(est.gradient() - problem.grad) < 4.5 * est.grad_se + 1e-12).all()
    small = problem.estimator(kind, n // 16).estimate(problem.f, problem.dist,
                                                      np.random.default_rng(7))
    ratio = np.sqrt((small.log_grad_se ** 2).mean() / (est.log_grad_se ** 2).mean())
    assert 3.0 < ratio < 5.0
    if kind.endswith("sat"):
        assert 1 < est.info["ess"] <= n and not est.info["exact_sampler"]


# ---------------------------------------------------------------------------
# Unbiasedness (replications of small-sample estimates)
# ---------------------------------------------------------------------------


def _replicate(problem, kind, n, reps, seed, field):
    rng = np.random.default_rng(seed)
    estimator = problem.estimator(kind, n)
    out = []
    for _ in range(reps):
        est = estimator.estimate(problem.f, problem.dist, rng)
        out.append(np.atleast_1d(getattr(est, field)() if callable(getattr(est, field))
                                 else getattr(est, field)))
    return np.array(out, dtype=np.float64)


def _assert_unbiased(samples, exact, z):
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    assert (se > 0).all()
    assert (np.abs(mean - exact) < z * se).all(), (mean, exact, se)


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", VALUE_AND_GRAD)
def test_score_function_and_indecater_are_unbiased(name, kind):
    problem = Problem(name, seed=8)
    values = _replicate(problem, kind, 8, 3000, 9, "value")
    _assert_unbiased(values, problem.value, 4)
    grads = _replicate(problem, kind, 8, 3000, 10, "grad")
    _assert_unbiased(grads, problem.grad, 4.5)


@pytest.mark.parametrize("name", THEORY_NAMES)
@pytest.mark.parametrize("kind", ["weightme-circuit", "weightme-rejection",
                                  "weightme-rb-circuit"])
def test_weightme_with_an_exact_sampler_is_unbiased_for_the_log_gradient(name, kind):
    """Theorem 5.2 of the WeightME paper, with as few as 2 models per estimate; and the
    same for the Rao-Blackwellised terms."""
    problem = Problem(name, seed=11)
    log_grads = _replicate(problem, kind, 2, 4000, 12, "log_grad")
    _assert_unbiased(log_grads, problem.log_grad, 4.5)


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_rao_blackwellised_weightme_terms(name):
    """The terms are 1/p for an atom the rest of the model forces true, -1/(1-p) for one
    it forces false and 0 for a free one (checked against brute force on the sampled
    models), and the variance of the estimate is not larger than with the plain terms
    (guaranteed; tested with the 8 % relative error of a variance from 300 replications
    as slack)."""
    problem = Problem(name, seed=46)
    sampler = CircuitModelSampler(problem.circuit)
    models = sampler.sample(problem.probs, 6, np.random.default_rng(47)).models
    est = WeightME(sampler, 6, rao_blackwell=True).estimate(
        problem.f, problem.dist, np.random.default_rng(47))
    expected = np.zeros((6, problem.k))
    for r, model in enumerate(models):
        for i in range(problem.k):
            other = model.copy()
            other[i] = 1 - other[i]
            if not sc.truth(problem.theory, other[None, :])[0]:
                expected[r, i] = (1 / problem.probs[i] if model[i] == 1
                                  else -1 / (1 - problem.probs[i]))
    assert est.log_grad == pytest.approx(expected.mean(axis=0), abs=1e-12)
    assert (expected == 0).any() and (expected != 0).any()
    plain = _replicate(problem, "weightme-circuit", 8, 300, 48, "log_grad")
    blackwell = _replicate(problem, "weightme-rb-circuit", 8, 300, 48, "log_grad")
    assert blackwell.var(axis=0, ddof=1).sum() <= 1.25 * plain.var(axis=0, ddof=1).sum()


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_weightme_with_the_sat_sampler_is_unbiased_for_value_and_gradient(name):
    """What the sequential sampler guarantees: the mean weight is unbiased for the WMC
    and the weighted mean of the WeightME terms for ∇WMC (not for ∇log WMC)."""
    problem = Problem(name, seed=13)
    values = _replicate(problem, "weightme-sat", 4, 2500, 14, "value")
    _assert_unbiased(values, problem.value, 4)
    grads = _replicate(problem, "weightme-sat", 4, 2500, 15, "grad")
    _assert_unbiased(grads, problem.grad, 4.5)


def test_the_self_normalised_log_gradient_of_the_sat_sampler_is_biased_at_small_n():
    """The documented limit of the SAT-based sampler: with one model per estimate the
    self-normalised average ignores the weight, so its mean is the mean under the
    proposal, not under P(M)/WMC. That bias is significant here (more than 6 standard
    errors on some atom). With 400 models per estimate it is no longer detectable: the
    mean of 100 estimates is within 4.5 standard errors of the exact gradient."""
    problem = Problem("pets", probs=[0.5, 0.5, 0.9, 0.5, 0.9, 0.5])
    one = _replicate(problem, "weightme-sat", 1, 6000, 16, "log_grad")
    se = one.std(axis=0, ddof=1) / np.sqrt(len(one))
    bias = np.abs(one.mean(axis=0) - problem.log_grad)
    assert (bias > 6 * se).any()
    many = _replicate(problem, "weightme-sat", 400, 100, 17, "log_grad")
    se = many.std(axis=0, ddof=1) / np.sqrt(len(many))
    assert (np.abs(many.mean(axis=0) - problem.log_grad) < 4.5 * se).all()
    assert se.max() < bias.max() / 4            # and the comparison could have seen it


# ---------------------------------------------------------------------------
# The reported standard error is the real one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["score-none", "score-loo", "indecater", "weightme-circuit",
                                  "weightme-sat"])
def test_reported_standard_error_matches_the_spread_of_repeated_estimates(kind):
    """Root mean square of the reported standard errors against the standard deviation
    of 400 repeated estimates (64 samples each). A standard deviation estimated from 400
    values has a relative error of about 1/sqrt(800) = 3.5 %; the reported errors are
    themselves noisy and, for the leave-one-out baseline and the self-normalised
    weights, first-order approximations, so the two must agree within 15 %."""
    problem = Problem("roles", seed=18)
    rng = np.random.default_rng(19)
    estimator = problem.estimator(kind, 64)
    log = kind.startswith("weightme")
    points, reported, value_points, value_reported = [], [], [], []
    for _ in range(400):
        est = estimator.estimate(problem.f, problem.dist, rng)
        points.append(est.log_grad if log else est.grad)
        reported.append(est.log_grad_se if log else est.grad_se)
        value_points.append(est.value)
        value_reported.append(est.value_se)
    spread = np.array(points).std(axis=0, ddof=1)
    rms = np.sqrt((np.array(reported) ** 2).mean(axis=0))
    assert (np.abs(rms / spread - 1.0) < 0.15).all(), rms / spread
    if kind != "weightme-circuit":                       # its value is exact
        v_spread = np.std(value_points, ddof=1)
        v_rms = np.sqrt(np.mean(np.square(value_reported)))
        assert abs(v_rms / v_spread - 1.0) < 0.15


# ---------------------------------------------------------------------------
# Variance comparison: recorded, asserted only where theory guarantees it
# ---------------------------------------------------------------------------


def _total_variance(problem, kind, n, reps, seed):
    """Sum over atoms of the variance of the estimates of ∇WMC and of ∇log WMC, and the
    mean number of oracle evaluations per estimate."""
    rng = np.random.default_rng(seed)
    estimator = problem.estimator(kind, n)
    grads, log_grads, evaluations = [], [], []
    for _ in range(reps):
        est = estimator.estimate(problem.f, problem.dist, rng)
        grads.append(est.gradient())
        log_grads.append(est.log_gradient())
        evaluations.append(est.n_evaluations)
    return (float(np.array(grads).var(axis=0, ddof=1).sum()),
            float(np.array(log_grads).var(axis=0, ddof=1).sum()),
            float(np.mean(evaluations)))


def test_variance_comparison_between_estimators(record_property, capsys):
    """Total variance of the gradient estimate of each estimator at the same number of
    samples (16), in two regimes: an untrained network (probabilities 0.5) and a nearly
    trained one (probabilities 0.97 / 0.03 around a model). The numbers are recorded in
    the test report. Asserted is only what theory guarantees:

    * IndeCateR is a Rao-Blackwellisation of the score function without baseline, so its
      variance for ∇WMC is not larger (same number of samples);
    * IndeCateR has zero variance when all probabilities are 0 or 1;
    * the Rao-Blackwellised WeightME terms do not have a larger variance than the plain
      ones (same sampler).
    """
    theory = sc.roles()
    k = len(theory.atoms)
    model = sc.models(theory)[5]
    regimes = {"untrained p=0.5": np.full(k, 0.5),
               "near a model p=0.97/0.03": np.where(model == 1, 0.97, 0.03)}
    kinds = ["score-none", "score-loo", "indecater", "weightme-circuit",
             "weightme-rb-circuit", "weightme-sat", "weightme-rb-sat", "ised"]
    table = {}
    for regime, probs in regimes.items():
        problem = Problem(theory, probs=probs)
        for kind in kinds:
            var_grad, var_log, evals = _total_variance(problem, kind, 16, 300, 20)
            table[(regime, kind)] = (var_grad, var_log, evals)
            record_property(f"{regime} | {kind}",
                            f"var(grad WMC)={var_grad:.3e} var(grad log WMC)={var_log:.3e} "
                            f"evaluations={evals:.0f}")
        # A sample variance from 300 replications has a relative error of about 8 %;
        # the guaranteed inequality is tested with that slack.
        assert table[(regime, "indecater")][0] <= 1.25 * table[(regime, "score-none")][0]
        assert table[(regime, "weightme-rb-circuit")][1] <= \
            1.25 * table[(regime, "weightme-circuit")][1]
    with capsys.disabled():
        print("\nvariance of gradient estimates, 16 samples, theory 'roles' (14 atoms):")
        for (regime, kind), (vg, vl, ev) in table.items():
            print(f"  {regime:28s} {kind:19s} var(grad WMC)={vg:9.3e} "
                  f"var(grad log WMC)={vl:9.3e} oracle evaluations={ev:6.0f}")
    hard = Problem(theory, probs=model.astype(float))
    var_grad, _, _ = _total_variance(hard, "indecater", 4, 20, 22)
    assert var_grad == 0.0


# ---------------------------------------------------------------------------
# Degenerate cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", VALUE_AND_GRAD + WEIGHTME + ["ised"])
def test_unsatisfiable_theory_gives_zero_value_and_zero_gradient(kind):
    problem = Problem(sc.unsatisfiable(), probs=[0.4, 0.7])
    assert problem.value == pytest.approx(0.0, abs=1e-300)
    if kind == "weightme-rejection":
        estimator = WeightME(RejectionModelSampler(problem.oracle, max_tries=200), 20)
    else:
        estimator = problem.estimator(kind, 20)
    est = estimator.estimate(problem.f, problem.dist, np.random.default_rng(23))
    assert est.value == 0.0
    assert np.isfinite(est.gradient()).all() and (est.log_gradient() == 0).all()
    if kind != "score-const":
        # (a constant baseline b leaves the zero-mean noise −b · score in ∇WMC)
        assert (est.gradient() == 0).all()
    if kind in WEIGHTME:
        assert est.info["no_model"]


def test_no_satisfying_sample_gives_zero_value_and_zero_gradient_not_nan():
    """A satisfiable theory whose WMC is far below 1/n: plain sampling sees no model.
    The honest answer is value 0 and no gradient signal; WeightME still has a gradient."""
    theory = sc.roles()
    k = len(theory.atoms)
    probs = sc.probabilities(k, seed=24)
    # A ⊓ C ⊑ ⊥, and the network is almost certain of both A(a) and C(a)
    probs[theory.atoms.index("A(a)")] = probs[theory.atoms.index("C(a)")] = 1 - 1e-7
    problem = Problem(theory, probs=probs)
    assert 0 < problem.value < 1e-6
    rng = np.random.default_rng(24)
    for kind in ("score-loo", "score-none", "ised"):
        est = problem.estimator(kind, 50).estimate(problem.f, problem.dist, rng)
        assert est.value == 0.0 and (est.gradient() == 0).all()
        assert (est.log_gradient() == 0).all() and np.isfinite(est.gradient()).all()
    est = problem.estimator("weightme-circuit", 2000).estimate(problem.f, problem.dist, rng)
    assert est.value == pytest.approx(problem.value, rel=1e-9)
    assert np.isfinite(est.log_grad).all()
    assert (np.abs(est.log_grad - problem.log_grad) < 4.5 * est.log_grad_se + 1e-9).all()
    assert np.abs(est.log_grad).max() > 1.0
    assert k == 14


@pytest.mark.parametrize("kind", ["score-loo", "score-none", "indecater"])
def test_gradient_at_probabilities_zero_and_one_is_the_conditional_form(kind):
    """At p in {0, 1} the score does not exist; the estimators fall back to
    f(x=1) − f(x=0), which is unbiased for the partial derivative WMC(x=1) − WMC(x=0)
    (reference: enumeration; the exact layer returns 0 there because it clamps)."""
    theory = sc.pets()
    probs = sc.probabilities(6, seed=25)
    probs[theory.atoms.index("Cat(a)")] = 1.0
    probs[theory.atoms.index("Dog(b)")] = 0.0
    problem = Problem(theory, probs=probs)
    assert problem.dist.deterministic.sum() == 2
    grads = _replicate(problem, kind, 8, 3000, 26, "grad")
    mean = grads.mean(axis=0)
    se = grads.std(axis=0, ddof=1) / np.sqrt(len(grads))
    assert (np.abs(mean - problem.grad) < 4.5 * se + 1e-12).all()
    assert np.abs(problem.grad[problem.dist.deterministic]).min() > 0.01   # not trivial
    est = problem.estimator(kind, 8).estimate(problem.f, problem.dist,
                                              np.random.default_rng(27))
    assert est.estimable.all() and np.isfinite(est.grad).all()


@pytest.mark.parametrize("kind", ["weightme-circuit", "weightme-sat"])
def test_weightme_marks_deterministic_atoms_as_not_estimable(kind):
    theory = sc.pets()
    probs = sc.probabilities(6, seed=28)
    i, j = theory.atoms.index("Cat(a)"), theory.atoms.index("Dog(b)")
    probs[i], probs[j] = 1.0, 0.0
    problem = Problem(theory, probs=probs)
    est = problem.estimator(kind, 4000).estimate(problem.f, problem.dist,
                                                 np.random.default_rng(29))
    assert not est.estimable[i] and not est.estimable[j] and est.estimable.sum() == 4
    assert est.log_grad[i] == 0.0 and est.log_grad[j] == 0.0
    free = est.estimable
    # (1e-9: atoms that have the same value in every model are estimated without error)
    assert (np.abs(est.log_grad - problem.log_grad)[free]
            < 4.5 * est.log_grad_se[free] + 1e-9).all()


def test_all_probabilities_zero_or_one():
    theory = sc.pets()
    model = sc.models(theory)[3]
    for world, expected in ((model, 1.0), (np.ones(6, dtype=np.int8), 0.0)):
        problem = Problem(theory, probs=world.astype(float))
        for kind in ("score-loo", "indecater"):
            est = problem.estimator(kind, 5).estimate(problem.f, problem.dist,
                                                      np.random.default_rng(30))
            assert est.value == expected and est.value_se == 0.0
            assert est.grad == pytest.approx(problem.grad, abs=1e-12)
            assert (est.grad_se == 0).all()


def test_gradient_mask_skips_atoms():
    problem = Problem("pets", seed=31)
    mask = np.array([True, False, True, False, True, False])
    for kind in VALUE_AND_GRAD + ["weightme-circuit", "ised"]:
        est = problem.estimator(kind, 50).estimate(problem.f, problem.dist,
                                                   np.random.default_rng(32), grad_mask=mask)
        assert (est.gradient()[~mask] == 0).all() and not est.estimable[~mask].any()
    full = problem.estimator("indecater", 50).estimate(problem.f, problem.dist,
                                                       np.random.default_rng(33))
    part = problem.estimator("indecater", 50).estimate(problem.f, problem.dist,
                                                       np.random.default_rng(33),
                                                       grad_mask=mask)
    assert part.n_evaluations < full.n_evaluations
    assert part.grad[mask] == pytest.approx(full.grad[mask])


def test_estimator_arguments_are_checked():
    with pytest.raises(ValueError):
        ScoreFunction(10, baseline="median")
    with pytest.raises(ValueError):
        ISED(10, semiring="max-plus")
    with pytest.raises(ValueError):
        ISED(10, normalize="l3")
    with pytest.raises(ValueError):
        AtomDistribution([0.2, 1.3])
    with pytest.raises(ValueError, match="sum to"):
        AtomDistribution([0.2, 0.3, 0.9], groups=[[0, 1]])
    with pytest.raises(ValueError, match="disjoint"):
        AtomDistribution([0.5, 0.5, 0.5], groups=[[0, 1], [1, 2]])
    problem = Problem("pets", seed=34)
    sampler = CircuitModelSampler(problem.circuit)
    with pytest.raises(ValueError, match="other atoms"):
        WeightME(sampler).bind(list(reversed(problem.theory.atoms)))
    grouped = AtomDistribution([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], groups=[[0, 1]])
    with pytest.raises(ValueError, match="Bernoulli"):
        WeightME(sampler).estimate(problem.f, grouped, np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Categorical groups
# ---------------------------------------------------------------------------


def _categorical_reference(theory, probs, groups):
    """Value and gradient (free-parameter convention) by torch autograd over an explicit
    enumeration of the one-hot worlds."""
    dist = AtomDistribution(probs, groups)
    worlds, _ = dist.enumerate()
    sat = torch.tensor(sc.truth(theory, worlds), dtype=torch.float64)
    p = torch.tensor(probs, dtype=torch.float64, requires_grad=True)
    grouped = {i for g in groups for i in g}
    total = torch.zeros((), dtype=torch.float64)
    for w, s in zip(worlds, sat):
        term = s.clone()
        for i, v in enumerate(w):
            if i in grouped:
                if v == 1:
                    term = term * p[i]
            else:
                term = term * (p[i] if v == 1 else 1 - p[i])
        total = total + term
    total.backward()
    return total.item(), p.grad.numpy().copy(), dist


def _digits_theory():
    """One individual, three mutually exclusive leaf classes and two super classes:
    D0 ⊑ Even, D1 ⊑ Odd, D2 ⊑ Even, Even ⊓ Odd ⊑ ⊥."""
    from mowl.nesy.moose import BOTTOM, NF1, NF2
    from mowl.nesy.sampling import ground_moose_axioms
    return ground_moose_axioms([NF1("D0", "Even"), NF1("D1", "Odd"), NF1("D2", "Even"),
                                NF2("Even", "Odd", BOTTOM)], ["x"]).theory


def test_categorical_groups_exact_and_unbiased():
    theory = _digits_theory()
    atoms = theory.atoms
    group = [atoms.index(f"D{i}(x)") for i in range(3)]
    probs = np.zeros(len(atoms))
    probs[group] = [0.5, 0.3, 0.2]
    probs[atoms.index("Even(x)")], probs[atoms.index("Odd(x)")] = 0.6, 0.35
    value, grad, dist = _categorical_reference(theory, probs, [group])
    oracle = ClauseOracle(theory)

    def f(worlds):
        return oracle.consistent(worlds).astype(float)

    # hand value: D0 or D2 with Even and not Odd, or D1 with Odd and not Even
    assert value == pytest.approx(0.7 * 0.6 * 0.65 + 0.3 * 0.35 * 0.4)
    exact = ExactEnumeration().estimate(f, dist, None)
    assert exact.value == pytest.approx(value, rel=1e-12)
    assert exact.grad == pytest.approx(grad, rel=1e-10, abs=1e-12)
    sample = dist.sample(2000, np.random.default_rng(35))
    assert (sample[:, group].sum(axis=1) == 1).all()
    assert abs(sample[:, group[0]].mean() - 0.5) < 4 * np.sqrt(0.25 / 2000)
    for estimator in (ScoreFunction(8, "loo"), ScoreFunction(8, "none"), IndeCateR(8)):
        rng = np.random.default_rng(36)
        ests = [estimator.estimate(f, dist, rng) for _ in range(3000)]
        _assert_unbiased(np.array([[e.value] for e in ests]), value, 4)
        grads = np.array([e.grad for e in ests])
        mean = grads.mean(axis=0)
        se = grads.std(axis=0, ddof=1) / np.sqrt(len(grads))
        assert (np.abs(mean - grad) < 4.5 * se + 1e-12).all(), type(estimator).__name__
    # a member at probability 0: its gradient entry is E[f | the group takes that value]
    probs[group] = [0.6, 0.4, 0.0]
    value, grad, dist = _categorical_reference(theory, probs, [group])
    assert dist.deterministic[group[2]] and abs(grad[group[2]]) > 0.1
    for estimator in (ScoreFunction(8, "loo"), IndeCateR(8)):
        rng = np.random.default_rng(37)
        grads = np.array([estimator.estimate(f, dist, rng).grad for _ in range(3000)])
        se = grads.std(axis=0, ddof=1) / np.sqrt(len(grads))
        assert (np.abs(grads.mean(axis=0) - grad) < 4.5 * se + 1e-12).all()


# ---------------------------------------------------------------------------
# ISED and the explanation bound: what they compute, and that they are biased
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("semiring,normalize", [("add-mult", "l1"), ("add-mult", "l2"),
                                                ("min-max", "l1"), ("min-max", "l2")])
def test_ised_is_the_derivative_of_its_aggregation_formula(semiring, normalize):
    """Recompute the ISED aggregate with torch on the same sampled worlds and compare the
    value and the autograd gradient."""
    problem = Problem("pets", seed=38)
    n = 40
    est = ISED(n, semiring, normalize).estimate(problem.f, problem.dist,
                                                np.random.default_rng(39))
    worlds = problem.dist.sample(n, np.random.default_rng(39))
    sat = torch.tensor(problem.f(worlds)) > 0.5
    assert 0 < sat.sum() < n
    p = torch.tensor(problem.probs, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(worlds, dtype=torch.float64)
    factors = torch.where(w == 1, p, 1 - p)
    if semiring == "add-mult":
        weight = factors.prod(dim=1)
        a, b = weight[sat].sum(), weight[~sat].sum()
    else:
        weight = factors.min(dim=1).values
        a, b = weight[sat].max(), weight[~sat].max()
    out = a / (a + b) if normalize == "l1" else a / torch.sqrt(a * a + b * b)
    out.backward()
    assert est.value == pytest.approx(out.item(), rel=1e-10)
    assert est.grad == pytest.approx(p.grad.numpy(), rel=1e-8, abs=1e-12)
    assert est.info["satisfying_samples"] == int(sat.sum())


def test_ised_is_biased_and_converges_to_its_own_limit():
    """The add-mult/L1 estimate converges to E[p(w) f(w)] / E[p(w)], not to the WMC. The
    limit is computed by enumeration; the difference from the WMC is recorded and must be
    larger than the estimate's error, the direction of the gradient must still agree
    with the exact gradient."""
    problem = Problem("pets", seed=40)
    worlds = sc.all_worlds(6)
    pw = sc.world_probability(worlds, problem.probs)
    sat = sc.truth(problem.theory, worlds)
    limit = (pw ** 2 * sat).sum() / (pw ** 2).sum()
    est = ISED(40000).estimate(problem.f, problem.dist, np.random.default_rng(41))
    assert abs(est.value - limit) < 4 * est.value_se
    assert abs(limit - problem.value) > 10 * est.value_se
    cosine = est.grad @ problem.grad / np.linalg.norm(est.grad) / np.linalg.norm(problem.grad)
    assert cosine > 0.5


@pytest.mark.parametrize("name", THEORY_NAMES)
def test_explanation_bound_is_a_lower_bound_and_exact_with_all_models(name):
    problem = Problem(name, seed=42)
    n_models = len(sc.models(problem.theory))
    sampler = CircuitModelSampler(problem.circuit)
    few = ExplanationBound(sampler, 3).estimate(problem.f, problem.dist,
                                                np.random.default_rng(43))
    assert 0 < few.value < problem.value and few.info["explanations"] <= 3
    # the gradient is the exact derivative of the sum over the sampled explanations
    models = np.unique(sampler.sample(problem.probs, 3, np.random.default_rng(43)).models,
                       axis=0)
    p = torch.tensor(problem.probs, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(models, dtype=torch.float64)
    bound = torch.where(w == 1, p, 1 - p).prod(dim=1).sum()
    bound.backward()
    assert few.value == pytest.approx(bound.item(), rel=1e-10)
    assert few.gradient() == pytest.approx(p.grad.numpy(), rel=1e-8, abs=1e-12)
    # with every model sampled the bound is the WMC and the gradient is exact
    # (under uniform probabilities every model is equally likely: 60 draws per model
    # miss one with probability below n_models * exp(-60))
    if n_models <= 200:
        uniform = Problem(problem.theory, probs=np.full(problem.k, 0.5))
        everything = ExplanationBound(CircuitModelSampler(uniform.circuit), 60 * n_models)
        est = everything.estimate(uniform.f, uniform.dist, np.random.default_rng(44))
        assert est.info["explanations"] == n_models
        assert est.value == pytest.approx(uniform.value, rel=1e-10)
        assert est.gradient() == pytest.approx(uniform.grad, rel=1e-8, abs=1e-12)
    # and with the SAT sampler
    sat = ExplanationBound(SequentialModelSampler(SatOracle(problem.theory)), 5)
    est = sat.estimate(problem.f, problem.dist, np.random.default_rng(45))
    assert 0 < est.value <= problem.value * (1 + 1e-12)
