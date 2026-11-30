"""Estimators of a probability and of its gradient from samples.

The quantity is ``P = E_{w ~ p}[f(w)]`` for a black-box function ``f`` of a world (in
this package ``f`` is an oracle's answer: 1 if the world is consistent with the theory)
and the product distribution ``p`` of the atoms
(:class:`~mowl.nesy.sampling.distribution.AtomDistribution`). An estimator returns an
:class:`Estimate`: the value, the gradient with respect to the atom probabilities, and
the standard error of both.

================================  =========  ===================  ==========================
Estimator                         Value      Gradient             Evaluations of ``f``
================================  =========  ===================  ==========================
:class:`ExactEnumeration`         exact      exact                all worlds
:class:`ScoreFunction`            unbiased   unbiased             ``n``
:class:`IndeCateR`                unbiased   unbiased             ``n · (atoms + 1)``
:class:`WeightME`                 sampler's  unbiased ``∇ log P``  none (a model sampler)
:class:`ISED`                     biased     biased               ``n``
:class:`ExplanationBound`         lower bd.  biased               none (a model sampler)
================================  =========  ===================  ==========================

"Unbiased" for WeightME holds with an exact model sampler; see the class for what holds
with the sequential (SAT) sampler. Which estimator has the lower variance depends on the
probabilities: the score function and IndeCateR need worlds that satisfy the theory to
turn up among plain samples (few do while the network is untrained and the theory is
tight), WeightME does not, and IndeCateR has zero variance when the probabilities are 0
or 1 while WeightME is best when they are near 1/2 (Maene, Derkinderen and De Raedt,
"On the Hardness of Probabilistic Neurosymbolic Learning", ICML 2024).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .distribution import AtomDistribution

WorldFunction = Callable[[np.ndarray], np.ndarray]


@dataclass
class Estimate:
    """Result of an estimator for one vector of atom probabilities.

    :ivar value: Estimate of ``P`` (``nan`` if the estimator has none).
    :ivar value_se: Standard error of ``value`` (0 if exact, ``nan`` if not available).
    :ivar grad: Estimate of ``∂P/∂p``, shape ``(k,)``, or ``None``.
    :ivar grad_se: Its standard error per atom.
    :ivar log_grad: Estimate of ``∂ log P/∂p`` when the estimator targets it directly
        (WeightME), else ``None``; use :meth:`log_gradient`.
    :ivar log_grad_se: Its standard error per atom.
    :ivar estimable: Per atom, whether the gradient entry was estimated. Entries that
        were not (outside the requested mask, or impossible for this estimator at a
        probability of 0 or 1) are 0.
    :ivar n_samples: Worlds or models drawn.
    :ivar n_evaluations: Distinct worlds passed to ``f``.
    :ivar log_value: Logarithm of ``value`` where the estimator has it directly (model
        samplers on large theories, where ``value`` itself underflows to 0); else
        ``None``.
    :ivar info: Estimator-specific numbers (for example the effective sample size).
    """

    value: float
    value_se: float
    grad: np.ndarray | None
    grad_se: np.ndarray | None
    estimable: np.ndarray
    n_samples: int
    n_evaluations: int
    log_grad: np.ndarray | None = None
    log_grad_se: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    log_value: float | None = None

    def log_of_value(self) -> float:
        """``log(value)``, ``-inf`` for a value of 0."""
        if self.log_value is not None:
            return float(self.log_value)
        return float(np.log(self.value)) if self.value > 0.0 else float("-inf")

    def gradient(self) -> np.ndarray:
        """``∂P/∂p`` (from ``log_grad · value`` if only that was estimated)."""
        if self.grad is not None:
            return self.grad
        if not np.isfinite(self.value):
            raise ValueError("This estimate has a gradient of log P but no value of P.")
        return self.log_grad * self.value

    def log_gradient(self) -> np.ndarray:
        """``∂ log P/∂p``: the direct estimate if there is one, else ``grad / value``
        (a ratio of two estimates: consistent, not unbiased). Zero when the value is 0,
        that is when no sampled world satisfied the theory: there is no signal then."""
        if self.log_grad is not None:
            return self.log_grad
        if not self.value > 0.0:
            return np.zeros_like(self.grad)
        return self.grad / self.value

    def log_gradient_se(self) -> np.ndarray:
        """Standard error of :meth:`log_gradient` (first order: the error of the value
        in the ratio is ignored)."""
        if self.log_grad is not None:
            return self.log_grad_se
        if not self.value > 0.0 or self.grad_se is None:
            return np.full_like(self.grad, np.nan)
        return self.grad_se / self.value


def _se(terms: np.ndarray) -> np.ndarray:
    """Standard error of the mean over axis 0."""
    n = terms.shape[0]
    if n < 2:
        return np.full(terms.shape[1:], np.nan)
    return terms.std(axis=0, ddof=1) / np.sqrt(n)


def _mask(dist: AtomDistribution, grad_mask) -> np.ndarray:
    if grad_mask is None:
        return np.ones(dist.k, dtype=bool)
    return np.asarray(grad_mask, dtype=bool)


class _Evaluator:
    """Evaluate ``f`` on many worlds once per distinct world and count them."""

    def __init__(self, f: WorldFunction):
        self.f = f
        self.n = 0

    def __call__(self, worlds: np.ndarray) -> np.ndarray:
        if len(worlds) == 0:
            return np.zeros(0)
        unique, inverse = np.unique(worlds, axis=0, return_inverse=True)
        self.n += len(unique)
        return np.asarray(self.f(unique), dtype=np.float64)[np.asarray(inverse).reshape(-1)]


def _conditional_terms(evaluate: _Evaluator, dist: AtomDistribution, worlds: np.ndarray,
                       values: np.ndarray, atoms) -> dict:
    """For each atom ``i`` in ``atoms`` the per-sample terms whose mean is the exact
    conditional form of the gradient given the other atoms: ``f(w, xᵢ=1) − f(w, xᵢ=0)``
    for a Bernoulli atom, ``f(w, group = i)`` for a group member. ``values`` holds
    ``f(worlds)``, so that only the changed worlds are evaluated."""
    n = worlds.shape[0]
    changed, where = [], []
    for i in atoms:
        if dist.group_of[i] >= 0:
            rows = np.flatnonzero(worlds[:, i] != 1)
            changed.append(dist.with_atom(worlds[rows], i, 1))
        else:
            rows = np.arange(n)
            flipped = worlds.copy()
            flipped[:, i] = 1 - flipped[:, i]
            changed.append(flipped)
        where.append(rows)
    results = evaluate(np.concatenate(changed)) if changed else np.zeros(0)
    terms, offset = {}, 0
    for i, rows in zip(atoms, where):
        other = results[offset:offset + len(rows)]
        offset += len(rows)
        if dist.group_of[i] >= 0:
            t = values.copy()
            t[rows] = other
        else:
            sign = 2.0 * worlds[:, i] - 1.0
            t = sign * (values - other)
        terms[int(i)] = t
    return terms


class Estimator:
    """Interface: ``estimate(f, dist, rng, grad_mask=None) -> Estimate``.

    :param f: Maps worlds ``(m, k)`` to values ``(m,)`` in ``[0, 1]``.
    :param dist: The distribution of the ``k`` atoms.
    :param rng: A :class:`numpy.random.Generator`.
    :param grad_mask: Optional bool mask of the atoms whose gradient is wanted (the
        others, for example atoms clamped by evidence, are skipped).
    """

    name = "estimator"
    supports_groups = True
    uses_function = True
    """Whether the estimator evaluates ``f``. Estimators that sample models of a fixed
    theory instead (WeightME, the explanation bound) do not, and can therefore not
    estimate anything but the probability of that theory."""

    def estimate(self, f: WorldFunction, dist: AtomDistribution, rng: np.random.Generator,
                 grad_mask=None) -> Estimate:
        raise NotImplementedError

    def bind(self, atoms) -> None:
        """Called by the loss with the names of the sampled atoms; estimators that
        carry a model sampler check that it samples the same atoms."""


class ExactEnumeration(Estimator):
    """All worlds: the exact value and gradient, for tests and very small problems.

    :param max_atoms: Refuse above this number of atoms.
    """

    name = "exact-enumeration"

    def __init__(self, max_atoms: int = 20):
        self.max_atoms = int(max_atoms)

    def estimate(self, f, dist, rng=None, grad_mask=None) -> Estimate:
        if dist.k > self.max_atoms:
            raise ValueError(f"{dist.k} atoms are too many to enumerate.")
        mask = _mask(dist, grad_mask)
        # Enumerate the full 0/1 frame of the Bernoulli atoms even at probability 0 or 1:
        # the gradient needs the worlds on the other side.
        worlds, weights = dist.enumerate()
        values = np.asarray(f(worlds), dtype=np.float64)
        value = float(weights @ values)
        grad = np.zeros(dist.k)
        for i in np.flatnonzero(mask):
            if dist.group_of[i] >= 0:
                g = dist.groups[dist.group_of[i]]
                others = dist._factors(worlds)
                others[:, g] = 1.0
                grad[i] = float((np.prod(others, axis=1) * values)[worlds[:, i] == 1].sum())
            else:
                others = dist._factors(worlds)
                others[:, i] = 1.0
                w = np.prod(others, axis=1) * values
                grad[i] = float(w[worlds[:, i] == 1].sum() - w[worlds[:, i] == 0].sum())
        return Estimate(value, 0.0, grad, np.zeros(dist.k), mask.copy(), len(worlds),
                        len(worlds))


class ScoreFunction(Estimator):
    """The score-function (REINFORCE) estimator with a baseline.

    ``∇P = E[(f(w) − b) ∇ log p(w)]``, from ``n`` sampled worlds. Unbiased for the value
    and for the gradient with each of the baselines:

    * ``"loo"`` (default): for sample ``j`` the mean of ``f`` over the other samples
      (leave-one-out, as in RLOO);
    * ``"none"``: no baseline;
    * a number: that constant.

    At an atom with probability 0 or 1 the score does not exist; the gradient entry is
    then estimated in its conditional form ``f(w, xᵢ=1) − f(w, xᵢ=0)`` on the same
    samples (one more evaluation per sample and such atom).

    The standard error of the gradient is the standard deviation of the per-sample terms
    over ``√n``; with the leave-one-out baseline the terms are weakly dependent and this
    is an approximation.

    :param n_samples: Worlds per estimate.
    :param baseline: See above.
    """

    name = "score-function"

    def __init__(self, n_samples: int = 100, baseline="loo"):
        if not (baseline in ("loo", "none") or isinstance(baseline, (int, float))):
            raise ValueError("baseline must be 'loo', 'none' or a number.")
        self.n_samples = int(n_samples)
        self.baseline = baseline

    def estimate(self, f, dist, rng, grad_mask=None) -> Estimate:
        mask = _mask(dist, grad_mask)
        n = self.n_samples
        evaluate = _Evaluator(f)
        worlds = dist.sample(n, rng)
        values = evaluate(worlds)
        if self.baseline == "loo":
            b = (values.sum() - values) / (n - 1) if n > 1 else np.zeros(n)
        elif self.baseline == "none":
            b = np.zeros(n)
        else:
            b = np.full(n, float(self.baseline))
        terms = (values - b)[:, None] * dist.score(worlds) + b[:, None] * dist.score_mean
        fixed = np.flatnonzero(dist.deterministic & mask)
        for i, t in _conditional_terms(evaluate, dist, worlds, values, fixed).items():
            terms[:, i] = t
        terms[:, ~mask] = 0.0
        return Estimate(float(values.mean()), float(_se(values)), terms.mean(axis=0),
                        _se(terms), mask.copy(), n, evaluate.n)


class IndeCateR(Estimator):
    """IndeCateR, the CatLog-derivative estimator for independent variables (De Smet,
    Sansone and Zuidberg Dos Martires, NeurIPS 2023).

    For every variable the sum over its values is carried out explicitly and only the
    other variables are sampled: for a Bernoulli atom the gradient entry is the mean of
    ``f(w, xᵢ=1) − f(w, xᵢ=0)``, for a member of a categorical group the mean of
    ``f(w, group = i)``. Unbiased, a Rao-Blackwellisation of the score function, exact at
    probabilities 0 and 1. The same ``n`` sampled worlds are used for every atom (the
    paper allows separate ones), so an estimate costs at most ``n · (atoms + 1)``
    evaluations of ``f``, fewer when changed worlds coincide.

    :param n_samples: Worlds per estimate.
    """

    name = "indecater"

    def __init__(self, n_samples: int = 10):
        self.n_samples = int(n_samples)

    def estimate(self, f, dist, rng, grad_mask=None) -> Estimate:
        mask = _mask(dist, grad_mask)
        n = self.n_samples
        evaluate = _Evaluator(f)
        worlds = dist.sample(n, rng)
        values = evaluate(worlds)
        terms = np.zeros((n, dist.k))
        wanted = np.flatnonzero(mask)
        for i, t in _conditional_terms(evaluate, dist, worlds, values, wanted).items():
            terms[:, i] = t
        return Estimate(float(values.mean()), float(_se(values)), terms.mean(axis=0),
                        _se(terms), mask.copy(), n, evaluate.n)


class ISED(Estimator):
    """An ISED-style estimator: infer, sample, estimate, descend (Solko-Breslin et al.,
    "Data-Efficient Learning with Neural Programs", NeurIPS 2024).

    ``n`` worlds are sampled and the oracle is run on each. The estimate aggregates, per
    oracle output, the probabilities of the sampled worlds that produced it, and
    normalises: with the add-mult semiring and outputs "consistent" / "inconsistent",

    .. math::
        \\hat P = \\frac{\\sum_{j: f(w_j)=1} p(w_j)}{\\sum_j p(w_j)}

    which is differentiable in the atom probabilities through ``p(w_j)``; that derivative
    is the gradient. With the min-max semiring the product ``p(w_j)`` is replaced by the
    smallest factor and the sum by the maximum.

    **This estimator is biased**, for the value and for the gradient, and does not
    converge to the exact ones with more samples: worlds are drawn in proportion to
    ``p(w)`` and weighted by ``p(w)`` again, so the limit is
    ``E[p(w) f(w)] / E[p(w)]``. It is included because it is what the paper does and
    because it only needs to *run* the oracle; its direction is usually good enough to
    train (the paper's claim), which the tests record without relying on it.

    Deviations from the paper: the output space here is binary and the result is used as
    an estimate of ``P`` (the paper feeds the normalised vector to a loss against the
    label); the default normalisation is L1, which makes the two outputs sum to one
    (``normalize="l2"`` gives the paper's L2 normalisation).

    :param n_samples: Worlds per estimate.
    :param semiring: ``"add-mult"`` or ``"min-max"``.
    :param normalize: ``"l1"`` or ``"l2"``.
    """

    name = "ised"

    def __init__(self, n_samples: int = 100, semiring: str = "add-mult",
                 normalize: str = "l1"):
        if semiring not in ("add-mult", "min-max"):
            raise ValueError("semiring must be 'add-mult' or 'min-max'.")
        if normalize not in ("l1", "l2"):
            raise ValueError("normalize must be 'l1' or 'l2'.")
        self.n_samples = int(n_samples)
        self.semiring = semiring
        self.normalize = normalize

    def _combine(self, a: float, b: float, da: np.ndarray, db: np.ndarray):
        """Normalised weight of the first output and its derivative."""
        if a + b <= 0.0:
            return 0.0, np.zeros_like(da)
        if self.normalize == "l1":
            total = a + b
            return a / total, (b * da - a * db) / total ** 2
        norm = np.sqrt(a * a + b * b)
        return a / norm, b * (b * da - a * db) / norm ** 3

    def estimate(self, f, dist, rng, grad_mask=None) -> Estimate:
        mask = _mask(dist, grad_mask)
        n = self.n_samples
        evaluate = _Evaluator(f)
        worlds = dist.sample(n, rng)
        sat = evaluate(worlds) > 0.5
        estimable = mask & ~dist.deterministic
        info = {"satisfying_samples": int(sat.sum())}
        value_se, grad_se = float("nan"), np.full(dist.k, np.nan)
        if self.semiring == "add-mult":
            log_p = dist.log_prob(worlds)
            a_j = np.exp(log_p - log_p.max())
            a_j = a_j / a_j.sum()                       # p(w_j) up to a common factor
            score = dist.score(worlds)
            a, b = float(a_j[sat].sum()), float(a_j[~sat].sum())
            da = (a_j[sat, None] * score[sat]).sum(axis=0)
            db = (a_j[~sat, None] * score[~sat]).sum(axis=0)
            value, grad = self._combine(a, b, da, db)
            if self.normalize == "l1":                  # delta method for the ratio
                resid = sat.astype(np.float64) - value
                value_se = float(np.sqrt((a_j ** 2 * resid ** 2).sum()))
                grad_se = np.sqrt((a_j[:, None] ** 2
                                   * (resid[:, None] * score - grad) ** 2).sum(axis=0))
        else:
            factors = dist._factors(worlds)
            smallest = factors.argmin(axis=1)
            m_j = factors[np.arange(n), smallest]
            sign = np.where((worlds[np.arange(n), smallest] == 1), 1.0, -1.0)

            def best(rows):
                d = np.zeros(dist.k)
                if len(rows) == 0:
                    return 0.0, d
                j = rows[int(np.argmax(m_j[rows]))]
                d[smallest[j]] = sign[j]
                return float(m_j[j]), d

            a, da = best(np.flatnonzero(sat))
            b, db = best(np.flatnonzero(~sat))
            value, grad = self._combine(a, b, da, db)
        grad = np.where(estimable, grad, 0.0)
        return Estimate(float(value), value_se, grad, grad_se, estimable, n, evaluate.n,
                        info=info)


class WeightME(Estimator):
    """WeightME, the weighted model estimator (Maene, Derkinderen and De Raedt, ICML
    2024): the gradient of ``log WMC`` from samples of *models* of the theory,

    .. math::
        \\frac{\\partial \\log WMC}{\\partial p_x} =
        E_M\\left[\\frac{1(x \\in M)}{p_x} - \\frac{1(x \\notin M)}{1 - p_x}\\right]

    with ``M`` drawn from ``P(M) / WMC``. No world that violates the theory is ever
    looked at, so the estimator works when the WMC is far too small for plain sampling.
    It does not use ``f``; the theory is the one of its model sampler.

    * With an exact sampler (:class:`~mowl.nesy.sampling.samplers.CircuitModelSampler`,
      :class:`~mowl.nesy.sampling.samplers.RejectionModelSampler`) the estimate of
      ``∇ log WMC`` is unbiased, as in the paper (Theorem 5.2).
    * With :class:`~mowl.nesy.sampling.samplers.SequentialModelSampler` the models carry
      importance weights ``u``. ``∇ log WMC`` is then the self-normalised average, which
      is consistent with a bias of order ``1/n``, not unbiased; the value (mean of ``u``)
      and ``∇WMC`` (mean of ``u`` times the term above) are unbiased. The paper's
      ``(ε, δ)`` guarantee is for a hashing-based approximate sampler and does not
      transfer.

    The paper assumes probabilities strictly between 0 and 1. At an atom with probability
    0 or 1 the formula is undefined and models carry no information about the other
    value; the gradient entry is 0 and is marked not estimable.

    Categorical groups are not supported.

    **Rao-Blackwellised terms** (``rao_blackwell=True``, not in the paper). The term of
    atom ``x`` for a model ``M`` is replaced by its expectation given the other atoms of
    ``M``: ``1/p_x`` if ``M`` stops being a model when ``x`` is made false (``x`` is
    forced true by the rest), ``-1/(1 - p_x)`` if ``x`` is forced false, and 0 if both
    values of ``x`` give a model. The expectation is the same, the variance is never
    larger. It costs one evaluation of ``f`` per model and atom, on the world with that
    atom flipped (``f`` must be the consistency check of the sampler's theory, as it is
    in :class:`~mowl.nesy.sampling.layer.SamplingWmc`).

    :param sampler: A model sampler (``sample(probs, n, rng) -> ModelSample``).
    :param n_samples: Models per estimate.
    :param value: Optional other estimator used only for the value of ``P`` when the
        sampler does not provide one.
    :param rao_blackwell: See above.
    """

    name = "weightme"
    supports_groups = False
    uses_function = False

    def __init__(self, sampler, n_samples: int = 100, value: Estimator | None = None,
                 rao_blackwell: bool = False):
        self.sampler = sampler
        self.n_samples = int(n_samples)
        self.value = value
        self.rao_blackwell = bool(rao_blackwell)

    def bind(self, atoms) -> None:
        if list(self.sampler.atoms) != list(atoms):
            raise ValueError("The model sampler of WeightME samples other atoms (or "
                             "another order) than the loss; build both on the same "
                             "atoms.")

    def estimate(self, f, dist, rng, grad_mask=None) -> Estimate:
        if dist.groups:
            raise ValueError("WeightME is defined for independent Bernoulli atoms.")
        mask = _mask(dist, grad_mask)
        estimable = mask & ~dist.deterministic
        sample = self.sampler.sample(dist.probs, self.n_samples, rng)
        value, value_se, evaluations = sample.value, sample.value_se, 0
        if not np.isfinite(value) and self.value is not None:
            other = self.value.estimate(f, dist, rng, grad_mask=np.zeros(dist.k, bool))
            value, value_se, evaluations = other.value, other.value_se, other.n_evaluations
        models = sample.models
        info = dict(sample.info, models=len(models), exact_sampler=sample.exact)
        zeros = np.zeros(dist.k)
        if len(models) == 0:
            info["no_model"] = True
            return Estimate(0.0 if not np.isfinite(value) else value, value_se, zeros,
                            zeros.copy(), estimable, sample.draws, evaluations,
                            log_grad=zeros.copy(), log_grad_se=np.full(dist.k, np.nan),
                            info=info)
        terms = dist.score(models)                       # the WeightME term per model
        terms[:, ~estimable] = 0.0
        if self.rao_blackwell:
            # zero where the model stays a model with the atom flipped
            evaluate = _Evaluator(f)
            wanted = np.flatnonzero(estimable)
            flipped = np.repeat(models, len(wanted), axis=0)
            rows = np.arange(len(flipped))
            columns = np.tile(wanted, len(models))
            flipped[rows, columns] = 1 - flipped[rows, columns]
            free = evaluate(flipped).reshape(len(models), len(wanted)) > 0.5
            terms[:, wanted] = np.where(free, 0.0, terms[:, wanted])
            evaluations += evaluate.n
            info["rao_blackwell"] = True
        if sample.weights is None:
            log_grad, log_grad_se = terms.mean(axis=0), _se(terms)
            grad = log_grad * value if np.isfinite(value) else None
            grad_se = log_grad_se * value if np.isfinite(value) else None
        else:
            # Importance weights, used through their logarithms. With ``share`` the
            # normalised weights: ∇log WMC = Σ share · term (self-normalised), and the
            # unbiased ∇WMC = mean(weight · term) = value · Σ share · term.
            log_w = (sample.log_weights if sample.log_weights is not None
                     else np.log(sample.weights))
            share = np.exp(log_w - log_w.max())
            share = share / share.sum()
            log_grad = share @ terms
            log_grad_se = np.sqrt((share[:, None] ** 2 * (terms - log_grad) ** 2).sum(axis=0))
            padded = np.zeros((sample.draws, dist.k))
            padded[:len(models)] = sample.draws * share[:, None] * terms
            grad, grad_se = value * log_grad, value * _se(padded)
            info["ess"] = float(1.0 / (share ** 2).sum())
        return Estimate(float(value), float(value_se), grad, grad_se, estimable,
                        sample.draws, evaluations, log_grad=log_grad,
                        log_grad_se=log_grad_se, info=info, log_value=sample.log_value)


class ExplanationBound(Estimator):
    """An EXAL-style lower bound from sampled explanations (Verreet, De Smet, De Raedt
    and Sansone, "EXPLAIN, AGREE, LEARN", ECAI 2024).

    A set ``Ψ`` of distinct models (the paper's explanations) is sampled; the estimate
    is ``Σ_{M ∈ Ψ} P(M)``, a lower bound of the WMC that is exact once ``Ψ`` holds every
    model, and its exact derivative is the gradient (the AGREE step: each explanation is
    weighted by the probability the network gives it). Biased towards the sampled
    models; no standard error is reported for the value because, given ``Ψ``, it is not
    an average.

    Deviation from the paper: EXPLAIN (a stochastic SAT search with a diversity
    parameter) is replaced by whichever model sampler is passed.

    :param sampler: A model sampler.
    :param n_samples: Models drawn (duplicates are merged).
    """

    name = "explanation-bound"
    supports_groups = False
    uses_function = False

    def __init__(self, sampler, n_samples: int = 100):
        self.sampler = sampler
        self.n_samples = int(n_samples)

    bind = WeightME.bind

    def estimate(self, f, dist, rng, grad_mask=None) -> Estimate:
        if dist.groups:
            raise ValueError("ExplanationBound is defined for independent Bernoulli atoms.")
        mask = _mask(dist, grad_mask)
        estimable = mask & ~dist.deterministic
        sample = self.sampler.sample(dist.probs, self.n_samples, rng)
        zeros = np.zeros(dist.k)
        if len(sample.models) == 0:
            return Estimate(0.0, float("nan"), zeros, np.full(dist.k, np.nan), estimable,
                            sample.draws, 0, info={"explanations": 0, "no_model": True})
        models = np.unique(sample.models, axis=0)
        log_p = dist.log_prob(models)
        top = log_p.max()
        if not np.isfinite(top):
            return Estimate(0.0, float("nan"), zeros, np.full(dist.k, np.nan), estimable,
                            sample.draws, 0, info={"explanations": len(models)})
        share = np.exp(log_p - top)
        value = float(np.exp(top) * share.sum())
        log_grad = np.where(estimable, (share / share.sum()) @ dist.score(models), 0.0)
        return Estimate(value, float("nan"), log_grad * value, np.full(dist.k, np.nan),
                        estimable, sample.draws, 0, log_grad=log_grad,
                        log_grad_se=np.full(dist.k, np.nan),
                        info={"explanations": len(models)},
                        log_value=float(top + np.log(share.sum())))
