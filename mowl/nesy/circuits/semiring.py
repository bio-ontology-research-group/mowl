"""Algebras in which a compiled circuit is evaluated.

A circuit is a structure; what its evaluation *means* is decided by the algebra: the
labels given to the positive and negative literal of every atom, the operation at
conjunctions (``times``) and the operation at disjunctions (``plus``). This is algebraic
model counting (Kimmig et al. 2017; Derkinderen et al. 2024, "Semirings for probabilistic
and neuro-symbolic logic programming"; Maene and De Raedt 2025, "The gradient of algebraic
model counting"). For a commutative semiring the algebraic model count of a theory is

.. math::

    \\mathrm{AMC} = \\bigoplus_{w \\models T} \\; \\bigotimes_{x} \\; \\alpha(x, w(x))

the ``plus`` over all models of the ``times`` over all atoms of the label of the atom's
value in that model. The evaluation engines of :mod:`mowl.nesy.circuits.engines` are
generic over the classes defined here; the algebra is a choice that is independent of how
the circuit was compiled and of which engine evaluates it.

What holds on an SDD
--------------------
The circuits of :func:`mowl.nesy.circuits.compile_theory` are SDDs: *deterministic*
(the elements of a decision node are mutually exclusive) and *decomposable* (prime and
sub of an element share no atom), but **not smooth**: PySDD trims its SDDs, so the
branches of a disjunction can mention different atoms. Consequences:

* **Determinism** makes ``plus`` add every model exactly once. It is what non-idempotent
  sums (probability, log-probability) need; idempotent sums (max) do not need it.
* **Decomposability** makes ``times`` use every literal at most once. All algebras here
  need it, except those with an idempotent ``times`` (Gödel).
* **Smoothness** matters exactly when ``plus(label(x), label(not x))`` is not the unit of
  ``times`` (Derkinderen et al. 2024, section on circuits). For probabilities
  ``p + (1 - p) = 1``, so the probability and log-probability semirings are correct on the
  unsmoothed SDD (:attr:`Semiring.neutral_sum`). For max-product ``max(p, 1 - p) != 1``:
  an atom that a branch does not mention must still contribute the weight of its better
  value, or the result is not the weight of a world. The engines therefore smooth *during
  evaluation* (no change to the circuit) whenever :attr:`Semiring.smooth_by_default` is
  set; with smoothing the value of every semiring equals the algebraic model count and does
  not depend on the vtree or on minimisation.
* **Negative literals.** A semiring has no subtraction, so the label of a negative literal
  is given, not derived: ``1 - p`` for probabilities, ``log1p(-p)`` in log space (never
  ``log(1 - exp(.))`` of the positive label), ``logsigmoid(-z)`` from logits, and the
  standard negation ``1 - p`` for fuzzy truth degrees.
* **Fuzzy algebras that are not semirings.** The product t-norm with the probabilistic sum
  and the Łukasiewicz pair are not distributive, so they have no algebraic model count:
  the value depends on the syntactic form of the formula. Evaluated on a circuit they
  give the truth degree of *the circuit read as a formula*, which agrees with the Boolean
  value for crisp inputs (0 or 1) but, in between, differs from the degree of the
  ontology's own axioms and changes with the vtree. They are marked
  ``is_semiring = False`` and are not smoothed. For the truth degree of the ground theory
  itself use :func:`evaluate_formula`, which needs no compilation at all. Gödel
  (max/min) *is* a semiring (a distributive lattice); smoothed, it gives the possibilistic
  reading: the degree of the best model, where a model is as good as its worst literal.

Adding an algebra
-----------------
Subclass :class:`Semiring` and define ``zero``, ``one``, :meth:`Semiring.plus`,
:meth:`Semiring.times` and :meth:`Semiring.labels`. The segment reductions used by the
layered engine have a generic implementation built from the two binary operations;
override :meth:`Semiring.sum_segments` and :meth:`Semiring.prod_segments` when a native
scatter operation exists (all built-in algebras but Łukasiewicz do). Register a name with
:func:`register_semiring`.
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import torch

from .formula import And, Atom, Formula, Not, Or


# ---------------------------------------------------------------------------
# Segment reductions
# ---------------------------------------------------------------------------


def _scatter(values: torch.Tensor, index: torch.Tensor, size: int, reduce: str,
             init: float) -> torch.Tensor:
    """``out[..., k] = reduce(values[..., index == k])``; ``init`` where a segment is empty."""
    out = values.new_full(values.shape[:-1] + (size,), init)
    return out.scatter_reduce(-1, index.expand(values.shape), values, reduce,
                              include_self=False)


def _segment_sum(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = values.new_zeros(values.shape[:-1] + (size,))
    return out.index_add(-1, index, values)


def fold_segments(op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                  identity: float, values: torch.Tensor, index: torch.Tensor,
                  size: int) -> torch.Tensor:
    """Segment reduction with an arbitrary associative, commutative binary operation.

    The segments are padded with ``identity`` to the length of the longest and folded
    pairwise, so the cost is ``log2(longest segment)`` tensor operations on a tensor of
    ``size * longest`` entries. It is the fallback that lets an algebra be defined by its
    two binary operations alone.
    """
    batch = values.shape[:-1]
    n = index.numel()
    if n == 0:
        return values.new_full(batch + (size,), identity)
    order = torch.argsort(index, stable=True)
    sorted_index = index[order]
    counts = torch.bincount(index, minlength=size)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(n, device=index.device) - starts[sorted_index]
    width = int(counts.max())
    dense = values.new_full(batch + (size * width,), identity)
    dense = dense.index_copy(-1, sorted_index * width + rank, values.index_select(-1, order))
    dense = dense.reshape(batch + (size, width))
    while dense.shape[-1] > 1:
        if dense.shape[-1] % 2:
            pad = dense.new_full(dense.shape[:-1] + (1,), identity)
            dense = torch.cat([dense, pad], dim=-1)
        dense = op(dense[..., 0::2], dense[..., 1::2])
    return dense[..., 0]


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class Semiring:
    """An algebra for circuit evaluation: labels, ``plus`` (disjunction), ``times``
    (conjunction) and their neutral elements.

    Class attributes:

    * ``zero`` / ``one``: neutral elements of ``plus`` / ``times`` (``zero`` annihilates
      ``times``), as Python floats;
    * ``is_semiring``: ``times`` distributes over ``plus``, so the algebraic model count
      exists and the value does not depend on the shape of the circuit;
    * ``idempotent_plus``: ``plus(a, a) == a`` (determinism of the circuit is not needed);
    * ``neutral_sum``: ``plus(label(x), label(not x)) == one`` for the labels made by
      :meth:`labels` (smoothness of the circuit is not needed);
    * ``smooth_by_default``: whether the engines smooth during evaluation unless told
      otherwise. True for the semirings without neutral sum.
    """

    name: str = ""
    zero: float = 0.0
    one: float = 1.0
    is_semiring: bool = True
    idempotent_plus: bool = False
    neutral_sum: bool = False
    smooth_by_default: bool = False

    # -- labels -------------------------------------------------------------
    def labels(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Labels of the positive and of the negative literal of every atom, from the
        probability (or truth degree) that the atom is true."""
        raise NotImplementedError

    def labels_from_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Labels from logits. The default goes through the sigmoid; log-space algebras
        override it with ``logsigmoid``, which loses no precision."""
        return self.labels(torch.sigmoid(logits))

    # -- binary operations ----------------------------------------------------
    def plus(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def times(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # -- segment reductions (layered engine) ----------------------------------
    def sum_segments(self, values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
        """``plus`` over the entries of ``values`` (last dimension) that share an index."""
        return fold_segments(self.plus, self.zero, values, index, size)

    def prod_segments(self, values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
        """``times`` over the entries of ``values`` (last dimension) that share an index."""
        return fold_segments(self.times, self.one, values, index, size)

    # -- reading a value ------------------------------------------------------
    def log_value(self, value: torch.Tensor) -> torch.Tensor:
        """Natural logarithm of a value of this algebra (finite: clamped at the smallest
        positive float)."""
        return torch.log(value.clamp_min(torch.finfo(value.dtype).tiny))

    def real_value(self, value: torch.Tensor) -> torch.Tensor:
        """The value as an ordinary number in ``[0, 1]`` (probability or truth degree)."""
        return value

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _clamped_probs(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Same clamp as the original probability-space layer.
    eps = torch.finfo(probs.dtype).tiny
    pos = probs.clamp(min=eps, max=1.0 - eps)
    return pos, 1.0 - pos


def _log_labels(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``log p`` and ``log(1 - p)`` without loss of precision near 0 and without
    infinities: a probability of exactly 0 (hard evidence) gets ``log`` of the smallest
    positive float, which keeps every gradient finite."""
    floor = math.log(torch.finfo(probs.dtype).tiny)
    floor_t = probs.new_full((), floor)
    pos_ok = probs > 0
    pos = torch.where(pos_ok, torch.log(torch.where(pos_ok, probs, torch.ones_like(probs))),
                      floor_t)
    neg_ok = probs < 1
    neg = torch.where(neg_ok, torch.log1p(-torch.where(neg_ok, probs, torch.zeros_like(probs))),
                      floor_t)
    return pos.clamp_min(floor), neg.clamp_min(floor)


def _segment_logsumexp(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    top = _scatter(values.detach(), index, size, "amax", -math.inf)
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    total = _segment_sum(torch.exp(values - top.index_select(-1, index)), index, size)
    positive = total > 0
    safe = torch.where(positive, total, torch.ones_like(total))
    return torch.where(positive, torch.log(safe) + top, total.new_full((), -math.inf))


# ---------------------------------------------------------------------------
# Built-in algebras
# ---------------------------------------------------------------------------


class ProbabilitySemiring(Semiring):
    """Sum and product on probabilities: the weighted model count. Underflows to 0 on
    circuits with many atoms; use :class:`LogProbabilitySemiring` for losses.

    :param clamp: Clamp the probabilities to ``[tiny, 1 - tiny]`` first, as the original
        layer did to keep ``log(WMC)`` finite. With the clamp an atom at exactly 0 has the
        weight ``tiny`` (about 1e-38 in float32), so a world that violates the theory gets
        a weight that is sometimes 0 and sometimes a denormal number, depending on the
        order of the multiplications and hence on the shape of the circuit; it also stops
        the gradient at exactly 0 and 1. The default is the exact labels ``p`` and
        ``1 - p``: a violated theory has weight exactly 0. Losses do not need the clamp,
        they are computed in log space.
    """

    name = "probability"
    neutral_sum = True

    def __init__(self, clamp: bool = False) -> None:
        self.clamp = clamp

    def __repr__(self) -> str:
        return f"ProbabilitySemiring(clamp={self.clamp})"

    def labels(self, probs):
        return _clamped_probs(probs) if self.clamp else (probs, 1.0 - probs)

    def plus(self, a, b):
        return a + b

    def times(self, a, b):
        return a * b

    def sum_segments(self, values, index, size):
        return _segment_sum(values, index, size)

    def prod_segments(self, values, index, size):
        return _scatter(values, index, size, "prod", 1.0)


class LogProbabilitySemiring(Semiring):
    """Logsumexp and sum on log-probabilities: the logarithm of the weighted model
    count, without underflow. The numerically safe path for the semantic loss."""

    name = "log"
    zero = -math.inf
    one = 0.0
    neutral_sum = True

    def labels(self, probs):
        return _log_labels(probs)

    def labels_from_logits(self, logits):
        return (torch.nn.functional.logsigmoid(logits),
                torch.nn.functional.logsigmoid(-logits))

    def plus(self, a, b):
        return torch.logaddexp(a, b)

    def times(self, a, b):
        return a + b

    def sum_segments(self, values, index, size):
        return _segment_logsumexp(values, index, size)

    def prod_segments(self, values, index, size):
        return _segment_sum(values, index, size)

    def log_value(self, value):
        return value

    def real_value(self, value):
        return torch.exp(value)


class MaxProductSemiring(Semiring):
    """Max and product (Viterbi): the probability of the most probable world that
    satisfies the theory. Needs smoothing on an SDD (done by the engines)."""

    name = "max-product"
    idempotent_plus = True
    smooth_by_default = True

    def labels(self, probs):
        return probs, 1.0 - probs

    def plus(self, a, b):
        return torch.maximum(a, b)

    def times(self, a, b):
        return a * b

    def sum_segments(self, values, index, size):
        return _scatter(values, index, size, "amax", 0.0)

    def prod_segments(self, values, index, size):
        return _scatter(values, index, size, "prod", 1.0)


class MaxPlusSemiring(Semiring):
    """Max and sum on log-probabilities (the tropical form of Viterbi): the
    log-probability of the most probable world, without underflow. Its gradient with
    respect to the literal labels is the most probable world itself."""

    name = "max-plus"
    zero = -math.inf
    one = 0.0
    idempotent_plus = True
    smooth_by_default = True

    def labels(self, probs):
        return _log_labels(probs)

    def labels_from_logits(self, logits):
        return (torch.nn.functional.logsigmoid(logits),
                torch.nn.functional.logsigmoid(-logits))

    def plus(self, a, b):
        return torch.maximum(a, b)

    def times(self, a, b):
        return a + b

    def sum_segments(self, values, index, size):
        return _scatter(values, index, size, "amax", -math.inf)

    def prod_segments(self, values, index, size):
        return _segment_sum(values, index, size)

    def log_value(self, value):
        return value

    def real_value(self, value):
        return torch.exp(value)


class GodelSemiring(Semiring):
    """Max and min on truth degrees (Gödel t-norm and t-conorm, standard negation). A
    semiring; smoothed, its value is the degree of the best model, a model being as good
    as its worst literal."""

    name = "godel"
    idempotent_plus = True
    smooth_by_default = True

    def labels(self, probs):
        return probs, 1.0 - probs

    def plus(self, a, b):
        return torch.maximum(a, b)

    def times(self, a, b):
        return torch.minimum(a, b)

    def sum_segments(self, values, index, size):
        return _scatter(values, index, size, "amax", 0.0)

    def prod_segments(self, values, index, size):
        return _scatter(values, index, size, "amin", 1.0)


class ProductFuzzyAlgebra(Semiring):
    """Product t-norm with the probabilistic sum ``a + b - ab`` and standard negation.
    Not a semiring: the value is the truth degree of the circuit read as a formula."""

    name = "product-fuzzy"
    is_semiring = False

    def labels(self, probs):
        return probs, 1.0 - probs

    def plus(self, a, b):
        return a + b - a * b

    def times(self, a, b):
        return a * b

    def sum_segments(self, values, index, size):
        # 1 - prod(1 - v) as -expm1(sum(log1p(-v))): exact also for very small degrees,
        # where 1 - (1 - v) would round them away.
        top = 1.0 - torch.finfo(values.dtype).eps
        return -torch.expm1(_segment_sum(torch.log1p(-values.clamp(max=top)), index, size))

    def prod_segments(self, values, index, size):
        return _scatter(values, index, size, "prod", 1.0)


class LukasiewiczAlgebra(Semiring):
    """Łukasiewicz t-norm ``max(0, a + b - 1)`` and t-conorm ``min(1, a + b)`` with
    standard negation. Not a semiring. Defined by its binary operations only, so it also
    shows the minimum an added algebra has to provide."""

    name = "lukasiewicz"
    is_semiring = False

    def labels(self, probs):
        return probs, 1.0 - probs

    def plus(self, a, b):
        return (a + b).clamp(max=1.0)

    def times(self, a, b):
        return (a + (b - 1.0)).clamp(min=0.0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SEMIRINGS: dict[str, Semiring] = {}


def register_semiring(semiring: Semiring, *aliases: str) -> Semiring:
    """Make ``semiring`` available by its name (and aliases) to :func:`get_semiring`."""
    for key in (semiring.name,) + aliases:
        _SEMIRINGS[key] = semiring
    return semiring


def get_semiring(semiring: "str | Semiring") -> Semiring:
    """Resolve a name (or pass a :class:`Semiring` through)."""
    if isinstance(semiring, Semiring):
        return semiring
    try:
        return _SEMIRINGS[semiring]
    except KeyError:
        raise ValueError(f"unknown semiring {semiring!r}; known: {list_semirings()}") from None


def list_semirings() -> list[str]:
    """Names of the registered algebras (without aliases)."""
    return sorted({s.name for s in _SEMIRINGS.values()})


PROBABILITY = register_semiring(ProbabilitySemiring(), "prob", "real")
#: The probability semiring with the clamp of the original layer.
PROBABILITY_CLAMPED = ProbabilitySemiring(clamp=True)
PROBABILITY_CLAMPED.name = "probability-clamped"
register_semiring(PROBABILITY_CLAMPED)
LOG = register_semiring(LogProbabilitySemiring(), "log-probability", "logprob")
MAX_PRODUCT = register_semiring(MaxProductSemiring(), "viterbi", "maxproduct")
MAX_PLUS = register_semiring(MaxPlusSemiring(), "log-viterbi", "tropical", "maxplus")
GODEL = register_semiring(GodelSemiring(), "gödel", "fuzzy", "minmax")
PRODUCT_FUZZY = register_semiring(ProductFuzzyAlgebra(), "product")
LUKASIEWICZ = register_semiring(LukasiewiczAlgebra(), "łukasiewicz")


# ---------------------------------------------------------------------------
# Evaluation of an uncompiled formula
# ---------------------------------------------------------------------------


def evaluate_formula(formula: "Formula | Sequence[Formula]", atom_probs: torch.Tensor,
                     atom_index: Mapping[str, int],
                     semiring: "str | Semiring" = "godel") -> torch.Tensor:
    """Value of a formula of :mod:`mowl.nesy.circuits.formula` in an algebra, by
    structural recursion and without compilation.

    This is the fuzzy semantics of a ground theory (conjunctions by ``times``,
    disjunctions by ``plus``, negation by ``1 - .`` pushed to the atoms), linear in the
    size of the formula. It is *not* a model count: for the probabilistic semirings the
    result is only correct on formulas that happen to be deterministic and decomposable,
    which is what compilation establishes.

    :param formula: A formula, or a sequence of formulas read as their conjunction.
    :param atom_probs: Tensor ``(..., n_atoms)``.
    :param atom_index: Position of every atom name in the last dimension of ``atom_probs``.
    :returns: Tensor ``(...,)``.
    """
    sr = get_semiring(semiring)
    pos, neg = sr.labels(atom_probs)
    batch = atom_probs.shape[:-1]

    def const(value: float) -> torch.Tensor:
        return atom_probs.new_full(batch, value)

    def rec(f: Formula, positive: bool) -> torch.Tensor:
        if isinstance(f, Atom):
            return (pos if positive else neg)[..., atom_index[f.name]]
        if isinstance(f, Not):
            return rec(f.arg, not positive)
        # De Morgan: a negated conjunction is a disjunction of negations and vice versa.
        if isinstance(f, And) == positive:
            out = const(sr.one)
            for sub in f.args:
                out = sr.times(out, rec(sub, positive))
            return out
        if isinstance(f, (And, Or)):
            out = const(sr.zero)
            for sub in f.args:
                out = sr.plus(out, rec(sub, positive))
            return out
        raise TypeError(f"unknown formula type: {type(f).__name__}")

    if isinstance(f := formula, (Atom, Not, And, Or)):
        return rec(f, True)
    out = const(sr.one)
    for clause in formula:
        out = sr.times(out, rec(clause, True))
    return out
