"""Tests of the algebras (mowl.nesy.circuits.semiring): every semiring against the
definition of the algebraic model count by enumeration of all assignments, the labels of
negative literals, smoothing, the algebras that are not semirings, the most probable
world, and user-defined algebras.
"""

import math
import random

import pytest
import torch

pytest.importorskip("pysdd")

from mowl.nesy.circuits import (And, Atom, GroundTheory, LayeredEngine, Not, Or,  # noqa: E402
                                RecursiveEngine, Semiring, WmcLayer, compile_theory,
                                evaluate_formula, get_semiring, list_semirings,
                                register_semiring)
from mowl.nesy.circuits.semiring import (GODEL, LOG, LUKASIEWICZ, MAX_PLUS,  # noqa: E402
                                         MAX_PRODUCT, PROBABILITY, PRODUCT_FUZZY,
                                         fold_segments)
from tests.nesy.circuit_helpers import (MINIMIZE, VTREES, brute_force,  # noqa: E402
                                        brute_force_batch, holds, models, random_theories)

DOUBLE = torch.float64
SEMIRINGS = [s for s in list_semirings() if get_semiring(s).is_semiring]
NOT_SEMIRINGS = [s for s in list_semirings() if not get_semiring(s).is_semiring]
ENGINES = {"layered": LayeredEngine, "recursive": RecursiveEngine}


def test_the_built_in_algebras():
    assert set(SEMIRINGS) >= {"probability", "log", "max-product", "max-plus", "godel"}
    assert set(NOT_SEMIRINGS) >= {"product-fuzzy", "lukasiewicz"}
    assert get_semiring("viterbi") is MAX_PRODUCT and get_semiring(LOG) is LOG
    with pytest.raises(ValueError, match="unknown semiring"):
        get_semiring("no-such-semiring")


# ---------------------------------------------------------------------------
# Semirings against enumeration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("semiring", SEMIRINGS)
def test_semiring_equals_enumeration_of_all_assignments(semiring, engine):
    """The value on the SDD is the algebraic model count, whatever the vtree and whether
    or not the SDD was minimised."""
    sr = get_semiring(semiring)
    torch.manual_seed(0)
    rng = random.Random(0)
    satisfiable = 0
    for theory in random_theories(50, seed=23):
        circuit = compile_theory(theory, vtree=rng.choice(VTREES), minimize=rng.choice(MINIMIZE))
        probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
        expected = brute_force_batch(theory, probs, sr)
        value = ENGINES[engine](circuit)(probs, sr)
        assert torch.allclose(value.expand(3), expected, rtol=1e-10, atol=1e-13)
        satisfiable += bool(torch.isfinite(sr.log_value(expected)).all()
                            and float(sr.real_value(expected).max()) > 0)
    assert satisfiable >= 25


@pytest.mark.parametrize("semiring", SEMIRINGS)
def test_semiring_with_evidence_equals_enumeration(semiring):
    sr = get_semiring(semiring)
    torch.manual_seed(1)
    rng = random.Random(1)
    for theory in random_theories(30, seed=29, max_atoms=7):
        n = len(theory.atoms)
        layer = WmcLayer(compile_theory(theory))
        probs = torch.rand(2, n, dtype=DOUBLE)
        evidence = {a: rng.random() < 0.5 for a in rng.sample(theory.atoms, k=min(n, 2))}
        clamped = probs.clone()
        for a, v in evidence.items():
            clamped[:, theory.atoms.index(a)] = 1.0 if v else 0.0
        expected = sr.real_value(brute_force_batch(theory, clamped, sr, evidence))
        value = sr.real_value(layer.evaluate(probs, sr, evidence=evidence))
        assert torch.allclose(value, expected, rtol=1e-10, atol=1e-13)


def test_log_semirings_are_the_logarithms_of_the_real_ones():
    torch.manual_seed(2)
    for theory in random_theories(30, seed=31):
        engine = LayeredEngine(compile_theory(theory))
        probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
        for real, log in ((PROBABILITY, LOG), (MAX_PRODUCT, MAX_PLUS)):
            a, b = engine(probs, real), engine(probs, log)
            assert torch.allclose(log.real_value(b), a, rtol=1e-10, atol=1e-14)
            positive = a > 0
            assert torch.allclose(b[positive], real.log_value(a)[positive], rtol=1e-10)
            assert torch.equal(log.log_value(b), b)


def test_model_count_by_the_probability_semiring_with_unit_labels():
    """Weights that do not sum to one need smoothing; with all labels 1 the smoothed
    value is the number of models, the unsmoothed one is not."""
    differs = 0
    for theory in random_theories(40, seed=37):
        n = len(theory.atoms)
        circuit = compile_theory(theory)
        ones = torch.ones(n, dtype=DOUBLE)
        expected = sum(1 for _ in models(theory))
        assert circuit.model_count() == expected
        for engine in ENGINES.values():
            assert float(engine(circuit).evaluate(ones, ones, "probability", True)) == expected
        differs += float(LayeredEngine(circuit).evaluate(ones, ones, "probability",
                                                         False)) != expected
    assert differs > 0


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------


def test_neutral_sum_semirings_do_not_need_smoothing():
    torch.manual_seed(3)
    for theory in random_theories(30, seed=41):
        engine = LayeredEngine(compile_theory(theory))
        probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
        for sr in (PROBABILITY, LOG):
            assert sr.neutral_sum and not sr.smooth_by_default
            assert torch.allclose(engine(probs, sr, smooth=True), engine(probs, sr, smooth=False),
                                  rtol=1e-10, atol=1e-14)


def test_max_product_without_smoothing_is_not_the_most_probable_world():
    """The pitfall the engines guard against: the theory ``a`` over the atoms a, b. The
    SDD is the literal a and does not mention b; without smoothing the value is p(a), the
    weight of no world."""
    circuit = compile_theory(GroundTheory(["a", "b"], [Atom("a")]))
    probs = torch.tensor([0.6, 0.7], dtype=DOUBLE)
    for engine in ENGINES.values():
        assert float(engine(circuit)(probs, "max-product")) == pytest.approx(0.6 * 0.7)
        assert float(engine(circuit)(probs, "max-product", smooth=False)) == pytest.approx(0.6)
        assert float(engine(circuit)(probs, "godel")) == pytest.approx(0.6)
        assert float(engine(circuit)(probs, "max-plus")) == pytest.approx(math.log(0.42))
    assert MAX_PRODUCT.smooth_by_default and MAX_PLUS.smooth_by_default
    assert GODEL.smooth_by_default and not MAX_PRODUCT.neutral_sum


def test_smoothed_value_does_not_depend_on_the_vtree():
    torch.manual_seed(4)
    for theory in random_theories(15, seed=43):
        probs = torch.rand(len(theory.atoms), dtype=DOUBLE)
        for semiring in SEMIRINGS:
            sr = get_semiring(semiring)
            values = [float(sr.real_value(LayeredEngine(compile_theory(
                theory, vtree=v, minimize=m))(probs, sr))) for v in VTREES
                for m in ("none", "final")]
            assert max(values) - min(values) <= 1e-10 * max(values), semiring


# ---------------------------------------------------------------------------
# Labels of negative literals
# ---------------------------------------------------------------------------


def test_labels_of_negative_literals():
    probs = torch.tensor([0.0, 1e-30, 0.25, 1.0 - 1e-12, 1.0], dtype=DOUBLE)
    for sr in (PROBABILITY, MAX_PRODUCT):
        pos, neg = sr.labels(probs)
        assert torch.allclose(pos + neg, torch.ones_like(pos))
        assert float(neg[-1]) == 0.0 and float(pos[2]) == 0.25
    for sr in (LOG, MAX_PLUS):
        pos, neg = sr.labels(probs)
        assert torch.isfinite(pos).all() and torch.isfinite(neg).all()
        assert float(pos[2]) == pytest.approx(math.log(0.25))
        assert float(neg[2]) == pytest.approx(math.log(0.75))
        # log1p keeps what log(1 - p) rounds away
        assert float(neg[1]) == pytest.approx(-1e-30, rel=1e-12)
        # exact 0 and 1 (hard evidence) get the log of the smallest float, not -inf
        floor = math.log(torch.finfo(DOUBLE).tiny)
        assert float(pos[0]) == pytest.approx(floor) and float(neg[-1]) == pytest.approx(floor)
        assert float(pos[-1]) == 0.0 and float(neg[0]) == 0.0
    for sr in (GODEL, PRODUCT_FUZZY, LUKASIEWICZ):
        pos, neg = sr.labels(probs)
        assert torch.equal(pos, probs) and torch.equal(neg, 1.0 - probs)


def test_log_labels_have_finite_gradients_everywhere():
    probs = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
    pos, neg = LOG.labels(probs)
    (grad,) = torch.autograd.grad(pos.sum() + neg.sum(), probs)
    assert torch.isfinite(grad).all()
    assert float(grad[1]) == pytest.approx(1 / 0.5 - 1 / 0.5)


def test_labels_from_logits():
    logits = torch.tensor([-800.0, -3.0, 0.0, 2.0, 800.0], dtype=DOUBLE)
    for sr in (LOG, MAX_PLUS):
        pos, neg = sr.labels_from_logits(logits)
        # exact where the sigmoid saturates: log sigmoid(-800) = -800
        assert float(pos[0]) == pytest.approx(-800.0) and float(neg[-1]) == pytest.approx(-800.0)
        mid = logits[1:4]
        ref_pos, ref_neg = sr.labels(torch.sigmoid(mid))
        assert torch.allclose(pos[1:4], ref_pos) and torch.allclose(neg[1:4], ref_neg)
    for sr in (PROBABILITY, GODEL):
        pos, neg = sr.labels_from_logits(logits[1:4])
        ref_pos, ref_neg = sr.labels(torch.sigmoid(logits[1:4]))
        assert torch.equal(pos, ref_pos) and torch.equal(neg, ref_neg)


# ---------------------------------------------------------------------------
# Algebras that are not semirings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("semiring", sorted(list_semirings()))
def test_crisp_inputs_give_the_boolean_value_in_every_algebra(semiring):
    """With every atom 0 or 1 all algebras agree with Boolean logic: the value is ``one``
    if the assignment is a model and ``zero`` if not (fuzzy algebras included)."""
    sr = get_semiring(semiring)
    for theory in random_theories(25, seed=47, max_atoms=5):
        n = len(theory.atoms)
        circuit = compile_theory(theory)
        worlds = torch.tensor([[(i >> k) & 1 for k in range(n)] for i in range(2 ** n)],
                              dtype=DOUBLE)
        expected = torch.tensor([float(all(holds(c, dict(zip(theory.atoms, map(bool, w))))
                                           for c in theory.clauses)) for w in worlds.tolist()],
                                dtype=DOUBLE)
        for engine in ENGINES.values():
            value = sr.real_value(engine(circuit)(worlds, sr)).expand(2 ** n)
            assert torch.allclose(value, expected, atol=1e-12)
        if not (sr.idempotent_plus or not sr.is_semiring):
            continue    # sums count a world once per disjunct that it satisfies
        direct = sr.real_value(evaluate_formula(theory.clauses, worlds,
                                                {a: i for i, a in enumerate(theory.atoms)}, sr))
        assert torch.allclose(direct, expected, atol=1e-12)


def test_non_semiring_value_depends_on_the_form_of_the_circuit():
    """Documented limitation: product and Łukasiewicz algebras are not distributive, so
    two circuits of the same theory can give different degrees. ``(a and b) or (a and
    not b)`` is equivalent to ``a``; a semiring cannot tell them apart."""
    probs = torch.tensor([0.5, 0.5], dtype=DOUBLE)
    index = {"a": 0, "b": 1}
    a, b = Atom("a"), Atom("b")
    long_form = Or((And((a, b)), And((a, Not(b)))))
    assert float(evaluate_formula(a, probs, index, "product-fuzzy")) == 0.5
    assert float(evaluate_formula(long_form, probs, index, "product-fuzzy")) == \
        pytest.approx(0.25 + 0.25 - 0.0625)
    assert float(evaluate_formula(long_form, probs, index, "lukasiewicz")) == 0.0
    assert not PRODUCT_FUZZY.is_semiring and not LUKASIEWICZ.is_semiring
    assert not PRODUCT_FUZZY.smooth_by_default and not LUKASIEWICZ.smooth_by_default
    # compiled, both forms are the same SDD, so the circuit gives the same value for both
    circuits = [compile_theory(GroundTheory(["a", "b"], [f])) for f in (a, long_form)]
    values = [float(LayeredEngine(c)(probs, "product-fuzzy")) for c in circuits]
    assert values[0] == values[1] == 0.5


def test_evaluate_formula_is_the_fuzzy_semantics_of_the_formula():
    probs = torch.tensor([[0.2, 0.7, 0.4], [0.9, 0.1, 0.5]], dtype=DOUBLE)
    index = {"a": 0, "b": 1, "c": 2}
    a, b, c = Atom("a"), Atom("b"), Atom("c")
    formula = Or((And((a, Not(b))), Not(Or((a, c)))))      # (a and not b) or (not a and not c)
    pa, pb, pc = probs[:, 0], probs[:, 1], probs[:, 2]
    godel = torch.maximum(torch.minimum(pa, 1 - pb), torch.minimum(1 - pa, 1 - pc))
    assert torch.allclose(evaluate_formula(formula, probs, index, "godel"), godel)
    x, y = pa * (1 - pb), (1 - pa) * (1 - pc)
    assert torch.allclose(evaluate_formula(formula, probs, index, "product-fuzzy"), x + y - x * y)
    luk = ((pa - pb).clamp(min=0) + (1 - pa - pc).clamp(min=0)).clamp(max=1)
    assert torch.allclose(evaluate_formula(formula, probs, index, "lukasiewicz"), luk)
    # a list of formulas is their conjunction
    both = evaluate_formula([formula, a], probs, index, "godel")
    assert torch.allclose(both, torch.minimum(godel, pa))
    assert evaluate_formula(formula, probs[0], index).shape == ()


# ---------------------------------------------------------------------------
# Most probable world
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", sorted(ENGINES))
def test_most_probable_world_against_enumeration(engine):
    torch.manual_seed(5)
    rng = random.Random(5)
    checked = 0
    for theory in random_theories(40, seed=53):
        n = len(theory.atoms)
        layer = WmcLayer(compile_theory(theory, vtree=rng.choice(VTREES)), engine=engine)
        probs = torch.rand(n, dtype=DOUBLE)
        evidence = {theory.atoms[0]: rng.random() < 0.5} if rng.random() < 0.5 else None
        best, best_world = -math.inf, None
        for world in models(theory, evidence):
            free = [i for i in range(n) if not evidence or theory.atoms[i] not in evidence]
            weight = sum(math.log(float(probs[i]) if world[i] else 1 - float(probs[i]))
                         for i in free)
            if weight > best:
                best, best_world = weight, world
        value, world = layer.most_probable_world(probs, evidence)
        if best_world is None:
            assert float(value) < -500           # no world (or only against the evidence)
            continue
        checked += 1
        assert float(value) == pytest.approx(best, rel=1e-9, abs=1e-9)
        assert tuple(world.tolist()) == best_world
        assert all(holds(c, dict(zip(theory.atoms, world.tolist()))) for c in theory.clauses)
        assert float(layer.evaluate(probs, "max-product", evidence=evidence)) == pytest.approx(
            math.exp(best), rel=1e-9)
    assert checked >= 20


def test_max_plus_is_differentiable():
    circuit = compile_theory(GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))]))
    probs = torch.tensor([0.3, 0.9], dtype=DOUBLE, requires_grad=True)
    value = WmcLayer(circuit).evaluate(probs, "max-plus")      # world: not a, b
    value.backward()
    assert float(value.detach()) == pytest.approx(math.log(0.7 * 0.9))
    assert probs.grad.tolist() == pytest.approx([-1 / 0.7, 1 / 0.9])


# ---------------------------------------------------------------------------
# Segment reductions and user-defined algebras
# ---------------------------------------------------------------------------


def test_generic_segment_fold_equals_the_native_reductions():
    torch.manual_seed(6)
    index = torch.tensor([3, 0, 3, 3, 1, 0, 3, 5, 5, 3, 3])
    values = torch.rand(2, 4, index.numel(), dtype=DOUBLE)
    for sr in (PROBABILITY, MAX_PRODUCT, GODEL, PRODUCT_FUZZY):
        for native, op, identity in ((sr.sum_segments, sr.plus, sr.zero),
                                     (sr.prod_segments, sr.times, sr.one)):
            out = native(values, index, 7)
            assert out.shape == (2, 4, 7)
            assert torch.allclose(out, fold_segments(op, identity, values, index, 7))
    logs = torch.log(values)
    for sr in (LOG, MAX_PLUS):
        assert torch.allclose(sr.sum_segments(logs, index, 7),
                              fold_segments(sr.plus, sr.zero, logs, index, 7))
        assert torch.allclose(sr.prod_segments(logs, index, 7),
                              fold_segments(sr.times, sr.one, logs, index, 7))
    # empty segments (2, 4, 6) hold the neutral element
    assert sr.sum_segments(logs, index, 7)[0, 0, 2] == -math.inf
    assert PROBABILITY.prod_segments(values, index, 7)[0, 0, 4] == 1.0
    empty = torch.zeros(2, 0, dtype=DOUBLE)
    assert torch.equal(fold_segments(PROBABILITY.plus, 0.0, empty, index[:0], 3),
                       torch.zeros(2, 3, dtype=DOUBLE))


def test_log_sum_of_empty_and_impossible_segments_has_no_nan_gradient():
    values = torch.tensor([-math.inf, -math.inf, -1.0, -2.0], dtype=DOUBLE, requires_grad=True)
    out = LOG.sum_segments(values, torch.tensor([0, 0, 1, 1]), 3)
    assert out[0] == -math.inf and out[2] == -math.inf
    assert float(out[1]) == pytest.approx(math.log(math.exp(-1) + math.exp(-2)))
    (grad,) = torch.autograd.grad(out[1], values)
    assert torch.isfinite(grad).all()


class MinCost(Semiring):
    """Cheapest model, the cost of a literal being ``-log`` of its probability. Defined by
    the two binary operations only (the segment reductions are the generic ones)."""

    name = "min-cost-test"
    zero = math.inf
    one = 0.0
    idempotent_plus = True
    smooth_by_default = True

    def labels(self, probs):
        return -torch.log(probs), -torch.log1p(-probs)

    def plus(self, a, b):
        return torch.minimum(a, b)

    def times(self, a, b):
        return a + b


def test_user_defined_semiring():
    sr = register_semiring(MinCost())
    assert get_semiring("min-cost-test") is sr and "min-cost-test" in list_semirings()
    torch.manual_seed(7)
    for theory in random_theories(30, seed=59):
        circuit = compile_theory(theory)
        probs = torch.rand(2, len(theory.atoms), dtype=DOUBLE) * 0.98 + 0.01
        expected = brute_force_batch(theory, probs, sr)
        for engine in ENGINES.values():
            value = engine(circuit)(probs, "min-cost-test").expand(2)
            assert torch.allclose(value, expected, rtol=1e-10)
        finite = torch.isfinite(expected)
        most_probable = LayeredEngine(circuit)(probs, "max-plus").expand(2)
        assert torch.allclose(-most_probable[finite], expected[finite], rtol=1e-10)
    # and the layer takes it by name or object
    layer = WmcLayer(circuit, semiring=sr)
    assert layer.semiring is sr
    assert torch.allclose(layer(probs).expand(2), expected, rtol=1e-10)


def test_lukasiewicz_uses_only_its_binary_operations():
    """The Łukasiewicz algebra overrides no segment reduction: the layered engine runs
    it through the generic fold and agrees with the recursive engine."""
    assert type(LUKASIEWICZ).sum_segments is Semiring.sum_segments
    torch.manual_seed(8)
    for theory in random_theories(20, seed=61):
        circuit = compile_theory(theory)
        probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
        assert torch.allclose(LayeredEngine(circuit)(probs, LUKASIEWICZ),
                              RecursiveEngine(circuit)(probs, LUKASIEWICZ).expand(3), atol=1e-12)


def test_brute_force_helper_itself():
    theory = GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))])
    probs = torch.tensor([0.3, 0.4], dtype=DOUBLE)
    assert float(brute_force(theory, probs, PROBABILITY)) == pytest.approx(1 - 0.7 * 0.6)
    assert float(brute_force(theory, probs, MAX_PRODUCT)) == pytest.approx(0.7 * 0.4)
    assert float(brute_force(theory, probs, GODEL)) == pytest.approx(0.4)
