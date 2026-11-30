"""Tests of the evaluation engines (mowl.nesy.circuits.engines) and of the WMC layer on
top of them: the layered engine against the original recursive evaluation (values and
gradients) on random formulas and on the circuits of Moose, DL-NeSy and Baobab; log
space where probability space underflows; batching; evidence; CPU and GPU.
"""

import math
import random

import pytest
import torch

pytest.importorskip("pysdd")

from mowl.nesy.circuits import (Atom, GroundTheory, LayeredCircuit,  # noqa: E402
                                LayeredEngine, Not, Or, RecursiveEngine, WmcLayer,
                                compile_theory, get_semiring, list_engines, list_semirings,
                                make_engine, register_engine)
from mowl.nesy.circuits.engines import _wmc_node  # noqa: E402
from tests.nesy.circuit_helpers import (METHOD_CIRCUITS, VTREES,  # noqa: E402
                                        brute_force_batch, gradient, random_theories)

DOUBLE = torch.float64


def legacy(circuit):
    """The layer as it was before the engines existed."""
    return WmcLayer.legacy(circuit)


def original_wmc(circuit, probs):
    """The original code path, written out: clamp, 1 - p, recursive walk."""
    eps = torch.finfo(probs.dtype).tiny
    pos = probs.clamp(min=eps, max=1.0 - eps)
    return _wmc_node(circuit.root, pos, 1.0 - pos, {})


@pytest.fixture(scope="module", params=sorted(METHOD_CIRCUITS))
def method_circuit(request):
    return METHOD_CIRCUITS[request.param]()


# ---------------------------------------------------------------------------
# Layered against recursive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vtree", VTREES)
def test_layered_equals_original_recursion_on_random_formulas(vtree):
    torch.manual_seed(0)
    for theory in random_theories(60, seed=VTREES.index(vtree)):
        circuit = compile_theory(theory, vtree=vtree)
        probs = torch.rand(4, len(theory.atoms), dtype=DOUBLE)
        layered = WmcLayer(circuit)
        value, grad = gradient(layered, probs)
        ref_value, ref_grad = gradient(lambda p: original_wmc(circuit, p).expand(4), probs)
        assert value.shape == (4,)
        assert torch.allclose(value, ref_value, rtol=1e-12, atol=1e-14)
        assert torch.allclose(grad, ref_grad, rtol=1e-10, atol=1e-12)


def test_recursive_engine_runs_the_original_function():
    theory = random_theories(1, seed=5)[0]
    circuit = compile_theory(theory)
    probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
    assert torch.equal(legacy(circuit)(probs), original_wmc(circuit, probs))


@pytest.mark.parametrize("semiring", list_semirings())
def test_layered_equals_recursive_in_every_algebra_on_random_formulas(semiring):
    torch.manual_seed(1)
    rng = random.Random(1)
    for theory in random_theories(60, seed=11):
        circuit = compile_theory(theory, vtree=rng.choice(VTREES))
        probs = torch.rand(3, len(theory.atoms), dtype=DOUBLE)
        layered, recursive = LayeredEngine(circuit), RecursiveEngine(circuit)
        for smooth in (False, True):
            value, grad = gradient(lambda p: layered(p, semiring, smooth), probs)
            ref_value, ref_grad = gradient(
                lambda p: recursive(p, semiring, smooth).expand(3), probs)
            assert torch.allclose(value, ref_value, rtol=1e-10, atol=1e-12), (semiring, smooth)
            if get_semiring(semiring).idempotent_plus or semiring == "lukasiewicz":
                continue    # max, min and clamp: the gradient is not unique at ties
            assert torch.allclose(grad, ref_grad, rtol=1e-8, atol=1e-10), (semiring, smooth)


def test_layered_equals_recursive_on_the_circuits_of_the_methods(method_circuit):
    circuit = method_circuit
    torch.manual_seed(2)
    probs = torch.rand(5, circuit.num_atoms(), dtype=DOUBLE)
    new, old = WmcLayer(circuit), legacy(circuit)
    model = next(iter(circuit.models()))            # evidence that the theory allows
    evidence = {name: model[name] for name in (circuit.atom_order[0], circuit.atom_order[-1])}
    functions = {
        "wmc": lambda layer: layer,
        "semantic_loss": lambda layer: layer.semantic_loss,
        "wmc_with_evidence": lambda layer: (lambda p: layer.wmc_with_evidence(p, evidence)),
        "conditional_log_likelihood":
            lambda layer: (lambda p: layer.conditional_log_likelihood(p, evidence)),
    }
    for name, make in functions.items():
        value, grad = gradient(make(new), probs)
        ref_value, ref_grad = gradient(make(old), probs)
        assert value.shape == (5,), name
        assert torch.allclose(value, ref_value, rtol=1e-9, atol=1e-300), name
        assert torch.allclose(grad, ref_grad, rtol=1e-7, atol=1e-12), name


@pytest.mark.parametrize("semiring", list_semirings())
def test_engines_agree_in_every_algebra_on_the_circuits_of_the_methods(method_circuit,
                                                                       semiring):
    circuit = method_circuit
    torch.manual_seed(3)
    probs = torch.rand(3, circuit.num_atoms(), dtype=DOUBLE)
    value = LayeredEngine(circuit)(probs, semiring)
    reference = RecursiveEngine(circuit)(probs, semiring)
    assert torch.allclose(value, reference, rtol=1e-9, atol=1e-300)


def test_method_objects_use_the_layered_engine_by_default():
    from mowl.nesy.alc_circuit import ALCCircuit, GCI, Atom as C, Or as COr
    from mowl.nesy.moose import NF1, compile_axioms
    moose = compile_axioms([NF1("A", "B")], ["x"])
    alc = ALCCircuit.from_axioms([GCI(C("A"), COr(C("B"), C("C")))], ["x"])
    for layer in (moose.layer, alc.layer):
        assert isinstance(layer._engine, LayeredEngine) and layer.log_space
    probs = torch.rand(len(moose.atoms), dtype=DOUBLE)
    assert float(moose.layer(probs)) == pytest.approx(float(legacy(moose.circuit)(probs)))


# ---------------------------------------------------------------------------
# Structure of the layered form
# ---------------------------------------------------------------------------


def test_layered_form_has_one_layer_per_height_not_per_node(method_circuit):
    layered = LayeredCircuit.from_circuit(method_circuit)
    assert layered.depth <= math.ceil(math.log2(method_circuit.num_atoms())) + 1
    assert layered.n_nodes >= layered.depth
    assert sum(layer.size for layer in layered.layers) == layered.n_nodes
    assert sum(layer.prime.numel() for layer in layered.layers) == layered.n_elements


def test_deep_circuit_drops_dead_values_and_does_not_recurse():
    """A right-linear vtree gives as many layers as atoms; values that no later layer
    reads leave the buffer, and neither engine needs Python recursion."""
    n = 1500
    atoms = [f"a{i}" for i in range(n)]
    clauses = [Or((Not(Atom(atoms[i])), Atom(atoms[i + 1]))) for i in range(n - 1)]
    circuit = compile_theory(GroundTheory(atoms, clauses), vtree="right")
    layered = LayeredCircuit.from_circuit(circuit)
    assert layered.depth > n // 2
    assert any(layer.keep is not None for layer in layered.layers)
    torch.manual_seed(4)
    probs = torch.rand(2, n, dtype=DOUBLE) * 0.2 + 0.4
    for semiring in ("log", "max-plus"):
        value, grad = gradient(lambda p: LayeredEngine(circuit)(p, semiring), probs)
        reference = RecursiveEngine(circuit)(probs, semiring)
        assert torch.allclose(value, reference, rtol=1e-10)
        assert torch.isfinite(grad).all()
    # a monotone chain has n + 1 models: all-false up to some point, true after it
    count = LayeredEngine(circuit).evaluate(torch.ones(n, dtype=DOUBLE),
                                            torch.ones(n, dtype=DOUBLE), "probability", True)
    assert float(count) == n + 1


def test_constant_circuits():
    a = Atom("a")
    tautology = compile_theory(GroundTheory(["a", "b"], [Or((a, Not(a)))]))
    contradiction = compile_theory(GroundTheory(["a", "b"], [a, Not(a)]))
    probs = torch.rand(3, 2, dtype=DOUBLE)
    assert torch.equal(WmcLayer(tautology)(probs), torch.ones(3, dtype=DOUBLE))
    assert torch.equal(WmcLayer(contradiction)(probs), torch.zeros(3, dtype=DOUBLE))
    assert torch.equal(WmcLayer(tautology).semantic_loss(probs), torch.zeros(3, dtype=DOUBLE))
    assert torch.equal(WmcLayer(contradiction).log_wmc(probs),
                       torch.full((3,), -math.inf, dtype=DOUBLE))
    # most probable world of a tautology: every atom at its more probable value
    value, world = WmcLayer(tautology).most_probable_world(probs)
    assert torch.equal(world, probs > 0.5)
    assert torch.allclose(value, torch.log(torch.maximum(probs, 1 - probs)).sum(-1))


def test_a_violated_theory_has_weight_exactly_zero_whatever_the_circuit():
    """Crisp assignments in float32, the free atoms at 0.5: a world that violates the
    theory has weight exactly 0 and a model has a positive weight, for every vtree and
    minimisation. (With the clamp of the original layer a violating world weighs 0 or a
    denormal number, depending on the shape of the circuit.)"""
    from tests.nesy.circuit_helpers import MINIMIZE, holds
    rng = random.Random(12)
    checked = 0
    for theory in random_theories(30, seed=83, max_atoms=6):
        n = len(theory.atoms)
        free = rng.randrange(n)                           # one atom stays undetermined
        worlds, expected = [], []
        for i in range(2 ** n):
            bits = [(i >> k) & 1 for k in range(n)]
            if bits[free]:
                continue
            both = []
            for value in (False, True):
                world = dict(zip(theory.atoms, map(bool, bits)))
                world[theory.atoms[free]] = value
                both.append(all(holds(c, world) for c in theory.clauses))
            row = [float(b) for b in bits]
            row[free] = 0.5
            worlds.append(row)
            expected.append(any(both))
        worlds = torch.tensor(worlds, dtype=torch.float32)
        expected = torch.tensor(expected)
        for vtree in VTREES:
            for minimize in MINIMIZE:
                value = WmcLayer(compile_theory(theory, vtree=vtree, minimize=minimize))(worlds)
                assert torch.equal(value > 0, expected), (vtree, minimize)
                assert torch.equal(value == 0, ~expected), (vtree, minimize)
        checked += int(expected.any()) and int((~expected).any())
    assert checked >= 5


def test_the_clamped_probability_semiring_is_the_original_labelling():
    theory = random_theories(1, seed=5)[0]
    circuit = compile_theory(theory)
    probs = torch.tensor([0.0, 1.0, 0.5, 0.25] * 2, dtype=torch.float32)[:len(theory.atoms)]
    clamped = get_semiring("probability-clamped")
    assert clamped.clamp and not get_semiring("probability").clamp
    pos, neg = clamped.labels(probs)
    assert float(pos[0]) == torch.finfo(torch.float32).tiny and float(neg[1]) == 0.0
    assert torch.equal(RecursiveEngine(circuit)(probs, clamped), original_wmc(circuit, probs))
    assert torch.equal(LayeredEngine(circuit)(probs, clamped).expand(()),
                       original_wmc(circuit, probs).expand(())) or torch.allclose(
        LayeredEngine(circuit)(probs, clamped), original_wmc(circuit, probs))


# ---------------------------------------------------------------------------
# Log space
# ---------------------------------------------------------------------------


def test_log_space_where_probability_space_underflows():
    """300 independent clauses ``a_i or b_i`` with small probabilities: the WMC is about
    1e-510, below the smallest positive float (32 or 64 bit). The log-space loss is exact
    and has a gradient; the probability-space one is stuck at -log(tiny)."""
    k = 300
    atoms = [f"{x}{i}" for i in range(k) for x in "ab"]
    clauses = [Or((Atom(f"a{i}"), Atom(f"b{i}"))) for i in range(k)]
    circuit = compile_theory(GroundTheory(atoms, clauses))
    probs = torch.full((2 * k,), 0.01, dtype=torch.float32)
    expected = -k * math.log(0.01 + 0.01 - 0.0001)

    new, old = WmcLayer(circuit), legacy(circuit)
    assert float(new(probs)) == 0.0                              # underflow
    stuck, stuck_grad = gradient(old.semantic_loss, probs)
    assert float(stuck) == pytest.approx(-math.log(torch.finfo(torch.float32).tiny))
    assert float(stuck_grad.abs().max()) == 0.0                  # nothing to learn from

    loss, grad = gradient(new.semantic_loss, probs)
    assert float(loss) == pytest.approx(expected, rel=1e-5)
    # d/dp of -log(p + q - pq) is -(1 - q) / (p + q - pq)
    assert torch.allclose(grad, torch.full_like(grad, -0.99 / 0.0199), rtol=1e-4)
    logits = torch.logit(probs)
    assert float(new.log_wmc_from_logits(logits)) == pytest.approx(-expected, rel=1e-5)


def test_log_space_equals_log_of_probability_space_when_nothing_underflows(method_circuit):
    torch.manual_seed(5)
    probs = torch.rand(4, method_circuit.num_atoms(), dtype=DOUBLE)
    layer = WmcLayer(method_circuit)
    assert torch.allclose(layer.log_wmc(probs), torch.log(layer(probs)), rtol=1e-10)
    assert torch.allclose(layer.log_wmc_from_logits(torch.logit(probs)),
                          torch.log(layer(probs)), rtol=1e-10)
    assert torch.allclose(layer.semantic_loss(probs), -torch.log(layer(probs)), rtol=1e-10)


def test_log_space_gradients_are_finite_at_hard_probabilities():
    theory = GroundTheory(["a", "b", "c"], [Or((Atom("a"), Atom("b"))), Or((Not(Atom("a")),
                                                                            Atom("c")))])
    layer = WmcLayer(compile_theory(theory))
    for values in ([0.0, 1.0, 0.3], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5], [1.0, 1.0, 1.0]):
        probs = torch.tensor(values, dtype=torch.float32)
        loss, grad = gradient(layer.semantic_loss, probs)
        assert torch.isfinite(loss) and torch.isfinite(grad).all(), values
        cll, grad = gradient(lambda p: layer.conditional_log_likelihood(p, {"b": True}), probs)
        assert torch.isfinite(cll) and torch.isfinite(grad).all(), values


# ---------------------------------------------------------------------------
# Batching and evidence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["layered", "recursive"])
def test_batch_shapes(engine, method_circuit):
    n = method_circuit.num_atoms()
    layer = WmcLayer(method_circuit, engine=engine)
    torch.manual_seed(6)
    probs = torch.rand(2, 3, n, dtype=DOUBLE)
    evidence = {method_circuit.atom_order[1]: True}
    functions = [layer, layer.semantic_loss, layer.log_wmc,
                 lambda p: layer.wmc_with_evidence(p, evidence),
                 lambda p: layer.conditional_log_likelihood(p, evidence),
                 lambda p: layer.evaluate(p, "max-product"),
                 lambda p: layer.evaluate(p, "godel", evidence=evidence)]
    for function in functions:
        full = function(probs)
        assert full.shape == (2, 3)
        assert function(probs[0]).shape == (3,)
        assert function(probs[0, 0]).shape == ()
        assert function(probs[:, :0]).shape == (2, 0)
        assert torch.allclose(full[1, 2], function(probs[1, 2]), rtol=1e-12)
        assert torch.allclose(full[0], function(probs[0]), rtol=1e-12)
    value, world = layer.most_probable_world(probs)
    assert value.shape == (2, 3) and world.shape == (2, 3, n) and world.dtype == torch.bool


def test_wrong_number_of_atoms_is_an_error(method_circuit):
    layer = WmcLayer(method_circuit)
    bad = torch.rand(method_circuit.num_atoms() + 1)
    for function in (layer, layer.semantic_loss, layer.log_wmc, layer.evaluate,
                     layer.log_wmc_from_logits, layer.most_probable_world):
        with pytest.raises(ValueError, match="atom probabilities"):
            function(bad)


@pytest.mark.parametrize("engine", ["layered", "recursive"])
def test_evidence_and_conditioning_against_enumeration(engine):
    torch.manual_seed(7)
    rng = random.Random(7)
    probability = get_semiring("probability")
    checked = 0
    for theory in random_theories(40, seed=17, max_atoms=7):
        n = len(theory.atoms)
        circuit = compile_theory(theory)
        layer = WmcLayer(circuit, engine=engine)
        probs = torch.rand(3, n, dtype=DOUBLE)
        chosen = rng.sample(theory.atoms, k=min(n, rng.randint(1, 2)))
        evidence = {a: rng.random() < 0.5 for a in chosen}
        # WMC(theory and evidence) = sum over the models that agree with the evidence,
        # the evidence atoms counted with weight 1
        clamped = probs.clone()
        for a, v in evidence.items():
            clamped[:, theory.atoms.index(a)] = 1.0 if v else 0.0
        joint = brute_force_batch(theory, clamped, probability, evidence)
        total = brute_force_batch(theory, probs, probability)
        assert torch.allclose(layer.wmc_with_evidence(probs, evidence).expand(3), joint,
                              rtol=1e-10, atol=1e-14)
        assert torch.allclose(layer.evaluate(probs, evidence=evidence).expand(3), joint,
                              rtol=1e-10, atol=1e-14)
        if float(joint.min()) > 1e-9:
            checked += 1
            cll = layer.conditional_log_likelihood(probs, evidence)
            assert torch.allclose(cll, torch.log(joint) - torch.log(total), rtol=1e-8,
                                  atol=1e-10)
            assert torch.allclose(layer.log_wmc(probs, evidence), torch.log(joint),
                                  rtol=1e-8, atol=1e-10)
    assert checked >= 10


def test_evidence_does_not_modify_the_input():
    circuit = compile_theory(GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))]))
    probs = torch.tensor([0.3, 0.4], dtype=DOUBLE)
    before = probs.clone()
    layer = WmcLayer(circuit)
    assert float(layer.wmc_with_evidence(probs, {"a": False})) == pytest.approx(0.4)
    assert float(layer.conditional_log_likelihood(probs, {"a": True})) == pytest.approx(
        math.log(1.0 / (1 - 0.7 * 0.6)))
    layer.most_probable_world(probs, {"a": False})
    assert torch.equal(probs, before)


# ---------------------------------------------------------------------------
# Engines as parts
# ---------------------------------------------------------------------------


def test_engine_can_be_a_name_a_class_or_an_object():
    circuit = compile_theory(GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))]))
    probs = torch.tensor([0.3, 0.4], dtype=DOUBLE)
    assert {"layered", "recursive"} <= set(list_engines())
    shared = LayeredEngine(circuit)
    for engine in ("layered", "recursive", LayeredEngine, RecursiveEngine, shared):
        assert float(WmcLayer(circuit, engine=engine)(probs)) == pytest.approx(1 - 0.7 * 0.6)
    assert WmcLayer(circuit, engine=shared)._engine is shared
    with pytest.raises(ValueError, match="unknown engine"):
        WmcLayer(circuit, engine="no-such-engine")
    with pytest.raises(TypeError):
        make_engine(3, circuit)


def test_a_registered_engine_is_used_by_the_layer():
    calls = []

    class Counting(RecursiveEngine):
        def evaluate(self, pos, neg, semiring="probability", smooth=None):
            calls.append(get_semiring(semiring).name)
            return super().evaluate(pos, neg, semiring, smooth)

    register_engine("counting-test", Counting)
    circuit = compile_theory(GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))]))
    layer = WmcLayer(circuit, engine="counting-test")
    probs = torch.tensor([0.3, 0.4], dtype=DOUBLE)
    layer(probs), layer.semantic_loss(probs), layer.evaluate(probs, "godel")
    assert calls == ["probability", "log", "godel"]


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


def _device_check(device, circuit):
    torch.manual_seed(8)
    cpu_probs = torch.rand(6, circuit.num_atoms(), dtype=DOUBLE)
    layer = WmcLayer(circuit)
    evidence = {circuit.atom_order[0]: True}
    functions = [layer, layer.semantic_loss,
                 lambda p: layer.wmc_with_evidence(p, evidence),
                 lambda p: layer.conditional_log_likelihood(p, evidence)]
    functions += [lambda p, s=s: layer.evaluate(p, s) for s in list_semirings()]
    for function in functions:
        reference, reference_grad = gradient(function, cpu_probs)
        value, grad = gradient(function, cpu_probs.to(device))
        assert value.device.type == device.type and grad.device.type == device.type
        assert torch.allclose(value.cpu(), reference, rtol=1e-9, atol=1e-300)
        assert torch.allclose(grad.cpu(), reference_grad, rtol=1e-6, atol=1e-10)
    value, world = layer.most_probable_world(cpu_probs.to(device))
    assert world.device.type == device.type
    assert torch.equal(world.cpu(), layer.most_probable_world(cpu_probs)[1])
    # the same layer keeps serving both devices
    assert torch.allclose(layer(cpu_probs), layer(cpu_probs.to(device)).cpu(), rtol=1e-12)


def test_cpu(method_circuit):
    _device_check(torch.device("cpu"), method_circuit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu(method_circuit):
    _device_check(torch.device("cuda"), method_circuit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_float32_training_step_on_a_method_circuit(method_circuit):
    """The use in training: float32 logits on the GPU, loss and backward on the GPU."""
    device = torch.device("cuda")
    torch.manual_seed(9)
    logits = torch.randn(32, method_circuit.num_atoms(), device=device, requires_grad=True)
    layer = WmcLayer(method_circuit)
    loss = layer.semantic_loss(torch.sigmoid(logits)).mean()
    loss.backward()
    assert loss.device.type == "cuda" and torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all() and float(logits.grad.abs().sum()) > 0
    reference = legacy(method_circuit).semantic_loss(torch.sigmoid(logits.detach().cpu())).mean()
    assert float(loss) == pytest.approx(float(reference), rel=1e-4)
