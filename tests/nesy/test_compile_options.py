"""Tests of the compile-time options of ``compile_theory`` (vtree, minimisation): they
change the size of the SDD, never the function it represents."""

import random

import pytest
import torch

pytest.importorskip("pysdd")

from mowl.nesy.circuits import (Atom, GroundTheory, Not, Or, WmcLayer,  # noqa: E402
                                compile_theory)
from mowl.nesy.circuits import circuit as circuit_module  # noqa: E402
from tests.nesy.circuit_helpers import (MINIMIZE, VTREES, brute_force_batch, models,  # noqa: E402
                                        random_theories)
from mowl.nesy.circuits.semiring import PROBABILITY  # noqa: E402

DOUBLE = torch.float64


def banded_theory(n=24, width=3, seed=0):
    """Clauses over atoms that are close in a hidden order, presented shuffled: the
    balanced vtree over the given order is poor, so there is something to minimise."""
    rng = random.Random(seed)
    hidden = [f"a{i}" for i in range(n)]
    clauses = []
    for i in range(n - width):
        picked = rng.sample(hidden[i:i + width + 1], 3)
        clauses.append(Or(tuple(Atom(a) if rng.random() < 0.5 else Not(Atom(a))
                                for a in picked)))
    atoms = hidden[:]
    rng.shuffle(atoms)
    return GroundTheory(atoms, clauses)


@pytest.mark.parametrize("minimize", MINIMIZE)
@pytest.mark.parametrize("vtree", VTREES)
def test_options_preserve_model_count_and_wmc_on_random_formulas(vtree, minimize):
    torch.manual_seed(0)
    for theory in random_theories(25, seed=71):
        circuit = compile_theory(theory, vtree=vtree, minimize=minimize)
        assert circuit.atom_order == theory.atoms
        assert circuit.atom_to_lit == {a: i + 1 for i, a in enumerate(theory.atoms)}
        assert circuit.model_count() == sum(1 for _ in models(theory))
        probs = torch.rand(2, len(theory.atoms), dtype=DOUBLE)
        expected = brute_force_batch(theory, probs, PROBABILITY)
        for engine in ("layered", "recursive"):
            value = WmcLayer(circuit, engine=engine)(probs).expand(2)
            assert torch.allclose(value, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("minimize", ["final", "auto"])
def test_minimisation_preserves_the_function_of_a_larger_theory(minimize):
    theory = banded_theory()
    plain = compile_theory(theory, minimize="none")
    small = compile_theory(theory, minimize=minimize)
    assert small.model_count() == plain.model_count() > 0
    torch.manual_seed(1)
    probs = torch.rand(8, len(theory.atoms), dtype=DOUBLE)
    a, b = WmcLayer(plain), WmcLayer(small)
    assert torch.allclose(a(probs), b(probs), rtol=1e-9)
    assert torch.allclose(a.semantic_loss(probs), b.semantic_loss(probs), rtol=1e-9)
    assert torch.allclose(a.evaluate(probs, "max-plus"), b.evaluate(probs, "max-plus"), rtol=1e-9)
    evidence = {theory.atoms[0]: True, theory.atoms[5]: False}
    assert torch.allclose(a.wmc_with_evidence(probs, evidence),
                          b.wmc_with_evidence(probs, evidence), rtol=1e-9, atol=1e-300)
    assert not small.manager.is_auto_gc_and_minimize_on()


def test_minimisation_of_a_few_hundred_atoms_with_a_running_jvm():
    """PySDD's vtree search recurses deeply and the JVM leaves the main thread little
    stack: on the main thread this theory ends in a segmentation fault. The compiler
    runs the minimisation on a thread with a large stack."""
    import jpype
    import mowl
    mowl.init_jvm("2g")                      # no effect if the JVM is already running
    assert jpype.isJVMStarted()
    theory = banded_theory(n=200, width=4, seed=3)
    theory = GroundTheory(sorted(theory.atoms, key=lambda a: int(a[1:])), theory.clauses)
    plain = compile_theory(theory, minimize="none")
    small = compile_theory(theory, minimize="auto")
    torch.manual_seed(3)
    probs = torch.rand(4, 200, dtype=DOUBLE)
    assert torch.allclose(WmcLayer(plain).log_wmc(probs), WmcLayer(small).log_wmc(probs),
                          rtol=1e-9)
    with pytest.raises(TypeError, match="unknown formula"):     # errors come back
        compile_theory(GroundTheory(["a"], ["not a formula"]), minimize="auto")


def test_adaptive_minimisation_starts_only_when_the_circuit_grows(monkeypatch):
    theory = banded_theory()
    plain = compile_theory(theory, minimize="none")
    assert circuit_module.DEFAULT_MINIMIZE == "adaptive"
    # below the threshold nothing is minimised: the same SDD as "none"
    assert compile_theory(theory).size() == plain.size()
    assert compile_theory(theory, minimize="adaptive").size() == plain.size()
    # with a threshold this theory crosses, the dynamic minimisation takes over
    monkeypatch.setattr(circuit_module, "ADAPTIVE_MIN_SIZE", 50)
    monkeypatch.setattr(circuit_module, "ADAPTIVE_ELEMENTS_PER_ATOM", 2)
    small = compile_theory(theory)
    assert small.size() < plain.size()
    assert not small.manager.is_auto_gc_and_minimize_on()
    assert small.model_count() == plain.model_count()
    torch.manual_seed(4)
    probs = torch.rand(6, len(theory.atoms), dtype=DOUBLE)
    assert torch.allclose(WmcLayer(small).log_wmc(probs), WmcLayer(plain).log_wmc(probs),
                          rtol=1e-9)
    # and the random formulas of the other tests under the low threshold
    for random_theory in random_theories(30, seed=73):
        circuit = compile_theory(random_theory)
        assert circuit.model_count() == sum(1 for _ in models(random_theory))


def test_final_minimisation_does_not_enlarge_the_circuit():
    theory = banded_theory()
    plain = compile_theory(theory, minimize="none")
    small = compile_theory(theory, minimize="final")
    assert small.size() <= plain.size()
    assert small.size() < plain.size()        # this theory is built to be improvable


def test_minimisation_on_the_circuits_of_the_methods():
    """Recompile the ground theories of Moose and DL-NeSy with every option."""
    from mowl.nesy.alc_circuit import ALCCircuit, GCI, Atom as C, Bot, Exists, Or as COr
    from mowl.nesy.alc_circuit import And as CAnd
    from mowl.nesy.moose import NF1, NF2, NF3, NF4, NF5, compile_axioms
    moose = compile_axioms([NF1("Dog", "Animal"), NF2("Dog", "Cat", "Both"), NF5("Both"),
                            NF3("Dog", "owner", "Person"), NF4("owner", "Person", "Pet")],
                           ["x", "y"])
    alc = ALCCircuit.from_axioms([GCI(C("A"), COr(C("B"), C("C"))),
                                  GCI(CAnd(C("B"), C("C")), Bot()),
                                  GCI(C("A"), Exists("r", C("B")))], ["a", "b"])
    for theory, reference in ((moose.theory, moose.circuit),
                              (GroundTheory(alc.ground.atoms, alc.ground.clauses), alc.circuit)):
        torch.manual_seed(2)
        probs = torch.rand(4, len(theory.atoms), dtype=DOUBLE)
        expected = WmcLayer(reference, engine="recursive")(probs)
        for vtree in ("balanced", "right"):
            for minimize in MINIMIZE:
                circuit = compile_theory(theory, vtree=vtree, minimize=minimize)
                assert circuit.model_count() == reference.model_count()
                assert torch.allclose(WmcLayer(circuit)(probs), expected, rtol=1e-9)


def test_option_values():
    from pysdd.sdd import Vtree
    theory = GroundTheory(["a", "b", "c"], [Or((Atom("a"), Atom("b"))), Not(Atom("c"))])
    assert circuit_module.DEFAULT_MINIMIZE in circuit_module.MINIMIZE_MODES
    assert set(circuit_module.VTREE_TYPES) == set(VTREES)
    counts = {compile_theory(theory, minimize=m).model_count()
              for m in (None, True, False, "none", "final", "auto", "adaptive")}
    assert counts == {3}
    # a vtree object with its own variable order
    custom = Vtree(var_count=3, var_order=[3, 1, 2], vtree_type="right")
    assert compile_theory(theory, vtree=custom).model_count() == 3
    with pytest.raises(ValueError, match="minimize"):
        compile_theory(theory, minimize="sometimes")
    with pytest.raises(ValueError, match="vtree"):
        compile_theory(theory, vtree="diagonal")
    with pytest.raises(ValueError, match="empty"):
        compile_theory(GroundTheory([], []))
    with pytest.raises(TypeError):
        compile_theory(theory, "right")       # options are keyword-only


def test_positional_call_of_the_methods_is_unchanged():
    """``compile_theory(theory)`` is what the three methods call."""
    theory = GroundTheory(["a", "b"], [Or((Atom("a"), Atom("b")))])
    circuit = compile_theory(theory)
    assert circuit.model_count() == 3 and circuit.size() > 0
    assert circuit.wmc({"a": (0.3, 0.7), "b": (0.4, 0.6)}) == pytest.approx(1 - 0.7 * 0.6)
    assert len(list(circuit.models())) == 3
