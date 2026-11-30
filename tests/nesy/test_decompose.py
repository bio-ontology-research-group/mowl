"""Independent components and merged disjunctions: both leave the weighted model count
unchanged."""

import itertools
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pysdd")

from mowl.nesy.circuits import (  # noqa: E402
    And, Atom, ComponentWmc, MergedDisjunctions, Not, Or, WmcLayer, compile_theory,
    split_components)
from mowl.nesy.circuits.provenance import _Theory, evaluate  # noqa: E402


def random_formula(rng, atoms, depth=2):
    if depth == 0 or rng.random() < 0.3:
        atom = Atom(rng.choice(atoms))
        return Not(atom) if rng.random() < 0.4 else atom
    parts = tuple(random_formula(rng, atoms, depth - 1) for _ in range(rng.randint(2, 3)))
    return And(parts) if rng.random() < 0.4 else Or(parts)


def enumerate_wmc(atoms, clauses, probs):
    total = torch.zeros((), dtype=probs.dtype)
    for values in itertools.product([False, True], repeat=len(atoms)):
        world = dict(zip(atoms, values))
        if all(evaluate(f, world) for f in clauses):
            weight = torch.ones((), dtype=probs.dtype)
            for p, v in zip(probs, values):
                weight = weight * (p if v else 1 - p)
            total = total + weight
    return total


def blocks_theory(rng, n_blocks, with_free=True):
    atoms, clauses = [], []
    for b in range(n_blocks):
        block = [f"b{b}_{i}" for i in range(rng.randint(1, 3))]
        atoms += block
        clauses += [random_formula(rng, block) for _ in range(rng.randint(1, 2))]
    if with_free:
        atoms.append("free")
    order = list(range(len(clauses)))
    rng.shuffle(order)
    rng.shuffle(atoms)
    return atoms, [clauses[i] for i in order]


def test_split_components_groups_formulas_that_share_atoms():
    a, b, c, d, e = (Atom(x) for x in "abcde")
    clauses = [Or((a, b)), Not(c), Or((b, d)), And(()), e, Or((d, Not(a)))]
    groups = split_components(clauses)
    assert groups[0] == [0, 2, 5]
    assert sorted(map(tuple, groups[1:])) == [(1,), (3,), (4,)]
    assert split_components([]) == []


@pytest.mark.parametrize("seed", range(40))
def test_component_wmc_equals_the_whole_circuit_and_enumeration(seed):
    rng = random.Random(seed)
    atoms, clauses = blocks_theory(rng, rng.randint(1, 4))
    theory = _Theory(atoms, clauses)
    parts = ComponentWmc(theory)
    g = torch.Generator().manual_seed(seed)
    probs = (0.05 + 0.9 * torch.rand(3, len(atoms), generator=g, dtype=torch.float64))
    probs.requires_grad_(True)
    whole = WmcLayer(compile_theory(theory))
    expected = torch.stack([enumerate_wmc(atoms, clauses, row) for row in probs])
    assert torch.allclose(parts(probs), expected, atol=1e-10)
    if bool((expected > 0).all()):
        assert torch.allclose(parts.log_wmc(probs), whole.log_wmc(probs), atol=1e-9)
        (grad,) = torch.autograd.grad(parts.log_wmc(probs).sum(), probs)
        (reference,) = torch.autograd.grad(whole.log_wmc(probs).sum(), probs)
        assert torch.allclose(grad, reference, atol=1e-8)
        assert torch.allclose(parts.semantic_loss(probs), -parts.log_wmc(probs))
    assert parts.size()["components"] == len(split_components(clauses))


def test_component_wmc_batch_shapes_and_free_atoms():
    theory = _Theory(["a", "free", "b"], [Atom("a"), Not(Atom("b"))])
    parts = ComponentWmc(theory)
    probs = torch.tensor([0.3, 0.9, 0.2], dtype=torch.float64)
    assert parts(probs).shape == ()
    assert torch.allclose(parts(probs), torch.tensor(0.3 * 0.8, dtype=torch.float64))
    assert parts(probs.expand(2, 5, 3)).shape == (2, 5)
    assert parts.size() == {"components": 2, "largest_component": 1,
                            "circuit_size": parts.size()["circuit_size"]}


def test_component_wmc_takes_a_compile_function():
    seen = []

    def compile(part):
        seen.append(list(part.atoms))
        return compile_theory(part)

    ComponentWmc(_Theory(["a", "b", "c"], [Or((Atom("a"), Atom("c"))), Atom("b")]), compile)
    assert sorted(seen) == [["a", "c"], ["b"]]


@pytest.mark.parametrize("seed", range(40))
def test_merged_disjunctions_leave_the_count_unchanged(seed):
    rng = random.Random(100 + seed)
    atoms = [f"x{i}" for i in range(rng.randint(3, 9))]
    names = [f"D{i}" for i in range(rng.randint(1, 4))]
    sets = {n: rng.sample(atoms, rng.randint(0, len(atoms))) for n in names}
    merged = MergedDisjunctions(sets, atoms)
    assert len(merged.variables) <= min(len(atoms), 2 ** len(names) - 1)
    # a random theory over the disjunctions
    terms = [Atom(n) for n in names]
    over_terms = [random_formula(rng, names) for _ in range(rng.randint(1, 3))]

    def expand(f, table):
        if isinstance(f, Atom):
            return table[f.name]
        if isinstance(f, Not):
            return Not(expand(f.arg, table))
        return type(f)(tuple(expand(g, table) for g in f.args))

    original = {n: Or(tuple(Atom(a) for a in sets[n])) for n in names}
    reduced = {n: merged.formula(n) for n in names}
    g = torch.Generator().manual_seed(seed)
    probs = 0.05 + 0.9 * torch.rand(len(atoms), generator=g, dtype=torch.float64)
    expected = enumerate_wmc(atoms, [expand(f, original) for f in over_terms], probs)
    value = enumerate_wmc(merged.variables, [expand(f, reduced) for f in over_terms],
                          merged.probabilities(probs))
    assert torch.allclose(value, expected, atol=1e-10)
    assert len(terms) == len(names)


def test_merged_disjunctions_signatures_and_batches():
    sets = {"A": ["a", "b", "c"], "B": ["c", "d"], "C": []}
    merged = MergedDisjunctions(sets, ["a", "b", "c", "d", "e"], prefix="v")
    assert merged.variable_of.tolist() == [0, 0, 1, 2, -1]
    assert merged.members == {"A": ["v0", "v1"], "B": ["v1", "v2"], "C": []}
    assert merged.formula("C") == Or(())
    probs = torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.9]], dtype=torch.float64)
    assert torch.allclose(merged.probabilities(probs),
                          torch.tensor([[0.75, 0.2, 0.1]], dtype=torch.float64))
    assert merged.probabilities(probs.expand(4, 3, 5)).shape == (4, 3, 3)
    probs = probs.clone().requires_grad_(True)
    merged.probabilities(probs).sum().backward()
    assert probs.grad[0, 4] == 0 and torch.isfinite(probs.grad).all()
    with pytest.raises(KeyError):
        MergedDisjunctions({"A": ["zz"]}, ["a"])


def test_merged_disjunctions_and_components_together():
    # has(X) over 3 individuals and a small hierarchy, as one theory
    classes = ["Root", "Left", "Right", "Leaf"]
    below = {"Root": classes, "Left": ["Left", "Leaf"], "Right": ["Right"], "Leaf": ["Leaf"]}
    atoms = [f"{c}({p})" for p in "xyz" for c in classes]
    sets = {c: [f"{d}({p})" for p in "xyz" for d in below[c]] for c in classes}
    merged = MergedDisjunctions(sets, atoms)
    assert len(merged.variables) == 4                # one per class: individuals sum out
    theory = [Or((Not(merged.formula("Left")), merged.formula("Right"))),
              Not(merged.formula("Leaf"))]
    parts = ComponentWmc(_Theory(merged.variables, theory))
    g = torch.Generator().manual_seed(0)
    probs = 0.05 + 0.4 * torch.rand(len(atoms), generator=g, dtype=torch.float64)

    def original(name):
        return Or(tuple(Atom(a) for a in sets[name]))

    expected = enumerate_wmc(atoms, [Or((Not(original("Left")), original("Right"))),
                                     Not(original("Leaf"))], probs)
    assert torch.allclose(parts(merged.probabilities(probs)), expected, atol=1e-10)
