"""Batched proof-based compilation (QueryBatch, compile_many), the fast absorption and the
provenance computed in dependency order."""

import itertools
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pysdd")

from mowl.nesy.circuits.provenance import (  # noqa: E402
    Exact, HornSource, Proof, Proofs, QueryBatch, TooManyProofs, _iterate, compile_many,
    evaluate, dnf_formula, minimise, proof_sets)
from mowl.nesy.moose import NF1, NF2, NF4, MooseProofs  # noqa: E402


def random_program(rng, n_inputs=5, n_derived=6, n_rules=14, cyclic=True):
    inputs = [f"i{k}" for k in range(n_inputs)]
    derived = [f"d{k}" for k in range(n_derived)]
    rules = []
    for _ in range(n_rules):
        h = rng.randrange(n_derived)
        pool = inputs + (derived if cyclic else derived[:h])
        body = tuple(rng.sample(pool, rng.randint(1, min(3, len(pool)))))
        rules.append((derived[h], body))
    return inputs, derived, rules


@pytest.mark.parametrize("seed", range(60))
def test_minimise_is_the_antichain_of_minimal_proofs(seed):
    rng = random.Random(seed)
    proofs = [Proof(rng.sample("abcdefg", rng.randint(0 if rng.random() < 0.05 else 1, 4)))
              for _ in range(rng.randint(0, 14))]
    expected = {p for p in set(proofs) if not any(q < p for q in set(proofs))}
    result = minimise(proofs)
    assert set(result) == expected
    assert len(result) == len(set(result))
    assert [len(p) for p in result] == sorted(len(p) for p in result)


def test_minimise_of_single_atoms_and_of_the_empty_proof():
    units = [Proof((a,)) for a in "abcab"]
    assert set(minimise(units)) == {Proof((a,)) for a in "abc"}
    assert minimise(units + [Proof()]) == [Proof()]
    assert minimise([]) == []


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("cyclic", [False, True])
def test_dependency_order_gives_the_proofs_of_the_fixpoint_iteration(seed, cyclic):
    rng = random.Random(seed)
    inputs, derived, rules = random_program(rng, cyclic=cyclic)
    certain = [inputs[0]] if seed % 5 == 0 else []
    found = proof_sets(rules, inputs, derived, certain=certain)
    reference = {a: [Proof((a,))] for a in inputs}
    reference.update({a: [Proof()] for a in certain})
    _iterate(range(len(rules)), rules, reference, Exact(), None)
    for goal in derived:
        assert set(found[goal]) == set(reference.get(goal, [])), goal


@pytest.mark.parametrize("seed", range(40))
def test_proofs_are_exactly_the_worlds_in_which_the_goal_is_derived(seed):
    rng = random.Random(1000 + seed)
    inputs, derived, rules = random_program(rng)
    found = proof_sets(rules, inputs, derived)
    for values in itertools.product([False, True], repeat=len(inputs)):
        world = {a for a, v in zip(inputs, values) if v}
        known, changed = set(world), True
        while changed:
            changed = False
            for head, body in rules:
                if head not in known and all(b in known for b in body):
                    known.add(head)
                    changed = True
        for goal in derived:
            assert evaluate(dnf_formula(found[goal]), world) == (goal in known)


def test_proof_limit_still_raises():
    rules = [("g", (f"a{i}", f"b{j}")) for i in range(4) for j in range(4)]
    inputs = [f"a{i}" for i in range(4)] + [f"b{j}" for j in range(4)]
    with pytest.raises(TooManyProofs):
        proof_sets(rules, inputs, ["g"], reducer=Exact(max_proofs=5))
    assert len(proof_sets(rules, inputs, ["g"], reducer=Exact(max_proofs=16))["g"]) == 16


def brute_force(rules, inputs, goals, probs):
    """P(goal derived) by enumeration of the worlds of the input atoms."""
    out = torch.zeros(len(goals), dtype=probs.dtype)
    for values in itertools.product([False, True], repeat=len(inputs)):
        weight = torch.ones((), dtype=probs.dtype)
        for p, v in zip(probs, values):
            weight = weight * (p if v else 1 - p)
        known, changed = {a for a, v in zip(inputs, values) if v}, True
        while changed:
            changed = False
            for head, body in rules:
                if head not in known and all(b in known for b in body):
                    known.add(head)
                    changed = True
        for k, goal in enumerate(goals):
            if goal in known:
                out[k] = out[k] + weight
    return out


@pytest.mark.parametrize("seed", range(40))
def test_query_batch_equals_enumeration_and_single_queries(seed):
    rng = random.Random(2000 + seed)
    inputs, derived, rules = random_program(rng, cyclic=seed % 2 == 0)
    source = HornSource(rules, inputs)
    goals = derived + inputs[:2] + ["never"]
    batch = compile_many(source, goals)
    assert sorted(batch.closed_form + batch.compiled + batch.always + batch.never) \
        == list(range(len(goals)))
    g = torch.Generator().manual_seed(seed)
    probs = 0.05 + 0.9 * torch.rand(3, len(inputs), generator=g, dtype=torch.float64)
    values = batch(probs)
    assert values.shape == (3, len(goals))
    for row in range(3):
        expected = brute_force(rules, inputs, goals, probs[row])
        assert torch.allclose(values[row], expected, atol=1e-10)
    assert torch.allclose(batch.log_prob(probs)[:, :-1].exp(), values[:, :-1], atol=1e-10)
    assert torch.all(values[:, -1] == 0)


def hierarchy(k, seed):
    rng = random.Random(seed)
    axioms = []
    for i in range(1, k):
        parents = {rng.randrange(max(0, i - 12), i)}
        if rng.random() < 0.5:
            parents.add(rng.randrange(0, i))
        axioms += [NF1(f"C{i}", f"C{p}") for p in parents]
    return axioms


@pytest.mark.parametrize("seed", range(5))
def test_class_hierarchy_needs_no_circuit(seed):
    k = 60
    source = MooseProofs(hierarchy(k, seed), [(f"C{i}", "p") for i in range(k)])
    goals = [source.atom(f"C{i}", "p") for i in range(k)]
    batch = source.compile_many(goals)
    assert batch.size()["closed_form"] == k and batch.size()["compiled"] == 0
    g = torch.Generator().manual_seed(seed)
    probs = (0.05 + 0.9 * torch.rand(4, 2, k, generator=g, dtype=torch.float64))
    probs.requires_grad_(True)
    values = batch(probs)
    assert values.shape == (4, 2, k)
    supers = source.completion.sub_super
    for i in range(k):
        below = [j for j in range(k) if f"C{i}" in supers.get(f"C{j}", ())]
        expected = 1 - torch.prod(1 - probs[..., below], dim=-1)
        assert torch.allclose(values[..., i], expected, atol=1e-12)
    # the same numbers as the queries compiled one by one into circuits
    for i in (0, k // 3, k - 1):
        single = source.compile(goals[i])
        assert torch.allclose(values[..., i], single(probs), atol=1e-10)
    batch.log_prob(probs).sum().backward()
    assert torch.isfinite(probs.grad).all()


def test_gradient_of_the_closed_form_against_finite_differences():
    source = MooseProofs(hierarchy(12, 3), [(f"C{i}", "p") for i in range(12)])
    batch = source.compile_many([source.atom(f"C{i}", "p") for i in range(12)])
    probs = (0.2 + 0.6 * torch.rand(2, 12, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda p: batch(p), (probs,), atol=1e-6)
    assert torch.autograd.gradcheck(lambda p: batch.log_complement(p), (probs,), atol=1e-6)


def test_overlapping_proofs_go_to_circuits_and_agree():
    axioms = [NF1("B", "A"), NF1("C", "A"), NF2("B", "C", "D"), NF1("D", "E"), NF1("B", "E"),
              NF2("A", "F", "G"), NF4("r", "B", "H")]
    inputs = [(c, "x") for c in "ABCDEFG"] + [(c, "y") for c in "ABC"] + [("r", "x", "y")]
    source = MooseProofs(axioms, inputs)
    goals = [source.atom(c, "x") for c in "ABCDEFGH"]
    batch = source.compile_many(goals)
    assert batch.size()["compiled"] >= 1 and batch.size()["closed_form"] >= 1
    probs = torch.rand(5, len(inputs), dtype=torch.float64)
    values = batch(probs)
    for k, goal in enumerate(goals):
        assert torch.allclose(values[:, k], source.compile(goal)(probs), atol=1e-10), goal


def test_proofs_of_several_atoms_without_overlap_are_closed_form():
    rules = [("g", ("a", "b")), ("g", ("c",)), ("g", ("d", "e", "f")), ("h", ("a", "b"))]
    inputs = list("abcdef")
    batch = compile_many(HornSource(rules, inputs), ["g", "h"])
    assert batch.closed_form == [0, 1] and not batch.compiled
    probs = torch.rand(6, dtype=torch.float64)
    expected = brute_force(rules, inputs, ["g", "h"], probs)
    assert torch.allclose(batch(probs), expected, atol=1e-12)


def test_certain_atoms_hard_probabilities_and_limits():
    rules = [("g", ("a",)), ("g", ("b",)), ("t", ("sure",)), ("u", ("missing",))]
    source = HornSource(rules, ["a", "b"], certain_atoms=["sure"])
    batch = compile_many(source, ["g", "t", "u"])
    assert batch.always == [1] and batch.never == [2]
    values = batch(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.3, 0.5]], dtype=torch.float64))
    assert torch.allclose(values[:, 0], torch.tensor([0.0, 1.0, 0.65], dtype=torch.float64),
                          atol=1e-9)
    assert torch.all(values[:, 1] == 1) and torch.all(values[:, 2] == 0)
    with pytest.raises(ValueError):
        compile_many(source, ["g"], route=object())
    many = [("g", (f"a{i}", f"b{j}")) for i in range(4) for j in range(4)]
    wide = HornSource(many, [f"a{i}" for i in range(4)] + [f"b{j}" for j in range(4)])
    with pytest.raises(TooManyProofs):
        compile_many(wide, ["g"], route=Proofs(max_proofs=5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_query_batch_on_gpu():
    source = MooseProofs(hierarchy(40, 0), [(f"C{i}", "p") for i in range(40)])
    batch = source.compile_many([source.atom(f"C{i}", "p") for i in range(40)])
    probs = torch.rand(8, 40, dtype=torch.float64)
    on_gpu = batch(probs.cuda())
    assert on_gpu.is_cuda and torch.allclose(on_gpu.cpu(), batch(probs), atol=1e-12)


def test_query_batch_is_a_plain_object_over_proofs():
    batch = QueryBatch(["a", "b", "c"], ["x", "y"],
                       {"x": [Proof(("a",)), Proof(("b",))], "y": [Proof(("b", "c"))]})
    probs = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)
    assert torch.allclose(batch(probs), torch.tensor([0.75, 0.25], dtype=torch.float64))
