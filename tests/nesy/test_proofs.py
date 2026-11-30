"""Tests of proof-based compilation (mowl.nesy.circuits.provenance, .bounds and
mowl.nesy.moose.proofs).

The reference everywhere is brute force: enumerate the worlds (truth assignments to the
input atoms), decide what is derived in each world by plain saturation
(``MooseProofs.closure``, no provenance) or, on OWL ontologies, by ELK, and add up the
probabilities of the worlds in which the query holds.
"""

import itertools
import random

import pytest
import torch

pytest.importorskip("pysdd")

from mowl.nesy.circuits.bounds import ProofBounds, Relax
from mowl.nesy.circuits.formula import And, Atom, Not, Or
from mowl.nesy.circuits.provenance import (FALSUM, CompiledQuery, Exact, HornSource, KeepTopK,
                                           Proofs, QueryLoss, TopKProofs, WholeTheory,
                                           compile_query, dnf_formula, evaluate, minimise,
                                           proof_sets, relevant_rules)
from mowl.nesy.moose import (BOTTOM, NF1, NF2, NF3, NF4, NF5, NF6, NF7, TOP, MooseProofs,
                             compile_axioms)

F = frozenset
DT = torch.float64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _worlds(atoms):
    for bits in itertools.product((False, True), repeat=len(atoms)):
        yield {a for a, b in zip(atoms, bits) if b}, bits


def _world_probability(bits, probs):
    out = 1.0
    for b, p in zip(bits, probs):
        out *= p if b else 1.0 - p
    return out


def _brute(mp, query, probs):
    """P(query holds in the closure of the world) by enumeration and saturation."""
    query = Atom(query) if isinstance(query, str) else query
    total = 0.0
    for world, bits in _worlds(mp.input_atoms):
        if evaluate(query, mp.closure(world)):
            total += _world_probability(bits, probs)
    return total


def _brute_gradient(mp, query, probs):
    """Exact gradient of the brute-force probability: it is multilinear, so the derivative
    with respect to atom i is P(query | i true) - P(query | i false)."""
    grad = []
    for i in range(len(probs)):
        hi = list(probs)
        lo = list(probs)
        hi[i], lo[i] = 1.0, 0.0
        grad.append(_brute(mp, query, hi) - _brute(mp, query, lo))
    return grad


def _random_problem(seed, n_axioms=8, n_inputs=6, chains=True, n_abox=1, inds="abc"):
    """A random normalised EL++ ontology with random certain and probabilistic assertions."""
    rng = random.Random(seed)
    classes, roles, inds = list("ABCDE"), ["r", "s", "t"], list(inds)
    kinds = ["nf1", "nf1", "nf2", "nf3", "nf4", "nf4", "dis", "nf6"] + (["nf7"] * 2 if chains
                                                                       else [])
    axioms = []
    for _ in range(n_axioms):
        kind = rng.choice(kinds)
        c1, c2, c3 = rng.sample(classes, 3)
        r1, r2 = rng.sample(roles, 2)
        if kind == "nf1":
            axioms.append(NF1(c1, c2))
        elif kind == "nf2":
            axioms.append(NF2(c1, c2, c3))
        elif kind == "nf3":
            axioms.append(NF3(c1, r1, c2))
        elif kind == "nf4":
            axioms.append(NF4(r1, c1, c2))
        elif kind == "dis":
            axioms.append(NF2(c1, c2, BOTTOM))
        elif kind == "nf6":
            axioms.append(NF6(r1, r2))
        else:
            axioms.append(NF7(r1, rng.choice(roles), r2))

    def assertion():
        if rng.random() < 0.5:
            return (rng.choice(classes), rng.choice(inds))
        return (rng.choice(roles), rng.choice(inds), rng.choice(inds))

    pool = []
    while len(pool) < n_inputs + n_abox:
        f = assertion()
        if f not in pool:
            pool.append(f)
    probs = [round(rng.uniform(0.05, 0.95), 3) for _ in range(n_inputs)]
    return axioms, pool[:n_inputs], pool[n_inputs:], probs


def _queries(mp):
    """Class, role and consistency queries of a problem."""
    out = [mp.inconsistent, mp.consistent]
    out += [mp.atom(c, a) for c in "ABCDE" for a in "abc"]
    out += [mp.role_atom(r, a, b) for r in "rst" for a in "abc" for b in "abc"]
    return out


def _t(values):
    return torch.tensor(values, dtype=DT)


# ---------------------------------------------------------------------------
# The generic engine: sets of proofs of ground Horn rules
# ---------------------------------------------------------------------------


def test_minimise_is_absorption():
    assert set(minimise([F("ab"), F("a"), F("bc"), F("abc")])) == {F("a"), F("bc")}
    assert minimise([F("a"), F()]) == [F()]


def test_proofs_of_a_small_program():
    rules = [("q", ("x", "y")), ("q", ("z",)), ("z", ("x", "w"))]
    proofs = proof_sets(rules, ["x", "y", "w"], ["q", "z", "nothing"])
    assert set(proofs["q"]) == {F("xy"), F("xw")}
    assert set(proofs["z"]) == {F("xw")}
    assert proofs["nothing"] == []


def test_cyclic_rules_reach_a_fixpoint():
    # p and q derive each other; only x and y ground them. A recursion over derivations
    # would not terminate; the fixpoint over proof sets does.
    rules = [("p", ("q",)), ("q", ("p",)), ("p", ("x",)), ("q", ("y",)), ("g", ("p", "q"))]
    proofs = proof_sets(rules, ["x", "y"], ["p", "q", "g"])
    assert set(proofs["p"]) == set(proofs["q"]) == set(proofs["g"]) == {F("x"), F("y")}
    # a cycle that nothing grounds has no proof
    assert proof_sets([("p", ("q",)), ("q", ("p",))], ["x"], ["p"])["p"] == []


def test_certain_atoms_and_derived_inputs():
    rules = [("q", ("c", "x")), ("x", ("y",))]
    proofs = proof_sets(rules, ["x", "y"], ["q", "x"], certain=["c"])
    assert set(proofs["x"]) == {F("x"), F("y")}       # an input that is also derived
    assert set(proofs["q"]) == {F("x"), F("y")}
    assert proof_sets([("q", ())], [], ["q"])["q"] == [F()]
    assert proof_sets(rules, ["x", "y"], ["q"], certain=["c", "y"])["q"] == [F()]


def test_relevant_rules_is_backward_reachability():
    rules = [("q", ("a",)), ("a", ("b",)), ("u", ("q",)), ("v", ("w",))]
    assert set(relevant_rules(rules, ["q"])) == {("q", ("a",)), ("a", ("b",))}


def test_reducers():
    weights = {"a": 0.9, "b": 0.8, "c": 0.1, "d": 0.2, "e": 0.5}
    proofs = [F("ab"), F("cd"), F("ae"), F("e")]            # minimal: ab, cd, e
    assert set(Exact()(proofs, weights)) == {F("ab"), F("cd"), F("e")}
    assert KeepTopK(2)(proofs, weights) == [F("ab"), F("e")]
    # Relax keeps one-atom proofs and the k best others, and relaxes the rest to their
    # least probable atom: cd -> c
    assert set(Relax(1)([F("ab"), F("cd"), F("be")], weights)) == {F("ab"), F("c"), F("e")}
    for k in (1, 2, 3):
        for kept in Relax(k)(proofs, weights), KeepTopK(k)(proofs, weights):
            assert len(set(kept)) == len(kept)
    # every proof has a subset among the relaxed ones (soundness of the upper bound)
    for k in (1, 2):
        relaxed = Relax(k)(proofs, weights)
        assert all(any(r <= p for r in relaxed) for p in proofs)


def test_a_generic_horn_source_compiles_without_moose():
    # The routes need nothing of Moose: any ground Horn program with input atoms will do.
    source = HornSource(rules=[("q", ("x", "y")), ("q", ("z",)), (FALSUM, ("x", "z"))],
                        input_atoms=["x", "y", "z"])
    p = _t([0.3, 0.6, 0.2])
    assert compile_query(source, "q")(p).item() == pytest.approx(0.2 + 0.8 * 0.18)
    assert compile_query(source, FALSUM)(p).item() == pytest.approx(0.06)
    q = compile_query(source, And((Atom("q"), Not(Atom(FALSUM)))))
    # q and consistent: (xy or z) and not (xz) = z(1-x) + xy(1-z)
    assert q(p).item() == pytest.approx(0.2 * 0.7 + 0.18 * 0.8)


def test_the_evaluation_engine_is_replaceable():
    """A route produces formulas; any engine can evaluate them. Here: enumeration."""
    def enumeration_engine(theory):
        def run(probs):
            total = probs.new_zeros(probs.shape[:-1])
            for world, bits in _worlds(theory.atoms):
                if all(evaluate(c, world) for c in theory.clauses):
                    w = torch.ones_like(total)
                    for i, b in enumerate(bits):
                        w = w * (probs[..., i] if b else 1 - probs[..., i])
                    total = total + w
            return total
        return run

    axioms, inputs, abox, probs = _random_problem(3)
    mp = MooseProofs(axioms, inputs, abox)
    p = _t(probs)
    for query in (mp.inconsistent, mp.atom("C", "a")):
        assert mp.compile(query, engine=enumeration_engine)(p).item() == pytest.approx(
            mp.compile(query)(p).item(), abs=1e-12)


# ---------------------------------------------------------------------------
# Moose: hand-written cases
# ---------------------------------------------------------------------------


def test_subclass_chain_and_conjunction():
    mp = MooseProofs([NF1("A", "B"), NF1("B", "C"), NF2("C", "D", "E")],
                     inputs=[("A", "a"), ("B", "a"), ("D", "a")])
    p = _t([0.3, 0.5, 0.4])
    c = 1 - 0.7 * 0.5                                  # C(a): A(a) or B(a)
    assert mp.compile(mp.atom("C", "a"))(p).item() == pytest.approx(c)
    assert mp.compile(mp.atom("E", "a"))(p).item() == pytest.approx(c * 0.4)
    assert mp.compile(mp.atom("E", "b"))(p).item() == 0.0


def test_existential_on_the_left_and_role_inclusion():
    # ∃s.B ⊑ C, r ⊑ s: C(a) needs r(a,b) or s(a,b), and B(b).
    mp = MooseProofs([NF4("s", "B", "C"), NF6("r", "s")],
                     inputs=[("r", "a", "b"), ("s", "a", "b"), ("B", "b")])
    p = _t([0.5, 0.2, 0.9])
    assert mp.compile(mp.atom("C", "a"))(p).item() == pytest.approx((1 - 0.5 * 0.8) * 0.9)
    assert mp.compile(mp.role_atom("s", "a", "b"))(p).item() == pytest.approx(1 - 0.5 * 0.8)
    assert mp.compile(mp.role_atom("r", "a", "b"))(p).item() == pytest.approx(0.5)


def test_role_chain_and_transitivity():
    # r transitive along a -> b -> c -> d, and ∃r.T ⊑ Reach.
    inputs = [("r", "a", "b"), ("r", "b", "c"), ("r", "c", "d"), ("r", "a", "c")]
    mp = MooseProofs([NF7("r", "r", "r"), NF4("r", "T", "Reach")], inputs, abox=[("T", "d")])
    p = _t([0.9, 0.8, 0.7, 0.4])
    # r(a,d): c reached from a (directly or over b), then c -> d
    a_c = 1 - (1 - 0.4) * (1 - 0.9 * 0.8)
    assert mp.compile(mp.role_atom("r", "a", "d"))(p).item() == pytest.approx(a_c * 0.7)
    assert mp.compile(mp.atom("Reach", "a"))(p).item() == pytest.approx(a_c * 0.7)
    assert mp.compile(mp.atom("Reach", "c"))(p).item() == pytest.approx(0.7)


def test_cyclic_derivations_in_the_ontology():
    # A ≡ B (a subsumption cycle) and a transitive role on a cycle of individuals.
    axioms = [NF1("A", "B"), NF1("B", "A"), NF7("r", "r", "r"), NF4("r", "A", "A")]
    inputs = [("A", "a"), ("B", "a"), ("r", "a", "b"), ("r", "b", "a"), ("B", "b")]
    mp = MooseProofs(axioms, inputs)
    probs = [0.2, 0.3, 0.6, 0.7, 0.4]
    for query in (mp.atom("A", "a"), mp.atom("B", "b"), mp.role_atom("r", "a", "a"),
                  mp.role_atom("r", "b", "b")):
        assert mp.compile(query)(_t(probs)).item() == pytest.approx(_brute(mp, query, probs))
    # A(a): A(a) or B(a), or the r-successor b is in A: r(a,b) and B(b)
    expected = 1 - (1 - 0.2) * (1 - 0.3) * (1 - 0.6 * 0.4)
    assert mp.compile(mp.atom("A", "a"))(_t(probs)).item() == pytest.approx(expected)


def test_inconsistency_and_its_complement():
    # Cat and Dog are disjoint, Kitten ⊑ Cat, ∃chases.Cat ⊑ ⊥ for mice.
    axioms = [NF2("Cat", "Dog", BOTTOM), NF1("Kitten", "Cat"), NF4("chases", "Cat", "Brave"),
              NF2("Brave", "Mouse", BOTTOM)]
    inputs = [("Kitten", "x"), ("Dog", "x"), ("chases", "m", "x"), ("Mouse", "m")]
    mp = MooseProofs(axioms, inputs)
    p = _t([0.6, 0.5, 0.3, 0.9])
    # ⊥: Kitten(x)∧Dog(x)  or  chases(m,x)∧Kitten(x)∧Mouse(m)
    expected = 0.6 * (1 - (1 - 0.5) * (1 - 0.3 * 0.9))
    assert mp.compile(mp.inconsistent)(p).item() == pytest.approx(expected)
    assert mp.compile(mp.consistent)(p).item() == pytest.approx(1 - expected)
    assert mp.compile(FALSUM)(p).item() == pytest.approx(expected)


def test_top_bottom_and_constant_queries():
    mp = MooseProofs([NF1(TOP, "B"), NF1("A", "C"), NF5("U")],
                     inputs=[("A", "a"), ("U", "b")], abox=[("A", "c")])
    p = _t([0.25, 0.1]).requires_grad_(True)
    always = mp.compile(mp.atom("B", "a"))
    assert always(p).item() == 1.0 and always.size()["lower_nodes"] == 0   # ⊤ ⊑ B
    assert mp.compile(mp.atom("C", "c"))(p).item() == 1.0                   # from the ABox
    never = mp.compile(mp.atom("C", "b"))
    assert never(p).item() == 0.0
    never(p).backward()                                 # constants stay differentiable
    assert torch.all(p.grad == 0)
    assert mp.compile(mp.inconsistent)(p).item() == pytest.approx(0.1)      # U ⊑ ⊥
    # ⊤ ⊑ ⊥: always inconsistent
    assert MooseProofs([NF1(TOP, BOTTOM)], [("A", "a")]).compile(FALSUM)(_t([0.5])).item() == 1.0


def test_subsumption_queries():
    axioms = [NF1("A", "B"), NF2("B", "C", BOTTOM)]
    mp = MooseProofs(axioms, inputs=[("A", "a"), ("C", "a"), ("C", "b")])
    probs = [0.5, 0.4, 0.3]
    p = _t(probs)
    assert mp.compile(mp.subsumption_entailed("A", "B"))(p).item() == 1.0
    # A ⊑ C is not entailed by the TBox; it is entailed only in the inconsistent worlds
    assert mp.compile(mp.subsumption_entailed("A", "C"))(p).item() == pytest.approx(0.5 * 0.4)
    on_domain = mp.subsumption_on_domain("A", "C")
    assert mp.compile(on_domain)(p).item() == pytest.approx(_brute(mp, on_domain, probs))
    assert mp.compile(on_domain)(p).item() == pytest.approx(1 - 0.5 * 0.6)


def test_with_assertions_shares_the_saturation():
    base = MooseProofs([NF1("A", "B"), NF2("B", "C", BOTTOM)], inputs=[("A", "a")])
    other = base.with_assertions([("A", "x"), ("C", "x")], abox=[("B", "y")])
    assert other.program is base.program and other.input_atoms == ["A(x)", "C(x)"]
    p = _t([0.5, 0.4])
    assert other.compile(other.inconsistent)(p).item() == pytest.approx(0.2)
    assert other.compile(other.atom("B", "y"))(p).item() == 1.0
    assert base.compile(base.atom("B", "a"))(_t([0.3])).item() == pytest.approx(0.3)


def test_batches_and_unknown_atoms():
    mp = MooseProofs([NF1("A", "B")], inputs=[("A", "a"), ("B", "a")])
    q = mp.compile(mp.atom("B", "a"))
    batch = torch.tensor([[0.5, 0.5], [1.0, 0.0], [0.0, 0.0]], dtype=DT)
    assert q(batch).tolist() == pytest.approx([0.75, 1.0, 0.0])
    with pytest.raises(KeyError):
        mp.compile("not an atom")
    assert mp.compile("B(nobody)")(batch).tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        MooseProofs([], inputs=[("A", "a"), ("A", "a")])


# ---------------------------------------------------------------------------
# Moose: random ontologies against brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_proof_probability_equals_enumeration(seed):
    axioms, inputs, abox, probs = _random_problem(seed)
    mp = MooseProofs(axioms, inputs, abox)
    p = _t(probs)
    for query in _queries(mp):
        assert mp.compile(query)(p).item() == pytest.approx(_brute(mp, query, probs),
                                                            abs=1e-12), (seed, query)


@pytest.mark.parametrize("seed", range(40))
def test_the_provenance_formula_is_right_in_every_world(seed):
    """Stronger than equal probabilities: the formula is true exactly in the worlds whose
    closure contains the query."""
    axioms, inputs, abox, _ = _random_problem(seed, n_inputs=5)
    mp = MooseProofs(axioms, inputs, abox)
    queries = [FALSUM] + [mp.atom(c, a) for c in "ABCDE" for a in "abc"] + [
        mp.role_atom(r, a, b) for r in "rst" for a in "abc" for b in "abc"]
    formulas = {q: Proofs().formulas(mp, q).lower for q in queries}
    for world, _ in _worlds(mp.input_atoms):
        closure = mp.closure(world)
        for q in queries:
            assert evaluate(formulas[q], world) == (q in closure), (seed, q, world)


@pytest.mark.parametrize("seed", range(40))
def test_slicing_never_changes_the_answer(seed):
    axioms, inputs, abox, probs = _random_problem(seed)
    sliced = MooseProofs(axioms, inputs, abox)
    full = MooseProofs(axioms, inputs, abox, slicing=False)
    p = _t(probs)
    for query in _queries(sliced):
        a = Proofs().formulas(sliced, query)
        used = sliced.last_stats["rule_instances"]
        b = Proofs().formulas(full, query)
        assert used <= full.last_stats["rule_instances"]
        for world, _ in _worlds(sliced.input_atoms):
            assert evaluate(a.lower, world) == evaluate(b.lower, world), (seed, query, world)
        assert CompiledQuery(a)(p).item() == pytest.approx(CompiledQuery(b)(p).item(), abs=1e-12)


def test_slicing_drops_what_the_query_cannot_depend_on():
    axioms = [NF1("A", "B"), NF4("r", "B", "C"), NF1("X", "Y"), NF4("s", "Y", "Z")]
    inputs = [("A", "b"), ("r", "a", "b"), ("X", "c"), ("s", "a", "c"), ("A", "d"),
              ("r", "d", "a")]
    mp = MooseProofs(axioms, inputs)
    formulas = Proofs().formulas(mp, mp.atom("C", "a"))
    # only A(b), r(a,b): X, Y, Z, s are other predicates; d is not reachable from a
    assert mp.last_stats["assertions_used"] == 2 and mp.last_stats["individuals_used"] == 2
    assert formulas.lower == And((Atom("A(b)"), Atom("r(a,b)")))
    MooseProofs(axioms, inputs, slicing=False).ground_rules([mp.atom("C", "a")])


# ---------------------------------------------------------------------------
# Top-k proofs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("scope", ["fact", "query"])
def test_top_k_is_a_lower_bound_and_exact_for_large_k(seed, scope):
    axioms, inputs, abox, probs = _random_problem(seed, n_axioms=10, n_inputs=7)
    mp = MooseProofs(axioms, inputs, abox)
    p = _t(probs)
    queries = [mp.inconsistent] + [mp.atom(c, a) for c in "ABCDE" for a in "abc"]
    for query in queries:
        exact = mp.compile(query)(p).item()
        values = [mp.compile(query, TopKProofs(k, scope), weights=p)(p).item()
                  for k in (1, 2, 3, 5, 1000)]
        assert all(v <= exact + 1e-12 for v in values), (seed, query, values, exact)
        assert values[-1] == pytest.approx(exact, abs=1e-12)
        if scope == "query":                    # nested proof sets: monotone in k
            assert all(a <= b + 1e-12 for a, b in zip(values, values[1:])), (seed, values)
        # k = 1 is the probability of the single most probable proof
        goal = _goal(query)
        minimal = proof_sets(mp.ground_rules([goal]), mp.input_atoms, [goal],
                             certain=mp.certain_atoms)[goal]
        best = max((_proof_probability(pr, mp, probs) for pr in minimal), default=0.0)
        if scope == "query":
            assert values[0] == pytest.approx(best, abs=1e-12)
        else:
            assert values[0] <= best + 1e-12


def _goal(query):
    return query if isinstance(query, str) else query.name


def _proof_probability(proof, mp, probs):
    weights = dict(zip(mp.input_atoms, probs))
    out = 1.0
    for a in proof:
        out *= weights[a]
    return out


def test_top_k_lower_bound_also_away_from_the_ranking_weights():
    """The proofs are chosen at some weights; the bound holds at all probabilities."""
    axioms, inputs, abox, probs = _random_problem(11, n_axioms=10, n_inputs=7)
    mp = MooseProofs(axioms, inputs, abox)
    rng = random.Random(0)
    for query in [mp.inconsistent] + [mp.atom(c, "a") for c in "ABCDE"]:
        exact = mp.compile(query)
        top = mp.compile(query, TopKProofs(1), weights=_t(probs))
        for _ in range(10):
            p = _t([rng.random() for _ in probs])
            assert top(p).item() <= exact(p).item() + 1e-12


def test_per_fact_top_k_is_not_monotone_in_k_but_per_query_top_k_is():
    """A counterexample kept as a test, so that nobody claims more than holds. x, y, z, u
    each have two one-atom proofs (0.6) and one two-atom proof through the shared atom b.
    Keeping 2 proofs per atom, h gets two proofs that share one atom (0.504). Keeping 3,
    the three most probable proofs of h are the ones through b, which overlap almost
    completely (0.4496): more proofs per atom, lower value. Both are lower bounds."""
    rules = [("h", ("x", "y")), ("h", ("x", "z")), ("h", ("x", "u")),
             ("x", ("a1",)), ("x", ("a2",)), ("x", ("b", "d")),
             ("y", ("c1",)), ("y", ("c2",)), ("y", ("b", "e")),
             ("z", ("g1",)), ("z", ("g2",)), ("z", ("b", "f")),
             ("u", ("h1",)), ("u", ("h2",)), ("u", ("b", "g"))]
    atoms = ["a1", "a2", "c1", "c2", "g1", "g2", "h1", "h2", "b", "d", "e", "f", "g"]
    p = _t([0.6] * 8 + [0.5, 0.9, 0.9, 0.9, 0.9])
    source = HornSource(rules, atoms)
    exact = compile_query(source, "h")(p).item()

    def value(k, scope):
        return compile_query(source, "h", TopKProofs(k, scope), weights=p)(p).item()

    fact = [value(k, "fact") for k in (1, 2, 3, 4, 100)]
    query = [value(k, "query") for k in (1, 2, 3, 4, 100)]
    assert fact[1] == pytest.approx(0.504) and fact[2] == pytest.approx(0.44955)
    assert fact[2] < fact[1]                                 # not monotone
    assert fact[0] == pytest.approx(0.36) and query[0] == pytest.approx(0.405)
    assert query == sorted(query)                            # monotone
    assert all(v <= exact + 1e-12 for v in fact + query)
    assert fact[-1] == pytest.approx(exact) and query[-1] == pytest.approx(exact)


def test_top_k_needs_bounds_for_negated_queries():
    mp = MooseProofs([NF2("A", "B", BOTTOM)], inputs=[("A", "a"), ("B", "a")])
    with pytest.raises(ValueError):
        mp.compile(mp.consistent, TopKProofs(1))
    assert mp.compile(mp.consistent, ProofBounds(1))(_t([0.5, 0.5])).item() == 0.75


# ---------------------------------------------------------------------------
# Lower and upper bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("scope", ["fact", "query"])
def test_bounds_enclose_the_exact_probability(seed, scope):
    axioms, inputs, abox, probs = _random_problem(seed, n_axioms=10, n_inputs=7)
    mp = MooseProofs(axioms, inputs, abox)
    rng = random.Random(seed)
    points = [_t(probs)] + [_t([rng.random() for _ in probs]) for _ in range(3)]
    queries = [mp.inconsistent, mp.consistent] + [mp.atom(c, a) for c in "ABCDE" for a in "ab"]
    for query in queries:
        exact = mp.compile(query)
        for k in (1, 2, 4):
            pair = mp.compile(query, ProofBounds(k, scope), weights=points[0])
            for p in points:            # at the ranking weights and away from them
                lo, hi, ex = pair.lower(p).item(), pair.upper(p).item(), exact(p).item()
                assert lo <= ex + 1e-12 and ex <= hi + 1e-12, (seed, query, k, lo, ex, hi)
                assert pair.gap(p).item() == pytest.approx(hi - lo)
                assert pair(p).item() == pytest.approx((lo + hi) / 2)
        tight = mp.compile(query, ProofBounds(1000, scope), weights=points[0])
        assert tight.exact and tight.gap(points[0]).item() == 0.0
        assert tight(points[0]).item() == pytest.approx(exact(points[0]).item(), abs=1e-12)


@pytest.mark.parametrize("seed", range(30))
def test_gradient_interval_contains_the_exact_gradient(seed):
    """Theorem 1 and Corollary 1 of Dierckx et al. for the proof-based pair of circuits."""
    axioms, inputs, abox, probs = _random_problem(seed, n_axioms=10, n_inputs=7)
    mp = MooseProofs(axioms, inputs, abox)
    p = _t(probs)
    for query in [mp.inconsistent, mp.consistent] + [mp.atom(c, "a") for c in "ABCDE"]:
        exact_grad = _t(_brute_gradient(mp, query, probs))
        for k in (1, 2):
            pair = mp.compile(query, ProofBounds(k), weights=p)
            g = pair.gradient_bounds(p)
            assert torch.all(g.low <= exact_grad + 1e-10), (seed, query, k)
            assert torch.all(exact_grad <= g.high + 1e-10), (seed, query, k)
            assert torch.all((exact_grad - g.mean).abs() <= g.radius + 1e-10)
            # the radius is the one of Corollary 1
            gap = pair.gap(p)
            assert torch.allclose(g.radius, (0.5 - p) * (g.upper - g.lower) + gap, atol=1e-12)
            # autograd through the midpoint is the mean of the two gradients
            q = p.clone().requires_grad_(True)
            pair(q).backward()
            assert torch.allclose(q.grad, g.mean, atol=1e-12)


def test_the_gap_is_visible_and_closes_with_k():
    # eight independent proofs of Goal(a): Goal ⊒ Aᵢ ⊓ Bᵢ
    axioms = [NF2(f"A{i}", f"B{i}", "Goal") for i in range(8)]
    inputs = [(f"{x}{i}", "a") for i in range(8) for x in "AB"]
    mp = MooseProofs(axioms, inputs)
    p = torch.full((16,), 0.5, dtype=DT)
    exact = mp.compile(mp.atom("Goal", "a"))(p).item()
    assert exact == pytest.approx(1 - 0.75 ** 8)
    gaps = []
    for k in (1, 2, 4, 8):
        pair = mp.compile(mp.atom("Goal", "a"), ProofBounds(k), weights=p)
        assert pair.lower(p).item() == pytest.approx(1 - 0.75 ** k)
        # the 8 - k other proofs are relaxed to one atom each
        assert pair.upper(p).item() == pytest.approx(1 - 0.75 ** k * 0.5 ** (8 - k))
        gaps.append(pair.gap(p).item())
    assert gaps == sorted(gaps, reverse=True) and gaps[-1] == 0.0


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_gradients_against_finite_differences(seed):
    axioms, inputs, abox, probs = _random_problem(seed, n_axioms=10, n_inputs=7)
    mp = MooseProofs(axioms, inputs, abox)
    p = _t(probs).requires_grad_(True)
    for query in (mp.inconsistent, mp.consistent, mp.atom("A", "a"), mp.atom("C", "b")):
        exact = mp.compile(query)
        assert torch.autograd.gradcheck(exact, (p,), eps=1e-6, atol=1e-7)
        pair = mp.compile(query, ProofBounds(1), weights=p)
        for fn in (pair.lower, pair.upper, pair):
            assert torch.autograd.gradcheck(fn, (p,), eps=1e-6, atol=1e-7)
        # and against the closed form from enumeration
        grad, = torch.autograd.grad(exact(p), p, allow_unused=True)
        grad = torch.zeros_like(p) if grad is None else grad
        assert torch.allclose(grad, _t(_brute_gradient(mp, query, probs)), atol=1e-10)


def test_query_loss_trains_towards_the_query():
    # Goal(a) needs A(a) and (r(a,b) and B(b)): maximising P(Goal(a)) raises all three and
    # leaves the irrelevant atom alone.
    axioms = [NF4("r", "B", "C"), NF2("A", "C", "Goal")]
    inputs = [("A", "a"), ("r", "a", "b"), ("B", "b"), ("B", "a")]
    mp = MooseProofs(axioms, inputs)
    logits = torch.zeros(4, dtype=DT, requires_grad=True)
    loss_fn = QueryLoss(mp.compile(mp.atom("Goal", "a")))
    optimiser = torch.optim.Adam([logits], lr=0.2)
    first = loss_fn(torch.sigmoid(logits)).item()
    for _ in range(80):
        optimiser.zero_grad()
        loss = loss_fn(torch.sigmoid(logits))
        loss.backward()
        optimiser.step()
    learned = torch.sigmoid(logits)
    assert loss.item() < first and bool((learned[:3] > 0.9).all())
    assert learned[3].item() == pytest.approx(0.5)


def test_consistency_loss_separates_disjoint_classes():
    mp = MooseProofs([NF2("Cat", "Dog", BOTTOM)], inputs=[("Cat", "x"), ("Dog", "x")])
    logits = torch.tensor([1.0, 0.5], dtype=DT, requires_grad=True)
    loss_fn = QueryLoss(mp.compile(mp.consistent))
    optimiser = torch.optim.Adam([logits], lr=0.2)
    for _ in range(100):
        optimiser.zero_grad()
        loss_fn(torch.sigmoid(logits)).backward()
        optimiser.step()
    cat, dog = torch.sigmoid(logits).tolist()
    assert cat * dog < 0.02


@pytest.mark.parametrize("mode", ["separate", "mid", "lower", "upper"])
def test_query_loss_modes_with_bounds(mode):
    axioms = [NF2(f"A{i}", f"B{i}", "Goal") for i in range(4)]
    inputs = [(f"{x}{i}", "a") for i in range(4) for x in "AB"]
    mp = MooseProofs(axioms, inputs)
    p = torch.full((2, 8), 0.5, dtype=DT, requires_grad=True)
    pair = mp.compile(mp.atom("Goal", "a"), ProofBounds(2), weights=p[0])
    lo, hi = 1 - 0.75 ** 2, 1 - 0.75 ** 2 * 0.25
    expected = {"separate": -(torch.log(_t(lo)) + torch.log(_t(hi))) / 2,
                "mid": -torch.log(_t((lo + hi) / 2)), "lower": -torch.log(_t(lo)),
                "upper": -torch.log(_t(hi))}[mode]
    loss = QueryLoss(pair, mode)(p)
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# Relation to the whole-theory route
# ---------------------------------------------------------------------------


def _all_atoms_as_inputs(axioms, individuals, classes, roles):
    inputs = [(c, a) for c in classes for a in individuals]
    inputs += [(r, a, b) for r in roles for a in individuals for b in individuals]
    return inputs


@pytest.mark.parametrize("seed", range(15))
def test_constraint_only_theories_agree_with_the_whole_theory(seed):
    """Where the two semantics coincide: if no ground rule has a head other than ⊥ (only
    disjointness and unsatisfiability axioms), then with every atom an input
    P(theory holds) = 1 - P(⊥ derived)."""
    rng = random.Random(seed)
    classes, individuals = list("ABCD"), ["a", "b"]
    axioms = []
    for _ in range(4):
        c1, c2 = rng.sample(classes, 2)
        axioms.append(rng.choice([NF2(c1, c2, BOTTOM), NF4("r", c1, BOTTOM), NF5(c1)]))
    if seed == 0:
        axioms = [NF2("A", "B", BOTTOM), NF4("r", "C", BOTTOM)]
    whole = compile_axioms(axioms, individuals, extra_concepts=classes, extra_roles=["r"])
    inputs = _all_atoms_as_inputs(axioms, individuals, classes, ["r"])
    mp = MooseProofs(axioms, inputs)
    probs = {name: rng.uniform(0.05, 0.95) for name in mp.input_atoms}
    assert set(probs) == set(whole.atoms)
    p_whole = whole.consistency(whole.probabilities(probs, dtype=DT)).item()
    p_proof = mp.compile(mp.consistent)(_t([probs[a] for a in mp.input_atoms])).item()
    assert p_proof == pytest.approx(p_whole, abs=1e-12)
    # and the WholeTheory route on the same source is the existing computation
    route = mp.compile(None, WholeTheory())
    assert route(_t([probs[a] for a in route.atoms])).item() == pytest.approx(p_whole, abs=1e-12)


@pytest.mark.parametrize("seed", range(15))
def test_whole_theory_probability_is_at_most_the_proof_based_consistency(seed):
    """Where they differ: a world whose true atoms are not closed under the rules (A(a)
    true, B(a) false with A ⊑ B) is not a model, so the whole-theory route counts it as a
    violation; the proof-based route derives B(a) and counts the world as consistent. Hence
    P(theory holds) <= 1 - P(⊥ derived) (strict in test_the_two_semantics_on_one_axiom)."""
    axioms, _, _, _ = _random_problem(seed, n_axioms=6, chains=False)
    individuals, classes, roles = ["a", "b"], list("ABCDE"), ["r", "s", "t"]
    whole = compile_axioms(axioms, individuals, extra_concepts=classes, extra_roles=roles)
    mp = MooseProofs(axioms, _all_atoms_as_inputs(axioms, individuals, classes, roles))
    rng = random.Random(seed)
    probs = {name: rng.uniform(0.05, 0.95) for name in mp.input_atoms}
    p_whole = whole.consistency(whole.probabilities(probs, dtype=DT)).item()
    p_proof = mp.compile(mp.consistent)(_t([probs[a] for a in mp.input_atoms])).item()
    assert p_whole <= p_proof + 1e-12


def test_the_two_semantics_on_one_axiom():
    # A ⊑ B with P(A) = 0.5, P(B) = 0.5.
    whole = compile_axioms([NF1("A", "B")], ["a"])
    assert whole.consistency(whole.probabilities(dtype=DT)).item() == pytest.approx(0.75)
    mp = MooseProofs([NF1("A", "B")], inputs=[("A", "a"), ("B", "a")])
    p = _t([0.5, 0.5])
    assert mp.compile(mp.consistent)(p).item() == 1.0       # nothing can be inconsistent
    assert mp.compile(mp.atom("B", "a"))(p).item() == pytest.approx(0.75)   # B(a) derived


@pytest.mark.parametrize("seed", range(20))
def test_hard_worlds_agree_with_the_whole_theory_circuit(seed):
    """With 0/1 input probabilities the two routes answer the same hard questions: ⊥ is
    derived iff the whole theory with the true inputs is unsatisfiable, and in consistent
    worlds an atom is derived iff the whole theory entails it."""
    axioms, inputs, abox, _ = _random_problem(seed, n_inputs=5, inds="ab")
    mp = MooseProofs(axioms, inputs, abox)
    whole = compile_axioms(axioms, ["a", "b"], extra_concepts="ABCDE", extra_roles="rst")
    queries = [mp.atom(c, a) for c in "ABCDE" for a in "ab"] + [
        mp.role_atom(r, a, b) for r in "rst" for a in "ab" for b in "ab"]
    compiled = {q: mp.compile(q) for q in queries + [FALSUM]}
    for world, bits in _worlds(mp.input_atoms):
        p = _t([1.0 if b else 0.0 for b in bits])
        evidence = {a: True for a in list(world) + mp.certain_atoms}
        # the WMC layer clamps probabilities to [tiny, 1 - tiny], hence approx
        inconsistent = compiled[FALSUM](p).item()
        assert inconsistent == pytest.approx(round(inconsistent), abs=1e-12)
        assert (inconsistent > 0.5) == (not whole.is_consistent(evidence)), (seed, world)
        if inconsistent < 0.5:
            for q in queries:
                value = compiled[q](p).item()
                assert value == pytest.approx(round(value), abs=1e-12)
                assert (value > 0.5) == whole.entails(q, True, evidence), (seed, world, q)


# ---------------------------------------------------------------------------
# Against ELK (needs the JVM; tests/__init__.py starts it)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_proof_probabilities_agree_with_elk(seed):
    """Worlds are decided by ELK instead of by our saturation: for every world the input
    assertions that are true are added to the ontology and ELK is asked for consistency
    and for the instances of every class."""
    from mowl.reasoning import SubsumptionOracle
    from tests.nesy.test_moose import _Onto
    # No role chains: with chains the Horn program is incomplete (see ground_horn).
    onto = _Onto(seed, n_axioms=7, individuals=3, chains=False)
    f, manager = onto.factory, onto.adapter.owl_manager
    rng = random.Random(1000 + seed)
    candidates = [("c", c, i) for c in onto.classes for i in onto.inds]
    candidates += [("r", r, s, o) for r in onto.roles for s in onto.inds for o in onto.inds
                   if s != o]
    chosen = rng.sample(candidates, 4)
    iri = lambda e: str(e.getIRI())  # noqa: E731
    inputs, owl_axioms = [], []
    for cand in chosen:
        if cand[0] == "c":
            inputs.append((iri(cand[1]), iri(cand[2])))
            owl_axioms.append(f.getOWLClassAssertionAxiom(cand[1], cand[2]))
        else:
            inputs.append((iri(cand[1]), iri(cand[2]), iri(cand[3])))
            owl_axioms.append(f.getOWLObjectPropertyAssertionAxiom(cand[1], cand[2], cand[3]))
    mp = MooseProofs.from_ontology(onto.ontology, inputs)
    probs = [rng.uniform(0.1, 0.9) for _ in inputs]

    p_inconsistent = 0.0
    p_instance = {(iri(c), iri(i)): 0.0 for c in onto.classes for i in onto.inds}
    for bits in itertools.product((False, True), repeat=len(inputs)):
        added = [ax for ax, b in zip(owl_axioms, bits)
                 if b and not onto.ontology.containsAxiom(ax)]
        for ax in added:
            manager.addAxiom(onto.ontology, ax)
        oracle = SubsumptionOracle(onto.ontology, "elk")
        weight = _world_probability(bits, probs)
        world = {a for a, b in zip(mp.input_atoms, bits) if b}
        if not oracle.is_consistent():
            p_inconsistent += weight
            assert FALSUM in mp.closure(world), (seed, bits)
        else:
            assert FALSUM not in mp.closure(world), (seed, bits)
            for c in onto.classes:
                for i in onto.inds:
                    if oracle.entails_instance(i, c):
                        p_instance[(iri(c), iri(i))] += weight
        oracle.dispose()
        for ax in added:
            manager.removeAxiom(onto.ontology, ax)

    p = _t(probs)
    assert mp.compile(mp.inconsistent)(p).item() == pytest.approx(p_inconsistent, abs=1e-12)
    for (c, i), expected in p_instance.items():
        # ELK is asked in consistent worlds only: P(C(i) derived and consistent)
        query = And((Atom(mp.atom(c, i)), mp.consistent))
        assert mp.compile(query)(p).item() == pytest.approx(expected, abs=1e-12), (seed, c, i)
