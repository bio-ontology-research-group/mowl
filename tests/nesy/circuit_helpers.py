"""Helpers shared by the tests of the circuit back end: random formulas, brute-force
enumeration, and small circuits of the three neuro-symbolic methods."""

import itertools
import random

import torch

from mowl.nesy.circuits import And, Atom, GroundTheory, Not, Or

VTREES = ("balanced", "right", "left", "vertical", "random")
MINIMIZE = ("none", "final", "auto", "adaptive")


def random_formula(rng, atoms, depth):
    if depth == 0 or rng.random() < 0.2:
        atom = Atom(rng.choice(atoms))
        return Not(atom) if rng.random() < 0.4 else atom
    parts = tuple(random_formula(rng, atoms, depth - 1) for _ in range(rng.randint(2, 3)))
    formula = And(parts) if rng.random() < 0.5 else Or(parts)
    return Not(formula) if rng.random() < 0.2 else formula


def random_theory(rng, max_atoms=8, depth=3):
    """A random theory over at most ``max_atoms`` atoms; some are satisfiable, some
    tautologies, some contradictions, and some atoms occur in no clause."""
    atoms = [f"a{i}" for i in range(rng.randint(1, max_atoms))]
    clauses = [random_formula(rng, atoms, depth) for _ in range(rng.randint(1, 3))]
    return GroundTheory(atoms, clauses)


def random_theories(count, seed=0, max_atoms=8):
    rng = random.Random(seed)
    return [random_theory(rng, max_atoms) for _ in range(count)]


def holds(formula, world):
    if isinstance(formula, Atom):
        return world[formula.name]
    if isinstance(formula, Not):
        return not holds(formula.arg, world)
    if isinstance(formula, And):
        return all(holds(f, world) for f in formula.args)
    if isinstance(formula, Or):
        return any(holds(f, world) for f in formula.args)
    raise TypeError(formula)


def models(theory, evidence=None):
    """All models of the theory (tuples of booleans in atom order) by enumeration."""
    evidence = evidence or {}
    for values in itertools.product((False, True), repeat=len(theory.atoms)):
        world = dict(zip(theory.atoms, values))
        if any(world[a] != v for a, v in evidence.items()):
            continue
        if all(holds(c, world) for c in theory.clauses):
            yield values


def brute_force(theory, probs, semiring, evidence=None):
    """Algebraic model count by its definition: ``plus`` over the models of ``times``
    over the atoms of the label of the atom's value. ``probs`` is one vector."""
    pos, neg = semiring.labels(probs)
    total = torch.full((), semiring.zero, dtype=probs.dtype)
    for values in models(theory, evidence):
        weight = torch.full((), semiring.one, dtype=probs.dtype)
        for i, value in enumerate(values):
            weight = semiring.times(weight, pos[i] if value else neg[i])
        total = semiring.plus(total, weight)
    return total


def brute_force_batch(theory, probs, semiring, evidence=None):
    return torch.stack([brute_force(theory, row, semiring, evidence) for row in probs])


def gradient(function, probs):
    """Value and gradient of ``function(probs).sum()``."""
    probs = probs.clone().requires_grad_(True)
    value = function(probs)
    if not value.requires_grad:                     # constant circuit
        return value.detach(), torch.zeros_like(probs)
    (grad,) = torch.autograd.grad(value.sum(), probs, allow_unused=True)
    return value.detach(), (torch.zeros_like(probs) if grad is None else grad)


# ---------------------------------------------------------------------------
# Circuits of the three methods
# ---------------------------------------------------------------------------


def moose_circuit():
    """EL++ with a role, an existential, a disjointness and a role chain; 2 individuals."""
    from mowl.nesy.moose import NF1, NF2, NF3, NF4, NF5, NF7, compile_axioms
    axioms = [NF1("Dog", "Animal"), NF1("Cat", "Animal"), NF2("Dog", "Cat", "Both"),
              NF5("Both"), NF3("Dog", "owner", "Person"), NF4("owner", "Person", "Pet"),
              NF7("owner", "owner", "owner")]
    return compile_axioms(axioms, ["x", "y"]).circuit


def alc_circuit():
    """ALC with disjunction, negation and both quantifiers; 2 individuals."""
    from mowl.nesy.alc_circuit import (ALCCircuit, GCI, And as CAnd, Atom as C, Bot, Exists,
                                       ForAll, Neg, Or as COr)
    tbox = [GCI(C("A"), COr(C("B"), C("C"))), GCI(CAnd(C("B"), C("C")), Bot()),
            GCI(C("A"), Exists("r", Neg(C("A")))), GCI(Neg(C("A")), ForAll("r", C("A")))]
    return ALCCircuit.from_axioms(tbox, ["a", "b"]).circuit


def baobab_circuit():
    """The ``disjunction`` OWL fixture of the Baobab tests over 3 individuals (needs the
    JVM)."""
    from mowl.nesy.baobab import compile_ontology
    from tests.nesy.test_baobab import load_fixture
    return compile_ontology(load_fixture("disjunction"), individuals=["a", "b", "c"]).circuit


METHOD_CIRCUITS = {"moose": moose_circuit, "alc_circuit": alc_circuit,
                   "baobab": baobab_circuit}
