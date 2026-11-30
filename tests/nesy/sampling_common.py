"""Small theories and brute-force truth shared by the tests of mowl.nesy.sampling.

The brute force here is independent of the package under test: formulas are evaluated by
a recursive function on Python dicts, models are enumerated with itertools.
"""

import itertools

import numpy as np

from mowl.nesy.circuits.circuit import GroundTheory
from mowl.nesy.circuits.formula import And, Atom, Not, Or


def evaluate(formula, assignment):
    if isinstance(formula, Atom):
        return assignment[formula.name]
    if isinstance(formula, Not):
        return not evaluate(formula.arg, assignment)
    if isinstance(formula, And):
        return all(evaluate(f, assignment) for f in formula.args)
    if isinstance(formula, Or):
        return any(evaluate(f, assignment) for f in formula.args)
    raise TypeError(formula)


def all_worlds(n):
    """Every 0/1 world over ``n`` atoms, int8 array (2**n, n)."""
    return np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int8).reshape(-1, n)


def truth(theory, worlds):
    """For each full world whether it satisfies every clause (brute force)."""
    out = []
    for row in worlds:
        assignment = {a: bool(v) for a, v in zip(theory.atoms, row)}
        out.append(all(evaluate(c, assignment) for c in theory.clauses))
    return np.array(out, dtype=bool)


def models(theory):
    """All models of the theory, int8 array (m, n)."""
    worlds = all_worlds(len(theory.atoms))
    return worlds[truth(theory, worlds)]


def extends(models_, world):
    """Whether some model agrees with the partial world (-1 = open)."""
    assigned = world >= 0
    return bool((models_[:, assigned] == world[assigned]).all(axis=1).any())


def world_probability(worlds, probs):
    """Probability of each full world under independent atoms."""
    probs = np.asarray(probs, dtype=np.float64)
    return np.prod(np.where(worlds == 1, probs, 1.0 - probs), axis=1)


def exact_wmc(theory, probs):
    """WMC and its gradient with respect to the atom probabilities, by enumeration."""
    worlds = all_worlds(len(theory.atoms))
    sat = truth(theory, worlds).astype(np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    value = float(world_probability(worlds, probs) @ sat)
    grad = np.zeros(len(probs))
    for i in range(len(probs)):
        rest = np.where(worlds == 1, probs, 1.0 - probs)
        rest[:, i] = 1.0
        w = np.prod(rest, axis=1) * sat
        grad[i] = w[worlds[:, i] == 1].sum() - w[worlds[:, i] == 0].sum()
    return value, grad


# ---------------------------------------------------------------------------
# Theories
# ---------------------------------------------------------------------------


def pets():
    """Cat ⊑ Animal, Dog ⊑ Animal, Cat ⊓ Dog ⊑ ⊥ over two individuals (6 atoms)."""
    from mowl.nesy.moose import NF1, NF2, BOTTOM
    from mowl.nesy.sampling import ground_moose_axioms
    return ground_moose_axioms([NF1("Cat", "Animal"), NF1("Dog", "Animal"),
                                NF2("Cat", "Dog", BOTTOM)], ["a", "b"]).theory


def roles():
    """∃r.B ⊑ A, A ⊓ C ⊑ ⊥, r ⊑ s over two individuals (14 atoms, with role atoms)."""
    from mowl.nesy.moose import NF2, NF4, NF6, BOTTOM
    from mowl.nesy.sampling import ground_moose_axioms
    return ground_moose_axioms([NF4("r", "B", "A"), NF2("A", "C", BOTTOM), NF6("r", "s")],
                               ["a", "b"]).theory


def nested():
    """Formulas that are not clauses (nested conjunctions, disjunctions, negations)."""
    x = [Atom(f"x{i}") for i in range(1, 8)]
    clauses = [
        Or((And((x[0], x[1])), And((x[2], Not(x[3]))))),
        Not(And((x[4], Or((x[0], x[5]))))),
        Or((x[1], x[3], x[5])),
        Not(Or((And((x[0], x[2], x[4])), And((Not(x[1]), Not(x[5]), x[6]))))),
        Or((Not(And((x[1], Or((x[2], Not(x[6])))))), x[3], And(()))),
        And((Or((x[6], x[0], Or((x[1], Not(x[2]))))), And(()))),
    ]
    return GroundTheory(atoms=[a.name for a in x], clauses=clauses)


def unsatisfiable():
    x, y = Atom("x"), Atom("y")
    return GroundTheory(atoms=["x", "y"], clauses=[Or((x, y)), Not(x), Not(y)])


def trivially_false():
    return GroundTheory(atoms=["x", "y"], clauses=[Atom("x"), Or(())])


THEORIES = {"pets": pets, "roles": roles, "nested": nested}


def probabilities(n, seed, low=0.15, high=0.85):
    """Fixed pseudo-random atom probabilities away from 0 and 1."""
    return np.random.default_rng(seed).uniform(low, high, size=n)
