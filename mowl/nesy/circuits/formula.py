"""Tiny Boolean-formula AST shared by the grounder and the SDD compiler.

The grounder in :mod:`mowl.nesy.baobab.theory` produces formulas in
this AST so that it has no dependency on PySDD. The compiler in
:mod:`mowl.nesy.circuits.circuit` walks the AST to build an
``SddManager``-resident node. Keeping the two phases decoupled means
the grounder is trivially unit-testable without a Java/JVM/PySDD
dependency, and lets us swap the back-end (e.g. for a d-DNNF compiler)
without touching the symbolic layer.

Provenance: ported from ``baobab/grounding/formula.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
This file is part of the circuit back end shared by the neuro-symbolic methods.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Atom:
    """A propositional atom referenced by name."""
    name: str


@dataclass(frozen=True)
class Not:
    arg: "Formula"


@dataclass(frozen=True)
class And:
    args: tuple["Formula", ...]


@dataclass(frozen=True)
class Or:
    args: tuple["Formula", ...]


Formula = Atom | Not | And | Or


# ---------------------------------------------------------------------------
# Constructors that simplify trivial cases.
# ---------------------------------------------------------------------------


def conj(parts: Iterable[Formula]) -> Formula:
    """Conjunction with identity element ``True`` (encoded as empty And)."""
    parts = tuple(parts)
    if len(parts) == 1:
        return parts[0]
    return And(parts)


def disj(parts: Iterable[Formula]) -> Formula:
    """Disjunction with identity element ``False`` (encoded as empty Or)."""
    parts = tuple(parts)
    if len(parts) == 1:
        return parts[0]
    return Or(parts)


def implies(antecedent: Formula, consequent: Formula) -> Formula:
    """``antecedent → consequent`` desugared to ``¬antecedent ∨ consequent``."""
    return Or((Not(antecedent), consequent))


def atoms_in(f: Formula) -> set[str]:
    """Return the set of atom names occurring in ``f``."""
    if isinstance(f, Atom):
        return {f.name}
    if isinstance(f, Not):
        return atoms_in(f.arg)
    out: set[str] = set()
    for sub in f.args:
        out |= atoms_in(sub)
    return out
