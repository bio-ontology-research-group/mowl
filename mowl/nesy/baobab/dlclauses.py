"""DL-clause language used by the consequence-based saturation calculus.

We follow Tena Cucala (DPhil thesis, Oxford), Chs 4–5, with simplifications
where the ALCHOQ target permits them. Reading guide:

* **Terms.** A term is one of: a variable (``x`` or ``y``), a *named*
  individual ``a``, or a *function term* ``f(t)`` for a Skolem function ``f``.
  In the ALCHOQ subset we use here, function terms appear only when an
  existential ``A ⊑ ∃R.B`` is clausified — ``f`` is the Skolem function for
  the witness. Auxiliary constants ``o_ρ`` (used for nominals/cardinality)
  are represented as :class:`AuxConstant`, an ordinary named individual whose
  name carries the nominal-label structure.

* **Atoms.** A DL atom is either a unary concept atom ``B(t)``, a binary
  role atom ``S(t, t')``, or an equality atom ``t ≈ t'``. We use
  :class:`Atom` as the umbrella; the three concrete forms are
  :class:`ConceptAtom`, :class:`RoleAtom`, :class:`EqAtom`.

* **Clauses.** A DL-clause is

  .. math:: B_1 \\wedge \\cdots \\wedge B_m \\to H_1 \\vee \\cdots \\vee H_k

  with body atoms ``B_i`` and head atoms ``H_j``. We split the data type
  into :class:`DLClause` (the input form, after structural transformation)
  and :class:`ContextClause` (a saturated clause carried inside a context;
  see the thesis Def. 3, Ch. 5). The two are identical in shape but
  semantically distinct, so we keep separate classes for type-safety in the
  saturation code.

Frozenness: clauses are hashable so they can be stored in sets and
de-duplicated during saturation.

Provenance: ported from ``baobab/sroiq/dlclauses.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


class Term:
    """Abstract base for terms."""

    __slots__ = ()


@dataclass(frozen=True)
class Variable(Term):
    """A first-order variable, conventionally ``x`` or ``y`` in DL-clauses."""

    name: str


@dataclass(frozen=True)
class Individual(Term):
    """A named individual ``a`` from the ABox signature."""

    name: str


@dataclass(frozen=True)
class AuxConstant(Term):
    """An auxiliary constant ``o_ρ`` introduced by the calculus for a nominal
    or a number-restriction witness.

    The ``root`` is the original nominal it descends from; ``label`` is the
    nominal label ``ρ`` — a tuple of ``(role, witness_index)`` pairs.
    Depth ``|ρ|`` is bounded by the calculus parameter ``Λ``.
    """

    root: str
    label: tuple[tuple[str, int], ...]

    def depth(self) -> int:
        return len(self.label)


@dataclass(frozen=True)
class FunctionTerm(Term):
    """A Skolem function term ``f(t)``.

    Produced when an existential is clausified: ``A(x) → ∃R.B``
    becomes ``A(x) → R(x, f(x)) ∧ B(f(x))`` for fresh ``f``.
    The argument ``arg`` is itself a term (typically a variable, but it
    can be an individual or another auxiliary constant after grounding
    rewrites).
    """

    function: str
    arg: Term


# ---------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------


class Atom:
    """Abstract base for DL atoms."""

    __slots__ = ()


@dataclass(frozen=True)
class ConceptAtom(Atom):
    """``B(t)``."""

    concept: str
    term: Term


@dataclass(frozen=True)
class RoleAtom(Atom):
    """``S(t₁, t₂)``."""

    role: str
    source: Term
    target: Term


@dataclass(frozen=True)
class EqAtom(Atom):
    """``t₁ ≈ t₂`` — an equality between terms.

    By convention the left-hand term is the ``≼``-greater one once the
    calculus has imposed its term order; before that the order is unspecified.
    """

    left: Term
    right: Term


# ---------------------------------------------------------------------------
# Clauses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DLClause:
    """Input-form DL-clause: ``body → head₁ ∨ … ∨ headₖ``.

    Both ``body`` and ``head`` are frozensets to give set-of-literals
    semantics and structural equality. An empty body means an
    unconditional disjunctive fact; an empty head means a refutation
    constraint (``body → ⊥``).
    """

    body: frozenset[Atom]
    head: frozenset[Atom]

    def is_definite(self) -> bool:
        """True iff the clause has at most one head atom — i.e. it would be
        a definite Horn clause if all atoms were ground."""
        return len(self.head) <= 1

    def is_fact(self) -> bool:
        """Empty body — an unconditional disjunctive fact."""
        return len(self.body) == 0

    def is_constraint(self) -> bool:
        """Empty head — a refutation clause ``body → ⊥``."""
        return len(self.head) == 0


@dataclass(frozen=True)
class ContextClause:
    """Saturated clause living inside a CB-saturation context.

    Structurally identical to :class:`DLClause`; semantically a clause that
    has been derived by the calculus inside a specific *context* (a
    container indexed by a concept atom or by a nominal — see
    :mod:`mowl.nesy.baobab.cb_saturation`). We keep the type separate so the
    saturation engine can statically distinguish input clauses from derived
    ones.
    """

    body: frozenset[Atom]
    head: frozenset[Atom]


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def clause(body: Iterable[Atom], head: Iterable[Atom]) -> DLClause:
    """Build a :class:`DLClause` from arbitrary iterables of atoms."""
    return DLClause(body=frozenset(body), head=frozenset(head))


def fact(*atoms: Atom) -> DLClause:
    """Build a fact ``→ atoms``."""
    return DLClause(body=frozenset(), head=frozenset(atoms))


def constraint(*atoms: Atom) -> DLClause:
    """Build a refutation constraint ``atoms → ⊥``."""
    return DLClause(body=frozenset(atoms), head=frozenset())


# Common variables.
X = Variable("x")
Y = Variable("y")


# ---------------------------------------------------------------------------
# Free variables / signature helpers
# ---------------------------------------------------------------------------


def term_vars(t: Term) -> set[Variable]:
    if isinstance(t, Variable):
        return {t}
    if isinstance(t, FunctionTerm):
        return term_vars(t.arg)
    return set()


def atom_vars(a: Atom) -> set[Variable]:
    if isinstance(a, ConceptAtom):
        return term_vars(a.term)
    if isinstance(a, RoleAtom):
        return term_vars(a.source) | term_vars(a.target)
    if isinstance(a, EqAtom):
        return term_vars(a.left) | term_vars(a.right)
    raise TypeError(f"unknown atom: {type(a).__name__}")


def clause_vars(c: DLClause | ContextClause) -> set[Variable]:
    out: set[Variable] = set()
    for a in c.body:
        out |= atom_vars(a)
    for a in c.head:
        out |= atom_vars(a)
    return out


# ---------------------------------------------------------------------------
# Pretty-printing for debugging.
# ---------------------------------------------------------------------------


def pretty_term(t: Term) -> str:
    if isinstance(t, Variable):
        return t.name
    if isinstance(t, Individual):
        return t.name
    if isinstance(t, AuxConstant):
        if not t.label:
            return t.root
        suffix = ".".join(f"{r}^{i}" for r, i in t.label)
        return f"{t.root}.{suffix}"
    if isinstance(t, FunctionTerm):
        return f"{t.function}({pretty_term(t.arg)})"
    raise TypeError(type(t).__name__)


def pretty_atom(a: Atom) -> str:
    if isinstance(a, ConceptAtom):
        return f"{a.concept}({pretty_term(a.term)})"
    if isinstance(a, RoleAtom):
        return f"{a.role}({pretty_term(a.source)}, {pretty_term(a.target)})"
    if isinstance(a, EqAtom):
        return f"{pretty_term(a.left)} ≈ {pretty_term(a.right)}"
    raise TypeError(type(a).__name__)


def pretty_clause(c: DLClause | ContextClause) -> str:
    body = " ∧ ".join(sorted(pretty_atom(a) for a in c.body)) or "⊤"
    if not c.head:
        head = "⊥"
    else:
        head = " ∨ ".join(sorted(pretty_atom(a) for a in c.head))
    return f"{body} → {head}"
