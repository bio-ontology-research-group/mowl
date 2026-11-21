"""First-order unification on DL-clause terms.

Used by :mod:`mowl.nesy.baobab.cb_saturation` to resolve atoms whose terms
differ only by a variable binding. For ALC after structural clausification
the terms in any clause are drawn from the finite alphabet
``Variable ∪ Individual ∪ AuxConstant ∪ FunctionTerm[(Variable | …)]`` —
no nested function applications past depth one, no role of ``Λ``-bounded
auxiliary constants in the unifier yet.

The unification algorithm is the standard Robinson algorithm with the
occurs check, restricted to this small term language. ``unify`` returns
``Some(σ)`` for a most-general unifier ``σ`` if one exists, otherwise
``None``. Substitutions are represented as ``dict[Variable, Term]``
mapping each variable to its instance.

Soundness note: substituting variables out of an atom or clause is
standard set-mapping; the resulting atom/clause is still a valid
:class:`mowl.nesy.baobab.dlclauses.Atom` / :class:`ContextClause`, and the
free-variable count never increases.

Provenance: ported from ``baobab/sroiq/unify.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from typing import Optional

from . import dlclauses as dlc


Subst = dict[dlc.Variable, dlc.Term]


# ---------------------------------------------------------------------------
# Apply a substitution
# ---------------------------------------------------------------------------


def apply_term(sigma: Subst, t: dlc.Term) -> dlc.Term:
    """Apply ``sigma`` to a term, recursively walking function terms."""
    if isinstance(t, dlc.Variable):
        return sigma.get(t, t)
    if isinstance(t, dlc.FunctionTerm):
        return dlc.FunctionTerm(t.function, apply_term(sigma, t.arg))
    # Individual / AuxConstant are ground; no substitution.
    return t


def apply_atom(sigma: Subst, a: dlc.Atom) -> dlc.Atom:
    if isinstance(a, dlc.ConceptAtom):
        return dlc.ConceptAtom(a.concept, apply_term(sigma, a.term))
    if isinstance(a, dlc.RoleAtom):
        return dlc.RoleAtom(
            a.role, apply_term(sigma, a.source), apply_term(sigma, a.target)
        )
    if isinstance(a, dlc.EqAtom):
        return dlc.EqAtom(apply_term(sigma, a.left), apply_term(sigma, a.right))
    raise TypeError(type(a).__name__)


def apply_clause(sigma: Subst, c: dlc.ContextClause) -> dlc.ContextClause:
    return dlc.ContextClause(
        body=frozenset(apply_atom(sigma, a) for a in c.body),
        head=frozenset(apply_atom(sigma, a) for a in c.head),
    )


# ---------------------------------------------------------------------------
# Robinson unification
# ---------------------------------------------------------------------------


def unify_terms(t1: dlc.Term, t2: dlc.Term, sigma: Subst | None = None) -> Optional[Subst]:
    """Unify ``t1`` and ``t2`` extending the given substitution.

    Returns the extended substitution on success, ``None`` on failure.
    The substitution is *closed* — applying it idempotently to any term
    leaves it unchanged.
    """
    if sigma is None:
        sigma = {}

    t1 = apply_term(sigma, t1)
    t2 = apply_term(sigma, t2)

    if t1 == t2:
        return sigma

    if isinstance(t1, dlc.Variable):
        if _occurs(t1, t2, sigma):
            return None
        # Compose: σ' = σ ∪ {t1 ↦ t2}, then propagate.
        new = {t1: t2}
        return {**{v: apply_term(new, w) for v, w in sigma.items()}, t1: t2}

    if isinstance(t2, dlc.Variable):
        return unify_terms(t2, t1, sigma)

    if isinstance(t1, dlc.FunctionTerm) and isinstance(t2, dlc.FunctionTerm):
        if t1.function != t2.function:
            return None
        return unify_terms(t1.arg, t2.arg, sigma)

    # Two distinct ground (or non-unifiable) terms.
    return None


def unify_atoms(a: dlc.Atom, b: dlc.Atom) -> Optional[Subst]:
    """Unify two atoms; return the most-general unifier or ``None``."""
    if isinstance(a, dlc.ConceptAtom) and isinstance(b, dlc.ConceptAtom):
        if a.concept != b.concept:
            return None
        return unify_terms(a.term, b.term)
    if isinstance(a, dlc.RoleAtom) and isinstance(b, dlc.RoleAtom):
        if a.role != b.role:
            return None
        s = unify_terms(a.source, b.source)
        if s is None:
            return None
        return unify_terms(apply_term(s, a.target), apply_term(s, b.target), s)
    if isinstance(a, dlc.EqAtom) and isinstance(b, dlc.EqAtom):
        s = unify_terms(a.left, b.left)
        if s is None:
            return None
        return unify_terms(apply_term(s, a.right), apply_term(s, b.right), s)
    return None


def _occurs(v: dlc.Variable, t: dlc.Term, sigma: Subst) -> bool:
    """Occurs check: does ``v`` appear in ``apply_term(sigma, t)``?"""
    t = apply_term(sigma, t)
    if isinstance(t, dlc.Variable):
        return t == v
    if isinstance(t, dlc.FunctionTerm):
        return _occurs(v, t.arg, sigma)
    return False


# ---------------------------------------------------------------------------
# Variable freshening — used by the resolver to avoid variable capture.
# ---------------------------------------------------------------------------


def freshen(c: dlc.ContextClause, suffix: str) -> dlc.ContextClause:
    """Rename every variable in ``c`` by appending ``suffix`` to its name.

    Used before resolving two clauses to avoid accidental variable capture.
    """
    sigma: Subst = {
        v: dlc.Variable(v.name + suffix) for v in dlc.clause_vars(c)
    }
    return apply_clause(sigma, c)


def canonicalise(c: dlc.ContextClause) -> dlc.ContextClause:
    """Rename variables to canonical names (``x``, ``y``, ``z``, ``v3``, …)
    in order of first appearance.

    Saturation needs this: without it, every resolution that touches a
    freshened variable produces a *new* clause modulo variable names,
    making the pool grow without bound. After canonicalisation, two
    clauses that are equal up to variable renaming get the same hash
    and collapse in the pool.
    """
    seen: list[dlc.Variable] = []

    def walk_term(t: dlc.Term) -> None:
        if isinstance(t, dlc.Variable):
            if t not in seen:
                seen.append(t)
        elif isinstance(t, dlc.FunctionTerm):
            walk_term(t.arg)

    def walk_atom(a: dlc.Atom) -> None:
        if isinstance(a, dlc.ConceptAtom):
            walk_term(a.term)
        elif isinstance(a, dlc.RoleAtom):
            walk_term(a.source)
            walk_term(a.target)
        elif isinstance(a, dlc.EqAtom):
            walk_term(a.left)
            walk_term(a.right)

    # Walk in a deterministic order — sort atoms by their pretty form so
    # the canonicalisation is stable across runs.
    for a in sorted(c.body, key=dlc.pretty_atom):
        walk_atom(a)
    for a in sorted(c.head, key=dlc.pretty_atom):
        walk_atom(a)

    canon_names = ["x", "y", "z"] + [f"v{i}" for i in range(3, max(3, len(seen) + 1))]
    sigma: Subst = {v: dlc.Variable(canon_names[i]) for i, v in enumerate(seen)}
    return apply_clause(sigma, c)
