"""Consequence-based saturation for ALCH (first cut).

This module saturates a DL-clause set under the consequence-based (CB)
inference rules. The Sequoia / Tena Cucala calculus organises derivations
into *contexts* — one per anchor concept — to constrain which inferences
fire where. That optimisation is essential for the single-exponential
ALCHOQ bound, but it makes the calculus deeply stateful. For the first
cut we use a simpler **unified clause pool**: one global set of clauses
that we close under propositional hyperresolution and subsumption. The
upper bound on the pool is the same as Sequoia's (number of distinct
DL-clauses over the finite signature, after Λ-bounded auxiliary-constant
introduction), so the loss is a constant factor, not a complexity-class
change.

Rules implemented
-----------------

* **Hyperresolution with full unification.** Given clauses
  ``Γ → Δ ∨ A`` and ``A' ∧ Γ' → Δ'`` whose atoms ``A`` and ``A'``
  unify under most-general unifier ``σ``, derive
  ``(Γ ∧ Γ')σ → (Δ ∨ Δ')σ``. Robinson unification on the term
  language ``Variable ∪ Individual ∪ AuxConstant ∪ FunctionTerm`` —
  see :func:`unify.unify_atoms`.

* **Succ.** A special case of full-unification hyperresolution: when
  the unifier binds a clause variable to a Skolem function term
  ``f(t)`` (introduced by clausification of ``A ⊑ ∃R.B``), the
  universal axiom is propagated across the existential witness. The
  resolvent atoms are guarded by ``_BOUND_TERM_DEPTH`` (currently
  ``1``) so the saturation cannot compose function terms into
  unbounded chains: every clause in the pool has all of its terms of
  depth ``≤ _BOUND_TERM_DEPTH``. The bound is sound for ALCHOQ-style
  consequence-based saturation because the Tena-Cucala calculus
  reifies inner existentials with ``Q``-atoms rather than producing
  nested Skolem terms — see :mod:`mowl.nesy.baobab.normalisation`.

* **Elim / Subsumption.** A clause is subsumed by another iff its body is
  a superset and its head is a subset (set-based propositional subsumption).
  Subsumed clauses are dropped before being added to the pool.

* **Factor.** Identical atoms in body or head are collapsed by the frozenset
  representation; no explicit rule needed.

Rules *not* yet implemented
---------------------------

The following are necessary for full ALCHOQ but not for the propositional
ALC subset + Succ we test here:

* **Pred** for the symmetric backward direction of ∃R.C / ∀R.C
  interactions across role-edges via reified ``Q``-atoms.
* **Eq / Ineq / Factor** for the paramodulation calculus on equality atoms.
* **Nom** for the auxiliary-constant introduction (nominals + at-most n).

Soundness
---------

Every derivation step in the implementation is an instance of classical
propositional resolution / factoring on the universal-closure of the
clause set, so the result is sound by classical first-order resolution.
Completeness for ALC requires the Pred/Succ rules, which the test suite
flags but does not yet exercise.

Provenance: ported from ``baobab/sroiq/cb_saturation.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from . import dlclauses as dlc
from . import unify as un


# Termination bound on the maximum function-term nesting depth allowed
# in any clause in the saturation pool. With depth ``1`` the term language
# is ``Variable ∪ Individual ∪ AuxConstant ∪ {f(t) : t ∈ Variable ∪
# Individual ∪ AuxConstant}`` — finitely many clauses over a finite
# signature, so saturation terminates. Required by the Succ rule (see
# module docstring).
_BOUND_TERM_DEPTH: int = 1

# Maximum number of distinct variables permitted in any clause in the
# saturation pool. ``3`` is the minimum needed for native handling of
# TransitiveRole (``R(x,y) ∧ R(y,z) → R(x,z)``) and length-2 RoleChain
# axioms (``R(x,y) ∧ S(y,z) → T(x,z)``). Longer role chains are
# currently encoded via the grounder hook channel; raising this bound
# proportionally would admit them as DL-clauses too.
_BOUND_VARS: int = 3


def _term_depth(t: dlc.Term) -> int:
    """Maximum function-term nesting depth in ``t``. ``Variable``,
    ``Individual``, ``AuxConstant`` have depth ``0``; ``f(t)`` has depth
    ``1 + _term_depth(t)``."""
    if isinstance(t, dlc.FunctionTerm):
        return 1 + _term_depth(t.arg)
    return 0


def _atom_term_depth(a: dlc.Atom) -> int:
    if isinstance(a, dlc.ConceptAtom):
        return _term_depth(a.term)
    if isinstance(a, dlc.RoleAtom):
        return max(_term_depth(a.source), _term_depth(a.target))
    if isinstance(a, dlc.EqAtom):
        return max(_term_depth(a.left), _term_depth(a.right))
    raise TypeError(type(a).__name__)


def _clause_term_depth(c: dlc.ContextClause) -> int:
    """Maximum function-term depth across all atoms of ``c``."""
    atoms = list(c.body) + list(c.head)
    if not atoms:
        return 0
    return max(_atom_term_depth(a) for a in atoms)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class SaturationResult:
    """Outcome of CB saturation.

    Fields
    ------
    clauses
        Saturated clause set. Each clause is propositionally closed under
        hyperresolution and subsumption-minimal.
    subsumptions
        Map ``A → {B : ⊨ A ⊑ B}`` over concept names appearing in the input.
    inconsistent
        ``True`` iff the empty clause was derived.
    """

    clauses: set[dlc.ContextClause] = field(default_factory=set)
    subsumptions: dict[str, set[str]] = field(default_factory=dict)
    inconsistent: bool = False


# ---------------------------------------------------------------------------
# Saturation
# ---------------------------------------------------------------------------


def saturate(
    tbox_clauses: Iterable[dlc.DLClause],
    concept_names: Iterable[str] | None = None,
) -> SaturationResult:
    """Saturate ``tbox_clauses`` under hyperresolution + subsumption.

    Parameters
    ----------
    tbox_clauses
        DL-clauses produced by :func:`mowl.nesy.baobab.normalisation.normalise`.
    concept_names
        Optional list of concept names to use as left-hand sides when
        reading off subsumptions. Defaults to every concept name seen in
        the clause set.
    """
    tbox_clauses = list(tbox_clauses)
    # Determine the structural bounds dynamically from the input
    # clauses. The bounds control termination; together with the
    # depth bound and finite signature they keep the term-and-atom
    # universe finite. ALCHOQ-only inputs need ``(2, 2)``; transitive
    # roles and length-2 role chains need ``(3, 2)``; ≤n cardinality
    # for ``n ≥ 2`` needs ``(n+2, n+1)``; longer role chains need
    # ``(k+1, k)`` for chain length ``k``.
    max_vars = max(
        (len(dlc.clause_vars(c)) for c in tbox_clauses), default=2
    )
    max_role_body = max(
        (sum(1 for a in c.body if isinstance(a, dlc.RoleAtom))
         for c in tbox_clauses),
        default=2,
    )
    bound_vars = max(2, max_vars)
    bound_role_body = max(2, max_role_body)
    pool: set[dlc.ContextClause] = set()

    # Init: copy input clauses into the pool as context clauses.
    for c in tbox_clauses:
        _try_add(
            pool,
            dlc.ContextClause(body=c.body, head=c.head),
            bound_vars,
            bound_role_body,
        )

    # Fixpoint: hyperresolve until no new clause appears.
    changed = True
    while changed:
        changed = False
        snapshot = list(pool)
        for i, c1 in enumerate(snapshot):
            for c2 in snapshot[i:]:  # include c1 with itself
                for resolvent in _hyper_resolvents(c1, c2):
                    if _try_add(pool, resolvent, bound_vars, bound_role_body):
                        changed = True

    # Read-off.
    if concept_names is None:
        concept_names = _concept_names_in(pool)

    subsumptions: dict[str, set[str]] = {name: set() for name in concept_names}
    inconsistent = False

    for clause_obj in pool:
        if not clause_obj.body and not clause_obj.head:
            inconsistent = True
            continue
        # A ⊑ B iff there's a clause `A(x) → B(x)` (after factoring) with
        # exactly one body atom A(x) and one head atom B(x).
        if (
            len(clause_obj.body) == 1
            and len(clause_obj.head) == 1
        ):
            b = next(iter(clause_obj.body))
            h = next(iter(clause_obj.head))
            if (
                isinstance(b, dlc.ConceptAtom)
                and isinstance(h, dlc.ConceptAtom)
                and b.term == dlc.X
                and h.term == dlc.X
            ):
                subsumptions.setdefault(b.concept, set()).add(h.concept)
        # A ⊑ ⊥ iff there's a clause `A(x) → ⊥` (single body, empty head).
        if len(clause_obj.body) == 1 and not clause_obj.head:
            b = next(iter(clause_obj.body))
            if isinstance(b, dlc.ConceptAtom) and b.term == dlc.X:
                subsumptions.setdefault(b.concept, set()).add("⊥")

    return SaturationResult(
        clauses=pool, subsumptions=subsumptions, inconsistent=inconsistent
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _try_add(
    pool: set[dlc.ContextClause],
    cc: dlc.ContextClause,
    bound_vars: int = 2,
    bound_role_body: int = 2,
) -> bool:
    """Add ``cc`` to ``pool`` modulo subsumption.

    Returns True if the pool changed (either a new clause was added, or
    an existing one was replaced by a strictly stronger version).
    ``bound_vars`` and ``bound_role_body`` are the per-input structural
    bounds, computed from the largest input clause.
    """
    if cc in pool:
        return False
    # Tautology elimination: a clause whose head shares any atom with
    # its body is trivially true and never useful for refutation; drop
    # it. Without this, resolution on self-referential existentials
    # generates an unbounded family of tautologies.
    if cc.body & cc.head:
        return False
    # Structural guard: bound the number of distinct variables by
    # ``bound_vars`` (computed per-input from the largest input clause)
    # and the number of role atoms in the body by 2.  The Sequoia /
    # Tena-Cucala calculus uses contexts to keep clauses within this
    # shape; we don't have contexts in this simplified pool
    # implementation, so we enforce the bound explicitly. Together
    # with the depth bound and finite signature, the term-and-atom
    # universe is finite, so saturation terminates.
    if len(dlc.clause_vars(cc)) > bound_vars:
        return False
    role_body = sum(1 for a in cc.body if isinstance(a, dlc.RoleAtom))
    if role_body > bound_role_body:
        return False
    # Succ-rule termination guard: bound function-term depth across all
    # atoms of the clause. Without this, repeated Succ steps could
    # compose function terms (``f(g(x))`` etc.) without bound. See the
    # module docstring for the soundness/completeness trade-off — the
    # bound is incomplete on chained existentials that would require
    # deeper terms, but the Tena-Cucala calculus reifies those via
    # ``Q``-atoms instead, so depth ``1`` suffices for ALCHOQ.
    if _clause_term_depth(cc) > _BOUND_TERM_DEPTH:
        return False
    # If any existing clause subsumes cc, drop cc.
    for existing in pool:
        if _subsumes(existing, cc) and existing != cc:
            return False
    # Drop any existing clause that cc strictly subsumes.
    to_drop = {
        existing
        for existing in pool
        if _subsumes(cc, existing) and existing != cc
    }
    pool.difference_update(to_drop)
    pool.add(cc)
    return True


def _subsumes(a: dlc.ContextClause, b: dlc.ContextClause) -> bool:
    """Propositional subsumption: ``a.body ⊆ b.body`` and ``a.head ⊆ b.head``."""
    return a.body <= b.body and a.head <= b.head


def _hyper_resolvents(
    c1: dlc.ContextClause, c2: dlc.ContextClause
) -> list[dlc.ContextClause]:
    """All single-step binary resolvents between two clauses, modulo unification.

    Standard binary first-order resolution with the most-general unifier:
    for each pair ``(h, b)`` with ``h ∈ c1.head`` and ``b ∈ c2.body``, try
    to unify ``h`` with ``b`` via :func:`unify.unify_atoms`. On success
    the resolvent is

        ``(c1.body ∪ (c2.body ∖ {b}))σ → ((c1.head ∖ {h}) ∪ c2.head)σ``

    where ``σ`` is the most-general unifier. We freshen variables in
    ``c2`` first so the two clauses share no variables.

    Symmetric pairs ``h ∈ c2.head, b ∈ c1.body`` are handled by the same
    loop after swapping inputs.
    """
    out: list[dlc.ContextClause] = []
    # Freshen c2's variables to avoid capture when we substitute over c1's.
    c2 = un.freshen(c2, "_")
    out.extend(_resolve_dir(c1, c2))
    # Swap and try again to catch the other-direction resolvents.
    out.extend(_resolve_dir(c2, c1))
    return out


def _resolve_dir(
    c_head_clause: dlc.ContextClause, c_body_clause: dlc.ContextClause
) -> list[dlc.ContextClause]:
    """Try to resolve a head atom of ``c_head_clause`` against a body atom
    of ``c_body_clause``."""
    out: list[dlc.ContextClause] = []
    for h in c_head_clause.head:
        for b in c_body_clause.body:
            sigma = un.unify_atoms(h, b)
            if sigma is None:
                continue
            # Succ-rule enabled: substitutions binding a variable to a
            # function term are now admitted. Termination is enforced
            # at the pool-insertion level by ``_BOUND_TERM_DEPTH`` in
            # :func:`_try_add` — any resolvent whose function-term
            # depth exceeds the bound is dropped.
            new_body = (
                {un.apply_atom(sigma, a) for a in c_head_clause.body}
                | {un.apply_atom(sigma, a) for a in (c_body_clause.body - {b})}
            )
            new_head = (
                {un.apply_atom(sigma, a) for a in (c_head_clause.head - {h})}
                | {un.apply_atom(sigma, a) for a in c_body_clause.head}
            )
            resolvent = dlc.ContextClause(
                body=frozenset(new_body), head=frozenset(new_head)
            )
            # Canonicalise variable names so two resolvents that differ
            # only by alpha-renaming collapse in the pool. Without this
            # the saturation does not terminate.
            out.append(un.canonicalise(resolvent))
    return out


def _concept_names_in(clauses: Iterable[dlc.ContextClause]) -> set[str]:
    out: set[str] = set()
    for c in clauses:
        for a in c.body | c.head:
            if isinstance(a, dlc.ConceptAtom):
                out.add(a.concept)
    return out
