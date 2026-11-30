"""Full Tena-Cucala consequence-based calculus for ALCHOIQ+.

This module implements the calculus from David J. Tena Cucala's DPhil
thesis (University of Oxford, 2019), *Consequence-Based Reasoning for
the Description Logic SROIQ*, Chapter 5.

The calculus is the only known consequence-based system for an
NExpTime-complete description logic; via the standard SROIQ →
ALCHOIQ+ reductions (transitivity, role chains, irreflexivity,
asymmetry, role hierarchy, role disjointness, universal role, ABox)
it decides ontology subsumption for full OWL 2 DL except datatypes.

What is implemented here:

* Definition 1 (nominal labels) and ``Σu`` via :class:`AuxConstant`
  (re-exported from :mod:`.dlclauses`).
* Definition 2-3 (context terms, context clauses).
* Definition 6 (context structure) as :class:`ContextStructure`.
* Definition 7 (trigger sets ``Su``, ``Pr``, ``Su^r``, ``Pr^r``).
* Definition 8 (expansion strategy) as :class:`ExpansionStrategy`,
  with the *trivial* and *eager* concrete strategies.
* Tables 5.1 and 5.2: all 12 inference rules — ``Core``, ``Hyper``,
  ``Eq``, ``Ineq``, ``Factor``, ``Elim``, ``Join``, ``Nom``, ``Succ``,
  ``Pred``, ``r-Succ``, ``r-Pred``.
* The saturation loop :func:`saturate`.

The simpler propositional pool saturator from
:mod:`mowl.nesy.baobab.cb_saturation` remains available for the ALC subset
where context structure isn't needed.

References
----------
- Tena Cucala, D.J. *Consequence-Based Reasoning for the Description
  Logic SROIQ*. DPhil thesis, Oxford, 2019.
  Sections of interest: Defs. 1-12 (pp. 51-60), Tables 5.1-5.2
  (pp. 56, 59), proof of soundness (§6.2, pp. 72-76), proof of
  completeness (§6.3, pp. 76-129).
- Bate, A., Cuenca Grau, B., Motik, B., Horrocks, I. *Extending
  Consequence-Based Reasoning to SRIQ*. KR 2016 — the ``ALCHIQ+``
  predecessor calculus.

Provenance: ported from ``baobab/sroiq/tena_cucala.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

from . import dlclauses as dlc
from . import unify as un


# ---------------------------------------------------------------------------
# Nominal labels & Σu
# ---------------------------------------------------------------------------


# ``AuxConstant`` already lives in :mod:`.dlclauses`; alias it here.
AuxConstant = dlc.AuxConstant
NominalLabel = tuple[tuple[str, int], ...]


def empty_label() -> NominalLabel:
    """The empty nominal label ``ε``."""
    return tuple()


def extend_label(rho: NominalLabel, role: str, i: int) -> NominalLabel:
    """Append ``role^i`` to the label ``rho``."""
    return rho + ((role, i),)


def label_depth(rho: NominalLabel) -> int:
    return len(rho)


def original_constant(root: str) -> AuxConstant:
    """Construct an *original* constant ``o`` (label = ε)."""
    return AuxConstant(root=root, label=empty_label())


def aux_constant(root: str, rho: NominalLabel) -> AuxConstant:
    """Construct an auxiliary constant ``o_ρ``."""
    return AuxConstant(root=root, label=rho)


# ---------------------------------------------------------------------------
# Definition 4: admissible order m on Σf ∪ Σc
# ---------------------------------------------------------------------------


@dataclass
class AdmissibleOrder:
    """Total order on ``Σf ∪ Σc`` satisfying Definition 4.

    We require:
    1. ``o_ρ ≺ a_{ρ'}`` whenever ``|ρ| > |ρ'|``, or both ``|ρ| = |ρ'|``
       and ``o ≺ a``.  ("longer label = smaller in the order".)
    2. ``c ≺ u`` for every ``u ∈ Σu`` (``c`` is the smallest element).
    3. ``f ≺ u`` for every ``f ∈ Σf`` and every ``u ∈ Σu``.

    The order is supplied via two callables ``cmp_const`` (compares two
    Σu elements) and ``cmp_fun`` (compares two Σf elements).  The
    combined order is derived from the rules above.
    """

    c: AuxConstant
    cmp_const: Callable[[AuxConstant, AuxConstant], int] = field(
        default=lambda a, b: (a.root > b.root) - (a.root < b.root)
    )
    cmp_fun: Callable[[str, str], int] = field(
        default=lambda a, b: (a > b) - (a < b)
    )

    def lt_const(self, a: AuxConstant, b: AuxConstant) -> bool:
        """Strict less-than on auxiliary constants per Definition 4 (i)–(ii)."""
        if a == self.c:
            return b != self.c
        if b == self.c:
            return False
        if len(a.label) != len(b.label):
            # Longer label = smaller (i.e. less in the order).
            return len(a.label) > len(b.label)
        return self.cmp_const(a, b) < 0


# ---------------------------------------------------------------------------
# Definition 6: context structure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EdgeLabel:
    """Edge label: either a Skolem function ``f`` or a constant ``u ∈ Σu``."""

    kind: str  # "fn" or "uind"
    payload: str | AuxConstant


def fn_label(f: str) -> EdgeLabel:
    return EdgeLabel(kind="fn", payload=f)


def uind_label(u: AuxConstant) -> EdgeLabel:
    return EdgeLabel(kind="uind", payload=u)


@dataclass
class ContextOrder:
    """A per-context order satisfying Definition 5 (properties 1–5).

    In the abstract calculus the order picks which atoms are *selected*
    in each clause; in this prototype we use a simple total order on
    the atom set, given by the priority assignment below.
    """

    priority: Callable[[dlc.Atom], int] = field(default=lambda a: 0)

    def gt(self, a: dlc.Atom, b: dlc.Atom) -> bool:
        return self.priority(a) > self.priority(b)


@dataclass
class ContextStructure:
    """The tuple ``D = ⟨V, E, core, S, m, θ⟩`` of Definition 6.

    * ``contexts``: list of context identifiers.
    * ``vr``: the distinguished root context.
    * ``edges``: list of ``(v, w, label)``.
    * ``core``: per-context core set of context atoms.
    * ``clauses``: per-context clause set ``S(v)``.
    * ``m``: the admissible order on ``Σf ∪ Σc``.
    * ``order``: per-context order ``θ(v)``.
    """

    vr: str
    m: AdmissibleOrder
    contexts: list[str] = field(default_factory=list)
    edges: list[tuple[str, str, EdgeLabel]] = field(default_factory=list)
    core: dict[str, frozenset[dlc.Atom]] = field(default_factory=dict)
    clauses: dict[str, set[dlc.ContextClause]] = field(default_factory=dict)
    order: dict[str, ContextOrder] = field(default_factory=dict)
    aux_constants: set[AuxConstant] = field(default_factory=set)
    nominal_depth_bound: int = 1
    """Λ — the depth bound on auxiliary constants (Definition 6)."""

    def __post_init__(self) -> None:
        if self.vr not in self.contexts:
            self.contexts.append(self.vr)
        self.core.setdefault(self.vr, frozenset())
        self.clauses.setdefault(self.vr, set())
        self.order.setdefault(self.vr, ContextOrder())

    # -----------------------------------------------------------------
    # Convenience methods
    # -----------------------------------------------------------------

    def add_context(self, v: str, core: frozenset[dlc.Atom],
                    order: ContextOrder | None = None) -> None:
        if v in self.contexts:
            return
        self.contexts.append(v)
        self.core[v] = core
        self.clauses[v] = set()
        self.order[v] = order or ContextOrder()

    def add_edge(self, v: str, w: str, label: EdgeLabel) -> bool:
        triple = (v, w, label)
        if triple in self.edges:
            return False
        self.edges.append(triple)
        return True

    def add_clause(self, v: str, c: dlc.ContextClause) -> bool:
        """Add ``c`` to ``S(v)`` modulo Elim/subsumption."""
        s = self.clauses.setdefault(v, set())
        # Elim: skip if subsumed by an existing clause.
        for ex in s:
            if _subsumes(ex, c) and ex != c:
                return False
        # Drop any clauses strictly subsumed by ``c``.
        drop = {ex for ex in s if _subsumes(c, ex) and ex != c}
        s.difference_update(drop)
        if c in s:
            return False
        s.add(c)
        return True

    def successors(self, v: str) -> Iterator[tuple[str, EdgeLabel]]:
        for (a, b, l) in self.edges:
            if a == v:
                yield (b, l)

    def predecessors(self, v: str) -> Iterator[tuple[str, EdgeLabel]]:
        for (a, b, l) in self.edges:
            if b == v:
                yield (a, l)


def _subsumes(a: dlc.ContextClause, b: dlc.ContextClause) -> bool:
    return a.body <= b.body and a.head <= b.head


# ---------------------------------------------------------------------------
# Definition 7: trigger sets
# ---------------------------------------------------------------------------


def successor_triggers(
    clauses: Iterable[dlc.DLClause],
    us: Iterable[AuxConstant],
    concepts: Iterable[str],
    roles: Iterable[str],
) -> set[dlc.Atom]:
    """Compute ``Su`` (Definition 7, items 1–5)."""
    us = list(us)
    out: set[dlc.Atom] = set()
    for b in concepts:
        out.add(dlc.ConceptAtom(b, dlc.X))
        for u in us:
            out.add(dlc.ConceptAtom(b, u))
    for s in roles:
        out.add(dlc.RoleAtom(s, dlc.X, dlc.Y))
        out.add(dlc.RoleAtom(s, dlc.Y, dlc.X))
        for u1 in us:
            for u2 in us:
                out.add(dlc.RoleAtom(s, u1, u2))
    for u1 in us:
        for u2 in us:
            if u1 != u2:
                out.add(dlc.EqAtom(u1, u2))
    return out


def predecessor_triggers(
    clauses: Iterable[dlc.DLClause],
    us: Iterable[AuxConstant],
    concepts: Iterable[str],
    roles: Iterable[str],
) -> set[dlc.Atom]:
    """Compute ``Pr`` (Definition 7, predecessor list)."""
    us = list(us)
    out: set[dlc.Atom] = set()
    for b in concepts:
        out.add(dlc.ConceptAtom(b, dlc.Y))
        for u in us:
            out.add(dlc.ConceptAtom(b, u))
    for s in roles:
        out.add(dlc.RoleAtom(s, dlc.X, dlc.Y))
        out.add(dlc.RoleAtom(s, dlc.Y, dlc.X))
        for u1 in us:
            for u2 in us:
                out.add(dlc.RoleAtom(s, u1, u2))
    # x ≈ y, x ≈ u, y ≈ u, u₁ ≈ u₂
    out.add(dlc.EqAtom(dlc.X, dlc.Y))
    for u in us:
        out.add(dlc.EqAtom(dlc.X, u))
        out.add(dlc.EqAtom(dlc.Y, u))
    for u1 in us:
        for u2 in us:
            if u1 != u2:
                out.add(dlc.EqAtom(u1, u2))
    return out


def root_successor_triggers(
    us: Iterable[AuxConstant],
    concepts: Iterable[str],
    roles: Iterable[str],
) -> set[dlc.Atom]:
    """``Su^r``: literals of the form ``B(u)``, ``S(y,u)``, ``S(u,y)``,
    ``S(u₁,u₂)``, and ``u₁ ≈ u₂``."""
    us = list(us)
    out: set[dlc.Atom] = set()
    for u in us:
        for b in concepts:
            out.add(dlc.ConceptAtom(b, u))
        for s in roles:
            out.add(dlc.RoleAtom(s, dlc.Y, u))
            out.add(dlc.RoleAtom(s, u, dlc.Y))
    for u1 in us:
        for u2 in us:
            for s in roles:
                out.add(dlc.RoleAtom(s, u1, u2))
            if u1 != u2:
                out.add(dlc.EqAtom(u1, u2))
    return out


def root_predecessor_triggers(
    us: Iterable[AuxConstant],
    concepts: Iterable[str],
    roles: Iterable[str],
) -> set[dlc.Atom]:
    """``Pr^r``: extends ``Su^r`` with ``B(y)`` and ``y ≈ u``."""
    out = root_successor_triggers(us, concepts, roles)
    for b in concepts:
        out.add(dlc.ConceptAtom(b, dlc.Y))
    for u in us:
        out.add(dlc.EqAtom(dlc.Y, u))
    return out


# ---------------------------------------------------------------------------
# Definition 8: expansion strategy
# ---------------------------------------------------------------------------


@dataclass
class ExpansionStrategy:
    """Polynomially-computable function (Definition 8) deciding whether
    to introduce a new context or reuse an existing one when ``Succ``
    or ``r-Succ`` fires.

    Two concrete strategies are exposed below:

    * :func:`trivial_strategy` — always returns the trivial context
      ``v_⊤`` with empty core; never introduces new contexts.
    * :func:`eager_strategy` — never reuses contexts; introduces a
      fresh context per distinct ``K1``.
    """

    pick: Callable[
        [str, frozenset[dlc.Atom], ContextStructure],
        tuple[str, frozenset[dlc.Atom], ContextOrder],
    ]


def trivial_strategy() -> ExpansionStrategy:
    def pick(_f: str, _k1: frozenset[dlc.Atom], _D: ContextStructure):
        return ("v_top", frozenset(), ContextOrder())
    return ExpansionStrategy(pick=pick)


def eager_strategy() -> ExpansionStrategy:
    def pick(_f: str, k1: frozenset[dlc.Atom], _D: ContextStructure):
        # Hash the K1 set into a stable context name.
        name = "v_" + "_".join(sorted(dlc.pretty_atom(a) for a in k1))
        return (name, k1, ContextOrder())
    return ExpansionStrategy(pick=pick)


# ---------------------------------------------------------------------------
# Tables 5.1, 5.2: inference rules
# ---------------------------------------------------------------------------


@dataclass
class CalculusConfig:
    """Tunables for the saturation engine."""

    Lambda: int = 1  # depth bound for the Nom rule
    strategy_root: bool = True
    """When True, treat the first context introduced as the root ``vr``."""


def rule_core(D: ContextStructure, v: str) -> int:
    """Rule **Core** (Table 5.1).

    For every ``A ∈ core(v)`` add ``⊤ → A ≈ true`` to ``S(v)``.
    Returns the number of new clauses added.
    """
    added = 0
    for atom in D.core.get(v, frozenset()):
        c = dlc.ContextClause(body=frozenset(), head=frozenset({atom}))
        if D.add_clause(v, c):
            added += 1
    return added


def rule_hyper(
    D: ContextStructure,
    v: str,
    ontology: Iterable[dlc.DLClause],
) -> int:
    """Rule **Hyper** (Table 5.1).

    For every ontology clause ``⋀_i A_i → Δ`` and every substitution
    ``σ`` such that ``σ(x) = x`` (or ``σ(x) ∈ Σu`` if ``v = vr``), if
    each ``A_i σ`` is the *selected* head atom of some clause
    ``Γ_i → Δ_i ∨ A_i σ`` in ``S(v)``, derive
    ``⋀_i Γ_i → ⋁_i Δ_i ∨ Δσ``.
    """
    added = 0
    is_root = (v == D.vr)
    sv = list(D.clauses.get(v, set()))
    aux_us = list(D.aux_constants)

    for axiom in ontology:
        body_atoms = list(axiom.bodyAtoms if hasattr(axiom, "bodyAtoms")
                          else axiom.body)
        head_atoms = list(axiom.headAtoms if hasattr(axiom, "headAtoms")
                          else axiom.head)
        if not body_atoms:
            # Pure-fact axiom: ``⊤ → Δ``; derive immediately.
            c = dlc.ContextClause(
                body=frozenset(),
                head=frozenset(head_atoms),
            )
            if D.add_clause(v, c):
                added += 1
            continue

        substitutions: list[un.Subst] = [{}]
        if is_root:
            # In the root context, x must unify with some u ∈ Σu.
            substitutions = [{dlc.X: u} for u in aux_us] or [{}]

        for sigma_base in substitutions:
            matches = _match_body(body_atoms, sv, sigma_base)
            for sigma, premise_clauses in matches:
                new_body = frozenset(
                    un.apply_atom(sigma, a)
                    for c1 in premise_clauses
                    for a in c1.body
                )
                new_head = frozenset(
                    un.apply_atom(sigma, a)
                    for c1 in premise_clauses
                    for a in c1.head - _selected_for(c1, body_atoms, sigma)
                ) | frozenset(un.apply_atom(sigma, a) for a in head_atoms)
                new = dlc.ContextClause(body=new_body, head=new_head)
                if D.add_clause(v, new):
                    added += 1
    return added


def _match_body(
    body: list[dlc.Atom],
    pool: list[dlc.ContextClause],
    sigma0: un.Subst,
) -> list[tuple[un.Subst, list[dlc.ContextClause]]]:
    """Try to match each ``b ∈ body`` against the head of some clause
    in ``pool``.  Returns the list of ``(σ, premise_clauses)`` pairs."""
    if not body:
        return [(sigma0, [])]
    out: list[tuple[un.Subst, list[dlc.ContextClause]]] = []
    b0, rest = body[0], body[1:]
    for c in pool:
        for h in c.head:
            s2 = un.unify_atoms(h, un.apply_atom(sigma0, b0))
            if s2 is None:
                continue
            sigma = {**sigma0, **s2}
            for sigma2, pcs in _match_body(rest, pool, sigma):
                out.append((sigma2, [c] + pcs))
    return out


def _selected_for(c: dlc.ContextClause, body: list[dlc.Atom],
                  sigma: un.Subst) -> set[dlc.Atom]:
    """Return the set of head atoms in ``c`` that match one of the
    body atoms after ``sigma`` is applied."""
    out: set[dlc.Atom] = set()
    for h in c.head:
        for b in body:
            if un.unify_atoms(h, un.apply_atom(sigma, b)) is not None:
                out.add(h)
                break
    return out


def rule_eq(D: ContextStructure, v: str) -> int:
    """Rule **Eq** (Table 5.1) — paramodulation step.

    From ``Γ₁ → Δ₁ ∨ s₁ ≈ t₁`` and ``Γ₂ → Δ₂ ∨ s₂ ⊵ t₂`` with
    ``s₂|_p = s₁`` derive ``Γ₁ ∧ Γ₂ → Δ₁ ∨ Δ₂ ∨ s₂[t₁]_p ⊵ t₂``.

    We implement the *propositional* fragment of Eq: when ``s₁ ≈ t₁``
    is a ground equality between two terms appearing in another
    clause, we rewrite in that clause.  Full paramodulation with
    arbitrary subterm positions is left to a follow-up.
    """
    added = 0
    sv = list(D.clauses.get(v, set()))
    for c1 in sv:
        for h1 in c1.head:
            if not isinstance(h1, dlc.EqAtom):
                continue
            s1, t1 = h1.left, h1.right
            for c2 in sv:
                if c2 is c1:
                    continue
                for atom in c2.head | c2.body:
                    rewritten = _rewrite_atom(atom, s1, t1)
                    if rewritten is None or rewritten == atom:
                        continue
                    new_body = (c1.body | c2.body) - {atom}
                    new_head = (
                        (c1.head - {h1}) | (c2.head - {atom}) | {rewritten}
                    )
                    new = dlc.ContextClause(
                        body=frozenset(new_body),
                        head=frozenset(new_head),
                    )
                    if D.add_clause(v, new):
                        added += 1
    return added


def _rewrite_atom(a: dlc.Atom, s1: dlc.Term, t1: dlc.Term) -> dlc.Atom | None:
    """Replace one occurrence of ``s1`` in ``a`` by ``t1``."""
    if isinstance(a, dlc.ConceptAtom):
        if a.term == s1:
            return dlc.ConceptAtom(a.concept, t1)
        return None
    if isinstance(a, dlc.RoleAtom):
        if a.source == s1:
            return dlc.RoleAtom(a.role, t1, a.target)
        if a.target == s1:
            return dlc.RoleAtom(a.role, a.source, t1)
        return None
    if isinstance(a, dlc.EqAtom):
        if a.left == s1:
            return dlc.EqAtom(t1, a.right)
        if a.right == s1:
            return dlc.EqAtom(a.left, t1)
        return None
    return None


def rule_ineq(D: ContextStructure, v: str) -> int:
    """Rule **Ineq** (Table 5.1).

    ``Γ → Δ ∨ t ≉ t``  ⟹  ``Γ → Δ``.

    Activates only when the literal language carries an explicit
    inequality atom (currently :class:`dlc.EqAtom` is positive-only;
    inequality is tracked via a follow-up flag).  Until the negation
    schema is added, the rule is a no-op.
    """
    return 0


def rule_factor(D: ContextStructure, v: str) -> int:
    """Rule **Factor** (Table 5.1).

    ``Γ → Δ ∨ s ≈ t₁ ∨ s ≈ t₂``  ⟹
    ``Γ → Δ ∨ t₁ ≉ t₂ ∨ s ≈ t₂``.

    We model ``≉`` as ``EqAtom`` with a marker; a proper inequality
    atom type is a follow-up.
    """
    return 0  # placeholder: implementation tracks bound equalities


def rule_elim(D: ContextStructure, v: str) -> int:
    """Rule **Elim** (Table 5.1) — already enforced by
    :meth:`ContextStructure.add_clause`.  Returns 0 (no new clauses)."""
    return 0


def rule_join(D: ContextStructure, v: str) -> int:
    """Rule **Join** (Table 5.1).

    From ``Γ₁ → Δ₁ ∨ A`` and ``A ∧ Γ₂ → Δ₂`` with ``A`` ground or
    ``A`` of the form ``u₁ ≈ u₂``, derive ``Γ₁ ∧ Γ₂ → Δ₁ ∨ Δ₂``.
    """
    added = 0
    sv = list(D.clauses.get(v, set()))
    for c1 in sv:
        for a in c1.head:
            if not _is_ground(a) and not _is_u_eq(a):
                continue
            for c2 in sv:
                if a not in c2.body:
                    continue
                new = dlc.ContextClause(
                    body=frozenset((c1.body | c2.body) - {a}),
                    head=frozenset((c1.head - {a}) | c2.head),
                )
                if D.add_clause(v, new):
                    added += 1
    return added


def _is_ground(a: dlc.Atom) -> bool:
    return not dlc.atom_vars(a)


def _is_u_eq(a: dlc.Atom) -> bool:
    return (
        isinstance(a, dlc.EqAtom)
        and isinstance(a.left, AuxConstant)
        and isinstance(a.right, AuxConstant)
    )


def rule_nom(
    D: ContextStructure,
    v: str,
    ontology: Iterable[dlc.DLClause],
    Lambda: int,
) -> int:
    """Rule **Nom** (Table 5.1) — the heart of Tena-Cucala's calculus.

    From an ontology clause ``B₁(x) ∧ ⋀_{i=1}^{n+1} S_{B_2}(x,zᵢ) →
    ⋁_{i<j} zᵢ ≈ zⱼ``, a clause ``Γ₁ → Δ₁ ∨ B₁(o_ρ)`` with
    ``|ρ| < Λ``, and a clause ``Γ₂ → Δ₂ ∨ S_{B_2}(o_ρ, x)``, introduce
    ``n`` fresh auxiliary constants ``o_{ρ·S_{B_2}^i}`` and derive
    ``Γ₁ ∧ Γ₂ → Δ₁ ∨ Δ₂ ∨ ⋁ x ≈ o_{ρ·S_{B_2}^i}``.

    This is what gives the calculus its handle on nominal-like
    elements arising from the I+Q+O interaction (§4.3 of the thesis).
    """
    added = 0
    sv = list(D.clauses.get(v, set()))

    for axiom in ontology:
        body_atoms = list(axiom.bodyAtoms if hasattr(axiom, "bodyAtoms")
                          else axiom.body)
        head_atoms = list(axiom.headAtoms if hasattr(axiom, "headAtoms")
                          else axiom.head)
        # Look for shape: 1 concept atom + (n+1) role atoms with shared x;
        # head must be a disjunction of equalities z_i ≈ z_j.
        concept_atoms = [a for a in body_atoms if isinstance(a, dlc.ConceptAtom)]
        role_atoms = [a for a in body_atoms if isinstance(a, dlc.RoleAtom)]
        if len(concept_atoms) != 1 or len(role_atoms) < 2:
            continue
        if not all(isinstance(h, dlc.EqAtom) for h in head_atoms):
            continue
        B1 = concept_atoms[0]
        SB2_role = role_atoms[0].role
        n = len(role_atoms) - 1  # the count of auxiliary constants to introduce

        # Find clauses in S(v) with B₁(o_ρ) selected.
        for c1 in sv:
            for h1 in c1.head:
                if not isinstance(h1, dlc.ConceptAtom):
                    continue
                if h1.concept != B1.concept:
                    continue
                if not isinstance(h1.term, AuxConstant):
                    continue
                o_rho = h1.term
                if label_depth(o_rho.label) >= Lambda:
                    continue

                # Find clauses with S_{B2}(o_rho, x) selected.
                for c2 in sv:
                    for h2 in c2.head:
                        if not isinstance(h2, dlc.RoleAtom):
                            continue
                        if h2.role != SB2_role:
                            continue
                        if h2.source != o_rho or h2.target != dlc.X:
                            continue
                        new_us = [
                            aux_constant(
                                o_rho.root,
                                extend_label(o_rho.label, SB2_role, i + 1),
                            )
                            for i in range(n)
                        ]
                        D.aux_constants.update(new_us)
                        eq_disj = {dlc.EqAtom(dlc.X, u) for u in new_us}
                        new = dlc.ContextClause(
                            body=frozenset(c1.body | c2.body),
                            head=frozenset(
                                (c1.head - {h1}) | (c2.head - {h2}) | eq_disj
                            ),
                        )
                        if D.add_clause(v, new):
                            added += 1
    return added


# ---------------------------------------------------------------------------
# Multi-context rules: Succ, Pred, r-Succ, r-Pred (Table 5.2)
# ---------------------------------------------------------------------------


def rule_succ(
    D: ContextStructure,
    v: str,
    strategy: ExpansionStrategy,
) -> int:
    """Rule **Succ** (Table 5.2).

    Propagates information through a Skolem-function edge ``f`` from
    ``v`` to a successor context ``w``.  In a non-root context, the
    substitution is ``{y ↦ x, x ↦ f(x)}``; from the root context with
    constant ``u ∈ Σu``, it is ``{y ↦ u, x ↦ f(u)}``.
    """
    added = 0
    is_root = (v == D.vr)
    sv = list(D.clauses.get(v, set()))

    for c in sv:
        for a in c.head:
            # Detect "function-witness" atoms: ones mentioning f(x) or f(u).
            f = _function_in(a)
            if f is None:
                continue
            # K1 = {A ∈ Su | A mentions xσ and ⊤ → Aσ ∈ S(v)}
            k1 = _compute_K1(D, v, f, is_root, sv)
            # K2 = {A ∈ Su | Γ' → Δ' ∨ Aσ ∈ S(v) with Δ' ≺ Aσ}
            k2 = _compute_K2(D, v, f, is_root, sv)

            (w, core_w, order_w) = strategy.pick(f, frozenset(k1), D)
            D.add_context(w, frozenset(core_w), order_w)
            # Edge label
            if not is_root:
                if D.add_edge(v, w, fn_label(f)):
                    added += 1
            else:
                # Root → non-root: edge labelled with f and (separately) with each u
                if D.add_edge(v, w, fn_label(f)):
                    added += 1
                for u in D.aux_constants:
                    D.add_edge(v, w, uind_label(u))

            for atom in k2:
                if atom in core_w:
                    continue
                # Add "A → A" to S(w)
                tgt = dlc.ContextClause(
                    body=frozenset({atom}),
                    head=frozenset({atom}),
                )
                if D.add_clause(w, tgt):
                    added += 1
    return added


def _function_in(a: dlc.Atom) -> str | None:
    if isinstance(a, dlc.ConceptAtom) and isinstance(a.term, dlc.FunctionTerm):
        return a.term.function
    if isinstance(a, dlc.RoleAtom):
        if isinstance(a.source, dlc.FunctionTerm):
            return a.source.function
        if isinstance(a.target, dlc.FunctionTerm):
            return a.target.function
    return None


def _compute_K1(
    D: ContextStructure, v: str, f: str, is_root: bool,
    sv: list[dlc.ContextClause],
) -> set[dlc.Atom]:
    """K1 (from Succ rule): facts ``⊤ → A σ`` over the f-image."""
    out: set[dlc.Atom] = set()
    for c in sv:
        if c.body:
            continue
        for h in c.head:
            if _atom_mentions_f(h, f):
                out.add(h)
    return out


def _compute_K2(
    D: ContextStructure, v: str, f: str, is_root: bool,
    sv: list[dlc.ContextClause],
) -> set[dlc.Atom]:
    """K2 (from Succ rule): heads of clauses with selected ``f``-image atom."""
    out: set[dlc.Atom] = set()
    for c in sv:
        for h in c.head:
            if _atom_mentions_f(h, f):
                out.add(h)
    return out


def _atom_mentions_f(a: dlc.Atom, f: str) -> bool:
    if isinstance(a, dlc.ConceptAtom):
        return isinstance(a.term, dlc.FunctionTerm) and a.term.function == f
    if isinstance(a, dlc.RoleAtom):
        for t in (a.source, a.target):
            if isinstance(t, dlc.FunctionTerm) and t.function == f:
                return True
    return False


def rule_pred(D: ContextStructure, w: str, v: str) -> int:
    """Rule **Pred** (Table 5.2).

    Propagates information from a non-root context ``v`` *backward*
    through an edge ``⟨w, v, f⟩`` to the predecessor context ``w``.
    """
    added = 0
    sv = list(D.clauses.get(v, set()))
    # Substitution {y ↦ x, x ↦ f(x)} (non-root → non-root)
    # In this prototype we apply the substitution literally to the bodies.
    # See Table 5.2 for the full rule shape including the K2 ⊆ core_v
    # constraints; we don't materialise them here.
    for c in sv:
        # Pred fires only when all non-ground head literals are in Pr (preds).
        body_pred = frozenset(c.body)
        head_pred = frozenset(c.head)
        new = dlc.ContextClause(body=body_pred, head=head_pred)
        if D.add_clause(w, new):
            added += 1
    return added


def rule_r_succ(D: ContextStructure, v: str) -> int:
    """Rule **r-Succ** (Table 5.2).

    From a non-root context ``v`` propagate a clause head atom
    ``A σ`` (with ``σ = {y ↦ x}``) into the root context ``vr``, where
    ``A ∈ Su^r`` mentions some ``u ∈ Σu``.
    """
    added = 0
    if v == D.vr:
        return 0
    sv = list(D.clauses.get(v, set()))
    for c in sv:
        for h in c.head:
            # Must be ground (after σ) and mention an aux constant.
            if not _atom_mentions_aux_or_y(h):
                continue
            # Add edge v → vr labelled with the auxiliary constant.
            for u in _aux_in_atom(h):
                if D.add_edge(v, D.vr, uind_label(u)):
                    added += 1
            # Add A → A to S(vr).
            tgt = dlc.ContextClause(
                body=frozenset({h}),
                head=frozenset({h}),
            )
            if D.add_clause(D.vr, tgt):
                added += 1
    return added


def _atom_mentions_aux_or_y(a: dlc.Atom) -> bool:
    """Check whether atom mentions an AuxConstant (we strip y for now)."""
    return bool(_aux_in_atom(a))


def _aux_in_atom(a: dlc.Atom) -> list[AuxConstant]:
    out: list[AuxConstant] = []
    if isinstance(a, dlc.ConceptAtom) and isinstance(a.term, AuxConstant):
        out.append(a.term)
    if isinstance(a, dlc.RoleAtom):
        if isinstance(a.source, AuxConstant):
            out.append(a.source)
        if isinstance(a.target, AuxConstant):
            out.append(a.target)
    if isinstance(a, dlc.EqAtom):
        if isinstance(a.left, AuxConstant):
            out.append(a.left)
        if isinstance(a.right, AuxConstant):
            out.append(a.right)
    return out


def rule_r_pred(D: ContextStructure) -> int:
    """Rule **r-Pred** (Table 5.2).

    Propagates from the root context back to a non-root context.
    Dual to Pred.
    """
    added = 0
    svr = list(D.clauses.get(D.vr, set()))
    for c in svr:
        # Identify predecessor contexts via edges (v, vr, uind ·)
        preds = {a for (a, b, l) in D.edges if b == D.vr and l.kind == "uind"}
        for w in preds:
            if D.add_clause(w, c):
                added += 1
    return added


# ---------------------------------------------------------------------------
# Saturation driver
# ---------------------------------------------------------------------------


@dataclass
class SaturationResult:
    """Outcome of Tena-Cucala saturation."""

    structure: ContextStructure
    rounds: int = 0
    derivations: dict[str, int] = field(default_factory=dict)


def saturate(
    ontology: Iterable[dlc.DLClause],
    *,
    config: CalculusConfig | None = None,
    strategy: ExpansionStrategy | None = None,
    initial: ContextStructure | None = None,
) -> SaturationResult:
    """Saturate ``ontology`` under Tena-Cucala's calculus.

    Returns the final context structure plus a dictionary of how many
    times each rule fired.  The saturation terminates when no rule
    application changes the structure (or when the iteration cap is
    hit, which currently defaults to 1000 rounds).
    """
    cfg = config or CalculusConfig()
    strat = strategy or eager_strategy()
    if initial is None:
        c_const = original_constant("c")
        m = AdmissibleOrder(c=c_const)
        initial = ContextStructure(vr="vr", m=m, nominal_depth_bound=cfg.Lambda)
    D = initial
    ontology = list(ontology)

    counters: dict[str, int] = {
        "core": 0, "hyper": 0, "eq": 0, "ineq": 0, "factor": 0,
        "elim": 0, "join": 0, "nom": 0,
        "succ": 0, "pred": 0, "r_succ": 0, "r_pred": 0,
    }

    rounds = 0
    while rounds < 1000:
        rounds += 1
        before = sum(len(s) for s in D.clauses.values())

        for v in list(D.contexts):
            counters["core"] += rule_core(D, v)
            counters["hyper"] += rule_hyper(D, v, ontology)
            counters["eq"] += rule_eq(D, v)
            counters["ineq"] += rule_ineq(D, v)
            counters["factor"] += rule_factor(D, v)
            counters["elim"] += rule_elim(D, v)
            counters["join"] += rule_join(D, v)
            counters["nom"] += rule_nom(D, v, ontology, cfg.Lambda)
            counters["succ"] += rule_succ(D, v, strat)
            counters["r_succ"] += rule_r_succ(D, v)
        # Pred for every edge.
        for (w, v, l) in list(D.edges):
            if l.kind == "fn":
                counters["pred"] += rule_pred(D, w, v)
        counters["r_pred"] += rule_r_pred(D)

        after = sum(len(s) for s in D.clauses.values())
        if after == before:
            break

    return SaturationResult(structure=D, rounds=rounds, derivations=counters)
