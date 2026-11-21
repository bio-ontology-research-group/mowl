"""Ground a saturated DL-clause set over a finite ABox domain.

Output is a :class:`mowl.nesy.baobab.theory.GroundTheory` — the same
data structure the EL++ pipeline produces — so the existing SDD compiler
and WMC layer can be reused unchanged.

Encoding choices
----------------

* Saturated context clauses are over a single universal variable ``x``.
  We instantiate ``x`` to each individual in the domain, producing one
  propositional implication per (clause, individual) pair.
* Heads with multiple disjuncts become :class:`grounding.formula.Or`
  nodes; refutation clauses (empty head) become negations of the body
  conjunction.
* ABox facts (concept assertions, role assertions) become unit-true
  clauses asserting the corresponding ground atom.

What this module DOES NOT do yet
--------------------------------

* Auxiliary-constant introduction for nominals / ``≤n R.C``: this is
  driven by the saturation engine, not the grounder. When that
  introduction is added in :mod:`mowl.nesy.baobab.cb_saturation`, the
  grounder needs no change — the auxiliary constants appear simply
  as additional individuals in the domain.
* Congruence clauses for the equality predicate. These will be emitted
  here (once the saturation engine produces ``EqAtom`` heads) by
  expanding equality atoms over the active individual domain.
* Skolem function terms in saturated clauses are not yet ground:
  this skeleton focuses on the propositional fragment of ALC where
  no function terms reach the WMC layer.

Provenance: ported from ``baobab/sroiq/grounding.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

from mowl.nesy.baobab.theory import Domain, concept_atom, eq_atom, role_atom
from mowl.nesy.circuits.formula import And, Atom, Formula, Not, Or, conj, disj
from mowl.nesy.baobab.theory import GroundTheory

from . import dlclauses as dlc
from .normalisation import GroundHooks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def ground(
    tbox_context_clauses: Iterable[dlc.ContextClause],
    abox_clauses: Iterable[dlc.DLClause],
    domain: Domain,
    hooks: GroundHooks | None = None,
    role_typing: "dict[str, tuple[frozenset[str], frozenset[str]]] | None" = None,
    with_equality: bool = True,
    closed_qexists: "list[tuple[str, str, str]] | None" = None,
) -> GroundTheory:
    """Ground a saturated DL-clause set over ``domain``.

    Parameters
    ----------
    tbox_context_clauses
        Iterable of :class:`ContextClause` objects produced by the
        CB saturation. Bodies and heads are over the variable ``x``
        (possibly together with role variables ``y``).
    abox_clauses
        DL-clauses produced by :mod:`mowl.nesy.baobab.normalisation` for
        the ABox part of the ontology. They are unit facts over named
        individuals.
    domain
        Finite set of individuals to ground over. Should include every
        named individual mentioned by the ABox.
    hooks
        Optional :class:`GroundHooks` produced by the clausifier. Carries
        nominal / cardinality / role-feature directives the grounder
        materialises over the active domain.
    """
    if not isinstance(domain, Domain):
        domain = Domain(tuple(domain))
    tbox_list = list(tbox_context_clauses)
    abox_list = list(abox_clauses)
    if hooks is None:
        hooks = GroundHooks()

    theory = GroundTheory(domain=domain)
    if role_typing:
        theory.role_typing = {r: (frozenset(s), frozenset(t)) for r, (s, t) in role_typing.items()}

    # ----- 1. Allocate concept and role atoms ---------------------------
    concept_names: set[str] = set()
    role_names: set[str] = set()
    for c in tbox_list + abox_list:
        for a in c.body | c.head:
            if isinstance(a, dlc.ConceptAtom):
                concept_names.add(a.concept)
            elif isinstance(a, dlc.RoleAtom):
                role_names.add(a.role)
    # Hooks may reference concept/role names that don't appear in any
    # clause (e.g. nominal pinning concepts, cardinality filler concepts,
    # inverse-of-R names). Register them so the SDD has the atoms.
    concept_names.update(hooks.nominal_to_individual.keys())
    for q, r, f in (closed_qexists or ()):   # closed qualified existentials
        concept_names.update({q, f})
        role_names.add(r)
    for q, _, r, f in hooks.at_least:
        concept_names.update({q, f})
        role_names.add(r)
    for q, _, r, f in hooks.at_most:
        concept_names.update({q, f})
        role_names.add(r)
    for chain, sup in hooks.role_chains:
        for r in chain:
            if r != "__refl__":
                role_names.add(r)
        role_names.add(sup)
    role_names.update(hooks.transitive_roles)
    role_names.update(hooks.asymmetric_roles)
    role_names.update(hooks.universal_roles)
    for r, s in hooks.role_inverses:
        role_names.update({r, s})
    for r, s in hooks.disjoint_role_pairs:
        role_names.update({r, s})
    for q, r in hooks.has_self_proxies:
        concept_names.add(q)
        role_names.add(r)

    for c in sorted(concept_names):
        for a in domain:
            name = concept_atom(c, a)
            theory.add_atom(name)
            theory.concept_atoms[(c, a)] = name

    for r in sorted(role_names):
        rt = theory.role_typing.get(r)
        for a in domain:
            if rt is not None and a not in rt[0]:
                continue   # a violates the declared domain of r: R(a,·) is false
            for b in domain:
                if rt is not None and b not in rt[1]:
                    continue   # b violates the declared range of r: R(·,b) is false
                name = role_atom(r, a, b)
                theory.add_atom(name)
                theory.role_atoms[(r, a, b)] = name

    # ----- 1b. Allocate equality atoms + emit congruence theory ---------
    # The equality predicate (and its cubic congruence theory) is only needed
    # for nominals, qualified number restrictions, and functional roles. When
    # the ontology uses none of these, equality atoms are free and irrelevant,
    # so callers can skip them (with_equality=False) -- essential to keep |Δ|
    # large on equality-free ontologies, where the |Δ|^3 congruence dominates.
    if with_equality:
        _allocate_equality(domain, theory)
        _ground_equality_axioms(domain, theory, concept_names, role_names)
        _ground_una_default(abox_list, domain, theory)

    # ----- 2. Ground TBox context clauses -------------------------------
    # Iterate over every variable→individual assignment so clauses with
    # two or more variables ground to all per-pair instances (essential
    # for role-axiom propagation).
    for cc in tbox_list:
        vars_ = sorted(_clause_vars(cc), key=lambda v: v.name)
        if not vars_:
            grounded = _ground_clause(cc, {}, theory)
            if grounded is not None:
                theory.clauses.append(grounded)
            continue
        for assignment in _all_assignments(vars_, domain):
            grounded = _ground_clause(cc, assignment, theory)
            if grounded is None:
                continue
            theory.clauses.append(grounded)

    # ----- 3. Ground ABox facts -----------------------------------------
    for c in abox_list:
        # ABox clauses are constants-only and we expect them to be facts
        # (empty body) or refutation constraints (empty head). We must
        # distinguish "empty set, treat as ⊤/⊥" from "failed to ground"
        # explicitly — the former is normal, the latter means the clause
        # refers to atoms outside the active signature.
        body_f, body_ok = _ground_constants_only(c.body, theory)
        head_f, head_ok = _ground_constants_only(c.head, theory)
        if not body_ok or not head_ok:
            # An atom in the clause referenced something we cannot ground
            # — skip silently. This covers ABox assertions on individuals
            # outside the active domain.
            continue
        if body_f is None and head_f is not None:
            # fact ⇒ assert the head conjunction
            theory.clauses.append(head_f)
        elif body_f is not None and head_f is None:
            # constraint ⇒ ¬ body
            theory.clauses.append(Not(body_f))
        elif body_f is None and head_f is None:
            # empty clause — inconsistent ontology. Encode as the contradiction.
            theory.clauses.append(And(()))  # empty And = True, so we instead emit ⊥:
            # Actually we want a contradiction. Use ¬⊤ via an empty Or.
            theory.clauses[-1] = Or(())
        else:
            # general clause ¬body ∨ head
            theory.clauses.append(Or((Not(body_f), head_f)))

    # ----- 4. Materialise GroundHooks -----------------------------------
    _ground_nominals(hooks, domain, theory)
    _ground_at_least(hooks, domain, theory)
    _ground_at_most(hooks, domain, theory)
    _ground_role_inverses(hooks, domain, theory)
    _ground_transitive_roles(hooks, domain, theory)
    _ground_role_chains(hooks, domain, theory)
    _ground_asymmetric_roles(hooks, domain, theory)
    _ground_disjoint_role_pairs(hooks, domain, theory)
    _ground_has_self(hooks, domain, theory)
    _ground_universal_roles(hooks, domain, theory)
    if closed_qexists:
        _ground_closed_qexists(closed_qexists, domain, theory)

    return theory


def _ground_closed_qexists(
    triples: "list[tuple[str, str, str]]", domain: Domain, theory: GroundTheory
) -> None:
    """Materialise the *exact* propositional biconditional
    ``X(a) ⟺ ∃ R.C`` over the named individual fillers, for each
    ``(X, R, C)``.  Sound and complete precisely when ``R``'s fillers are
    closed to the named domain (e.g. under ``role_typing``); the caller
    asserts that closure.  Unlike the Skolemised existential, this gives
    the *backward* and *closure* directions (``X → ∃`` and ``¬∃ → ¬X``),
    so a property is recovered from the absence of a filler, not only its
    presence.  ``_ra`` already returns the false constant for fillers
    pruned by ``role_typing``, so they drop out of the disjunction."""
    for q, role, filler in triples:
        for a in domain:
            rhs = disj([conj((_ra(theory, role, a, b), _ca(theory, filler, b)))
                        for b in domain])
            qa = _ca(theory, q, a)
            theory.clauses.append(Or((Not(qa), rhs)))   # X(a) → ∃ R.C
            theory.clauses.append(Or((Not(rhs), qa)))   # ∃ R.C → X(a)


def _allocate_equality(domain: Domain, theory: GroundTheory) -> None:
    """Allocate one propositional atom ``≈(a, b)`` per ordered pair in
    ``domain × domain``. Stored in :attr:`GroundTheory.eq_atoms`."""
    for a in domain:
        for b in domain:
            name = eq_atom(a, b)
            theory.add_atom(name)
            theory.eq_atoms[(a, b)] = name


def _eq(theory: GroundTheory, a: str, b: str) -> Formula:
    """Helper to look up the equality atom formula for ``(a, b)``."""
    return Atom(theory.eq_atoms[(a, b)])


def _ground_equality_axioms(
    domain: Domain,
    theory: GroundTheory,
    concept_names: set[str],
    role_names: set[str],
) -> None:
    """Emit the propositional theory of equality over the named domain.

    Reflexivity, symmetry, transitivity, plus substitution (congruence)
    over every concept atom and every role atom. Cubic in the domain
    size for transitivity and role congruence; quadratic for the rest.
    """
    individuals = list(domain)

    # Reflexivity: ≈(a, a) is a fact.
    for a in individuals:
        theory.clauses.append(_eq(theory, a, a))

    # Symmetry: ≈(a, b) → ≈(b, a).
    for a in individuals:
        for b in individuals:
            if a == b:
                continue
            theory.clauses.append(
                Or((Not(_eq(theory, a, b)), _eq(theory, b, a)))
            )

    # Transitivity: ≈(a, b) ∧ ≈(b, c) → ≈(a, c).
    for a in individuals:
        for b in individuals:
            for c in individuals:
                if a == b or b == c or a == c:
                    continue
                body = And((_eq(theory, a, b), _eq(theory, b, c)))
                theory.clauses.append(
                    Or((Not(body), _eq(theory, a, c)))
                )

    # Concept congruence: C(a) ∧ ≈(a, b) → C(b).
    for c in sorted(concept_names):
        for a in individuals:
            for b in individuals:
                if a == b:
                    continue
                body = And((_ca(theory, c, a), _eq(theory, a, b)))
                theory.clauses.append(
                    Or((Not(body), _ca(theory, c, b)))
                )

    # Role congruence: R(a, k) ∧ ≈(a, b) → R(b, k); and on the target.
    for r in sorted(role_names):
        for a in individuals:
            for b in individuals:
                if a == b:
                    continue
                for k in individuals:
                    body_src = And((_ra(theory, r, a, k), _eq(theory, a, b)))
                    theory.clauses.append(
                        Or((Not(body_src), _ra(theory, r, b, k)))
                    )
                    body_tgt = And((_ra(theory, r, k, a), _eq(theory, a, b)))
                    theory.clauses.append(
                        Or((Not(body_tgt), _ra(theory, r, k, b)))
                    )


def _ground_una_default(
    abox_list: list[dlc.DLClause], domain: Domain, theory: GroundTheory
) -> None:
    """Emit ``¬≈(a, b)`` for every unordered pair of named individuals
    not in the same SameIndividual equivalence class.

    This preserves the Unique-Name-Assumption-like behaviour of the
    grounder on ontologies that do not mention identity axioms. When
    ``SameIndividual(a, b)`` is asserted, the equivalence-class
    computation here carves an exception so the explicit identity
    fact is consistent. ``DifferentIndividuals`` does not influence
    the class structure; it asserts ``¬≈`` as an ABox fact (redundant
    with the UNA default but explicit).
    """
    # Build SameIndividual equivalence classes from ABox facts of the
    # shape ``→ ≈(a, b)`` (unit-true equality assertion).
    classes: dict[str, str] = {a: a for a in domain}

    def find(x: str) -> str:
        while classes[x] != x:
            classes[x] = classes[classes[x]]
            x = classes[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            classes[rx] = ry

    for c in abox_list:
        if c.body or len(c.head) != 1:
            continue
        atom = next(iter(c.head))
        if not isinstance(atom, dlc.EqAtom):
            continue
        if not (isinstance(atom.left, dlc.Individual)
                and isinstance(atom.right, dlc.Individual)):
            continue
        if atom.left.name in domain.individuals and \
                atom.right.name in domain.individuals:
            union(atom.left.name, atom.right.name)

    individuals = list(domain)
    for i, a in enumerate(individuals):
        for b in individuals[i + 1:]:
            if find(a) == find(b):
                continue
            theory.clauses.append(Not(_eq(theory, a, b)))


def _ground_has_self(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """For each ``(Q, R)`` proxy and each domain individual ``a``, emit
    ``Q(a) ↔ R(a, a)``."""
    for q, r in hooks.has_self_proxies:
        for a in domain:
            q_at = _ca(theory, q, a)
            r_at = _ra(theory, r, a, a)
            theory.clauses.append(Or((Not(q_at), r_at)))
            theory.clauses.append(Or((Not(r_at), q_at)))


def _ground_universal_roles(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """The universal role connects every ordered pair: emit ``U(a, b)``
    as a unit-true fact for every pair."""
    for r in hooks.universal_roles:
        for a in domain:
            for b in domain:
                theory.clauses.append(_ra(theory, r, a, b))


def _ground_asymmetric_roles(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    for r in hooks.asymmetric_roles:
        for a in domain:
            for b in domain:
                if a == b:
                    continue
                body = And((_ra(theory, r, a, b), _ra(theory, r, b, a)))
                theory.clauses.append(Not(body))


def _ground_disjoint_role_pairs(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    for r1, r2 in hooks.disjoint_role_pairs:
        for a in domain:
            for b in domain:
                body = And((_ra(theory, r1, a, b), _ra(theory, r2, a, b)))
                theory.clauses.append(Not(body))


# ---------------------------------------------------------------------------
# Ground-hook expansion
# ---------------------------------------------------------------------------


def _ca(theory: GroundTheory, concept: str, ind: str) -> Formula:
    return Atom(concept_atom(concept, ind))


def _ra(theory: GroundTheory, role: str, src: str, dst: str) -> Formula:
    rt = theory.role_typing.get(role)
    if rt is not None and (src not in rt[0] or dst not in rt[1]):
        return Or(())   # provably false: violates the role's declared domain/range
    return Atom(role_atom(role, src, dst))


def _ground_nominals(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """For each ``Nom_a → a`` and each domain individual ``b`` emit
    ``Nom_a(b)`` iff ``b == a``, ``¬Nom_a(b)`` otherwise."""
    for nom_name, indiv in hooks.nominal_to_individual.items():
        for b in domain:
            atom_f = _ca(theory, nom_name, b)
            if b == indiv:
                theory.clauses.append(atom_f)
            else:
                theory.clauses.append(Not(atom_f))


def _at_least_clause(
    q: str, n: int, role: str, filler: str, src: str, domain: Domain,
    theory: GroundTheory,
) -> Formula:
    """Encode ``Q(src) ↔ |{y ∈ domain : R(src,y) ∧ F(y)}| ≥ n``.

    Direction ``Q(src) → ∃≥n y …``: ``¬Q(src) ∨ disjunction over n-subsets``.
    Direction ``∃≥n y … → Q(src)``: ``¬(R∧F over each n-tuple) ∨ Q(src)``.

    For small ``n`` and small domains we encode both directions
    exhaustively: ``Q(src) ↔ ⋁_{S⊆domain, |S|=n} ⋀_{y∈S} R(src,y)∧F(y)``.
    """
    others = list(domain)
    big_or_parts: list[Formula] = []
    for subset in combinations(others, n):
        and_parts: list[Formula] = []
        for y in subset:
            and_parts.append(_ra(theory, role, src, y))
            and_parts.append(_ca(theory, filler, y))
        big_or_parts.append(conj(and_parts) if and_parts else And(()))
    rhs = disj(big_or_parts) if big_or_parts else Or(())
    q_atom = _ca(theory, q, src)
    # Q(src) ↔ rhs encoded as two implications.
    return And(
        (
            Or((Not(q_atom), rhs)),  # Q(src) → rhs
            Or((Not(rhs), q_atom)),  # rhs → Q(src)
        )
    )


def _at_most_clause(
    q: str, n: int, role: str, filler: str, src: str, domain: Domain,
    theory: GroundTheory,
) -> Formula:
    """Encode ``Q(src) ↔ |{y ∈ domain : R(src,y) ∧ F(y)}| ≤ n``ish.

    Without equality reasoning the constraint would degenerate to a UNA
    reading ("at most ``n`` *named* successors"). With the equality
    grounding now in place, the encoding is: ``Q(src)`` holds iff any
    pair of ``R``-successors filled by ``F`` is forced equal. Concretely
    we emit, for every ``(n+1)``-subset of the domain, an implication

        ``R(src, y₀)∧F(y₀) ∧ … ∧ R(src, yₙ)∧F(yₙ) → ⋁_{i<j} ≈(yᵢ, yⱼ)``

    and link ``Q(src)`` as the conjunction of those implications via
    the same ``Q ↔ rhs`` shape used elsewhere.
    """
    others = list(domain)
    q_atom = _ca(theory, q, src)
    # Each (n+1)-subset becomes one "if all distinct, contradiction" clause.
    per_subset_implications: list[Formula] = []
    for subset in combinations(others, n + 1):
        body_parts: list[Formula] = []
        for y in subset:
            body_parts.append(_ra(theory, role, src, y))
            body_parts.append(_ca(theory, filler, y))
        body = conj(body_parts) if body_parts else And(())
        # Head: some pair of subset elements must be equal.
        eq_pairs: list[Formula] = []
        for i, yi in enumerate(subset):
            for yj in subset[i + 1:]:
                eq_pairs.append(_eq(theory, yi, yj))
        head = disj(eq_pairs) if eq_pairs else Or(())
        per_subset_implications.append(Or((Not(body), head)))
    rhs = conj(per_subset_implications) if per_subset_implications else And(())
    # Q(src) ↔ rhs encoded as two implications.
    return And(
        (
            Or((Not(q_atom), rhs)),  # Q(src) → rhs
            Or((Not(rhs), q_atom)),  # rhs → Q(src)
        )
    )


def _ground_at_least(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    for q, n, role, filler in hooks.at_least:
        for src in domain:
            theory.clauses.append(
                _at_least_clause(q, n, role, filler, src, domain, theory)
            )


def _ground_at_most(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    for q, n, role, filler in hooks.at_most:
        for src in domain:
            theory.clauses.append(
                _at_most_clause(q, n, role, filler, src, domain, theory)
            )


def _ground_role_inverses(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """For each ``R ≡ S⁻`` and each ordered pair ``(a,b)``, emit
    ``R(a,b) ↔ S(b,a)``."""
    for r, s in hooks.role_inverses:
        for a in domain:
            for b in domain:
                ra = _ra(theory, r, a, b)
                sb = _ra(theory, s, b, a)
                theory.clauses.append(Or((Not(ra), sb)))
                theory.clauses.append(Or((Not(sb), ra)))


def _ground_transitive_roles(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """For each ``Trans(R)`` and ordered triple ``(a,b,c)`` emit
    ``R(a,b) ∧ R(b,c) → R(a,c)``."""
    for r in hooks.transitive_roles:
        for a in domain:
            for b in domain:
                for c in domain:
                    if a == b and b == c:
                        continue  # trivially R(a,a) → R(a,a)
                    body = And((_ra(theory, r, a, b), _ra(theory, r, b, c)))
                    head = _ra(theory, r, a, c)
                    theory.clauses.append(Or((Not(body), head)))


def _ground_role_chains(
    hooks: GroundHooks, domain: Domain, theory: GroundTheory
) -> None:
    """For each role chain ``R₁ ∘ … ∘ Rₖ ⊑ S`` and each chain of
    intermediate individuals, emit the corresponding ground implication.
    The special chain ``("__refl__",)`` means ``∀x. S(x,x)``."""
    for chain, sup in hooks.role_chains:
        if chain == ("__refl__",):
            for a in domain:
                theory.clauses.append(_ra(theory, sup, a, a))
            continue
        k = len(chain)
        if k < 1:
            continue
        # Enumerate (a₀, a₁, …, aₖ) over the domain.

        def gen(prefix):
            if len(prefix) == k + 1:
                yield prefix
                return
            for ind in domain:
                yield from gen(prefix + (ind,))
        for chain_path in gen(()):
            body_lits = [
                _ra(theory, chain[i], chain_path[i], chain_path[i + 1])
                for i in range(k)
            ]
            head_lit = _ra(theory, sup, chain_path[0], chain_path[k])
            body = conj(body_lits)
            theory.clauses.append(Or((Not(body), head_lit)))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _ground_atom(
    a: dlc.Atom, sub: dict[dlc.Variable, str], theory: GroundTheory
) -> Formula | None:
    """Ground a DL atom under a variable→individual substitution.

    Returns ``None`` if the atom involves a term that cannot be ground
    in this skeleton — function terms or auxiliary constants outside the
    domain.
    """
    if isinstance(a, dlc.ConceptAtom):
        t = a.term
        if isinstance(t, dlc.Variable):
            ind = sub.get(t)
            if ind is None:
                return None
            return Atom(concept_atom(a.concept, ind))
        if isinstance(t, dlc.Individual):
            return Atom(concept_atom(a.concept, t.name))
        return None  # function terms / aux constants not yet supported

    if isinstance(a, dlc.RoleAtom):
        s = a.source
        u = a.target

        def to_ind(t: dlc.Term) -> str | None:
            if isinstance(t, dlc.Variable):
                return sub.get(t)
            if isinstance(t, dlc.Individual):
                return t.name
            return None

        si = to_ind(s)
        ui = to_ind(u)
        if si is None or ui is None:
            return None
        rt = theory.role_typing.get(a.role)
        if rt is not None and (si not in rt[0] or ui not in rt[1]):
            return Or(())   # provably false: violates the role's declared domain/range
        return Atom(role_atom(a.role, si, ui))

    if isinstance(a, dlc.EqAtom):
        # Map an EqAtom over individuals to the propositional ≈(a, b)
        # atom emitted by :func:`_allocate_equality`. Variables are
        # resolved through ``sub`` as for concept atoms.
        def to_ind(t: dlc.Term) -> str | None:
            if isinstance(t, dlc.Variable):
                return sub.get(t)
            if isinstance(t, dlc.Individual):
                return t.name
            return None

        li = to_ind(a.left)
        ri = to_ind(a.right)
        if li is None or ri is None:
            return None
        key = (li, ri)
        if key not in theory.eq_atoms:
            return None
        return Atom(theory.eq_atoms[key])

    raise TypeError(f"unknown atom type: {type(a).__name__}")


def _ground_clause(
    c: dlc.ContextClause,
    assignment: dict[dlc.Variable, str],
    theory: GroundTheory,
) -> Formula | None:
    """Ground a clause under a variable→individual assignment."""
    body_lits: list[Formula] = []
    for atom in c.body:
        f = _ground_atom(atom, assignment, theory)
        if f is None:
            return None
        body_lits.append(f)
    head_lits: list[Formula] = []
    for atom in c.head:
        f = _ground_atom(atom, assignment, theory)
        if f is None:
            return None
        head_lits.append(f)

    body_f = conj(body_lits) if body_lits else None
    head_f = disj(head_lits) if head_lits else None

    if body_f is None and head_f is None:
        return Or(())  # empty Or is False — refutation
    if body_f is None:
        return head_f
    if head_f is None:
        return Not(body_f)
    return Or((Not(body_f), head_f))


def _clause_vars(c: dlc.ContextClause) -> set[dlc.Variable]:
    return dlc.clause_vars(c)


def _all_assignments(vars_: list[dlc.Variable], domain: Domain):
    """Enumerate every (vars_ → individuals) total assignment."""
    if not vars_:
        yield {}
        return
    head, *tail = vars_
    for rest in _all_assignments(tail, domain):
        for ind in domain:
            yield {head: ind, **rest}


def _ground_constants_only(
    atoms: frozenset[dlc.Atom], theory: GroundTheory
) -> tuple[Formula | None, bool]:
    """Ground a set of constant-only atoms into their conjunction.

    Returns ``(formula, ok)`` where ``ok`` is ``False`` if any atom could
    not be ground (typically because it references a function term or an
    individual outside the domain). ``formula`` is ``None`` iff the input
    set was empty — the caller is expected to interpret this as ⊤ on the
    body side or ⊥ on the head side.
    """
    if not atoms:
        return None, True
    parts: list[Formula] = []
    for a in atoms:
        f = _ground_atom(a, {}, theory)
        if f is None:
            return None, False
        parts.append(f)
    return conj(parts), True
