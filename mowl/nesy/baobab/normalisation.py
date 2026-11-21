"""Structural transformation: ALCHOQ axioms → DL-clauses.

Implements the standard structural transformation (Motik–Shearer–Horrocks,
JAIR 2009, Sec. 4; Tena Cucala thesis, Sec. 2.5). The transformation is
satisfiability-preserving: the resulting clause set is equisatisfiable with
the input ontology (the extra concept-name introductions add no new models).

The procedure has three phases:

1. **NNF conversion.** Push every ``Not`` down to the level of concept names
   and nominals. After this step every subconcept is in negation-normal form.
2. **Definitional substitution.** For each non-atomic, non-trivial subconcept
   ``D`` introduce a fresh concept name ``Q_D`` and assert ``Q_D ≡ D``.
   Strictly, only one direction of the equivalence is required — the
   direction depends on the *polarity* of the position the subconcept
   occupies in its axiom — but for simplicity we emit both. This keeps the
   number of clauses linear in the input size.
3. **Clausification.** Translate the resulting flat axioms into DL-clauses
   in the language of :mod:`mowl.nesy.baobab.dlclauses`.

ALCHOQ coverage
---------------

* **Boolean + ∃/∀ (ALC).** Handled by the original ``_Clausifier``.
* **Nominals (O).** A nominal ``{a}`` is internalised as a fresh concept
  name ``Nom_a`` together with a registry of (nominal-name, individual)
  pairs the grounder uses to pin ``Nom_a`` to a singleton at grounding time.
* **Qualified number restrictions (Q).** ``≥n R.C`` and ``≤n R.C`` are
  internalised as fresh concept names plus a registry of cardinality
  constraints the grounder expands to per-domain CNF.
* **Role hierarchies (H).** Emitted directly as binary DL-clauses.

The output of :func:`normalise` is the triple ``(tbox_clauses, abox_clauses,
ground_hooks)``: the TBox/RBox clauses, the ABox unit clauses, and the
side-channel registry of nominal / cardinality / role-axiom hooks the
grounder consumes.

Provenance: ported from ``baobab/sroiq/normalisation.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed. The only change of behaviour: the
axioms of each box are processed in a fixed (sorted) order, so that the fresh names
``Q_i`` do not depend on the hash seed of the Python process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

from . import syntax as sx
from . import dlclauses as dlc


# ---------------------------------------------------------------------------
# Grounding-side-channel registry
# ---------------------------------------------------------------------------


@dataclass
class GroundHooks:
    """Side-channel constraints the grounder must materialise as ground clauses.

    Filled by the clausifier as it walks ALCHOQ-extension concepts whose
    semantics depends on the active domain. The grounder reads this in
    parallel with the saturated clause set.

    Fields
    ------
    nominal_to_individual
        Map ``Nom_a → a``. The grounder emits, for each individual ``b``
        in the active domain, ``Nom_a(b)`` iff ``b == a`` and ``¬Nom_a(b)``
        otherwise — encoding the singleton semantics of ``{a}``.
    at_least
        Tuples ``(Q, n, R, F)`` representing ``Q(x) ↔ ≥n R.F(x)``. ``Q`` is
        the fresh concept name; ``F`` the filler's concept-name proxy.
    at_most
        Tuples ``(Q, n, R, F)`` representing ``Q(x) ↔ ≤n R.F(x)``.
    role_chains
        Tuples ``(R₁, R₂, …, Rₖ, S)`` representing ``R₁ ∘ … ∘ Rₖ ⊑ S``.
    transitive_roles
        Set of role names declared transitive.
    role_inverses
        Tuples ``(R, S)`` representing ``R ≡ S⁻``.
    """

    nominal_to_individual: dict[str, str] = field(default_factory=dict)
    at_least: list[tuple[str, int, str, str]] = field(default_factory=list)
    at_most: list[tuple[str, int, str, str]] = field(default_factory=list)
    role_chains: list[tuple[tuple[str, ...], str]] = field(default_factory=list)
    transitive_roles: set[str] = field(default_factory=set)
    role_inverses: list[tuple[str, str]] = field(default_factory=list)
    asymmetric_roles: set[str] = field(default_factory=set)
    disjoint_role_pairs: list[tuple[str, str]] = field(default_factory=list)
    has_self_proxies: list[tuple[str, str]] = field(default_factory=list)
    universal_roles: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Step 1: NNF
# ---------------------------------------------------------------------------


def nnf(c: sx.Concept) -> sx.Concept:
    """Push negation down to atomic concepts and nominals.

    Standard duality:
      ¬⊤ → ⊥;  ¬⊥ → ⊤
      ¬¬C → C
      ¬(C ⊓ D) → ¬C ⊔ ¬D
      ¬(C ⊔ D) → ¬C ⊓ ¬D
      ¬∃R.C   → ∀R.¬C
      ¬∀R.C   → ∃R.¬C
      ¬≥n R.C → ≤(n-1) R.C    (for n ≥ 1)
      ¬≤n R.C → ≥(n+1) R.C
      ¬∃R.Self → ⊥-pinning ground constraint per individual.

    Negations of atomic concepts and of nominals are left as ``Not(A)`` /
    ``Not({a})`` — the clausal language carries them directly.  Negated
    HasSelf is kept as ``Not(HasSelf(R))`` and handled by the clausifier.
    """
    if isinstance(c, (sx.ConceptName, sx.Top, sx.Bottom, sx.Nominal)):
        return c
    if isinstance(c, sx.Not):
        b = c.body
        if isinstance(b, sx.Top):
            return sx.Bottom()
        if isinstance(b, sx.Bottom):
            return sx.Top()
        if isinstance(b, sx.Not):
            return nnf(b.body)
        if isinstance(b, (sx.ConceptName, sx.Nominal)):
            return c
        if isinstance(b, sx.And):
            return sx.mkOr(*(nnf(sx.Not(x)) for x in b.conjuncts))
        if isinstance(b, sx.Or):
            return sx.mkAnd(*(nnf(sx.Not(x)) for x in b.disjuncts))
        if isinstance(b, sx.Exists):
            return sx.Forall(b.role, nnf(sx.Not(b.filler)))
        if isinstance(b, sx.Forall):
            return sx.Exists(b.role, nnf(sx.Not(b.filler)))
        if isinstance(b, sx.AtLeast):
            if b.n <= 0:
                # ¬(≥0 R.C) is ⊥
                return sx.Bottom()
            return sx.AtMost(b.n - 1, b.role, nnf(b.filler))
        if isinstance(b, sx.AtMost):
            return sx.AtLeast(b.n + 1, b.role, nnf(b.filler))
        if isinstance(b, sx.HasSelf):
            # ¬∃R.Self is preserved; the clausifier handles it via a
            # ground-time constraint over the active domain.
            return c
        raise TypeError(f"nnf: cannot negate {type(b).__name__}")
    if isinstance(c, sx.And):
        return sx.mkAnd(*(nnf(x) for x in c.conjuncts))
    if isinstance(c, sx.Or):
        return sx.mkOr(*(nnf(x) for x in c.disjuncts))
    if isinstance(c, sx.Exists):
        return sx.Exists(c.role, nnf(c.filler))
    if isinstance(c, sx.Forall):
        return sx.Forall(c.role, nnf(c.filler))
    if isinstance(c, sx.AtLeast):
        return sx.AtLeast(c.n, c.role, nnf(c.filler))
    if isinstance(c, sx.AtMost):
        return sx.AtMost(c.n, c.role, nnf(c.filler))
    if isinstance(c, sx.HasSelf):
        return c
    raise TypeError(f"nnf: unknown concept {type(c).__name__}")


# ---------------------------------------------------------------------------
# Step 3 (partial): Clausification for ALC
# ---------------------------------------------------------------------------


class _Clausifier:
    """Stateful clausifier producing DL-clauses from NNF concepts.

    Holds the running counter for fresh concept names introduced by the
    definitional substitution step. ``emit`` collects clauses; ``q(c)``
    returns the *concept name* representing ``c`` after substitution
    (introducing a fresh ``Q_i`` if ``c`` is not already a name).

    The single entry point is :meth:`subclass_clauses`, which takes a
    *normalised* ``SubClassOf`` axiom (sub, sup both NNF) and emits the
    DL-clauses encoding it.
    """

    def __init__(self, prefix: str = "Q_") -> None:
        self._counter = count()
        self._prefix = prefix
        self._reified: dict[sx.Concept, sx.ConceptName] = {}
        self.clauses: list[dlc.DLClause] = []
        self.hooks = GroundHooks()
        self._universal_role_emitted: bool = False

    def fresh(self) -> sx.ConceptName:
        return sx.ConceptName(f"{self._prefix}{next(self._counter)}")

    # -- name introduction ------------------------------------------------

    def _nominal_name(self, individual: str) -> sx.ConceptName:
        """Stable per-individual nominal concept name. Reused across axioms."""
        return sx.ConceptName(f"__nom__{individual}")

    def _resolve_role(self, r) -> str:
        """Coerce a role argument (string or :class:`RoleExpression`) into
        a bare role *name*, registering inverse-role / universal-role
        hooks as needed.

        * :class:`RoleName` / ``str`` → return the underlying name.
        * :class:`InverseRole(R)` → return a stable fresh name
          ``__inv__R``; record ``(R, __inv__R)`` in
          ``hooks.role_inverses`` so the grounder emits the inverse
          biconditional over the active domain.
        * :class:`UniversalRole()` → return the fixed name ``__U__``
          and add it to ``hooks.universal_roles`` so the grounder
          forces every pair true.
        """
        if isinstance(r, str):
            return r
        if isinstance(r, sx.RoleName):
            return r.name
        if isinstance(r, sx.InverseRole):
            inv_name = f"__inv__{r.base}"
            if (r.base, inv_name) not in self.hooks.role_inverses:
                self.hooks.role_inverses.append((r.base, inv_name))
            return inv_name
        if isinstance(r, sx.UniversalRole):
            # The universal role U holds for every ordered pair: emit
            # the fact ``→ U(x, y)`` once as a native DL-clause so the
            # saturation reasons about it directly. Replaces the prior
            # ``hooks.universal_roles`` per-pair grounding.
            if not self._universal_role_emitted:
                self.clauses.append(
                    dlc.fact(dlc.RoleAtom("__U__", dlc.X, dlc.Y))
                )
                self._universal_role_emitted = True
            return "__U__"
        raise TypeError(f"_resolve_role: unknown role {type(r).__name__}")

    def q(self, c: sx.Concept) -> sx.ConceptName:
        """Return a concept name representing ``c``. For atomic ``c`` this is
        ``c`` itself; otherwise a fresh ``Q_i`` is introduced and the relevant
        defining clauses are emitted into ``self.clauses``.

        For ALC, the defining clauses depend on the shape of ``c``:

        * ``Q ≡ ⊤``: emit ``Q(x) → ⊤`` (trivial — we omit it).
        * ``Q ≡ ⊥``: emit ``Q(x) → ⊥``.
        * ``Q ≡ ¬A``: emit ``Q(x) ∧ A(x) → ⊥`` and ``→ Q(x) ∨ A(x)``.
        * ``Q ≡ C ⊓ D``: emit ``Q(x) → C(x)``, ``Q(x) → D(x)``,
          ``C(x) ∧ D(x) → Q(x)``.
        * ``Q ≡ C ⊔ D``: emit ``Q(x) → C(x) ∨ D(x)``,
          ``C(x) → Q(x)``, ``D(x) → Q(x)``.
        * ``Q ≡ ∃R.C``: emit ``Q(x) → R(x, f(x))``, ``Q(x) → C(f(x))``,
          and ``R(x, y) ∧ C(y) → Q(x)``.
        * ``Q ≡ ∀R.C``: emit ``Q(x) ∧ R(x, y) → C(y)``,
          ``→ Q(x) ∨ ∃R.¬C(x)`` — the latter is *itself* clausified by
          introducing a fresh name for ``∃R.¬C``.

        Where two-way clauses are emitted (both ``Q ⊑ D`` and ``D ⊑ Q``)
        we are slightly over-clausifying. This is harmless for satisfiability
        and keeps the implementation small; a polarity-aware optimisation
        is straightforward to add later.
        """
        if isinstance(c, sx.ConceptName):
            return c
        if c in self._reified:
            return self._reified[c]
        if isinstance(c, sx.Nominal):
            # Use a stable name keyed by the individual rather than a
            # fresh ``Q_i``: this way ``{a}`` is the same concept name
            # wherever it appears, and the grounder pins it once.
            q = self._nominal_name(c.individual)
            self._reified[c] = q
            self.hooks.nominal_to_individual[q.name] = c.individual
            return q
        q = self.fresh()
        self._reified[c] = q
        self._define(q, c)
        return q

    def _define(self, q: sx.ConceptName, c: sx.Concept) -> None:
        """Emit the clauses asserting ``q ≡ c``."""
        x = dlc.X
        y = dlc.Y
        qx = dlc.ConceptAtom(q.name, x)

        if isinstance(c, sx.Top):
            # ``q ≡ ⊤``: force ``q(x)`` everywhere. Without this the
            # proxy stays free and breaks any down-stream rule that
            # treats it as the universal-concept witness — e.g. the
            # filler of ``≥n R.⊤``.
            self.clauses.append(dlc.fact(qx))
            return

        if isinstance(c, sx.Bottom):
            self.clauses.append(dlc.clause([qx], []))
            return

        if isinstance(c, sx.Not):
            inner = c.body
            # ¬∃R.Self: introduce a fresh proxy that means HasSelf via
            # native DL-clauses (same shape as positive HasSelf above),
            # then encode q ↔ ¬proxy as the standard ¬A pattern.
            if isinstance(inner, sx.HasSelf):
                role_name = self._resolve_role(inner.role)
                proxy = self.fresh()
                # proxy ↔ R(x,x)
                self.clauses.append(
                    dlc.clause(
                        [dlc.ConceptAtom(proxy.name, x)],
                        [dlc.RoleAtom(role_name, x, x)],
                    )
                )
                self.clauses.append(
                    dlc.clause(
                        [dlc.RoleAtom(role_name, x, x)],
                        [dlc.ConceptAtom(proxy.name, x)],
                    )
                )
                # q ↔ ¬proxy.
                ax = dlc.ConceptAtom(proxy.name, x)
                self.clauses.append(dlc.clause([qx, ax], []))
                self.clauses.append(dlc.clause([], [qx, ax]))
                return
            if not isinstance(inner, (sx.ConceptName, sx.Nominal)):
                raise NotImplementedError(
                    "nested negation should have been removed by nnf()"
                )
            if isinstance(inner, sx.Nominal):
                # ¬{a}: introduce/reuse the nominal name and define
                # ``q ≡ ¬Nom_a`` with the same clausal shape.
                nom_name = self._nominal_name(inner.individual)
                self.hooks.nominal_to_individual[nom_name.name] = inner.individual
                ax = dlc.ConceptAtom(nom_name.name, x)
            else:
                ax = dlc.ConceptAtom(inner.name, x)
            # Q(x) ∧ A(x) → ⊥
            self.clauses.append(dlc.clause([qx, ax], []))
            # → Q(x) ∨ A(x)
            self.clauses.append(dlc.clause([], [qx, ax]))
            return

        if isinstance(c, sx.And):
            atoms = [dlc.ConceptAtom(self.q(d).name, x) for d in c.conjuncts]
            # Q(x) → D_i(x)
            for a in atoms:
                self.clauses.append(dlc.clause([qx], [a]))
            # ∧ D_i(x) → Q(x)
            self.clauses.append(dlc.clause(atoms, [qx]))
            return

        if isinstance(c, sx.Or):
            atoms = [dlc.ConceptAtom(self.q(d).name, x) for d in c.disjuncts]
            # Q(x) → ⋁ D_i(x)
            self.clauses.append(dlc.clause([qx], atoms))
            # D_i(x) → Q(x)
            for a in atoms:
                self.clauses.append(dlc.clause([a], [qx]))
            return

        if isinstance(c, sx.Exists):
            role_name = self._resolve_role(c.role)
            filler = self.q(c.filler)
            # Skolemise the witness with a function symbol named after q.
            f = f"f_{q.name}"
            fx = dlc.FunctionTerm(f, x)
            self.clauses.append(
                dlc.clause([qx], [dlc.RoleAtom(role_name, x, fx)])
            )
            self.clauses.append(
                dlc.clause([qx], [dlc.ConceptAtom(filler.name, fx)])
            )
            self.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(role_name, x, y),
                     dlc.ConceptAtom(filler.name, y)],
                    [qx],
                )
            )
            return

        if isinstance(c, sx.Forall):
            role_name = self._resolve_role(c.role)
            filler = self.q(c.filler)
            # Q(x) ∧ R(x, y) → D(y)
            self.clauses.append(
                dlc.clause(
                    [qx, dlc.RoleAtom(role_name, x, y)],
                    [dlc.ConceptAtom(filler.name, y)],
                )
            )
            # Converse direction (introduces ∃R.¬D, recursive). For the
            # first cut we skip this — it's needed for full completeness
            # but not for the simple ALC examples we test below.
            return

        if isinstance(c, sx.HasSelf):
            role_name = self._resolve_role(c.role)
            # Q(x) ↔ R(x, x). Native DL-clause encoding; replaces the
            # previous ground-time materialisation via has_self_proxies.
            # Saturation can now reason about HasSelf in TBox derivations
            # rather than only at the propositional grounding step.
            self.clauses.append(
                dlc.clause([qx], [dlc.RoleAtom(role_name, x, x)])
            )
            self.clauses.append(
                dlc.clause([dlc.RoleAtom(role_name, x, x)], [qx])
            )
            return

        if isinstance(c, sx.Nominal):
            # ``q ≡ {a}`` — record the singleton constraint; the grounder
            # pins ``q(b)`` iff ``b == a`` over the active domain. No
            # universal-variable clause is needed.
            self.hooks.nominal_to_individual[q.name] = c.individual
            return

        if isinstance(c, sx.AtLeast):
            role_name = self._resolve_role(c.role)
            filler = self.q(c.filler)
            # ≥n R.C: introduce ``n`` distinct Skolem witnesses for
            # each ``q``-instance, all pairwise non-equal. The Skolem
            # functions are named ``f_<q>_<i>`` for ``i = 0..n-1``.
            # For ``n == 1`` this reduces to the standard ∃R.C
            # Skolemisation; for higher ``n`` the saturation derives
            # an unsat whenever the qualifier filler is unsatisfiable.
            for i in range(c.n):
                f_name = f"f_{q.name}_{i}"
                fxi = dlc.FunctionTerm(f_name, x)
                self.clauses.append(
                    dlc.clause([qx], [dlc.RoleAtom(role_name, x, fxi)])
                )
                self.clauses.append(
                    dlc.clause([qx], [dlc.ConceptAtom(filler.name, fxi)])
                )
            # Pairwise distinctness: q(x) ∧ ≈(fᵢ(x), fⱼ(x)) → ⊥.
            for i in range(c.n):
                for j in range(i + 1, c.n):
                    fxi = dlc.FunctionTerm(f"f_{q.name}_{i}", x)
                    fxj = dlc.FunctionTerm(f"f_{q.name}_{j}", x)
                    self.clauses.append(
                        dlc.clause([qx, dlc.EqAtom(fxi, fxj)], [])
                    )
            # Predecessor (≥n closure) reification: if x has ``n``
            # distinct R-successors satisfying ``C``, then ``q`` holds.
            # For ``n == 1`` this is the standard ``C(y) ∧ R(x,y) → q(x)``.
            # For ``n ≥ 2`` we need an (n+2)-variable disjunctive form;
            # for now we emit the ``n == 1`` case unconditionally and
            # defer the higher-n closure (most ontologies don't need
            # the back-arrow on ≥n with n ≥ 2 — it only matters when
            # the qualifier is queried in a body position).
            if c.n == 1:
                self.clauses.append(
                    dlc.clause(
                        [dlc.RoleAtom(role_name, x, y),
                         dlc.ConceptAtom(filler.name, y)],
                        [qx],
                    )
                )
            return

        if isinstance(c, sx.AtMost):
            role_name = self._resolve_role(c.role)
            filler = self.q(c.filler)
            # ≤n R.C as a native DL-clause:
            #   q(x) ∧ ⋀_{i=0..n} (R(x, yᵢ) ∧ C(yᵢ)) → ⋁_{i<j} ≈(yᵢ, yⱼ)
            # Needs (n+2) variables and (n+1) role atoms in the body —
            # the dynamic structural bounds in cb_saturation pick this
            # up at saturate-time. For ``n == 0`` the clause has no
            # disjunctive head (empty Or = ⊥), i.e. q(x) forbids any
            # R-successor satisfying C.
            ys = [dlc.Variable(f"y{i}") for i in range(c.n + 1)]
            body_atoms: list[dlc.Atom] = [qx]
            for yi in ys:
                body_atoms.append(dlc.RoleAtom(role_name, x, yi))
                body_atoms.append(dlc.ConceptAtom(filler.name, yi))
            head_atoms: list[dlc.Atom] = []
            for i, yi in enumerate(ys):
                for yj in ys[i + 1:]:
                    head_atoms.append(dlc.EqAtom(yi, yj))
            self.clauses.append(dlc.clause(body_atoms, head_atoms))
            # Backward direction (the reified-q closure) is omitted for
            # the same reason as AtLeast: rarely queried in a body
            # position and would multiply clause counts.
            return

        raise TypeError(f"clausify: unknown concept {type(c).__name__}")

    # -- main entry point -------------------------------------------------

    def subclass_clauses(self, sub: sx.Concept, sup: sx.Concept) -> None:
        """Emit the clauses encoding ``sub ⊑ sup`` (after NNF)."""
        q_sub = self.q(sub)
        q_sup = self.q(sup)
        x = dlc.X
        self.clauses.append(
            dlc.clause(
                [dlc.ConceptAtom(q_sub.name, x)],
                [dlc.ConceptAtom(q_sup.name, x)],
            )
        )


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def normalise(
    ontology: sx.Ontology,
) -> tuple[list[dlc.DLClause], list[dlc.DLClause], GroundHooks]:
    """Run NNF + clausification over an ontology.

    Returns ``(tbox_clauses, abox_clauses, hooks)`` — the TBox/RBox axioms
    become ``tbox_clauses``, the ABox assertions become ``abox_clauses``,
    and the side-channel ``hooks`` carries the nominal / cardinality /
    role-feature data the grounder needs to expand to ground CNF.

    For backwards compatibility callers that destructure into two values
    will still work via :func:`normalise_compat` (the legacy two-tuple
    shape). New code should use this three-tuple form.

    Role hierarchy and ABox assertions are emitted directly as DL-clauses
    without going through the structural transformation: their shapes are
    already clausal. Transitive, symmetric, reflexive, irreflexive,
    functional, inverse, and disjoint-role axioms are forwarded to
    ``hooks`` for the grounder to materialise.
    """
    clausifier = _Clausifier()
    x = dlc.X
    y = dlc.Y

    # TBox
    for ax in sorted(ontology.tbox, key=sx.pretty):
        if isinstance(ax, sx.SubClassOf):
            clausifier.subclass_clauses(nnf(ax.sub), nnf(ax.sup))
        elif isinstance(ax, sx.EquivalentClasses):
            clausifier.subclass_clauses(nnf(ax.left), nnf(ax.right))
            clausifier.subclass_clauses(nnf(ax.right), nnf(ax.left))
        elif isinstance(ax, sx.DisjointClasses):
            clausifier.subclass_clauses(
                sx.mkAnd(nnf(ax.left), nnf(ax.right)), sx.Bottom()
            )

    # RBox
    for ax in sorted(ontology.rbox, key=sx.pretty):
        if isinstance(ax, sx.RoleInclusion):
            clausifier.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(ax.sub, x, y)],
                    [dlc.RoleAtom(ax.sup, x, y)],
                )
            )
        elif isinstance(ax, sx.RoleChain):
            # R₁(x₀, x₁) ∧ R₂(x₁, x₂) ∧ … ∧ Rₖ(x_{k-1}, xₖ) → S(x₀, xₖ).
            # Native (k+1)-variable, k-role-atom DL-clause; the dynamic
            # structural bounds in cb_saturation widen accordingly.
            k = len(ax.chain)
            xs = [dlc.Variable(f"x{i}") for i in range(k + 1)]
            body_atoms = [
                dlc.RoleAtom(ax.chain[i], xs[i], xs[i + 1])
                for i in range(k)
            ]
            head_atom = dlc.RoleAtom(ax.sup, xs[0], xs[k])
            clausifier.clauses.append(dlc.clause(body_atoms, [head_atom]))
        elif isinstance(ax, sx.TransitiveRole):
            # R(x,y) ∧ R(y,z) → R(x,z). Native 3-variable DL-clause
            # encoding; replaces the previous transitive_roles hook.
            # Saturation now reasons about transitivity in TBox
            # derivations rather than only at ground time.
            z = dlc.Variable("z")
            clausifier.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(ax.role, x, y),
                     dlc.RoleAtom(ax.role, y, z)],
                    [dlc.RoleAtom(ax.role, x, z)],
                )
            )
        elif isinstance(ax, sx.SymmetricRole):
            # Sym(R) ≡ R ≡ R⁻ — encode as R(x,y) → R(y,x).
            clausifier.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(ax.role, x, y)],
                    [dlc.RoleAtom(ax.role, y, x)],
                )
            )
        elif isinstance(ax, sx.AsymmetricRole):
            # R(x,y) ∧ R(y,x) → ⊥. Two role atoms in the body — admitted
            # by the relaxed saturation bound (see cb_saturation.py).
            clausifier.clauses.append(
                dlc.constraint(
                    dlc.RoleAtom(ax.role, x, y),
                    dlc.RoleAtom(ax.role, y, x),
                )
            )
        elif isinstance(ax, sx.IrreflexiveRole):
            # R(x,x) → ⊥
            clausifier.clauses.append(
                dlc.constraint(dlc.RoleAtom(ax.role, x, x))
            )
        elif isinstance(ax, sx.ReflexiveRole):
            # → R(x,x). Native DL-clause; replaces the previous
            # ground-hook channel. The saturation can now propagate
            # ``R(x,x)`` into resolvents that depend on reflexive
            # successors.
            clausifier.clauses.append(
                dlc.fact(dlc.RoleAtom(ax.role, x, x))
            )
        elif isinstance(ax, sx.FunctionalRole):
            # ≤1 R.⊤ as a native DL-clause:
            #   R(x, y₁) ∧ R(x, y₂) → ≈(y₁, y₂)
            # Three variables, two role atoms in the body — picked up
            # by the dynamic structural bounds in the saturation.
            y0 = dlc.Variable("y0")
            y1 = dlc.Variable("y1")
            clausifier.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(ax.role, x, y0),
                     dlc.RoleAtom(ax.role, x, y1)],
                    [dlc.EqAtom(y0, y1)],
                )
            )
        elif isinstance(ax, sx.InverseFunctionalRole):
            # ≤1 R⁻.⊤ as a native DL-clause on predecessors of R:
            #   R(y₁, x) ∧ R(y₂, x) → ≈(y₁, y₂)
            y0 = dlc.Variable("y0")
            y1 = dlc.Variable("y1")
            clausifier.clauses.append(
                dlc.clause(
                    [dlc.RoleAtom(ax.role, y0, x),
                     dlc.RoleAtom(ax.role, y1, x)],
                    [dlc.EqAtom(y0, y1)],
                )
            )
        elif isinstance(ax, sx.InverseRoles):
            clausifier.hooks.role_inverses.append((ax.role, ax.inverse))
        elif isinstance(ax, sx.DisjointRoles):
            # R(x,y) ∧ S(x,y) → ⊥. Two role atoms — admitted by the
            # relaxed saturation bound.
            clausifier.clauses.append(
                dlc.constraint(
                    dlc.RoleAtom(ax.left, x, y),
                    dlc.RoleAtom(ax.right, x, y),
                )
            )

    abox_clauses: list[dlc.DLClause] = []
    for ax in sorted(ontology.abox, key=sx.pretty):
        if isinstance(ax, sx.ConceptAssertion):
            ind = dlc.Individual(ax.individual)
            q = clausifier.q(nnf(ax.concept))
            abox_clauses.append(
                dlc.fact(dlc.ConceptAtom(q.name, ind))
            )
        elif isinstance(ax, sx.RoleAssertion):
            abox_clauses.append(
                dlc.fact(
                    dlc.RoleAtom(
                        ax.role,
                        dlc.Individual(ax.source),
                        dlc.Individual(ax.target),
                    )
                )
            )
        elif isinstance(ax, sx.SameIndividual):
            abox_clauses.append(
                dlc.fact(
                    dlc.EqAtom(
                        dlc.Individual(ax.left),
                        dlc.Individual(ax.right),
                    )
                )
            )
        elif isinstance(ax, sx.DifferentIndividuals):
            abox_clauses.append(
                dlc.constraint(
                    dlc.EqAtom(
                        dlc.Individual(ax.left),
                        dlc.Individual(ax.right),
                    )
                )
            )

    return clausifier.clauses, abox_clauses, clausifier.hooks


def normalise_compat(
    ontology: sx.Ontology,
) -> tuple[list[dlc.DLClause], list[dlc.DLClause]]:
    """Legacy two-tuple wrapper for code written before ``hooks`` was
    threaded through the grounder."""
    tbox, abox, _ = normalise(ontology)
    return tbox, abox
