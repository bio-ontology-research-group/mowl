"""SROIQ concept, role, and axiom syntax.

This is the *user-facing* representation of an ontology: ordinary OWL-shaped
concept/role expressions and TBox/ABox/RBox axioms. Internal reasoning operates
on the DL-clause normal form (:mod:`mowl.nesy.baobab.dlclauses`), which is produced
by :mod:`mowl.nesy.baobab.normalisation`.

The target fragment is **full SROIQ**:

* **AL** + **C**: full Boolean connectives plus existentials and universals
  (:class:`Top`, :class:`Bottom`, :class:`Not`, :class:`And`, :class:`Or`,
  :class:`Exists`, :class:`Forall`).
* **H**: role hierarchies (:class:`RoleInclusion`).
* **O**: nominals — concept of the form ``{a}`` (:class:`Nominal`).
* **Q**: qualified number restrictions ``≥n R.C`` and ``≤n R.C``
  (:class:`AtLeast`, :class:`AtMost`).
* **I**: inverse roles — :class:`InverseRole` may stand in any role position;
  :class:`InverseRoles` RBox axiom links named inverses.
* **R**: complex role inclusions including role chains
  (:class:`RoleChain`), transitive/symmetric/asymmetric/reflexive/
  irreflexive/functional declarations, disjoint role pairs, and the
  universal role :class:`UniversalRole`.
* **Self**: :class:`HasSelf` — local reflexivity restriction ``∃R.Self``.

Roles in concept positions can be either a bare role name (``str``) or any
:class:`RoleExpression`.  At normalisation time inverse roles are
internalised as fresh role names plus an :class:`InverseRoles` hook; the
universal role is materialised as a per-pair ground fact.

All concept and individual identifiers are strings — Pythonic and easy to
debug. ``⊤`` and ``⊥`` are singletons; nominals carry an individual name.

The dataclasses are ``frozen`` so they hash structurally; this gives us a
clean set-of-axioms semantics throughout the rest of the package.

Provenance: ported from ``baobab/sroiq/syntax.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union


# ---------------------------------------------------------------------------
# Role expressions
# ---------------------------------------------------------------------------


class RoleExpression:
    """Abstract base for role expressions used in concept positions."""

    __slots__ = ()


@dataclass(frozen=True)
class RoleName(RoleExpression):
    """A bare role name ``R``."""

    name: str


@dataclass(frozen=True)
class InverseRole(RoleExpression):
    """The inverse ``R⁻`` of a role.

    Note: nested inverses are flattened by :func:`mkRole`; the base role
    is always a name.
    """

    base: str


@dataclass(frozen=True)
class UniversalRole(RoleExpression):
    """The universal role ``U`` — connects every pair of individuals."""


def mkRole(r: Union[str, RoleExpression]) -> RoleExpression:
    """Coerce a role into a :class:`RoleExpression`. Strings are wrapped
    in :class:`RoleName`; nested inverses are flattened
    (``Inv(Inv(R)) → R``)."""
    if isinstance(r, str):
        return RoleName(r)
    if isinstance(r, RoleName):
        return r
    if isinstance(r, UniversalRole):
        return r
    if isinstance(r, InverseRole):
        return r  # already minimal
    raise TypeError(f"mkRole: unknown role expression {type(r).__name__}")


# ---------------------------------------------------------------------------
# Concept expressions
# ---------------------------------------------------------------------------


class Concept:
    """Abstract base for all concept expressions. Inherit, do not instantiate."""

    __slots__ = ()


@dataclass(frozen=True)
class ConceptName(Concept):
    """An atomic concept name ``A``."""

    name: str


@dataclass(frozen=True)
class Top(Concept):
    """``⊤`` — universal concept."""


@dataclass(frozen=True)
class Bottom(Concept):
    """``⊥`` — empty concept."""


@dataclass(frozen=True)
class Nominal(Concept):
    """``{a}`` — singleton concept containing exactly the named individual ``a``."""

    individual: str


@dataclass(frozen=True)
class Not(Concept):
    """``¬C`` — concept negation."""

    body: Concept


@dataclass(frozen=True)
class And(Concept):
    """``C₁ ⊓ … ⊓ Cₙ`` — concept intersection.

    Stored as a frozenset of conjuncts; flat (no nested ``And``) and
    de-duplicated by construction. Use the :func:`mkAnd` helper if you
    are building from arbitrary iterables.
    """

    conjuncts: frozenset[Concept]


@dataclass(frozen=True)
class Or(Concept):
    """``C₁ ⊔ … ⊔ Cₙ`` — concept union.

    Same flat-and-deduplicated invariant as :class:`And`; use :func:`mkOr`
    for safe construction.
    """

    disjuncts: frozenset[Concept]


@dataclass(frozen=True)
class Exists(Concept):
    """``∃R.C`` — existential restriction.

    The ``role`` field may be either a bare role name (``str``) or any
    :class:`RoleExpression` (a :class:`RoleName`, :class:`InverseRole`,
    or :class:`UniversalRole`).  The clausifier coerces it through
    :func:`mkRole` and replaces inverse expressions with their named
    inverse via the :class:`InverseRoles` hook channel.
    """

    role: Union[str, RoleExpression]
    filler: Concept


@dataclass(frozen=True)
class Forall(Concept):
    """``∀R.C`` — universal restriction.  Same role-position contract as
    :class:`Exists`."""

    role: Union[str, RoleExpression]
    filler: Concept


@dataclass(frozen=True)
class AtLeast(Concept):
    """``≥n R.C`` — qualified at-least number restriction (``n ≥ 1``).
    Same role-position contract as :class:`Exists`."""

    n: int
    role: Union[str, RoleExpression]
    filler: Concept


@dataclass(frozen=True)
class AtMost(Concept):
    """``≤n R.C`` — qualified at-most number restriction (``n ≥ 0``).
    Same role-position contract as :class:`Exists`."""

    n: int
    role: Union[str, RoleExpression]
    filler: Concept


@dataclass(frozen=True)
class HasSelf(Concept):
    """``∃R.Self`` — local reflexivity: ``x`` is related to itself by ``R``."""

    role: Union[str, RoleExpression]


# ---------------------------------------------------------------------------
# Smart constructors that enforce the flat-set invariant on And / Or.
# ---------------------------------------------------------------------------


def mkAnd(*concepts: Concept) -> Concept:
    """Build an ``And`` over the given concepts. Flattens nested ``And``,
    drops ``⊤``, collapses to ``⊥`` if any conjunct is ``⊥``, and returns
    a single concept directly when the result has only one conjunct.
    """
    flat: set[Concept] = set()
    for c in concepts:
        if isinstance(c, Top):
            continue
        if isinstance(c, Bottom):
            return Bottom()
        if isinstance(c, And):
            flat.update(c.conjuncts)
        else:
            flat.add(c)
    if not flat:
        return Top()
    if len(flat) == 1:
        return next(iter(flat))
    return And(frozenset(flat))


def mkOr(*concepts: Concept) -> Concept:
    """Build an ``Or`` over the given concepts. Dual to :func:`mkAnd`:
    flattens nested ``Or``, drops ``⊥``, collapses to ``⊤`` if any
    disjunct is ``⊤``, and returns a single concept directly when only
    one disjunct remains.
    """
    flat: set[Concept] = set()
    for c in concepts:
        if isinstance(c, Bottom):
            continue
        if isinstance(c, Top):
            return Top()
        if isinstance(c, Or):
            flat.update(c.disjuncts)
        else:
            flat.add(c)
    if not flat:
        return Bottom()
    if len(flat) == 1:
        return next(iter(flat))
    return Or(frozenset(flat))


# ---------------------------------------------------------------------------
# Axioms — TBox, ABox, RBox
# ---------------------------------------------------------------------------


class Axiom:
    """Abstract base for ontology axioms."""

    __slots__ = ()


@dataclass(frozen=True)
class SubClassOf(Axiom):
    """TBox: ``C ⊑ D``."""

    sub: Concept
    sup: Concept


@dataclass(frozen=True)
class EquivalentClasses(Axiom):
    """TBox: ``C ≡ D``. Lowered to two :class:`SubClassOf` during normalisation."""

    left: Concept
    right: Concept


@dataclass(frozen=True)
class DisjointClasses(Axiom):
    """TBox: ``C ⊓ D ⊑ ⊥`` (binary form). Multi-class disjointness
    is expressed by emitting the pairwise binary disjointness axioms.
    """

    left: Concept
    right: Concept


@dataclass(frozen=True)
class RoleInclusion(Axiom):
    """RBox: ``R ⊑ S``."""

    sub: str
    sup: str


@dataclass(frozen=True)
class RoleChain(Axiom):
    """RBox: ``R₁ ∘ R₂ ∘ … ∘ Rₖ ⊑ S``."""

    chain: tuple[str, ...]
    sup: str


@dataclass(frozen=True)
class TransitiveRole(Axiom):
    """RBox: ``Trans(R)``."""

    role: str


@dataclass(frozen=True)
class SymmetricRole(Axiom):
    """RBox: ``Sym(R)``."""

    role: str


@dataclass(frozen=True)
class AsymmetricRole(Axiom):
    """RBox: ``Asym(R)``."""

    role: str


@dataclass(frozen=True)
class ReflexiveRole(Axiom):
    """RBox: ``Refl(R)``."""

    role: str


@dataclass(frozen=True)
class IrreflexiveRole(Axiom):
    """RBox: ``Irrefl(R)``."""

    role: str


@dataclass(frozen=True)
class InverseRoles(Axiom):
    """RBox: ``R ≡ S⁻`` — ``S`` is the named inverse of ``R``."""

    role: str
    inverse: str


@dataclass(frozen=True)
class FunctionalRole(Axiom):
    """RBox: ``Func(R)``. Equivalent to ``⊤ ⊑ ≤1 R.⊤``."""

    role: str


@dataclass(frozen=True)
class InverseFunctionalRole(Axiom):
    """RBox: ``InvFunc(R)``. Equivalent to ``⊤ ⊑ ≤1 R⁻.⊤``."""

    role: str


@dataclass(frozen=True)
class DisjointRoles(Axiom):
    """RBox: ``Disjoint(R, S)``: no pair is in both."""

    left: str
    right: str


@dataclass(frozen=True)
class ConceptAssertion(Axiom):
    """ABox: ``C(a)``."""

    concept: Concept
    individual: str


@dataclass(frozen=True)
class RoleAssertion(Axiom):
    """ABox: ``R(a, b)``."""

    role: str
    source: str
    target: str


@dataclass(frozen=True)
class SameIndividual(Axiom):
    """ABox: ``a ≈ b``."""

    left: str
    right: str


@dataclass(frozen=True)
class DifferentIndividuals(Axiom):
    """ABox: ``a ≢ b``."""

    left: str
    right: str


# ---------------------------------------------------------------------------
# Ontology container
# ---------------------------------------------------------------------------


@dataclass
class Ontology:
    """A set of axioms with cached signature accessors.

    The ``tbox``/``abox``/``rbox`` partitions are derived on access from the
    untyped ``axioms`` set; we keep the axioms as one set so set-theoretic
    operations (union, intersection, etc.) work directly on ontologies.
    """

    axioms: set[Axiom] = field(default_factory=set)

    def add(self, axiom: Axiom) -> None:
        self.axioms.add(axiom)

    @property
    def tbox(self) -> set[Axiom]:
        return {
            a
            for a in self.axioms
            if isinstance(a, (SubClassOf, EquivalentClasses, DisjointClasses))
        }

    @property
    def rbox(self) -> set[Axiom]:
        return {
            a
            for a in self.axioms
            if isinstance(
                a,
                (
                    RoleInclusion,
                    RoleChain,
                    TransitiveRole,
                    SymmetricRole,
                    AsymmetricRole,
                    ReflexiveRole,
                    IrreflexiveRole,
                    InverseRoles,
                    FunctionalRole,
                    InverseFunctionalRole,
                    DisjointRoles,
                ),
            )
        }

    @property
    def abox(self) -> set[Axiom]:
        return {
            a
            for a in self.axioms
            if isinstance(
                a,
                (
                    ConceptAssertion,
                    RoleAssertion,
                    SameIndividual,
                    DifferentIndividuals,
                ),
            )
        }

    def concept_names(self) -> set[str]:
        """Concept names occurring anywhere in the ontology."""
        seen: set[str] = set()
        for ax in self.axioms:
            for c in _iter_concepts(ax):
                _collect_concept_names(c, seen)
        return seen

    def role_names(self) -> set[str]:
        """Role names occurring anywhere in the ontology."""
        seen: set[str] = set()
        for ax in self.axioms:
            if isinstance(ax, RoleInclusion):
                seen.add(ax.sub)
                seen.add(ax.sup)
            elif isinstance(ax, RoleChain):
                seen.update(ax.chain)
                seen.add(ax.sup)
            elif isinstance(
                ax,
                (
                    TransitiveRole,
                    SymmetricRole,
                    AsymmetricRole,
                    ReflexiveRole,
                    IrreflexiveRole,
                    FunctionalRole,
                    InverseFunctionalRole,
                ),
            ):
                seen.add(ax.role)
            elif isinstance(ax, InverseRoles):
                seen.add(ax.role)
                seen.add(ax.inverse)
            elif isinstance(ax, DisjointRoles):
                seen.add(ax.left)
                seen.add(ax.right)
            elif isinstance(ax, RoleAssertion):
                seen.add(ax.role)
            else:
                for c in _iter_concepts(ax):
                    _collect_role_names(c, seen)
        return seen

    def individual_names(self) -> set[str]:
        """Named individuals occurring in ABox axioms or as nominals in TBox/RBox."""
        seen: set[str] = set()
        for ax in self.axioms:
            if isinstance(ax, ConceptAssertion):
                seen.add(ax.individual)
            elif isinstance(ax, RoleAssertion):
                seen.add(ax.source)
                seen.add(ax.target)
            elif isinstance(ax, (SameIndividual, DifferentIndividuals)):
                seen.add(ax.left)
                seen.add(ax.right)
            for c in _iter_concepts(ax):
                _collect_individual_names(c, seen)
        return seen


# ---------------------------------------------------------------------------
# Internal helpers — recursive walkers.
# ---------------------------------------------------------------------------


def _iter_concepts(ax: Axiom):
    if isinstance(ax, SubClassOf):
        yield ax.sub
        yield ax.sup
    elif isinstance(ax, EquivalentClasses):
        yield ax.left
        yield ax.right
    elif isinstance(ax, DisjointClasses):
        yield ax.left
        yield ax.right
    elif isinstance(ax, ConceptAssertion):
        yield ax.concept


def _collect_concept_names(c: Concept, out: set[str]) -> None:
    if isinstance(c, ConceptName):
        out.add(c.name)
    elif isinstance(c, Not):
        _collect_concept_names(c.body, out)
    elif isinstance(c, And):
        for x in c.conjuncts:
            _collect_concept_names(x, out)
    elif isinstance(c, Or):
        for x in c.disjuncts:
            _collect_concept_names(x, out)
    elif isinstance(c, (Exists, Forall, AtLeast, AtMost)):
        _collect_concept_names(c.filler, out)
    # HasSelf has no inner concept.


def _role_base_name(r: Union[str, RoleExpression]) -> str | None:
    """Return the underlying role *name* for collection purposes, or
    ``None`` if the expression is the universal role."""
    if isinstance(r, str):
        return r
    if isinstance(r, RoleName):
        return r.name
    if isinstance(r, InverseRole):
        return r.base
    if isinstance(r, UniversalRole):
        return None  # universal role has its own implicit identity
    raise TypeError(f"_role_base_name: unknown {type(r).__name__}")


def _collect_role_names(c: Concept, out: set[str]) -> None:
    if isinstance(c, (Exists, Forall, AtLeast, AtMost)):
        name = _role_base_name(c.role)
        if name is not None:
            out.add(name)
        _collect_role_names(c.filler, out)
    elif isinstance(c, HasSelf):
        name = _role_base_name(c.role)
        if name is not None:
            out.add(name)
    elif isinstance(c, Not):
        _collect_role_names(c.body, out)
    elif isinstance(c, And):
        for x in c.conjuncts:
            _collect_role_names(x, out)
    elif isinstance(c, Or):
        for x in c.disjuncts:
            _collect_role_names(x, out)


def _collect_individual_names(c: Concept, out: set[str]) -> None:
    if isinstance(c, Nominal):
        out.add(c.individual)
    elif isinstance(c, Not):
        _collect_individual_names(c.body, out)
    elif isinstance(c, And):
        for x in c.conjuncts:
            _collect_individual_names(x, out)
    elif isinstance(c, Or):
        for x in c.disjuncts:
            _collect_individual_names(x, out)
    elif isinstance(c, (Exists, Forall, AtLeast, AtMost)):
        _collect_individual_names(c.filler, out)


# ---------------------------------------------------------------------------
# Friendly pretty-printing for tests and debugging.
# ---------------------------------------------------------------------------


def _pretty_role(r: Union[str, RoleExpression]) -> str:
    if isinstance(r, str):
        return r
    if isinstance(r, RoleName):
        return r.name
    if isinstance(r, InverseRole):
        return f"{r.base}⁻"
    if isinstance(r, UniversalRole):
        return "U"
    raise TypeError(f"pretty role: unknown {type(r).__name__}")


def pretty(c: Concept | Axiom) -> str:
    """Human-readable Unicode rendering."""
    if isinstance(c, ConceptName):
        return c.name
    if isinstance(c, Top):
        return "⊤"
    if isinstance(c, Bottom):
        return "⊥"
    if isinstance(c, Nominal):
        return "{" + c.individual + "}"
    if isinstance(c, Not):
        return "¬" + pretty(c.body)
    if isinstance(c, And):
        if not c.conjuncts:
            return "⊤"
        return "(" + " ⊓ ".join(sorted(pretty(x) for x in c.conjuncts)) + ")"
    if isinstance(c, Or):
        if not c.disjuncts:
            return "⊥"
        return "(" + " ⊔ ".join(sorted(pretty(x) for x in c.disjuncts)) + ")"
    if isinstance(c, Exists):
        return f"∃{_pretty_role(c.role)}.{pretty(c.filler)}"
    if isinstance(c, Forall):
        return f"∀{_pretty_role(c.role)}.{pretty(c.filler)}"
    if isinstance(c, AtLeast):
        return f"≥{c.n} {_pretty_role(c.role)}.{pretty(c.filler)}"
    if isinstance(c, AtMost):
        return f"≤{c.n} {_pretty_role(c.role)}.{pretty(c.filler)}"
    if isinstance(c, HasSelf):
        return f"∃{_pretty_role(c.role)}.Self"
    if isinstance(c, SubClassOf):
        return f"{pretty(c.sub)} ⊑ {pretty(c.sup)}"
    if isinstance(c, EquivalentClasses):
        return f"{pretty(c.left)} ≡ {pretty(c.right)}"
    if isinstance(c, DisjointClasses):
        return f"{pretty(c.left)} ⊓ {pretty(c.right)} ⊑ ⊥"
    if isinstance(c, RoleInclusion):
        return f"{c.sub} ⊑ {c.sup}"
    if isinstance(c, RoleChain):
        return " ∘ ".join(c.chain) + f" ⊑ {c.sup}"
    if isinstance(c, TransitiveRole):
        return f"Trans({c.role})"
    if isinstance(c, SymmetricRole):
        return f"Sym({c.role})"
    if isinstance(c, AsymmetricRole):
        return f"Asym({c.role})"
    if isinstance(c, ReflexiveRole):
        return f"Refl({c.role})"
    if isinstance(c, IrreflexiveRole):
        return f"Irrefl({c.role})"
    if isinstance(c, InverseRoles):
        return f"{c.role} ≡ {c.inverse}⁻"
    if isinstance(c, FunctionalRole):
        return f"Func({c.role})"
    if isinstance(c, InverseFunctionalRole):
        return f"InvFunc({c.role})"
    if isinstance(c, DisjointRoles):
        return f"Disjoint({c.left}, {c.right})"
    if isinstance(c, ConceptAssertion):
        return f"{pretty(c.concept)}({c.individual})"
    if isinstance(c, RoleAssertion):
        return f"{c.role}({c.source}, {c.target})"
    if isinstance(c, SameIndividual):
        return f"{c.left} ≈ {c.right}"
    if isinstance(c, DifferentIndividuals):
        return f"{c.left} ≢ {c.right}"
    raise TypeError(f"unknown syntax element: {type(c).__name__}")
