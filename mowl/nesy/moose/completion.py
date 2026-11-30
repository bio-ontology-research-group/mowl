"""ELK-style completion for normalised EL++ TBoxes.

Provenance: ported from the Moose repository (``moose/elpp/completion.py``, commit
d431c593b91643754626622baaf7752896fec88b). Changes: nominal normal forms removed (see
:mod:`mowl.nesy.moose.axioms`); the saturation of the role hierarchy is a proper
transitive closure (the source loop could miss super-roles depending on iteration
order); super-roles are also looked up for roles without an entry; edges into a context are
found through a reverse index instead of a scan over all edges (same conclusions, the
saturation is no longer quadratic in the number of edges).

This module implements the saturation calculus of Kazakov, Krötzsch &
Simančík (*The Incredible ELK*, JAR 2014, §4) for the EL++ fragment we
need: NF1–NF7 from :mod:`mowl.nesy.moose.axioms`. We follow ELK's design
choices closely:

* **Contexts indexed by concepts.** ELK organises derivations into one
  *context* per concept ``C`` that appears as the left-hand side of a
  derivation. The context for ``C`` stores the set of concepts ``D``
  that have been derived as super-concepts of ``C``, and the set of
  outgoing role edges ``(R, D)`` produced by NF3 derivations from ``C``.

* **Worklist saturation.** We do not re-scan the whole derivation set
  on each iteration (as a naive Baader-style implementation would). A
  conclusion is added to the worklist exactly once when it is first
  derived, and rules consume conclusions from the worklist. This is
  what gives ELK its scaling.

* **Conclusions are TBox subsumptions, not ABox assertions.** Existential
  axioms ``A ⊑ ∃R.B`` create an *edge* from the context of ``A`` to the
  context of ``B`` — they do *not* introduce fresh anonymous individuals.
  Grounding to a finite ABox happens later in :mod:`mowl.nesy.moose.ground_horn`.

The rule names below correspond directly to *The Incredible ELK*, Sec. 4,
Table 2. Code comments cite the rule name on each application.

The output is a :class:`CompletionResult` whose ``derived_subsumptions``
field is exactly the set of pairs ``(C, D)`` such that the input TBox
entails ``C ⊑ D``, restricted to concepts that occur in the input.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable

from .axioms import (
    Axiom,
    BOTTOM,
    NF1,
    NF2,
    NF3,
    NF4,
    NF5,
    NF6,
    NF7,
    TOP,
)


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class CompletionResult:
    """Saturated derivation produced by :class:`Completion`.

    Attributes
    ----------
    sub_super
        Map ``C → {D : ⊨ C ⊑ D}``. Always contains ``C ∈ sub_super[C]``
        and ``⊤ ∈ sub_super[C]`` for every ``C`` in the signature.
    edges
        Map ``C → {(R, D) : ELK has derived an R-edge from C to D}``.
        Edges are concept-to-concept (TBox-level), not individual-level.
    role_sub
        Map ``R → {S : ⊨ R ⊑ S}`` after saturation under NF6/NF7.
    concept_names
        All concept names that occur in the (normalised) input TBox.
    role_names
        All role names that occur in the (normalised) input TBox.
    """

    sub_super: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    edges: dict[str, set[tuple[str, str]]] = field(
        default_factory=lambda: defaultdict(set)
    )
    role_sub: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    concept_names: set[str] = field(default_factory=set)
    role_names: set[str] = field(default_factory=set)

    # ---- query helpers -------------------------------------------------

    def entails(self, sub: str, sup: str) -> bool:
        """Return ``True`` iff the saturation derived ``sub ⊑ sup``."""
        return sup in self.sub_super.get(sub, set())

    def is_unsatisfiable(self, concept: str) -> bool:
        """Return ``True`` iff ``concept`` was derived to be ``⊑ ⊥``."""
        return BOTTOM in self.sub_super.get(concept, set())

    def all_subsumptions(self) -> list[tuple[str, str]]:
        """All non-trivial entailments ``(C, D)`` with ``C ≠ D ≠ ⊤``."""
        out: list[tuple[str, str]] = []
        for c, sups in self.sub_super.items():
            for d in sups:
                if d != c and d != TOP:
                    out.append((c, d))
        return out


# ---------------------------------------------------------------------------
# Saturation engine
# ---------------------------------------------------------------------------


class Completion:
    """Worklist-driven ELK saturation for a normalised EL++ TBox.

    Usage::

        ax = [NF1("Kinase", "Enzyme"), NF2("Kinase", "Phosphatase", "⊥")]
        result = Completion(ax).saturate()
        result.entails("Kinase", "Enzyme")        # True
        result.is_unsatisfiable("Kinase")         # False
    """

    def __init__(self, axioms: Iterable[Axiom]):
        self.axioms: list[Axiom] = list(axioms)

        # Indexes used by the rules.  Every index is built once at __init__
        # and then read-only during saturation; this matches ELK's static
        # indexing strategy.

        # NF1: A ⊑ B  indexed by A
        self._nf1_by_sub: dict[str, list[NF1]] = defaultdict(list)
        # NF2: A1 ⊓ A2 ⊑ B  indexed by *both* A1 and A2
        self._nf2_by_sub: dict[str, list[NF2]] = defaultdict(list)
        # NF3: A ⊑ ∃R.B  indexed by A
        self._nf3_by_sub: dict[str, list[NF3]] = defaultdict(list)
        # NF4: ∃R.A ⊑ B  indexed by (R, A)
        self._nf4_by_role_filler: dict[tuple[str, str], list[NF4]] = defaultdict(list)
        # NF5: A ⊑ ⊥  indexed by A
        self._nf5_by_sub: dict[str, list[NF5]] = defaultdict(list)
        # NF6: R ⊑ S  indexed by R
        self._nf6_by_sub: dict[str, list[NF6]] = defaultdict(list)
        # NF7: R1 ∘ R2 ⊑ S  indexed by (R1, R2)
        self._nf7_by_pair: dict[tuple[str, str], list[NF7]] = defaultdict(list)

        self._concept_names: set[str] = set()
        self._role_names: set[str] = set()

        for ax in self.axioms:
            self._index(ax)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def _index(self, ax: Axiom) -> None:
        if isinstance(ax, NF1):
            self._nf1_by_sub[ax.sub].append(ax)
            self._concept_names.update([ax.sub, ax.sup])
        elif isinstance(ax, NF2):
            self._nf2_by_sub[ax.sub1].append(ax)
            self._nf2_by_sub[ax.sub2].append(ax)
            self._concept_names.update([ax.sub1, ax.sub2, ax.sup])
        elif isinstance(ax, NF3):
            self._nf3_by_sub[ax.sub].append(ax)
            self._concept_names.update([ax.sub, ax.filler])
            self._role_names.add(ax.role)
        elif isinstance(ax, NF4):
            self._nf4_by_role_filler[(ax.role, ax.filler)].append(ax)
            self._concept_names.update([ax.filler, ax.sup])
            self._role_names.add(ax.role)
        elif isinstance(ax, NF5):
            self._nf5_by_sub[ax.sub].append(ax)
            self._concept_names.add(ax.sub)
        elif isinstance(ax, NF6):
            self._nf6_by_sub[ax.sub].append(ax)
            self._role_names.update([ax.sub, ax.sup])
        elif isinstance(ax, NF7):
            self._nf7_by_pair[(ax.r1, ax.r2)].append(ax)
            self._role_names.update([ax.r1, ax.r2, ax.sup])
        else:  # pragma: no cover
            raise TypeError(f"unknown axiom type: {type(ax).__name__}")

    # ------------------------------------------------------------------
    # Saturation
    # ------------------------------------------------------------------

    def saturate(self) -> CompletionResult:
        """Run the worklist to fixpoint and return the completion."""

        result = CompletionResult()
        result.concept_names = set(self._concept_names) | {TOP, BOTTOM}
        result.role_names = set(self._role_names)

        # ----- Role hierarchy: saturate NF6/NF7 first ------------------
        # NF7 (role composition) is included in the saturated role-sub
        # only as a *first-class* relation; the propagation through edges
        # is handled inside the worklist loop.  We compute the reflexive-
        # transitive closure of NF6 here.
        for r in result.role_names:
            result.role_sub[r].add(r)
        changed = True
        while changed:
            changed = False
            for r in list(result.role_names):
                for nf6 in self._nf6_by_sub.get(r, []):
                    new = {nf6.sup} | result.role_sub[nf6.sup]
                    if not new <= result.role_sub[r]:
                        result.role_sub[r] |= new
                        changed = True

        # ----- Worklist for concept-side conclusions -------------------
        # Each entry is one of:
        #   ("sub", C, D)        — derived  C ⊑ D
        #   ("edge", C, R, D)    — derived  R-edge from context C to D
        worklist: deque = deque()

        def add_sub(c: str, d: str) -> None:
            if d not in result.sub_super[c]:
                result.sub_super[c].add(d)
                worklist.append(("sub", c, d))

        # Reverse index of the edges: target -> {(parent, role)}. The rules that walk
        # back over the edges into a context look them up here instead of scanning all
        # edges (which made the saturation quadratic).
        incoming: dict[str, set[tuple[str, str]]] = defaultdict(set)

        def add_edge(c: str, r: str, d: str) -> None:
            if (r, d) not in result.edges[c]:
                result.edges[c].add((r, d))
                incoming[d].add((c, r))
                worklist.append(("edge", c, r, d))

        # ----- Init rule R₀ --------------------------------------------
        # For every concept C in the signature, derive C ⊑ C and C ⊑ ⊤.
        for c in self._concept_names:
            if c == BOTTOM:
                continue
            add_sub(c, c)
            add_sub(c, TOP)

        # ----- Main loop -----------------------------------------------
        while worklist:
            item = worklist.popleft()

            if item[0] == "sub":
                _, c, d = item

                # Rule R⊑ : C ⊑ D and D ⊑ E   ⟹   C ⊑ E      (NF1)
                for nf1 in self._nf1_by_sub.get(d, []):
                    add_sub(c, nf1.sup)

                # Rule R⊓ : C ⊑ D and C ⊑ D'    where D ⊓ D' ⊑ E
                #            ⟹  C ⊑ E                          (NF2)
                # We index NF2 by either side, scan the other side in C.
                for nf2 in self._nf2_by_sub.get(d, []):
                    other = nf2.sub2 if nf2.sub1 == d else nf2.sub1
                    if other in result.sub_super.get(c, set()):
                        add_sub(c, nf2.sup)

                # Rule R⊥ : C ⊑ ⊥ axiomatically (NF5)
                for _ in self._nf5_by_sub.get(d, []):
                    add_sub(c, BOTTOM)

                # Rule R∃ : C ⊑ D and D ⊑ ∃R.E  ⟹  edge (C, R, E)
                #                                                  (NF3)
                for nf3 in self._nf3_by_sub.get(d, []):
                    add_edge(c, nf3.role, nf3.filler)

                # Rule R⊥-edge : C ⊑ D and there is an R-edge (X, S, C)
                #     with D ⊑ ⊥  ⟹  X ⊑ ⊥
                # i.e. unsat propagates *backwards* along edges.
                if d == BOTTOM:
                    for parent, _role in list(incoming.get(c, ())):
                        add_sub(parent, BOTTOM)

                # Rule R∃⁻ (NF4): C ⊑ D and there is an R-edge (X, S, C)
                #     with ∃S.D ⊑ E and S ⊑ R*  ⟹  X ⊑ E
                # We trigger by walking back over edges to C.
                for parent, role in list(incoming.get(c, ())):
                    # role might be a sub-role of the role used in NF4
                    for super_role in result.role_sub.get(role, {role}):
                        for nf4 in self._nf4_by_role_filler.get(
                            (super_role, d), []
                        ):
                            add_sub(parent, nf4.sup)

            else:  # item[0] == "edge"
                _, c, r, d = item

                # Rule R∃⁻ (NF4): use the new edge to fire NF4 against
                # everything currently above d.
                for super_role in result.role_sub.get(r, {r}):
                    for d_super in list(result.sub_super.get(d, set())):
                        for nf4 in self._nf4_by_role_filler.get(
                            (super_role, d_super), []
                        ):
                            add_sub(c, nf4.sup)

                # Rule R⊥-edge: edge to a known-unsat target propagates.
                if BOTTOM in result.sub_super.get(d, set()):
                    add_sub(c, BOTTOM)

                # Rule R∘ (NF7): compose with edges leaving d.
                #   edge(C, R, D) and edge(D, R', E) and R ∘ R' ⊑ S
                #     ⟹  edge(C, S, E) (and any super-role of S)
                for (r2, e) in list(result.edges.get(d, set())):
                    for nf7 in self._nf7_by_pair.get((r, r2), []):
                        for super_role in result.role_sub.get(nf7.sup, {nf7.sup}):
                            add_edge(c, super_role, e)
                # Symmetric: another edge into c with role r0 plus this
                #            new edge gives a composition.
                for parent, r0 in list(incoming.get(c, ())):
                    for nf7 in self._nf7_by_pair.get((r0, r), []):
                        for super_role in result.role_sub.get(
                            nf7.sup, {nf7.sup}
                        ):
                            add_edge(parent, super_role, d)

                # Plain role-hierarchy lift: an R-edge is also an S-edge
                # for every R ⊑ S.
                for super_role in result.role_sub.get(r, set()):
                    if super_role != r:
                        add_edge(c, super_role, d)

        return result
