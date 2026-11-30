"""ALC tableau with choice-point extraction.

Provenance: ported from the DL-NeSy repository (``dl_nesy/alc_tableau.py``, commit
9e3e9014929c42eeac2fa5824a77a7e6750758d4). The completion rules, the internalisation of the
TBox as universal concepts ``nnf(¬C ⊔ D)``, the subset blocking, the clash-aware ⊔-rule and
the Boolean choice variable per ⊔-rule application are the source's. Two things differ, both
because the source does not do what its paper says (Definition "Tableau constraint formula",
Theorem "Correctness of tableau reduction"):

* The source follows *one* branch of every ⊔-rule (a heuristic: prefer an atomic disjunct),
  records the choice points, and decides satisfiability as "some node has no clash", which is
  not sound (a clashing root next to an open successor counts as satisfiable) and does not
  produce the formula ψ(d) of the paper. Here the ⊔-rule is explored exhaustively (both
  disjuncts), and the result carries ψ(d), a propositional formula over the choice variables
  that is true exactly when following the choices ``d`` reaches a clash-free, fully expanded
  completion tree. ``d = 0`` selects the left disjunct, ``d = 1`` the right one.
  ``ψ`` is satisfiable iff the concept is satisfiable with respect to the TBox.
* The exploration is capped (``max_branches``, ``max_nodes``) and raises
  :class:`TableauLimitError` instead of silently truncating.

Choice variables are named per (path of the node in the completion tree, disjunction), so
the same variable means the same decision in every branch. The decision tree is exponential
in the worst case (ALC satisfiability is PSPACE-complete); this is meant for the small
TBoxes of a neuro-symbolic constraint, not for classification of large ontologies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from mowl.nesy.circuits.formula import And, Atom as FAtom, Formula, Not, Or

from .concepts import (And as CAnd, Atom, Bot, Concept, Exists, ForAll, Neg, Or as COr,
                       gci_to_nnf, nnf)


class TableauLimitError(RuntimeError):
    """The tableau exceeded ``max_nodes`` or ``max_branches``."""


@dataclass
class ChoicePoint:
    """One application of the ⊔-rule, i.e. one Boolean choice variable."""

    var_name: str
    node_path: tuple
    disjunction: COr
    left_concept: Concept
    right_concept: Concept


@dataclass
class _Node:
    id: int
    label: set
    path: tuple
    parent: Optional[int] = None
    successors: dict = field(default_factory=dict)

    def copy(self) -> "_Node":
        return _Node(self.id, set(self.label), self.path, self.parent,
                     {r: list(s) for r, s in self.successors.items()})


@dataclass
class TableauResult:
    """Outcome of :meth:`ALCTableau.build`.

    :param formula: ψ over the choice variables (see the module docstring).
    :param choice_points: The choice variables, in order of creation.
    :param is_satisfiable: Whether some branch is open (ψ is satisfiable).
    :param n_branches: Number of explored leaves (open and closed).
    :param n_open_branches: Number of open leaves.
    :param max_tree_nodes: Largest completion tree over all branches.
    :param concept_vars: Names of the atomic concepts in labels of open branches.
    """

    formula: Formula
    choice_points: list
    is_satisfiable: bool
    n_branches: int
    n_open_branches: int
    max_tree_nodes: int
    concept_vars: set

    @property
    def variables(self) -> list[str]:
        """Names of the choice variables."""
        return [cp.var_name for cp in self.choice_points]

    def circuit(self):
        """Compile ψ into an SDD (:class:`mowl.nesy.circuits.Circuit`) over the choice
        variables."""
        from mowl.nesy.circuits import GroundTheory, compile_theory
        if not self.choice_points:
            raise ValueError("The tableau made no choice: ψ is the constant "
                             f"{self.is_satisfiable}; there is nothing to compile.")
        return compile_theory(GroundTheory(self.variables, [self.formula]))


_TRUE = And(())
_FALSE = Or(())


def _is_true(f):
    return isinstance(f, And) and not f.args


def _is_false(f):
    return isinstance(f, Or) and not f.args


def _ite(var: str, hi: Formula, lo: Formula) -> Formula:
    """``(var ∧ hi) ∨ (¬var ∧ lo)`` with constant folding."""
    if hi == lo:
        return hi
    v = FAtom(var)
    if _is_true(hi) and _is_false(lo):
        return v
    if _is_false(hi) and _is_true(lo):
        return Not(v)
    if _is_false(lo):
        return And((v, hi))
    if _is_false(hi):
        return And((Not(v), lo))
    return Or((And((v, hi)), And((Not(v), lo))))


class ALCTableau:
    """ALC tableau for concept satisfiability with respect to a TBox, with the ⊔-rule
    applications exposed as Boolean choice variables.

    :param tbox: General concept inclusions.
    :param max_nodes: Largest allowed completion tree (per branch).
    :param max_branches: Largest allowed number of leaves.
    """

    def __init__(self, tbox: list, max_nodes: int = 1000, max_branches: int = 100000):
        self.tbox = list(tbox)
        self.max_nodes = max_nodes
        self.max_branches = max_branches
        self.universal_axioms = [gci_to_nnf(g) for g in self.tbox]
        self._reset()

    def _reset(self):
        self.choice_points: list[ChoicePoint] = []
        self._registry: dict = {}
        self._branches = 0
        self._open = 0
        self._max_nodes_seen = 0
        self._concept_vars: set = set()

    # -- label predicates ---------------------------------------------------

    @staticmethod
    def _has_clash(label: set) -> bool:
        if Bot() in label:
            return True
        for c in label:
            if isinstance(c, Neg) and c.concept in label:
                return True
        return False

    def _would_clash(self, label: set, c: Concept) -> bool:
        """Would adding ``c`` to ``label`` close the branch immediately?"""
        if isinstance(c, Bot):
            return True
        if isinstance(c, Atom):
            return Neg(c) in label
        if isinstance(c, Neg) and isinstance(c.concept, Atom):
            return c.concept in label
        if isinstance(c, CAnd):
            return self._would_clash(label, c.left) or self._would_clash(label, c.right)
        if isinstance(c, COr):
            return self._would_clash(label, c.left) and self._would_clash(label, c.right)
        return False

    # -- blocking -----------------------------------------------------------

    @staticmethod
    def _blocked(nodes: list, node: _Node) -> bool:
        """Subset blocking, inherited by descendants of a blocked node."""
        cur = node
        while cur.parent is not None:
            anc = nodes[cur.parent]
            if cur.label <= anc.label:
                return True
            cur = anc
        return False

    # -- expansion ----------------------------------------------------------

    def _deterministic_step(self, nodes: list) -> bool:
        """Apply one deterministic rule somewhere. Returns whether something changed."""
        for node in nodes:
            if self._blocked(nodes, node):
                continue
            for ax in self.universal_axioms:
                if ax not in node.label:
                    node.label.add(ax)
                    return True
            for c in list(node.label):
                if isinstance(c, CAnd):
                    if c.left not in node.label or c.right not in node.label:
                        node.label.add(c.left)
                        node.label.add(c.right)
                        return True
                elif isinstance(c, COr):
                    if c.left in node.label or c.right in node.label:
                        continue
                    lc, rc = self._would_clash(node.label, c.left), \
                        self._would_clash(node.label, c.right)
                    if lc and rc:
                        node.label.add(Bot())
                        return True
                    if lc:
                        node.label.add(c.right)
                        return True
                    if rc:
                        node.label.add(c.left)
                        return True
                elif isinstance(c, ForAll):
                    for sid in node.successors.get(c.role, []):
                        succ = nodes[sid]
                        if c.filler not in succ.label:
                            succ.label.add(c.filler)
                            return True
                elif isinstance(c, Exists):
                    if any(c.filler in nodes[s].label for s in node.successors.get(c.role, [])):
                        continue
                    if len(nodes) >= self.max_nodes:
                        raise TableauLimitError(f"completion tree exceeds {self.max_nodes} nodes")
                    new = _Node(len(nodes), {c.filler}, node.path + ((c.role, c.filler),),
                                parent=node.id)
                    nodes.append(new)
                    node.successors.setdefault(c.role, []).append(new.id)
                    return True
        return False

    def _pending_choice(self, nodes: list):
        for node in nodes:
            if self._blocked(nodes, node):
                continue
            for c in sorted(node.label, key=repr):
                if isinstance(c, COr) and c.left not in node.label \
                        and c.right not in node.label:
                    return node, c
        return None

    def _variable(self, node: _Node, disj: COr) -> str:
        key = (node.path, disj)
        if key not in self._registry:
            name = f"d{len(self._registry)}"
            self._registry[key] = name
            self.choice_points.append(ChoicePoint(name, node.path, disj, disj.left, disj.right))
        return self._registry[key]

    def _solve(self, nodes: list) -> Formula:
        while True:
            self._max_nodes_seen = max(self._max_nodes_seen, len(nodes))
            if any(self._has_clash(n.label) for n in nodes if not self._blocked(nodes, n)):
                self._branches += 1
                self._check_branches()
                return _FALSE
            if self._deterministic_step(nodes):
                continue
            pending = self._pending_choice(nodes)
            if pending is None:
                self._branches += 1
                self._open += 1
                self._check_branches()
                for n in nodes:
                    if not self._blocked(nodes, n):
                        self._concept_vars |= atoms_of_label(n.label)
                return _TRUE
            node, disj = pending
            var = self._variable(node, disj)
            branches = []
            for side in (disj.left, disj.right):
                copy = [n.copy() for n in nodes]
                copy[node.id].label.add(side)
                branches.append(self._solve(copy))
            return _ite(var, branches[1], branches[0])

    def _check_branches(self):
        if self._branches > self.max_branches:
            raise TableauLimitError(f"more than {self.max_branches} tableau branches")

    def build(self, root_concept: Concept) -> TableauResult:
        """Run the tableau for ``root_concept`` with respect to the TBox."""
        self._reset()
        root = _Node(0, {nnf(root_concept)}, ())
        psi = self._solve([root])
        return TableauResult(psi, list(self.choice_points), not _is_false(psi),
                             self._branches, self._open, self._max_nodes_seen,
                             set(self._concept_vars))

    def is_satisfiable(self, concept: Concept) -> bool:
        """Whether ``concept`` is satisfiable with respect to the TBox."""
        return self.build(concept).is_satisfiable

    def entails_subsumption(self, sub: Concept, sup: Concept) -> bool:
        """Whether ``sub ⊑ sup`` follows from the TBox."""
        return not self.is_satisfiable(CAnd(sub, Neg(sup)))


def atoms_of_label(label: set) -> set:
    """Names of atomic concepts (positive or negated) in a tableau label."""
    out = set()
    for c in label:
        if isinstance(c, Atom):
            out.add(c.name)
        elif isinstance(c, Neg) and isinstance(c.concept, Atom):
            out.add(c.concept.name)
    return out
