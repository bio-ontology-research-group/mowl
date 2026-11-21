"""Compile a :class:`GroundTheory` into a Sentential Decision Diagram.

The compiler walks the formula AST of :mod:`mowl.nesy.circuits.formula` (produced by
the groundings of the neuro-symbolic methods), allocates one PySDD literal per
ground atom, and conjoins the per-clause SDD nodes. The result is a
:class:`Circuit` that exposes:

* exact weighted model counting (WMC) for differentiable training;
* marginal probability for each atom under a given weight assignment;
* a generator over satisfying assignments (used by the RS enumerator
  by the reasoning-shortcut enumeration of the Baobab repository).

WMC at training time receives a vector of probabilities indexed by
:attr:`Circuit.atom_order`; the gradient flows back through PySDD's
log-WMC operation. We compute log-WMC in PyTorch directly (PySDD has
its own WMC API but we want gradients), so the SDD is used purely as
a *structure* — it tells us which conjunctions of literals are
satisfying and which are not. The actual probability arithmetic is
done by :mod:`mowl.nesy.circuits.wmc_layer`.

PySDD is an optional dependency of mOWL (``pip install mowl-borg[nesy]``); it is imported
when a theory is compiled.

Provenance: ported from the Baobab repository (``baobab/grounding/circuit.py``, commit
fcd9846196b56a5b66ef3da4eda7641940751625). The only change is that
:class:`GroundTheory`, which Baobab keeps in ``baobab.grounding.ground_horn`` together with
its domain and predicate tables, is defined here in the minimal form the compiler needs
(``atoms`` and ``clauses``); any object with these two attributes can be compiled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .formula import And, Atom, Formula, Not, Or

if TYPE_CHECKING:  # pragma: no cover
    from pysdd.sdd import SddManager, SddNode


@dataclass
class GroundTheory:
    """A grounded propositional theory ready for SDD compilation (minimal form).

    :param atoms: Ordered atom names; the position is the 0-based index used by the WMC
        layer to bind per-atom probabilities to SDD literals.
    :param clauses: Formulas whose conjunction is the theory.
    """

    atoms: list[str] = field(default_factory=list)
    clauses: list[Formula] = field(default_factory=list)


@dataclass
class Circuit:
    """A compiled SDD over the atoms of a :class:`GroundTheory`."""

    manager: "SddManager"
    root: "SddNode"
    atom_order: list[str]
    atom_to_lit: dict[str, int]

    def num_atoms(self) -> int:
        return len(self.atom_order)

    def size(self) -> int:
        """Number of SDD nodes in the compiled root (a useful proxy
        for circuit complexity)."""
        return self.root.size()

    def model_count(self) -> int:
        """Number of satisfying total assignments (no probabilities)."""
        wmc = self.root.wmc(log_mode=False)
        for lit in range(1, self.num_atoms() + 1):
            wmc.set_literal_weight(lit, 1.0)
            wmc.set_literal_weight(-lit, 1.0)
        return int(round(wmc.propagate()))

    def wmc(self, weights: dict[str, tuple[float, float]]) -> float:
        """Weighted model count under per-atom ``(true_weight, false_weight)``.

        Atoms not present in ``weights`` default to ``(1.0, 1.0)`` —
        i.e. unconstrained. To compute ``P(formula | atom = T)`` set
        the atom's weights to ``(1.0, 0.0)``; to compute the marginal
        of a specific assignment, set every atom in the assignment to
        ``(1.0, 0.0)`` for True or ``(0.0, 1.0)`` for False.
        """
        wmc = self.root.wmc(log_mode=False)
        for name, lit in self.atom_to_lit.items():
            wt, wf = weights.get(name, (1.0, 1.0))
            wmc.set_literal_weight(lit, wt)
            wmc.set_literal_weight(-lit, wf)
        return float(wmc.propagate())

    def models(self):
        """Iterate over satisfying assignments as ``dict[atom_name -> bool]``.

        Uses PySDD's enumerator. Intended for *small* theories — the
        RS-enumeration use case typically operates on subsets of the
        circuit obtained by clamping evidence first. The result count
        is bounded above by :meth:`model_count`.
        """
        for model in self.root.models():
            yield {
                name: bool(model[lit])
                for name, lit in self.atom_to_lit.items()
            }


def compile_theory(theory: GroundTheory) -> Circuit:
    """Compile a :class:`GroundTheory` into a :class:`Circuit`.

    Allocates one PySDD variable per ground atom (in the order
    recorded by the grounder), then folds the formula list into a
    single conjunction.
    """
    try:
        from pysdd.sdd import SddManager  # local import keeps top-level lightweight
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Compiling circuits needs PySDD, an optional dependency of mOWL: "
            "pip install pysdd (or pip install mowl-borg[nesy])."
        ) from exc

    n = len(theory.atoms)
    if n == 0:
        raise ValueError("cannot compile an empty theory")

    manager = SddManager(var_count=n, auto_gc_and_minimize=False)

    # 1-based DIMACS literals: atom i ↔ manager.literal(i + 1)
    atom_to_lit = {name: idx + 1 for idx, name in enumerate(theory.atoms)}

    def to_sdd(f: Formula):
        if isinstance(f, Atom):
            return manager.literal(atom_to_lit[f.name])
        if isinstance(f, Not):
            return -to_sdd(f.arg)
        if isinstance(f, And):
            node = manager.true()
            for sub in f.args:
                node = node & to_sdd(sub)
            return node
        if isinstance(f, Or):
            node = manager.false()
            for sub in f.args:
                node = node | to_sdd(sub)
            return node
        raise TypeError(f"unknown formula type: {type(f).__name__}")

    root = manager.true()
    for clause in theory.clauses:
        root = root & to_sdd(clause)
    root.ref()

    return Circuit(
        manager=manager,
        root=root,
        atom_order=list(theory.atoms),
        atom_to_lit=atom_to_lit,
    )
