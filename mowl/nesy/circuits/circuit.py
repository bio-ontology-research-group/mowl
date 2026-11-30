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


_MINIMIZE_STACK_BYTES = 512 * 1024 * 1024


def _run_with_large_stack(function):
    """Run ``function()`` on a new thread with a large stack and return its result."""
    import threading
    outcome = {}

    def target():
        try:
            outcome["value"] = function()
        except BaseException as exc:  # noqa: B902  (re-raised on the calling thread)
            outcome["error"] = exc

    previous = threading.stack_size(_MINIMIZE_STACK_BYTES)
    try:
        thread = threading.Thread(target=target, name="sdd-minimize")
        thread.start()
    finally:
        threading.stack_size(previous)
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


VTREE_TYPES = ("balanced", "right", "left", "vertical", "random")
MINIMIZE_MODES = ("none", "final", "auto", "adaptive")

#: ``minimize="adaptive"`` switches dynamic minimisation on once the live SDD holds more
#: than this many elements per atom (and at least ``ADAPTIVE_MIN_SIZE`` elements).
ADAPTIVE_ELEMENTS_PER_ATOM = 500
ADAPTIVE_MIN_SIZE = 20000

#: Default of ``compile_theory(minimize=...)``; chosen by the measurements reported in
#: ``docs/source/nesy/circuits.rst`` (script ``experiments/nesy/benchmark_wmc.py``):
#: minimisation makes circuits that are small anyway slower to compile and to evaluate,
#: and is the difference between feasible and not when the SDD blows up.
DEFAULT_MINIMIZE = "adaptive"


def compile_theory(theory: GroundTheory, *, vtree="balanced", minimize: str | None = None,
                   minimize_time_limit: float | None = None) -> Circuit:
    """Compile a :class:`GroundTheory` into a :class:`Circuit`.

    Allocates one PySDD variable per ground atom (in the order
    recorded by the grounder), then folds the formula list into a
    single conjunction.

    The size of an SDD depends on its vtree (the tree that fixes how the atoms are
    split recursively). The options choose the initial vtree and whether PySDD searches
    for a better one; they change the size and shape of the circuit, never the function
    it represents, and are independent of the evaluation engine and of the algebra.

    :param vtree: Initial vtree over the atoms in the order of ``theory.atoms``:
        ``"balanced"`` (default), ``"right"`` (right-linear: the SDD is an OBDD),
        ``"left"``, ``"vertical"``, ``"random"``, or a ``pysdd.sdd.Vtree``.
    :param minimize: ``"none"``: keep the initial vtree (what the compiler did before
        the option existed). ``"final"``: compile, then let PySDD search for a smaller SDD
        once. ``"auto"``: PySDD's dynamic minimisation and garbage collection while the
        clauses are conjoined, which also limits the size of intermediate results.
        ``"adaptive"`` (the default, :data:`DEFAULT_MINIMIZE`): as ``"none"`` until the
        SDD holds more than :data:`ADAPTIVE_ELEMENTS_PER_ATOM` elements per atom (and
        :data:`ADAPTIVE_MIN_SIZE` in all), then as ``"auto"``. ``True`` and ``False``
        mean ``"final"`` and ``"none"``.
    :param minimize_time_limit: Limit in seconds (CPU time) on one vtree search; PySDD's
        default is 180.
    """
    try:
        from pysdd.sdd import SddManager, Vtree  # local import keeps top-level lightweight
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Compiling circuits needs PySDD, an optional dependency of mOWL: "
            "pip install pysdd (or pip install mowl-borg[nesy])."
        ) from exc

    n = len(theory.atoms)
    if n == 0:
        raise ValueError("cannot compile an empty theory")

    if minimize is None:
        minimize = DEFAULT_MINIMIZE
    elif minimize is True:
        minimize = "final"
    elif minimize is False:
        minimize = "none"
    if minimize not in MINIMIZE_MODES:
        raise ValueError(f"minimize must be one of {MINIMIZE_MODES}, got {minimize!r}")
    if isinstance(vtree, str):
        if vtree not in VTREE_TYPES:
            raise ValueError(f"vtree must be one of {VTREE_TYPES}, got {vtree!r}")
        vtree = Vtree(var_count=n, vtree_type=vtree)

    manager = SddManager.from_vtree(vtree)
    if minimize_time_limit is not None:
        manager.set_vtree_search_time_limit(minimize_time_limit)
    if minimize == "auto":
        manager.auto_gc_and_minimize_on()
    else:
        manager.auto_gc_and_minimize_off()

    # 1-based DIMACS literals: atom i ↔ manager.literal(i + 1)
    atom_to_lit = {name: idx + 1 for idx, name in enumerate(theory.atoms)}

    # Every node returned by ``to_sdd`` and every running result holds a reference, and
    # loses it once it has been combined. Without dynamic minimisation that is
    # bookkeeping only; with it, an unreferenced node can be collected by the next
    # operation.
    def fold(node, parts, combine):
        node.ref()
        for sub in parts:
            other = to_sdd(sub)
            result = combine(node, other)
            result.ref()
            node.deref()
            other.deref()
            node = result
        return node

    def to_sdd(f: Formula):
        if isinstance(f, Atom):
            node = manager.literal(atom_to_lit[f.name])
            node.ref()
            return node
        if isinstance(f, Not):
            inner = to_sdd(f.arg)
            node = -inner
            node.ref()
            inner.deref()
            return node
        if isinstance(f, And):
            return fold(manager.true(), f.args, lambda a, b: a & b)
        if isinstance(f, Or):
            return fold(manager.false(), f.args, lambda a, b: a | b)
        raise TypeError(f"unknown formula type: {type(f).__name__}")

    def build():
        if minimize != "adaptive":
            root = fold(manager.true(), theory.clauses, lambda a, b: a & b)
        else:
            limit = max(ADAPTIVE_MIN_SIZE, ADAPTIVE_ELEMENTS_PER_ATOM * n)
            root = manager.true()
            root.ref()
            dynamic = False
            for clause in theory.clauses:
                extended = fold(root, [clause], lambda a, b: a & b)
                root.deref()            # the reference this loop held on the old root
                root = extended
                if not dynamic and manager.live_size() > limit:
                    manager.auto_gc_and_minimize_on()
                    dynamic = True
        if minimize == "final":
            # The limited search: ``SddManager.minimize`` ignores the time limits.
            manager.minimize_limited()
        elif minimize in ("auto", "adaptive"):
            # The layered engine reads the SDD later; the vtree must not move any more.
            manager.auto_gc_and_minimize_off()
        return root

    # PySDD's vtree search recurses deeply. A running JVM (mOWL always has one once an
    # ontology is loaded) leaves the main thread about 1 MB of stack, which the search
    # overflows from a few hundred atoms on (a segmentation fault, not an exception), so
    # minimisation runs on a thread with a stack of its own.
    root = build() if minimize == "none" else _run_with_large_stack(build)

    return Circuit(
        manager=manager,
        root=root,
        atom_order=list(theory.atoms),
        atom_to_lit=atom_to_lit,
    )
