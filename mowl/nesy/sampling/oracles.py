"""Oracles: the symbolic side as a black box that judges sampled worlds.

An oracle answers one question about a *world*: is this set of literals consistent with
the theory? A world is an ``int8`` vector over :attr:`Oracle.atoms` with entries 1 (the
atom is true), 0 (false) and -1 (nothing is said about it; only oracles with
:attr:`Oracle.partial` accept it). Entailment of a query literal is the same question
asked about the world with the opposite literal added.

What an oracle *estimates* when worlds are sampled depends on what is sampled; the three
cases are (``T`` the theory, ``p`` the atom probabilities, atoms independent):

``full``
    Every atom is sampled. ``E[consistent(world)] = P(world ⊨ T)``, the weighted model
    count of ``T``: the quantity :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`
    computes exactly on the compiled circuit.
``projected``
    Only the atoms in ``S`` are sampled, the others are -1. ``E[consistent] = P(the
    sampled literals extend to a model of T)``, the weighted model count of ``∃ rest. T``.
    It is at least the full count, and equal to it when ``S`` is all atoms. This is what
    Baobab counts by default (its auxiliary atoms are existentially quantified).
``open world``
    The atoms in ``S`` are sampled and only those that come out true are asserted (false
    is mapped to -1). ``E[consistent] = P(the sampled positive assertions are jointly
    consistent with T)``. It is at least the projected count.

:class:`ClauseOracle` answers only the first (it evaluates the clauses on a full
assignment); :class:`CircuitOracle`, :class:`SatOracle` and
:class:`~mowl.nesy.sampling.reasoner.ReasonerOracle` answer all three. The first three
work on the ground propositional theory and agree with each other on every world by
construction. The reasoner works on the ontology itself, with unnamed individuals; see
its documentation for when it agrees with a ground theory.

Oracle answers are cached per world, and the calls that reach the underlying procedure
are counted (:meth:`Oracle.stats`): with a reasoner these calls are the cost that matters.
"""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np

from mowl.nesy.circuits.formula import And, Atom, Formula, Not, Or

TRUE, FALSE, UNASSIGNED = 1, 0, -1


class Oracle:
    """Base class: caching, call counting and entailment on top of ``_consistent``.

    Subclasses implement :meth:`_consistent` (one world) or :meth:`_consistent_batch`.

    :param atoms: The atoms a world assigns, in the order of the world vectors.
    :param cache: Remember the answer for every world asked.

    :ivar queries: Worlds asked (including repeated ones).
    :ivar calls: Worlds decided by the underlying procedure (the others were cache hits).
    :ivar seconds: Wall time spent in the underlying procedure.
    """

    partial = False
    """Whether worlds may leave atoms unassigned (-1)."""

    def __init__(self, atoms: Sequence[str], cache: bool = True):
        self.atoms = list(atoms)
        self.index = {a: i for i, a in enumerate(self.atoms)}
        if len(self.index) != len(self.atoms):
            raise ValueError("Duplicate atom names.")
        self._cache = {} if cache else None
        self.queries = 0
        self.calls = 0
        self.seconds = 0.0

    # ---------------------------------------------------------------- to implement

    def _consistent(self, world: np.ndarray) -> bool:
        raise NotImplementedError

    def _consistent_batch(self, worlds: np.ndarray) -> np.ndarray:
        return np.fromiter((self._consistent(w) for w in worlds), dtype=bool,
                           count=len(worlds))

    def witness(self, world: np.ndarray):
        """A full assignment of the atoms that extends ``world`` and is consistent, or
        ``None`` if there is none or the oracle cannot produce one (the default)."""
        return None

    def propagate(self, world: np.ndarray):
        """``world`` extended by literals that follow from it and the theory, found by a
        cheap sound procedure (not necessarily all of them), or ``None`` if that
        procedure finds a contradiction. The default knows no such procedure and returns
        the world unchanged."""
        return np.array(world, dtype=np.int8, copy=True)

    # ---------------------------------------------------------------- public

    def _as_worlds(self, worlds):
        worlds = np.asarray(worlds, dtype=np.int8)
        single = worlds.ndim == 1
        if single:
            worlds = worlds[None, :]
        if worlds.ndim != 2 or worlds.shape[1] != len(self.atoms):
            raise ValueError(f"Worlds need {len(self.atoms)} entries, one per atom; got "
                             f"shape {worlds.shape}.")
        if not self.partial and (worlds < 0).any():
            raise ValueError(f"{type(self).__name__} needs full assignments: every atom "
                             f"must be 0 or 1.")
        return worlds, single

    def consistent(self, worlds) -> np.ndarray:
        """For each world (shape ``(m, n_atoms)`` or ``(n_atoms,)``) whether its literals
        are consistent with the theory. Returns a bool array ``(m,)`` or a bool."""
        worlds, single = self._as_worlds(worlds)
        m = worlds.shape[0]
        out = np.empty(m, dtype=bool)
        self.queries += m
        pending: dict[bytes, list[int]] = {}
        cache = self._cache
        for r in range(m):
            key = worlds[r].tobytes()
            if cache is not None and key in cache:
                out[r] = cache[key]
            else:
                pending.setdefault(key, []).append(r)
        if pending:
            first = [rows[0] for rows in pending.values()]
            start = time.perf_counter()
            answers = np.asarray(self._consistent_batch(worlds[first]), dtype=bool)
            self.seconds += time.perf_counter() - start
            self.calls += len(first)
            for (key, rows), answer in zip(pending.items(), answers):
                out[rows] = answer
                if cache is not None:
                    cache[key] = bool(answer)
        return bool(out[0]) if single else out

    def entails(self, worlds, query: Mapping[str, bool]) -> np.ndarray:
        """For each world whether the theory and the world's literals entail every
        literal of ``query`` (atom name to bool). An inconsistent world entails
        everything. It is decided by consistency checks, so it is cached and counted
        like them."""
        worlds, single = self._as_worlds(worlds)
        out = np.ones(worlds.shape[0], dtype=bool)
        for name, value in query.items():
            i = self.index[name]
            want = TRUE if value else FALSE
            column = worlds[:, i]
            open_rows = np.flatnonzero(column == UNASSIGNED)
            if len(open_rows):
                against = worlds[open_rows].copy()
                against[:, i] = 1 - want
                out[open_rows] &= ~self.consistent(against)
            contra = np.flatnonzero((column != UNASSIGNED) & (column != want))
            if len(contra):
                out[contra] &= ~self.consistent(worlds[contra])
        return bool(out[0]) if single else out

    def is_satisfiable(self) -> bool:
        """Whether the theory itself is consistent (needs :attr:`partial`)."""
        if not self.partial:
            raise NotImplementedError(f"{type(self).__name__} only judges full worlds.")
        return bool(self.consistent(np.full(len(self.atoms), UNASSIGNED, dtype=np.int8)))

    def stats(self) -> dict:
        """``queries``, ``calls`` (cache misses), ``cache_hits``, ``seconds`` and the
        number of cached worlds."""
        return {"queries": self.queries, "calls": self.calls,
                "cache_hits": self.queries - self.calls, "seconds": self.seconds,
                "cached": len(self._cache) if self._cache is not None else 0}

    def reset_stats(self) -> None:
        self.queries = 0
        self.calls = 0
        self.seconds = 0.0

    def clear_cache(self) -> None:
        if self._cache is not None:
            self._cache.clear()

    def dispose(self) -> None:
        """Release external resources (solver, reasoner)."""


# ---------------------------------------------------------------------------
# (a) Reference oracles: clause evaluation and the compiled circuit
# ---------------------------------------------------------------------------


def _evaluate(formula: Formula, worlds: np.ndarray, index: Mapping[str, int]) -> np.ndarray:
    """Truth value of ``formula`` in each row of a 0/1 matrix."""
    if isinstance(formula, Atom):
        return worlds[:, index[formula.name]].astype(bool)
    if isinstance(formula, Not):
        return ~_evaluate(formula.arg, worlds, index)
    if isinstance(formula, And):
        out = np.ones(worlds.shape[0], dtype=bool)
        for sub in formula.args:
            out &= _evaluate(sub, worlds, index)
        return out
    if isinstance(formula, Or):
        out = np.zeros(worlds.shape[0], dtype=bool)
        for sub in formula.args:
            out |= _evaluate(sub, worlds, index)
        return out
    raise TypeError(f"unknown formula type: {type(formula).__name__}")


class ClauseOracle(Oracle):
    """Evaluate the clauses of a ground theory on a full assignment.

    The cheapest oracle and the reference: no solver, no circuit, linear in the size of
    the theory per world. It needs every atom to be sampled, and then
    ``E[consistent] = WMC(theory)`` exactly as the compiled circuit computes it.

    :param theory: Any object with ``atoms`` and ``clauses``
        (:class:`~mowl.nesy.circuits.circuit.GroundTheory`).
    """

    partial = False

    def __init__(self, theory, cache: bool = True):
        super().__init__(theory.atoms, cache=cache)
        self.clauses = list(theory.clauses)

    def _consistent_batch(self, worlds: np.ndarray) -> np.ndarray:
        out = np.ones(worlds.shape[0], dtype=bool)
        for clause in self.clauses:
            out &= _evaluate(clause, worlds, self.index)
            if not out.any():
                break
        return out


class CircuitOracle(Oracle):
    """Ask the compiled circuit whether a (partial) world has a model.

    A reference for small theories: it needs the SDD, which is what sampling is meant to
    avoid. Atoms the circuit quantifies out (Baobab's auxiliary atoms) are ignored, so on
    a projected circuit it answers for the projected theory.

    :param circuit: A :class:`~mowl.nesy.circuits.circuit.Circuit`.
    """

    partial = True

    def __init__(self, circuit, cache: bool = True):
        super().__init__(circuit.atom_order, cache=cache)
        self.circuit = circuit

    def _consistent(self, world: np.ndarray) -> bool:
        weights = {self.atoms[i]: ((1.0, 0.0) if world[i] == TRUE else (0.0, 1.0))
                   for i in np.flatnonzero(world != UNASSIGNED)}
        return self.circuit.wmc(weights) > 0.0


# ---------------------------------------------------------------------------
# (b) SAT solver on the CNF of the ground theory
# ---------------------------------------------------------------------------


def theory_to_cnf(theory) -> tuple[list[list[int]], int]:
    """The clauses of ``theory`` as a CNF in DIMACS literals.

    Atom ``i`` (0-based position in ``theory.atoms``) is variable ``i + 1``. Formulas
    that are not clauses get auxiliary variables above ``len(theory.atoms)`` by a
    polarity-based (Plaisted-Greenbaum) encoding: the CNF is satisfiable together with a
    set of literals over the atoms exactly when the theory is, and every model of the CNF
    restricted to the atoms is a model of the theory. The number of models over *all*
    variables is not preserved; nothing here counts them.

    :returns: ``(clauses, number of variables)``.
    """
    index = {a: i + 1 for i, a in enumerate(theory.atoms)}
    counter = [len(theory.atoms)]
    clauses: list[list[int]] = []

    def nnf(f: Formula, positive: bool):
        if isinstance(f, Atom):
            v = index[f.name]
            return ("lit", v if positive else -v)
        if isinstance(f, Not):
            return nnf(f.arg, not positive)
        if isinstance(f, (And, Or)):
            conjunction = isinstance(f, And) == positive
            return ("and" if conjunction else "or", [nnf(sub, positive) for sub in f.args])
        raise TypeError(f"unknown formula type: {type(f).__name__}")

    def add(prefix: list[int], node) -> None:
        """Add clauses for ``(all guards hold) → node``; ``prefix`` holds the negated
        guards."""
        kind, payload = node
        if kind == "lit":
            clauses.append(prefix + [payload])
        elif kind == "and":
            for child in payload:
                add(prefix, child)
        else:
            literals: list[int] = []
            stack = list(payload)
            while stack:
                child_kind, child = stack.pop()
                if child_kind == "lit":
                    literals.append(child)
                elif child_kind == "or":
                    stack.extend(child)
                else:
                    counter[0] += 1
                    literals.append(counter[0])
                    add([-counter[0]], ("and", child))
            clauses.append(prefix + literals)

    for clause in theory.clauses:
        add([], nnf(clause, True))
    return clauses, counter[0]


class SatOracle(Oracle):
    """Decide a (partial) world with a SAT solver on the CNF of the ground theory.

    No circuit is built. One incremental solver holds the CNF; a world is a set of
    assumptions. With every atom assigned the answer is the clause check of
    :class:`ClauseOracle`; with some atoms left open it is satisfiability of the theory
    with the given literals (the ``projected`` and ``open world`` quantities of the
    module documentation).

    python-sat is an optional dependency (``pip install python-sat`` or
    ``pip install mowl-borg[nesy-sampling]``).

    :param theory: Any object with ``atoms`` and ``clauses``.
    :param solver: A python-sat solver name (default ``"minisat22"``).
    """

    partial = True

    def __init__(self, theory, solver: str = "minisat22", cache: bool = True):
        try:
            from pysat.solvers import Solver
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "SatOracle needs python-sat, an optional dependency of mOWL: "
                "pip install python-sat (or pip install mowl-borg[nesy-sampling])."
            ) from exc
        super().__init__(theory.atoms, cache=cache)
        self.cnf, self.num_vars = theory_to_cnf(theory)
        self._trivially_unsat = any(len(c) == 0 for c in self.cnf)
        self.solver_name = solver
        self._solver = Solver(name=solver,
                              bootstrap_with=[c for c in self.cnf if len(c) > 0])
        self._last: tuple[bytes, np.ndarray] | None = None
        self._witnesses: dict[bytes, np.ndarray] | None = {} if cache else None
        self._can_propagate = True
        self.propagations = 0

    def _assumptions(self, world: np.ndarray) -> list[int]:
        assigned = np.flatnonzero(world != UNASSIGNED)
        return np.where(world[assigned] == TRUE, assigned + 1, -(assigned + 1)).tolist()

    def _solve(self, world: np.ndarray):
        if self._trivially_unsat:
            return None
        if not self._solver.solve(assumptions=self._assumptions(world)):
            return None
        n = len(self.atoms)
        model = np.asarray(self._solver.get_model()[:n], dtype=np.int64)
        full = np.zeros(n, dtype=np.int8)
        full[np.abs(model[model > 0]) - 1] = 1
        return full

    def _consistent(self, world: np.ndarray) -> bool:
        model = self._solve(world)
        if model is not None:
            key = world.tobytes()
            self._last = (key, model)
            if self._witnesses is not None:
                self._witnesses[key] = model
        return model is not None

    def witness(self, world: np.ndarray):
        """A model of the theory that extends ``world``. The model found by the
        consistency call for the same world is reused (kept with the cache); otherwise
        this is one solver call, counted like the others."""
        world = np.asarray(world, dtype=np.int8)
        key = world.tobytes()
        if self._witnesses is not None and key in self._witnesses:
            return self._witnesses[key].copy()
        if self._last is not None and self._last[0] == key:
            return self._last[1].copy()
        self.queries += 1
        if self._cache is not None and self._cache.get(key) is False:
            return None
        start = time.perf_counter()
        model = self._solve(world)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        if self._cache is not None:
            self._cache[key] = model is not None
            if model is not None:
                self._witnesses[key] = model
        return model

    def propagate(self, world: np.ndarray):
        """The world extended by the literals unit propagation derives from it (sound;
        complete for the entailed atoms of a definite Horn theory, not in general), or
        ``None`` if propagation runs into a conflict. Not a solver call: counted in
        ``propagations``. Solvers without propagation return the world unchanged."""
        world = np.array(world, dtype=np.int8, copy=True)
        if self._trivially_unsat:
            return None
        if not self._can_propagate:
            return world
        try:
            status, literals = self._solver.propagate(assumptions=self._assumptions(world))
        except (NotImplementedError, AttributeError):
            self._can_propagate = False
            return world
        self.propagations += 1
        if not status:
            return None
        literals = np.asarray(literals, dtype=np.int64)
        literals = literals[np.abs(literals) <= len(self.atoms)]
        world[np.abs(literals) - 1] = literals > 0
        return world

    def stats(self) -> dict:
        return dict(super().stats(), propagations=self.propagations)

    def reset_stats(self) -> None:
        super().reset_stats()
        self.propagations = 0

    def clear_cache(self) -> None:
        super().clear_cache()
        if self._witnesses is not None:
            self._witnesses.clear()

    def dispose(self) -> None:
        if self._solver is not None:
            self._solver.delete()
            self._solver = None
