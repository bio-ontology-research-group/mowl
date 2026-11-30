"""Proof-based compilation: compile what a query depends on, not the whole ground theory.

The whole-theory route of :mod:`mowl.nesy` grounds an ontology over all individuals and
compiles the conjunction of all ground clauses into one circuit. This module holds the other
route. It works on a *ground Horn program* (rules ``head ← body₁, …, bodyₙ`` over atom
names, with the head ``"⊥"`` for integrity rules) and a set of *input atoms*, the atoms that
carry a probability (the outputs of a network). For a query it computes the **provenance**:
a formula over the input atoms only that is true exactly in the worlds (truth assignments
to the input atoms) in which the query is derived. For Horn programs the provenance is a
monotone DNF, a disjunction of *proofs*, each a conjunction of input atoms; the minimal
proofs are the justifications of the query. Only this formula is compiled.

Semantics (ProbLog / DeepProbLog): input atoms are independent Bernoulli variables, every
other atom is *determined*: it is true exactly when it is derived from the true input atoms
and the certain facts (least Herbrand model). The compiled circuit computes
``P(query is derived)``. Compare the whole-theory route, which treats *every* atom as a free
Bernoulli variable and computes ``P(the assignment is a model of the theory)`` (semantic
loss). See ``docs/source/nesy/proofs.rst`` for when the two coincide.

Parts, each replaceable on its own:

* a **source** of ground rules (any object with ``input_atoms``, ``certain_atoms``,
  ``ground_rules(goals)`` and, for the whole-theory route, ``ground_theory()``;
  :class:`HornSource` is the plain container, :class:`mowl.nesy.moose.MooseProofs` the
  EL++ one);
* a **compilation route** that turns a source and a query into formulas:
  :class:`WholeTheory`, :class:`Proofs` (exact), :class:`TopKProofs` (lower bound,
  Scallop style), and :class:`mowl.nesy.circuits.bounds.ProofBounds` (lower and upper);
* an **evaluation engine** that turns a formula into a differentiable function of the atom
  probabilities (default: SDD compilation and
  :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`);
* the training loop, which only sees :class:`CompiledQuery` (a function of probabilities)
  or :class:`QueryLoss`.

Cycles in the derivations (``A ⊑ B``, ``B ⊑ A``; transitive roles) are handled by computing
the provenance as a least fixpoint over sets of proofs, not by recursion over derivations:
a proof that goes round a cycle is a superset of a proof that does not and is absorbed.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Collection, Iterable, Mapping, Sequence

import torch

from .formula import And, Atom, Formula, Not, Or, atoms_in

FALSUM = "⊥"
"""Head of integrity rules: the atom that is derived exactly when the world is inconsistent."""

TRUE: Formula = And(())
FALSE: Formula = Or(())

Proof = frozenset
Rule = tuple  # (head: str, body: tuple[str, ...])


# ---------------------------------------------------------------------------
# Sets of proofs (monotone DNFs)
# ---------------------------------------------------------------------------


def minimise(proofs: Iterable[Proof]) -> list[Proof]:
    """Absorption: drop every proof that is a proper superset of another one. The result is
    the antichain of minimal proofs, the canonical form of a monotone DNF, shortest proofs
    first."""
    ordered = sorted(set(proofs), key=len)
    if ordered and not ordered[0]:
        return ordered[:1]                          # the empty proof absorbs all others
    if not ordered or len(ordered[-1]) == 1:
        return ordered                              # single atoms absorb nothing
    kept: list[Proof] = []
    # a subset q of p has all its atoms in p: index every kept proof under one of its atoms
    # and test only the kept proofs indexed under an atom of p
    by_atom: dict[str, list[Proof]] = defaultdict(list)
    for p in ordered:
        if len(p) > 1 and any(q <= p for a in p for q in by_atom.get(a, ())):
            continue
        kept.append(p)
        by_atom[next(iter(p))].append(p)
    return kept


def proof_probability(proof: Proof, weights: Mapping[str, float] | None) -> float:
    """Probability that all atoms of ``proof`` are true (atoms without a weight: 0.5)."""
    out = 1.0
    for a in proof:
        out *= 0.5 if weights is None else float(weights.get(a, 0.5))
    return out


def rank(proofs: Iterable[Proof], weights: Mapping[str, float] | None) -> list[Proof]:
    """Proofs from most to least probable. Ties are broken by size and then by the sorted
    atom names, so the order is total and a subset always comes before its supersets."""
    return sorted(proofs, key=lambda p: (-proof_probability(p, weights), len(p), sorted(p)))


class TooManyProofs(RuntimeError):
    """An atom has more minimal proofs than the limit given to :class:`Proofs`."""


@dataclass(frozen=True)
class Exact:
    """Keep all minimal proofs (raise :class:`TooManyProofs` beyond ``max_proofs``)."""
    max_proofs: int | None = None

    def __call__(self, proofs, weights):
        kept = minimise(proofs)
        if self.max_proofs is not None and len(kept) > self.max_proofs:
            raise TooManyProofs(
                f"more than {self.max_proofs} minimal proofs of one atom: use TopKProofs or "
                "ProofBounds, or raise max_proofs")
        return kept


@dataclass(frozen=True)
class KeepTopK:
    """Keep the ``k`` most probable minimal proofs (a subset: a lower bound)."""
    k: int

    def __call__(self, proofs, weights):
        kept = minimise(proofs)
        return kept if len(kept) <= self.k else rank(kept, weights)[:self.k]


Reducer = Callable[[Iterable[Proof], Mapping[str, float] | None], list]


# ---------------------------------------------------------------------------
# Relevance slicing and the provenance fixpoint
# ---------------------------------------------------------------------------


def relevant_rules(rules: Iterable[Rule], goals: Collection[str]) -> list[Rule]:
    """The rules a goal can depend on: backward reachability from ``goals`` over the rules
    (a rule is kept iff its head is reachable). Dropping the others changes no proof."""
    by_head: dict[str, list[Rule]] = defaultdict(list)
    for rule in rules:
        by_head[rule[0]].append(rule)
    seen, stack, out = set(goals), list(goals), []
    while stack:
        for rule in by_head.get(stack.pop(), ()):
            out.append(rule)
            for b in rule[1]:
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
    return out


def proof_sets(rules: Iterable[Rule], inputs: Collection[str], goals: Collection[str], *,
               certain: Collection[str] = (), reducer: Reducer | None = None,
               weights: Mapping[str, float] | None = None) -> dict[str, list[Proof]]:
    """Provenance of ``goals`` as sets of proofs over ``inputs``: the least fixpoint of

    ``proofs(f) = reduce( [{f}] if f is an input  ∪
    ⋃_{f ← b₁…bₙ} proofs(b₁) ⊗ … ⊗ proofs(bₙ) )``

    where ``⊗`` unions one proof of every body atom and atoms in ``certain`` have the empty
    proof (true). With the default reducer (:class:`Exact`, absorption only) the result is
    the set of all minimal proofs. The fixpoint is reached in finitely many steps also for
    cyclic rule sets: with :class:`Exact` the proof sets only grow as monotone DNFs; with
    :class:`KeepTopK` they improve in a fixed total order of proofs; with
    :class:`mowl.nesy.circuits.bounds.Relax` they only get weaker.

    :param rules: Ground rules ``(head, body)``; ``body`` a tuple of atom names.
    :param inputs: The probabilistic atoms. An input atom may also be the head of rules.
    :param goals: Atoms whose proofs are returned (only rules they depend on are used).
    :param certain: Atoms that are true in every world (for example the ABox).
    :param reducer: What to keep of a set of proofs (see above).
    :param weights: Probabilities of the input atoms, for reducers that rank proofs.
    :returns: For every goal its list of proofs (empty: never derived; ``[frozenset()]``:
        always derived).
    """
    reducer = reducer or Exact()
    rules = relevant_rules(rules, goals)
    certain = set(certain)
    empty = Proof()
    dnf: dict[str, list[Proof]] = {a: [Proof((a,))] for a in inputs}
    dnf.update({a: [empty] for a in certain})

    if isinstance(reducer, Exact):
        # The set of minimal proofs does not depend on the order of evaluation, so every
        # atom is computed once, after the atoms it depends on; only the rules inside a
        # cycle of derivations need the fixpoint iteration below.
        # A rule with its head in its body adds no minimal proof.
        rules = [rule for rule in rules if rule[0] not in rule[1]]
        by_head: dict[str, list[int]] = defaultdict(list)
        for i, (head, _) in enumerate(rules):
            by_head[head].append(i)

        def update(head) -> bool:
            """Proofs of ``head`` from the current proofs of its rule bodies."""
            old = dnf.get(head)
            if old == [empty]:
                return False
            found = set(old or ())
            before = len(found)
            for i in by_head[head]:
                found.update(_product(rules[i][1], dnf))
            if len(found) == before:
                return False
            new = reducer(found, weights)
            if old is not None and set(new) == set(old):
                return False
            dnf[head] = new
            return True

        for component in _components(rules, by_head):
            if len(component) == 1:
                update(component[0])
                continue
            changed = True                          # a cycle: rounds until nothing changes
            while changed:
                changed = False
                for head in component:
                    changed = update(head) or changed
        return {g: list(dnf.get(g, [])) for g in goals}
    _iterate(range(len(rules)), rules, dnf, reducer, weights)
    return {g: list(dnf.get(g, [])) for g in goals}


def _product(body, dnf) -> list[Proof]:
    """The proofs of a rule body: one proof of every body atom, united ([] if some body atom
    has no proof)."""
    if any(b not in dnf for b in body):
        return []
    if len(body) == 1:
        return dnf[body[0]]
    product = [Proof()]
    for b in body:
        product = minimise(p | q for p in product for q in dnf[b])
    return product


def _components(rules, by_head) -> list[list[str]]:
    """Strongly connected components of the atoms that are heads of rules, under "the head
    depends on the body atoms", each component after the components it depends on (Tarjan,
    without recursion)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set = set()
    stack: list[str] = []
    out: list[list[str]] = []
    for root in by_head:
        if root in index:
            continue
        work = [(root, iter([b for i in by_head[root] for b in rules[i][1]]))]
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, successors = work[-1]
            advanced = False
            for b in successors:
                if b not in by_head:
                    continue                        # an input or underivable atom
                if b not in index:
                    index[b] = low[b] = len(index)
                    stack.append(b)
                    on_stack.add(b)
                    work.append((b, iter([c for i in by_head[b] for c in rules[i][1]])))
                    advanced = True
                    break
                if b in on_stack:
                    low[node] = min(low[node], index[b])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    a = stack.pop()
                    on_stack.discard(a)
                    component.append(a)
                    if a == node:
                        break
                out.append(component)
    return out


def _iterate(selected, rules, dnf, reducer, weights) -> None:
    """Fixpoint iteration over the rules ``selected`` (indices into ``rules``); the proofs
    of the atoms that no selected rule derives are taken as final."""
    empty = Proof()
    selected = list(selected)
    by_body: dict[str, list[int]] = defaultdict(list)
    for i in selected:
        for b in set(rules[i][1]):
            by_body[b].append(i)
    queue = deque(selected)
    queued = dict.fromkeys(selected, True)
    while queue:
        i = queue.popleft()
        queued[i] = False
        head, body = rules[i]
        old = dnf.get(head)
        if old is not None and old == [empty]:
            continue                                # already true in every world
        if any(b not in dnf for b in body):
            continue                                # some body atom has no proof (yet)
        product = [empty]
        for b in body:
            product = minimise(p | q for p in product for q in dnf[b])
        new = reducer((old or []) + product, weights)
        if old is None or set(new) != set(old):
            dnf[head] = new
            for j in by_body.get(head, ()):
                if not queued[j]:
                    queued[j] = True
                    queue.append(j)


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def dnf_formula(proofs: Iterable[Proof]) -> Formula:
    """The disjunction of the conjunctions of the atoms of each proof."""
    proofs = list(proofs)
    if any(len(p) == 0 for p in proofs):
        return TRUE
    terms = []
    for p in sorted(proofs, key=lambda p: (len(p), sorted(p))):
        atoms = tuple(Atom(a) for a in sorted(p))
        terms.append(atoms[0] if len(atoms) == 1 else And(atoms))
    return terms[0] if len(terms) == 1 else Or(tuple(terms))


def substitute(query: Formula, positive: Mapping[str, Formula],
               negative: Mapping[str, Formula] | None = None) -> Formula:
    """Replace every atom of ``query`` by a formula: by ``positive[atom]`` where the atom
    occurs under an even number of negations and by ``negative[atom]`` (default: the same)
    where it occurs under an odd number. With lower bounds as ``positive`` and upper bounds
    as ``negative`` the result is a lower bound of the query, and the other way round."""
    negative = positive if negative is None else negative

    def walk(f: Formula, pos: bool) -> Formula:
        if isinstance(f, Atom):
            return (positive if pos else negative)[f.name]
        if isinstance(f, Not):
            return Not(walk(f.arg, not pos))
        if isinstance(f, And):
            return And(tuple(walk(g, pos) for g in f.args))
        if isinstance(f, Or):
            return Or(tuple(walk(g, pos) for g in f.args))
        raise TypeError(f"unknown formula type: {type(f).__name__}")

    return walk(query, True)


def evaluate(formula: Formula, world: Mapping[str, bool] | Collection[str]) -> bool:
    """Truth value of ``formula`` in ``world`` (a dict atom to bool, or the set of true
    atoms)."""
    if isinstance(formula, Atom):
        return bool(world[formula.name]) if isinstance(world, Mapping) else formula.name in world
    if isinstance(formula, Not):
        return not evaluate(formula.arg, world)
    if isinstance(formula, And):
        return all(evaluate(f, world) for f in formula.args)
    if isinstance(formula, Or):
        return any(evaluate(f, world) for f in formula.args)
    raise TypeError(f"unknown formula type: {type(formula).__name__}")


def as_formula(query) -> Formula:
    """A query as a formula: an atom name becomes :class:`Atom`, a formula is returned."""
    return Atom(query) if isinstance(query, str) else query


# ---------------------------------------------------------------------------
# Sources and routes
# ---------------------------------------------------------------------------


@dataclass
class HornSource:
    """A ground Horn program with probabilistic input atoms: the plain container of what a
    compilation route needs. Any object with these attributes and methods is a source.

    :param rules: Ground rules ``(head, body)``; the head :data:`FALSUM` for integrity rules.
    :param input_atoms: The probabilistic atoms, in the order of the probability vectors.
    :param certain_atoms: Atoms true in every world.
    :param theory: For the whole-theory route only: an object with ``atoms`` and ``clauses``.
    """

    rules: list
    input_atoms: list
    certain_atoms: list = field(default_factory=list)
    theory: object = None

    def ground_rules(self, goals: Collection[str]) -> list:
        return relevant_rules(self.rules, goals)

    def ground_theory(self):
        if self.theory is None:
            raise ValueError("this source has no whole ground theory")
        return self.theory


@dataclass
class QueryFormulas:
    """What a compilation route hands to an evaluation engine.

    :param atoms: The atoms the formulas are over, in the order of the probability vector
        the compiled query expects (the source's input atoms for the proof routes, all
        ground atoms for the whole-theory route).
    :param lower: A formula that implies the exact one (the exact one if ``exact``).
    :param upper: A formula implied by the exact one, or ``None`` if the route has none.
    :param exact: Whether ``lower`` (and ``upper``) is the exact formula.
    :param semantics: ``"proofs"`` (probability that the query is derived; only input atoms
        are random) or ``"models"`` (probability that the assignment to all atoms is a model
        of the theory and satisfies the query).
    :param stats: Sizes: ground rules used, proofs per goal, and so on.
    """

    atoms: list
    lower: Formula
    upper: Formula | None
    exact: bool
    semantics: str = "proofs"
    stats: dict = field(default_factory=dict)


def _weights_dict(source, weights) -> Mapping[str, float] | None:
    if weights is None or isinstance(weights, Mapping):
        return weights
    values = torch.as_tensor(weights).detach().reshape(-1).tolist()
    if len(values) != len(source.input_atoms):
        raise ValueError(f"expected {len(source.input_atoms)} weights, got {len(values)}")
    return dict(zip(source.input_atoms, values))


class _ProofRoute:
    """Shared code of the proof-based routes."""

    def _reducers(self):                 # (lower reducer, upper reducer or None)
        raise NotImplementedError

    scope = "fact"

    def formulas(self, source, query, weights=None) -> QueryFormulas:
        query = as_formula(query)
        goals = sorted(atoms_in(query))
        weights = _weights_dict(source, weights)
        rules = list(source.ground_rules(goals))
        lower_reducer, upper_reducer = self._reducers()
        kwargs = dict(certain=source.certain_atoms, weights=weights)
        stats = {"ground_rules": len(rules), "input_atoms": len(source.input_atoms)}
        if self.scope == "query":
            exact = proof_sets(rules, source.input_atoms, goals, **kwargs)
            lower = {g: lower_reducer(ps, weights) for g, ps in exact.items()}
            upper = (None if upper_reducer is None else
                     {g: upper_reducer(ps, weights) for g, ps in exact.items()})
            stats["minimal_proofs"] = {g: len(ps) for g, ps in exact.items()}
        else:
            lower = proof_sets(rules, source.input_atoms, goals, reducer=lower_reducer, **kwargs)
            upper = (None if upper_reducer is None else
                     proof_sets(rules, source.input_atoms, goals, reducer=upper_reducer,
                                **kwargs))
        stats["proofs"] = {g: len(ps) for g, ps in lower.items()}
        lo = {g: dnf_formula(ps) for g, ps in lower.items()}
        is_exact = isinstance(lower_reducer, Exact)
        if upper is None:
            # Without upper proof sets a lower bound exists only if no goal is negated.
            if not is_exact and _has_negative_atom(query):
                raise ValueError("a query with negated atoms needs a route with lower and "
                                 "upper bounds (ProofBounds) or the exact route (Proofs)")
            return QueryFormulas(list(source.input_atoms), substitute(query, lo),
                                 substitute(query, lo) if is_exact else None, is_exact,
                                 "proofs", stats)
        stats["upper_terms"] = {g: len(ps) for g, ps in upper.items()}
        up = {g: dnf_formula(ps) for g, ps in upper.items()}
        same = all(set(lower[g]) == set(upper[g]) for g in goals)
        return QueryFormulas(list(source.input_atoms), substitute(query, lo, up),
                             substitute(query, up, lo), same, "proofs", stats)


def _has_negative_atom(f: Formula, pos: bool = True) -> bool:
    if isinstance(f, Atom):
        return not pos
    if isinstance(f, Not):
        return _has_negative_atom(f.arg, not pos)
    return any(_has_negative_atom(g, pos) for g in f.args)


@dataclass(frozen=True)
class Proofs(_ProofRoute):
    """Exact proof-based route: all minimal proofs of every atom of the query.

    :param max_proofs: Give up with :class:`TooManyProofs` when some atom has more minimal
        proofs than this (their number can grow exponentially, for example with the paths
        of a transitive role). Default: no limit.
    """

    max_proofs: int | None = None

    def _reducers(self):
        return Exact(self.max_proofs), None


@dataclass(frozen=True)
class TopKProofs(_ProofRoute):
    """The ``k`` most probable proofs under the current probabilities (a lower bound).

    :param k: Number of proofs kept.
    :param scope: ``"fact"`` keeps ``k`` proofs of *every* derived atom during the fixpoint
        (Scallop's top-k provenance; nothing larger is ever built, but the ``k`` proofs of
        the query need not be its ``k`` most probable ones, and the value need not grow
        with ``k``). ``"query"`` computes all minimal proofs and keeps the ``k`` most
        probable ones of each query atom (exactly the top ``k``; monotone in ``k``; as
        expensive to enumerate as the exact route, only the circuit is smaller).

    Both are sets of genuine proofs, so the probability is a lower bound of the exact one,
    and both equal the exact route once ``k`` is at least the number of minimal proofs of
    every atom involved. The choice depends on the probabilities: recompile when they have
    moved (:meth:`CompiledQuery` is built for fixed ``weights``).
    """

    k: int
    scope: str = "fact"

    def __post_init__(self):
        if self.k < 1:
            raise ValueError("k must be at least 1")
        if self.scope not in ("fact", "query"):
            raise ValueError("scope is 'fact' or 'query'")

    def _reducers(self):
        return KeepTopK(self.k), None


@dataclass(frozen=True)
class WholeTheory:
    """The route of the existing entry points: the conjunction of all ground clauses (and
    of the query, if any) over *all* ground atoms. The value is the probability that an
    independent assignment to all atoms is a model of the theory and satisfies the query
    (semantic loss semantics); :data:`FALSUM` in the query is false."""

    def formulas(self, source, query=None, weights=None) -> QueryFormulas:
        theory = source.ground_theory()
        clauses = list(theory.clauses)
        if query is not None:
            query = as_formula(query)
            names = set(theory.atoms)
            mapping = {a: (FALSE if a == FALSUM else Atom(a)) for a in atoms_in(query)}
            missing = [a for a in mapping if a != FALSUM and a not in names]
            if missing:
                raise KeyError(f"query atoms not in the ground theory: {missing}")
            clauses.append(substitute(query, mapping))
        formula = clauses[0] if len(clauses) == 1 else And(tuple(clauses))
        return QueryFormulas(list(theory.atoms), formula, formula, True, "models",
                             {"clauses": len(theory.clauses), "atoms": len(theory.atoms)})


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class _Theory:
    atoms: list
    clauses: list


def sdd_engine(theory):
    """Default evaluation engine: compile to an SDD (PySDD) and count with
    :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`. An engine is any callable that takes an
    object with ``atoms`` and ``clauses`` and returns a callable from a ``(..., n_atoms)``
    tensor of probabilities to a ``(...)`` tensor."""
    from .circuit import compile_theory
    from .wmc_layer import WmcLayer
    return WmcLayer(compile_theory(theory))


class _Evaluator:
    """One formula over a subset of the atoms of a probability vector."""

    def __init__(self, formula: Formula, atom_order: Sequence[str], engine):
        used = atoms_in(formula)
        self.atoms = [a for a in atom_order if a in used]
        missing = used - set(self.atoms)
        if missing:
            raise KeyError(f"formula atoms without a probability: {sorted(missing)}")
        self.index = torch.tensor([i for i, a in enumerate(atom_order) if a in used],
                                  dtype=torch.long)
        if self.atoms:
            self.constant = None
            self.layer = engine(_Theory(self.atoms, [formula]))
        else:                                       # nothing to compile
            self.constant = 1.0 if evaluate(formula, {}) else 0.0
            self.layer = None

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        if self.layer is None:
            return probs.sum(dim=-1) * 0.0 + self.constant
        return self.layer(probs.index_select(-1, self.index.to(probs.device)))

    def size(self):
        circuit = getattr(self.layer, "circuit", None)
        return 0 if circuit is None else circuit.size()


@dataclass
class GradientBounds:
    """Gradients of a lower/upper pair of circuits and the interval they give for the
    gradient of the exact probability (Dierckx, Dubray and Nijssen, IJCAI 2025, Theorem 1
    and Corollary 1). All tensors have the shape of the probability vector.

    :param lower: Gradient of the lower-bound probability.
    :param upper: Gradient of the upper-bound probability.
    :param low: Lower end of the interval that contains the exact gradient.
    :param high: Upper end.
    :param mean: ``(lower + upper) / 2``, the gradient that is used for learning.
    :param radius: ``|exact - mean| <= radius``.
    """

    lower: torch.Tensor
    upper: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    mean: torch.Tensor
    radius: torch.Tensor


class CompiledQuery:
    """A query compiled along some route: a differentiable function of atom probabilities.

    :param formulas: The output of a route.
    :param atom_order: Names of the columns of the probability vectors (default:
        ``formulas.atoms``).
    :param engine: Evaluation engine (default :func:`sdd_engine`).

    Calling it with a ``(..., n_atoms)`` tensor gives the probability: the exact one for an
    exact route, the lower bound for a top-k route, the midpoint of the bounds for a route
    with lower and upper bounds.
    """

    def __init__(self, formulas: QueryFormulas, atom_order: Sequence[str] | None = None,
                 engine=sdd_engine):
        self.formulas = formulas
        self.atoms = list(formulas.atoms if atom_order is None else atom_order)
        self._lower = _Evaluator(formulas.lower, self.atoms, engine)
        if formulas.upper is None:
            self._upper = None
        elif formulas.exact:
            self._upper = self._lower
        else:
            self._upper = _Evaluator(formulas.upper, self.atoms, engine)

    @property
    def exact(self) -> bool:
        return self.formulas.exact

    @property
    def has_upper(self) -> bool:
        return self._upper is not None

    def lower(self, probs: torch.Tensor) -> torch.Tensor:
        """Lower bound of the probability (the exact value if :attr:`exact`)."""
        return self._lower(probs)

    def upper(self, probs: torch.Tensor) -> torch.Tensor:
        """Upper bound of the probability (the exact value if :attr:`exact`)."""
        if self._upper is None:
            raise ValueError("this route has no upper bound (use ProofBounds)")
        return self._upper(probs)

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        if self._upper is None or self._upper is self._lower:
            return self._lower(probs)
        return 0.5 * (self._lower(probs) + self._upper(probs))

    def gap(self, probs: torch.Tensor) -> torch.Tensor:
        """``upper - lower``: how loose the approximation is at ``probs`` (0 if exact)."""
        return self.upper(probs) - self.lower(probs)

    def gradient_bounds(self, probs: torch.Tensor) -> GradientBounds:
        """The interval that contains the gradient of the exact probability with respect to
        every atom probability, from the gradients of the two bounds and their gap. For
        every atom with probability ``w``, lower gradient ``l``, upper gradient ``u`` and
        gap ``g``: ``(1-w) l + w u - g  <=  exact  <=  w l + (1-w) u + g``."""
        p = probs.detach().clone().requires_grad_(True)
        lb, ub = self.lower(p), self.upper(p)
        g_lb, = torch.autograd.grad(lb.sum(), p, retain_graph=True, allow_unused=True)
        g_ub, = torch.autograd.grad(ub.sum(), p, allow_unused=True)
        g_lb = torch.zeros_like(p) if g_lb is None else g_lb
        g_ub = torch.zeros_like(p) if g_ub is None else g_ub
        w = p.detach()
        gap = (ub - lb).detach().unsqueeze(-1)
        low = (1 - w) * g_lb + w * g_ub - gap
        high = w * g_lb + (1 - w) * g_ub + gap
        return GradientBounds(g_lb, g_ub, low, high, 0.5 * (g_lb + g_ub), 0.5 * (high - low))

    def size(self) -> dict:
        """Circuit sizes (nodes; 0 for a constant) and number of atoms compiled."""
        out = {"lower_nodes": self._lower.size(), "lower_atoms": len(self._lower.atoms)}
        if self._upper is not None and self._upper is not self._lower:
            out.update(upper_nodes=self._upper.size(), upper_atoms=len(self._upper.atoms))
        return out


def compile_query(source, query, route=None, weights=None, engine=sdd_engine) -> CompiledQuery:
    """Compile ``query`` (an atom name or a formula over atom names, :data:`FALSUM`
    included) against ``source`` along ``route`` (default :class:`Proofs`)."""
    route = Proofs() if route is None else route
    return CompiledQuery(route.formulas(source, query, weights), engine=engine)


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """``log(1 - exp(x))`` for ``x <= 0``, stable at both ends."""
    return torch.where(x > -0.6931471805599453, torch.log(-torch.expm1(x)),
                       torch.log1p(-torch.exp(x)))


class QueryBatch:
    """Many atom queries of one source, compiled and evaluated together.

    A query whose minimal proofs share no atom needs no circuit: its proofs are independent
    events, so ``P(query) = 1 - ∏_proofs (1 - ∏_atoms p)`` exactly. This is the case for
    every query all of whose proofs are single atoms, for example "x is an instance of C"
    in a class hierarchy with probabilistic assertions for all classes (the proofs are the
    assertions of the subclasses of C). All such queries are evaluated in one pair of sparse
    matrix products, in log space, for a whole batch of probability vectors. The remaining
    queries are compiled one by one with ``engine``.

    :param atom_order: Names of the columns of the probability vectors.
    :param goals: The query atoms; the columns of the result.
    :param proofs: For every goal its minimal proofs (the output of :func:`proof_sets`).
    :param engine: Evaluation engine for the queries that need a circuit.
    :ivar closed_form: Indices of the goals evaluated in closed form.
    :ivar compiled: Indices of the goals with a circuit.
    """

    def __init__(self, atom_order: Sequence[str], goals: Sequence[str],
                 proofs: Mapping[str, Sequence[Proof]], engine=sdd_engine):
        self.atoms = list(atom_order)
        self.goals = list(goals)
        column = {a: i for i, a in enumerate(self.atoms)}
        terms: dict[Proof, int] = {}
        term_atom: tuple[list, list] = ([], [])
        goal_term: tuple[list, list] = ([], [])
        self.always: list[int] = []
        self.never: list[int] = []
        self.closed_form: list[int] = []
        self.compiled: list[int] = []
        self._evaluators: list[_Evaluator] = []
        for g, goal in enumerate(self.goals):
            found = proofs[goal]
            if not found:
                self.never.append(g)
            elif any(len(p) == 0 for p in found):
                self.always.append(g)
            elif sum(len(p) for p in found) == len(frozenset().union(*found)):
                row = len(self.closed_form)
                self.closed_form.append(g)
                for p in found:
                    t = terms.get(p)
                    if t is None:
                        t = terms[p] = len(terms)
                        term_atom[0].extend([t] * len(p))
                        term_atom[1].extend(column[a] for a in p)
                    goal_term[0].append(row)
                    goal_term[1].append(t)
            else:
                self.compiled.append(g)
                self._evaluators.append(_Evaluator(dnf_formula(found), self.atoms, engine))
        self._unit = all(len(p) == 1 for p in terms)
        self._shapes = (len(self.closed_form), len(terms), len(self.atoms))
        self._term_atom = torch.tensor(term_atom, dtype=torch.long).reshape(2, -1)
        self._goal_term = torch.tensor(goal_term, dtype=torch.long).reshape(2, -1)
        self._matrices: dict = {}

    def _on(self, device, dtype):
        key = (str(device), dtype)
        if key not in self._matrices:
            n_goals, n_terms, n_atoms = self._shapes

            def sparse(index, shape):
                values = torch.ones(index.shape[1], dtype=dtype, device=device)
                return torch.sparse_coo_tensor(index.to(device), values, shape).coalesce()

            term_atom, goal_term = self._term_atom, self._goal_term
            if self._unit:                          # one matrix: goals x atoms
                atom_of_term = torch.empty(n_terms, dtype=torch.long)
                atom_of_term[term_atom[0]] = term_atom[1]
                index = torch.stack([goal_term[0], atom_of_term[goal_term[1]]])
                self._matrices[key] = (None, sparse(index, (n_goals, n_atoms)))
            else:
                self._matrices[key] = (sparse(term_atom, (n_terms, n_atoms)),
                                       sparse(goal_term, (n_goals, n_terms)))
        return self._matrices[key]

    def log_complement(self, probs: torch.Tensor) -> torch.Tensor:
        """``log P(goal is not derived)``, shape ``(..., n_goals)``. Probabilities are
        clamped to ``[tiny, 1 - eps]`` of the dtype before taking logarithms."""
        lead = probs.shape[:-1]
        flat = probs.reshape(-1, probs.shape[-1])
        info = torch.finfo(flat.dtype)
        out = flat.new_zeros((flat.shape[0], len(self.goals)))
        if self.always:
            out[:, self.always] = -float("inf")
        if self.closed_form:
            p = flat.clamp(info.tiny, 1 - info.eps).transpose(0, 1)      # atoms x batch
            term_atom, last = self._on(flat.device, flat.dtype)
            if term_atom is None:
                values = torch.sparse.mm(last, torch.log1p(-p))
            else:
                values = torch.sparse.mm(last, _log1mexp(torch.sparse.mm(term_atom,
                                                                         torch.log(p))))
            index = torch.tensor(self.closed_form, device=flat.device)
            out = out.index_copy(1, index, values.transpose(0, 1))
        if self.compiled:
            values = torch.stack([torch.log1p(-e(flat).clamp(max=1 - info.eps))
                                  for e in self._evaluators], dim=1)
            index = torch.tensor(self.compiled, device=flat.device)
            out = out.index_copy(1, index, values)
        return out.reshape(*lead, len(self.goals))

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        """``P(goal is derived)``, shape ``(..., n_goals)``."""
        return -torch.expm1(self.log_complement(probs))

    def log_prob(self, probs: torch.Tensor) -> torch.Tensor:
        """``log P(goal is derived)``, shape ``(..., n_goals)``."""
        return _log1mexp(self.log_complement(probs))

    def size(self) -> dict:
        """Sizes: goals by kind, distinct proofs and matrix entries of the closed-form
        part, total circuit size of the compiled part."""
        return {"closed_form": len(self.closed_form), "compiled": len(self.compiled),
                "always": len(self.always), "never": len(self.never),
                "proofs": self._shapes[1], "entries": int(self._goal_term.shape[1]),
                "circuit_size": sum(e.size() for e in self._evaluators)}


def compile_many(source, goals: Sequence[str], route=None, engine=sdd_engine) -> QueryBatch:
    """Compile the atom queries ``goals`` against ``source`` together: one grounding and one
    provenance computation for all of them (exact proofs; ``route`` may be a
    :class:`Proofs` with a proof limit)."""
    route = Proofs() if route is None else route
    if not isinstance(route, Proofs):
        raise ValueError("compile_many supports the exact route (Proofs) only")
    goals = list(goals)
    rules = list(source.ground_rules(goals))
    found = proof_sets(rules, source.input_atoms, goals, certain=source.certain_atoms,
                       reducer=Exact(route.max_proofs))
    return QueryBatch(source.input_atoms, goals, found, engine)


@dataclass
class QueryLoss:
    """``-log P(query)`` averaged over the batch, as a training component.

    :param query: A :class:`CompiledQuery`.
    :param mode: What to do when the query has a lower and an upper bound: ``"separate"``
        (default) treats the two circuits as two training instances,
        ``-(log lower + log upper) / 2`` (Dierckx et al., equation 6); ``"mid"`` is
        ``-log((lower + upper) / 2)``; ``"lower"`` and ``"upper"`` use one bound. Without an
        upper bound, and for an exact query, it is ``-log`` of the value.
    """

    query: CompiledQuery
    mode: str = "separate"

    def __call__(self, probs: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(probs.dtype).tiny
        q = self.query

        def nll(x):
            return -torch.log(x.clamp_min(eps))

        if not q.has_upper or q.exact or self.mode == "lower":
            return nll(q.lower(probs)).mean()
        if self.mode == "upper":
            return nll(q.upper(probs)).mean()
        if self.mode == "mid":
            return nll(q(probs)).mean()
        if self.mode == "separate":
            return 0.5 * (nll(q.lower(probs)) + nll(q.upper(probs))).mean()
        raise ValueError(f"unknown mode: {self.mode}")
