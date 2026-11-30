"""Proof-based compilation for Moose: compile only what a query depends on.

:func:`mowl.nesy.moose.compile_axioms` grounds the Horn program over all individuals (one
atom per class and individual, one per role and ordered pair) and compiles the whole ground
theory. :class:`MooseProofs` is the other route for the same Horn program:

1. **Slice before grounding.** From the query, walk the schematic Horn rules backwards to
   the class and role names it can depend on, and the role assertions forwards to the
   individuals it can depend on; drop every rule and assertion outside.
2. **Ground by forward chaining.** Saturate the remaining assertions (all input atoms
   taken as true) under the Horn rules and record every rule instance that fires. Only
   atoms that can be derived at all are ever created.
3. **Provenance.** Hand the recorded instances to a compilation route of
   :mod:`mowl.nesy.circuits.provenance` (exact proofs, top-k proofs, lower and upper
   bounds), which gives the query a formula over the input atoms only, and compile that.

The probability computed is ``P(query is derived)`` when the input atoms are independent
and all other atoms are determined by derivation (see
:mod:`mowl.nesy.circuits.provenance` and the documentation page for how this relates to
the probability of the whole theory). The Horn program is the one of
:mod:`mowl.nesy.moose.horn`, so what is derivable is exactly what the whole ground theory
entails, with the same documented incompleteness (role chains through an anonymous
successor).

Assertions are written as tuples: ``(class, individual)`` and ``(role, subject, object)``.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Collection, Iterable, Sequence

from mowl.nesy.circuits.formula import And, Atom, Formula, Not, Or
from mowl.nesy.circuits.provenance import (FALSE, FALSUM, TRUE, CompiledQuery, Proofs,
                                           as_formula, compile_query, sdd_engine,
                                           compile_many)

from .axioms import BOTTOM, NF1, TOP, Axiom
from .completion import Completion
from .domain import Domain, concept_atom, role_atom
from .ground_horn import ground
from .horn import HornProgram, to_horn

assert FALSUM == BOTTOM


class _WholeTheory:
    def __init__(self, atoms, clauses):
        self.atoms, self.clauses = atoms, clauses


def _name(fact) -> str:
    if fact == BOTTOM:
        return FALSUM
    return concept_atom(*fact) if len(fact) == 2 else role_atom(*fact)


class _Rules:
    """The schematic Horn program restricted to a set of predicates, indexed for forward
    chaining. Predicates are ``("c", class)``, ``("r", role)`` and ``⊥``."""

    def __init__(self, program: HornProgram, predicates=None):
        def ok(pred):
            return predicates is None or pred in predicates

        self.facts = []                       # heads of ⊤ ⊑ B
        self.always_inconsistent = False
        self.def_by_body = defaultdict(list)  # class -> [(head, body)]
        self.int_by_body = defaultdict(list)  # class -> [body]
        self.ex_by_role = defaultdict(list)   # role -> [(filler, sup)]
        self.ex_by_filler = defaultdict(list)  # class -> [(role, sup)]
        self.inc_by_sub = defaultdict(list)   # role -> [super-role]
        self.chain_by_r1 = defaultdict(list)  # role -> [(r2, sup)]
        self.chain_by_r2 = defaultdict(list)  # role -> [(r1, sup)]
        for clause in program.definite:
            if not ok(("c", clause.head)):
                continue
            body = tuple(sorted(clause.body))
            if not body:
                self.facts.append(clause.head)
            for b in body:
                self.def_by_body[b].append((clause.head, body))
        if ok(BOTTOM):
            for clause in program.integrity:
                body = tuple(sorted(clause.body))
                if not body:
                    self.always_inconsistent = True
                for b in body:
                    self.int_by_body[b].append(body)
        for ex in program.exists_left:
            if ex.sup == TOP or ex.filler == BOTTOM:
                continue
            if not ok(BOTTOM if ex.sup == BOTTOM else ("c", ex.sup)):
                continue
            self.ex_by_role[ex.role].append((ex.filler, ex.sup))
            if ex.filler != TOP:
                self.ex_by_filler[ex.filler].append((ex.role, ex.sup))
        for sub, sup in program.role_inclusions:
            if ok(("r", sup)) and sub != sup:
                self.inc_by_sub[sub].append(sup)
        for r1, r2, sup in program.role_chains:
            if ok(("r", sup)):
                self.chain_by_r1[r1].append((r2, sup))
                self.chain_by_r2[r2].append((r1, sup))


def _relevant_predicates(program: HornProgram, goals) -> set:
    """Backward reachability from the goal predicates over the schematic rules."""
    deps = defaultdict(set)
    for clause in program.definite:
        deps[("c", clause.head)].update(("c", b) for b in clause.body)
    for clause in program.integrity:
        deps[BOTTOM].update(("c", b) for b in clause.body)
    for ex in program.exists_left:
        head = BOTTOM if ex.sup == BOTTOM else ("c", ex.sup)
        deps[head].add(("r", ex.role))
        if ex.filler != TOP:
            deps[head].add(("c", ex.filler))
    for sub, sup in program.role_inclusions:
        deps[("r", sup)].add(("r", sub))
    for r1, r2, sup in program.role_chains:
        deps[("r", sup)].update((("r", r1), ("r", r2)))
    seen, stack = set(goals), list(goals)
    while stack:
        for p in deps.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def _chase(rules: _Rules, base: Iterable, individuals: Iterable[str], record: bool):
    """Forward chaining from the assertions ``base``. Returns the set of derived facts and,
    if ``record``, the set of rule instances ``(head, body)`` that fired."""
    known, queue, instances = set(), deque(), set()
    concepts_of = defaultdict(set)
    out, inn = defaultdict(set), defaultdict(set)

    def add(head, body):
        if record:
            instances.add((head, body))
        if head not in known:
            known.add(head)
            queue.append(head)

    for fact in base:
        if fact not in known:
            known.add(fact)
            queue.append(fact)
    for head in rules.facts:
        for a in individuals:
            add((head, a), ())
    if rules.always_inconsistent:
        add(BOTTOM, ())

    while queue:
        fact = queue.popleft()
        if fact == BOTTOM:
            continue
        if len(fact) == 2:
            c, a = fact
            mine = concepts_of[a]
            mine.add(c)
            for head, body in rules.def_by_body.get(c, ()):
                if all(b in mine for b in body):
                    add((head, a), tuple((b, a) for b in body))
            for body in rules.int_by_body.get(c, ()):
                if all(b in mine for b in body):
                    add(BOTTOM, tuple((b, a) for b in body))
            for role, sup in rules.ex_by_filler.get(c, ()):
                for s in inn.get((role, a), ()):
                    add(BOTTOM if sup == BOTTOM else (sup, s), ((role, s, a), fact))
        else:
            r, a, b = fact
            out[(r, a)].add(b)
            inn[(r, b)].add(a)
            for filler, sup in rules.ex_by_role.get(r, ()):
                head = BOTTOM if sup == BOTTOM else (sup, a)
                if filler == TOP:
                    add(head, (fact,))
                elif filler in concepts_of.get(b, ()):
                    add(head, (fact, (filler, b)))
            for sup in rules.inc_by_sub.get(r, ()):
                add((sup, a, b), (fact,))
            for r2, sup in rules.chain_by_r1.get(r, ()):
                for c in list(out.get((r2, b), ())):
                    add((sup, a, c), (fact, (r2, b, c)))
            for r1, sup in rules.chain_by_r2.get(r, ()):
                for z in list(inn.get((r1, a), ())):
                    add((sup, z, b), ((r1, z, a), fact))
    return known, instances


class MooseProofs:
    """An EL++ ontology with probabilistic assertions, as a source for the proof-based
    compilation routes (and for the whole-theory route, for comparison).

    :param axioms: Normalised axioms (:mod:`mowl.nesy.moose.axioms`).
    :param inputs: The probabilistic assertions, tuples ``(class, individual)`` or
        ``(role, subject, object)``. Their order is the order of the probability vectors.
    :param abox: Certain assertions (same form).
    :param individuals: Further individuals of the domain (they matter for ``⊤ ⊑ B`` and
        for the whole-theory route).
    :param slicing: Restrict rules and assertions to what the query can depend on before
        grounding (default). ``False`` grounds everything derivable; the answers are the
        same.
    """

    def __init__(self, axioms: Iterable[Axiom], inputs: Sequence[tuple],
                 abox: Iterable[tuple] = (), individuals: Iterable[str] = (),
                 slicing: bool = True, _saturated=None):
        self.axioms = list(axioms)
        if _saturated is None:
            self.completion = Completion(self.axioms).saturate()
            self.program = to_horn(self.completion, self.axioms)
            self._all_rules = _Rules(self.program)
        else:
            self.completion, self.program, self._all_rules = _saturated
        self.inputs = [tuple(f) for f in inputs]
        self.abox = [tuple(f) for f in abox]
        for f in self.inputs + self.abox:
            if len(f) not in (2, 3) or (len(f) == 2 and f[0] in (TOP, BOTTOM)):
                raise ValueError(f"not an assertion: {f!r}")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("duplicate input assertions")
        self.slicing = slicing
        self._facts = {}
        self.input_atoms = [self._register(f) for f in self.inputs]
        self.certain_atoms = [self._register(f) for f in self.abox]
        seen = dict.fromkeys(x for f in self.inputs + self.abox for x in f[1:])
        seen.update(dict.fromkeys(individuals))
        self.individuals = tuple(seen)
        self.last_stats: dict = {}

    def with_assertions(self, inputs: Sequence[tuple], abox: Iterable[tuple] = (),
                        individuals: Iterable[str] = ()) -> "MooseProofs":
        """The same ontology with other assertions (for example those of another training
        example). The saturation of the TBox is shared, not repeated."""
        return MooseProofs(self.axioms, inputs, abox, individuals, self.slicing,
                           _saturated=(self.completion, self.program, self._all_rules))

    @classmethod
    def from_ontology(cls, ontology, inputs: Sequence[tuple], individuals: Iterable[str] = (),
                      slicing: bool = True) -> "MooseProofs":
        """From an OWL API ontology (EL++, see :mod:`mowl.nesy.moose.from_owl`): the TBox
        and RBox are normalised, the ABox assertions are certain. Names are IRIs. Needs the
        JVM."""
        from .from_owl import _concept, read_ontology
        data = read_ontology(ontology)
        axioms = list(data.axioms)
        abox = []
        for c, a in data.class_assertions:
            c = _concept(c)
            if c == BOTTOM:
                axioms.append(NF1(TOP, BOTTOM))          # ⊥(a) asserted: inconsistent
            elif c != TOP:
                abox.append((c, a))
        abox.extend(data.role_assertions)
        return cls(axioms, inputs, abox=abox,
                   individuals=list(data.individuals) + list(individuals), slicing=slicing)

    # ------------------------------------------------------------------ atoms

    def _register(self, fact) -> str:
        name = _name(fact)
        self._facts[name] = fact
        return name

    def atom(self, concept: str, individual: str) -> str:
        """Name of the atom ``concept(individual)``."""
        return self._register((concept, individual))

    def role_atom(self, role: str, source: str, target: str) -> str:
        """Name of the atom ``role(source, target)``."""
        return self._register((role, source, target))

    def _fact(self, name: str):
        if name == FALSUM:
            return BOTTOM
        if name not in self._facts:
            # not built by atom() / role_atom(): read "pred(x)" or "pred(x,y)"
            pred, bracket, args = name[:-1].partition("(")
            args = args.split(",")
            if not (name.endswith(")") and bracket and pred and len(args) in (1, 2)
                    and all(args)):
                raise KeyError(f"not an atom name: {name!r} (build atom names with atom() "
                               "and role_atom())")
            self._facts[name] = (pred, *args)
        return self._facts[name]

    @property
    def inconsistent(self) -> Formula:
        """The query "the ontology with the true input assertions is inconsistent"."""
        return Atom(FALSUM)

    @property
    def consistent(self) -> Formula:
        """The negation of :attr:`inconsistent`: the counterpart of the semantic loss."""
        return Not(Atom(FALSUM))

    def subsumption_entailed(self, sub: str, sup: str) -> Formula:
        """The query "``sub ⊑ sup`` is entailed". Assertions cannot make a subsumption
        between classes hold in EL++ without nominals except by making the ontology
        inconsistent, so this is true if the TBox entails it and :attr:`inconsistent`
        otherwise."""
        done = self.completion
        if (sup == TOP or sub == BOTTOM or sub == sup or done.entails(sub, sup)
                or done.is_unsatisfiable(sub) or done.entails(TOP, sup)
                or done.is_unsatisfiable(TOP)):
            return TRUE
        return Atom(FALSUM)

    def subsumption_on_domain(self, sub: str, sup: str) -> Formula:
        """``⋀ₐ (sub(a) → sup(a))`` over the individuals: every individual *derived* to be
        in ``sub`` is derived to be in ``sup`` (a statement about the least model, not an
        entailment; the counterpart of :meth:`MooseCircuit.subsumption`)."""
        parts = []
        for a in self.individuals:
            left = TRUE if sub == TOP else FALSE if sub == BOTTOM else Atom(self.atom(sub, a))
            right = TRUE if sup == TOP else FALSE if sup == BOTTOM else Atom(self.atom(sup, a))
            parts.append(Or((Not(left), right)))
        return And(tuple(parts))

    # ------------------------------------------------------------- the source

    def _slice(self, goals: Collection):
        """Rules and assertions the goal facts can depend on."""
        base = self.inputs + self.abox
        if not self.slicing:
            return self._all_rules, base, self.individuals
        preds = _relevant_predicates(
            self.program, {BOTTOM if g == BOTTOM else ("c" if len(g) == 2 else "r", g[0])
                           for g in goals})
        base = [f for f in base if ("c" if len(f) == 2 else "r", f[0]) in preds]
        individuals = self.individuals
        if BOTTOM not in goals:
            # a fact about `a` depends only on individuals reachable from `a` over roles
            succ = defaultdict(set)
            for f in base:
                if len(f) == 3:
                    succ[f[1]].add(f[2])
            reach, stack = set(), [g[1] for g in goals]
            while stack:
                a = stack.pop()
                if a not in reach:
                    reach.add(a)
                    stack.extend(succ.get(a, ()))
            base = [f for f in base if all(x in reach for x in f[1:])]
            individuals = [a for a in self.individuals if a in reach]
        return _Rules(self.program, preds), base, individuals

    def ground_rules(self, goals: Collection[str]) -> list:
        """The ground rule instances (over atom names) that can take part in a derivation
        of ``goals`` from the input and ABox assertions."""
        goal_facts = {self._fact(g) for g in goals}
        rules, base, individuals = self._slice(goal_facts)
        known, instances = _chase(rules, base, individuals, record=True)
        named = {}

        def name(fact):
            if fact not in named:
                named[fact] = self._register(fact) if fact != BOTTOM else FALSUM
            return named[fact]

        out = [(name(h), tuple(name(b) for b in body)) for h, body in instances]
        self.last_stats = {"assertions_used": len(base), "individuals_used": len(individuals),
                           "derivable_atoms": len(known), "rule_instances": len(out)}
        return out

    def ground_theory(self):
        """The whole ground theory over all individuals, as
        :func:`mowl.nesy.moose.ground` builds it, with the ABox as unit clauses."""
        if not self.individuals:
            raise ValueError("no individuals")
        both = self.inputs + self.abox
        theory = ground(self.program, Domain(self.individuals),
                        extra_concepts={f[0] for f in both if len(f) == 2},
                        extra_roles={f[0] for f in both if len(f) == 3})
        self._facts.update({n: k for k, n in theory.concept_atoms.items()})
        self._facts.update({n: k for k, n in theory.role_atoms.items()})
        return _WholeTheory(theory.atoms, theory.clauses + [Atom(a) for a in self.certain_atoms])

    # ------------------------------------------------------------ convenience

    def closure(self, true_inputs: Iterable[str] = ()) -> set:
        """All atoms derived when exactly the input atoms ``true_inputs`` (names) are true,
        together with the ABox; contains ``"⊥"`` iff that world is inconsistent. Plain
        saturation, no provenance: the reference the compiled probabilities are tested
        against."""
        true_inputs = set(true_inputs)
        unknown = true_inputs - set(self.input_atoms)
        if unknown:
            raise KeyError(f"not input atoms: {sorted(unknown)}")
        base = [f for f, n in zip(self.inputs, self.input_atoms) if n in true_inputs]
        known, _ = _chase(self._all_rules, base + self.abox, self.individuals, record=False)
        return {_name(f) for f in known}

    def compile(self, query, route=None, weights=None, engine=sdd_engine) -> CompiledQuery:
        """Compile a query: an atom name (:meth:`atom`, :meth:`role_atom`), ``"⊥"`` or a
        formula over them (:attr:`inconsistent`, :attr:`consistent`,
        :meth:`subsumption_entailed`, ...).

        :param route: A compilation route of :mod:`mowl.nesy.circuits.provenance` or
            :mod:`mowl.nesy.circuits.bounds` (default: exact proofs).
        :param weights: Current probabilities of the input atoms (a mapping from atom name
            or a vector in the order of :attr:`input_atoms`), for routes that rank proofs.
        :param engine: Evaluation engine (default: SDD and weighted model counting).
        :returns: A :class:`~mowl.nesy.circuits.provenance.CompiledQuery`; its probability
            vectors are over :attr:`input_atoms` (over all ground atoms for the whole-theory
            route, see its ``atoms``).
        """
        return compile_query(self, as_formula(query), Proofs() if route is None else route,
                             weights, engine)

    def compile_many(self, goals: Sequence[str], route=None, engine=sdd_engine):
        """Compile many atom queries together (one grounding, one provenance computation):
        a :class:`~mowl.nesy.circuits.provenance.QueryBatch`, a function from probability
        vectors over :attr:`input_atoms` to one probability per goal. Queries whose proofs
        share no atom, such as class membership in a hierarchy, are evaluated in closed
        form without a circuit."""
        return compile_many(self, goals, route, engine)
