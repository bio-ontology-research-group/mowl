Compiling only what a query depends on
======================================

:func:`mowl.nesy.moose.compile_ontology` grounds the ontology over all individuals (one atom
per class and individual, one per role and ordered pair of individuals) and compiles the
whole ground theory into one circuit. That circuit grows quickly. The proof-based route
compiles, for one query, only a formula over the assertions the query can be derived from.
It is available for Moose (EL++) as :class:`mowl.nesy.moose.MooseProofs`; the machinery
(:mod:`mowl.nesy.circuits.provenance`, :mod:`mowl.nesy.circuits.bounds`) works on any ground
Horn program.

What is computed, and how it differs from the semantic loss
-----------------------------------------------------------

The two routes do not compute the same number, because they make different atoms random.

**Whole theory (semantic loss).** Every ground atom is an independent Bernoulli variable
with the probability the network gives it. The circuit computes

.. math::

   P_{\text{models}} = P(\text{the assignment to all atoms is a model of the ground theory}).

**Proofs (ProbLog and DeepProbLog semantics).** Only the *input atoms* are random: the
assertions that carry a probability. A *world* is a set of true input atoms. Every other
atom is determined: it is true in a world exactly if it is derived from the ontology, the
certain assertions (the ABox) and the true input atoms. For a query :math:`q`, a class
assertion, a role assertion or ``⊥``,

.. math::

   P_{\text{proofs}}(q) = \sum_{W} P(W)\,[\,q \text{ is derived in } W\,].

The formula that is compiled is the *provenance* of the query: the disjunction of its
proofs, each a conjunction of input atoms. The minimal proofs are the justifications of the
query. ``⊥`` is a query like any other: :math:`P_{\text{proofs}}(\bot)` is the probability
that the ontology with the true input assertions is inconsistent, and
:math:`1 - P_{\text{proofs}}(\bot)` (the query :attr:`~mowl.nesy.moose.MooseProofs.consistent`)
is the counterpart of the probability behind the semantic loss.

How the two relate, when every ground atom is an input atom so that both routes see the
same probabilities:

* An assignment is a model exactly if it is *closed* under the rules of the Horn program
  and nothing in it derives ``⊥``. So
  :math:`P_{\text{models}} = P(\text{closed and consistent}) \le P(\text{consistent}) = 1 - P_{\text{proofs}}(\bot)`.
* **They coincide** exactly when assignments that are consistent but not closed have
  probability 0. This is the case when the ground program has only integrity rules
  (disjointness, unsatisfiable classes, ``∃r.A ⊑ ⊥``: nothing can be derived except ``⊥``),
  and for 0/1 probabilities whose true atoms are closed.
* **They differ** as soon as a rule with a head other than ``⊥`` can fire. With ``A ⊑ B``,
  ``P(A(a)) = P(B(a)) = 0.5``: the world in which ``A(a)`` is true and ``B(a)`` false is
  not a model, so :math:`P_{\text{models}} = 0.75`; the proof-based route derives ``B(a)``
  in that world, nothing is inconsistent, :math:`1 - P_{\text{proofs}}(\bot) = 1`, and
  :math:`P_{\text{proofs}}(B(a)) = 0.75`.
* For hard questions they agree: with 0/1 probabilities, ``⊥`` is derived exactly if the
  whole theory with the true input atoms is unsatisfiable, and in a consistent world an
  atom is derived exactly if the whole theory entails it.

In words: the semantic loss asks a network to predict the consequences as well (it is
penalised for ``A(a)`` without ``B(a)``); the proof-based probability computes the
consequences itself and asks only whether they contain the query or a contradiction. If a
network also predicts an atom that can be derived, and that atom is made an input, its
prediction counts as one more independent proof of the atom, not as a constraint on it.
Because the results differ, whole-theory compilation stays the default of the existing
entry points (``compile_ontology``, ``compile_axioms``, ``SemanticLoss``).

Two more points of the proof semantics. In an inconsistent world only what is derived
counts (no *ex falso*): ask for ``And((Atom(q), moose.consistent))`` to have "derived and
consistent" and ``Or((Atom(q), moose.inconsistent))`` for classical entailment. A negated
atom in a query means "not derived", which is a closed-world reading of the least model.

Worked example
--------------

.. testcode::

   import torch
   from mowl.nesy.moose import BOTTOM, NF1, NF2, NF4, MooseProofs
   from mowl.nesy.circuits.provenance import QueryLoss

   axioms = [NF1("Kitten", "Cat"),               # Kitten ⊑ Cat
             NF2("Cat", "Dog", BOTTOM),          # Cat ⊓ Dog ⊑ ⊥
             NF4("owns", "Cat", "CatOwner")]     # ∃owns.Cat ⊑ CatOwner
   moose = MooseProofs(axioms, inputs=[("Kitten", "tom"), ("Cat", "tom"), ("Dog", "tom"),
                                       ("owns", "ann", "tom"), ("Dog", "rex")])
   probs = torch.tensor([0.9, 0.3, 0.2, 0.5, 0.7], dtype=torch.float64)

   owner = moose.compile(moose.atom("CatOwner", "ann"))
   print(round(owner(probs).item(), 4))          # 0.5 * (1 - 0.1 * 0.7)
   print(owner.formulas.lower)
   print(round(moose.compile(moose.inconsistent)(probs).item(), 4))   # 0.2 * 0.93
   print(round(moose.compile(moose.consistent)(probs).item(), 4))

   # Training component: -log P(query), differentiable in the probabilities.
   logits = torch.zeros(5, dtype=torch.float64, requires_grad=True)
   loss = QueryLoss(owner)(torch.sigmoid(logits))
   loss.backward()
   print([round(g, 3) for g in logits.grad.tolist()])   # Dog(tom), Dog(rex): no gradient

.. testoutput::

   0.465
   Or(args=(And(args=(Atom(name='Cat(tom)'), Atom(name='owns(ann,tom)'))), And(args=(Atom(name='Kitten(tom)'), Atom(name='owns(ann,tom)')))))
   0.186
   0.814
   [-0.167, -0.167, 0.0, -0.5, 0.0]

The probability vectors are over ``moose.input_atoms`` (in the order of ``inputs``). ``abox=``
takes the certain assertions.
:meth:`~mowl.nesy.moose.MooseProofs.with_assertions` gives the same ontology with other
assertions (another training example) without saturating the TBox again.
:meth:`MooseProofs.from_ontology
<mowl.nesy.moose.MooseProofs.from_ontology>` reads an OWL API ontology: the TBox is
normalised as for ``compile_ontology``, its ABox is certain, and ``inputs`` names the
probabilistic assertions by IRI.

A query is an atom name (:meth:`~mowl.nesy.moose.MooseProofs.atom`,
:meth:`~mowl.nesy.moose.MooseProofs.role_atom`), ``"⊥"``, or a formula
(:mod:`mowl.nesy.circuits.formula`) over them. Subsumption has two readings:
:meth:`~mowl.nesy.moose.MooseProofs.subsumption_entailed` (``C ⊑ D`` is entailed; assertions
cannot change that in EL++ without nominals unless they make the ontology inconsistent, so
the query is true or equal to ``⊥``) and
:meth:`~mowl.nesy.moose.MooseProofs.subsumption_on_domain` (every individual derived to be
a ``C`` is derived to be a ``D``).

How it is built
---------------

1. **Slicing before grounding.** From the query, the schematic Horn rules are walked
   backwards to the class and role names the query can depend on, and the role assertions
   forwards from the individual of the query to the individuals it can depend on. Rules and
   assertions outside are dropped (for ``⊥`` all individuals stay). ``slicing=False``
   switches this off; the answers are the same. Module extraction with the OWL API is not
   used: the slice is taken on the saturated Horn program, where it is finer than a
   locality module of the ontology.
2. **Grounding by forward chaining.** The remaining assertions are saturated under the Horn
   rules with all input atoms taken as true, and every rule instance that fires is recorded.
   Atoms that cannot be derived are never created.
3. **Provenance.** The proofs of every derived atom are computed as a least fixpoint over
   sets of proofs: an input atom proves itself, a rule instance combines one proof of each
   body atom, and a proof that contains another proof is dropped. Cyclic derivations
   (``A ⊑ B``, ``B ⊑ A``; a transitive role on a cycle of individuals) need no special
   treatment: going round a cycle only yields proofs that contain a shorter one.
4. **Compilation and evaluation** of the resulting formula, by default to an SDD with
   :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`.

Each step is a separate part. A *source* provides ground rules (``MooseProofs``, or
:class:`~mowl.nesy.circuits.provenance.HornSource` for any ground Horn program); a
*compilation route* turns a source and a query into formulas; an *evaluation engine* turns
a formula into a function of probabilities (``engine=`` of ``compile``; any callable from an
object with ``atoms`` and ``clauses`` to a function on probability tensors); the training
loop sees only :class:`~mowl.nesy.circuits.provenance.CompiledQuery` or
:class:`~mowl.nesy.circuits.provenance.QueryLoss`.

================================================== ============================================
Route                                              Result
================================================== ============================================
``WholeTheory()``                                  all ground clauses over all ground atoms
                                                   (:math:`P_{\text{models}}`)
``Proofs()``                                       all minimal proofs (exact)
``TopKProofs(k)``                                  the ``k`` most probable proofs (lower bound)
``ProofBounds(k)``                                 a lower and an upper bound from ``k`` proofs
================================================== ============================================

The proof routes apply to Horn programs. Of the other methods, the Horn part of a Baobab
theory (DL-clauses with one head atom) can be given to them as a
:class:`~mowl.nesy.circuits.provenance.HornSource`; clauses with disjunctive heads, and the
ALC grounding, have no monotone provenance and need the whole theory or the tableau's
choice formula.

Many queries at once
--------------------

:meth:`~mowl.nesy.moose.MooseProofs.compile_many` compiles a list of atom queries together:
the ontology is grounded once and the proofs of all queries are computed in one pass, every
atom after the atoms it depends on. The result is a
:class:`~mowl.nesy.circuits.provenance.QueryBatch`, a function from probability vectors to
one probability per query.

A query whose minimal proofs share no atom needs no circuit. Its proofs are independent
events, so its probability is :math:`1 - \prod_{\text{proofs}} (1 - \prod_{\text{atoms}} p)`
exactly. This covers every query all of whose proofs are single atoms, in particular "x is
an instance of C" in a class hierarchy when there is a probabilistic assertion for every
class: the proofs are the assertions of the subclasses of C. All such queries are evaluated
together by sparse matrix products in log space, for a whole batch of individuals; the other
queries get a circuit each.

.. testcode::

   axioms = [NF1("Kitten", "Cat"), NF1("Cat", "Animal"), NF1("Dog", "Animal")]
   classes = ["Kitten", "Cat", "Dog", "Animal"]
   moose = MooseProofs(axioms, inputs=[(c, "x") for c in classes])
   batch = moose.compile_many([moose.atom(c, "x") for c in classes])
   print(batch.size()["closed_form"], batch.size()["compiled"])
   # one row per individual: the same circuit-free function serves all of them
   probs = torch.tensor([[0.5, 0.5, 0.0, 0.0],
                         [0.0, 0.0, 0.2, 0.1]], dtype=torch.float64)
   print([[round(v, 2) for v in row] for row in batch(probs).tolist()])

.. testoutput::

   4 0
   [[0.5, 0.75, 0.0, 0.75], [0.0, 0.0, 0.2, 0.28]]

``batch.log_prob`` and ``batch.log_complement`` give the logarithms of the probability and
of its complement without leaving log space.

Top-k proofs
------------

The number of minimal proofs can grow exponentially (a transitive role has one proof per
path). ``Proofs(max_proofs=n)`` stops with an error beyond ``n`` proofs of one atom.
``TopKProofs(k)`` keeps the ``k`` most probable proofs under the probabilities given as
``weights``:

* ``scope="fact"`` (default) keeps ``k`` proofs of every derived atom during the fixpoint,
  as Scallop's top-k provenance does. Nothing larger is ever built. The ``k`` proofs that
  reach the query need not be its ``k`` most probable ones, and the value is not guaranteed
  to grow with ``k``.
* ``scope="query"`` computes all minimal proofs and keeps the ``k`` most probable ones of
  the query atoms. The value grows with ``k``; enumeration costs as much as the exact route,
  only the circuit is smaller.

Both give a lower bound of the exact probability at every value of the probabilities (the
proofs are genuine), and the exact probability once ``k`` reaches the number of minimal
proofs. The selection is made at the ``weights`` given; compile again when the probabilities
have moved. A query with a negated atom (``consistent``) has no lower bound from proofs
alone and needs ``ProofBounds``.

Lower and upper bounds
----------------------

``ProofBounds(k)`` follows Dierckx, Dubray and Nijssen, *Learning from Logical Constraints
with Lower- and Upper-Bound Arithmetic Circuits* (IJCAI 2025): two circuits that enclose
the exact probability, learning from both, and a gap that says how loose they are.

.. testcode::

   from mowl.nesy.circuits.bounds import ProofBounds

   # Goal(a) has eight proofs: A_i(a) and B_i(a), for i = 0..7.
   axioms = [NF2(f"A{i}", f"B{i}", "Goal") for i in range(8)]
   moose = MooseProofs(axioms, inputs=[(f"{x}{i}", "a") for i in range(8) for x in "AB"])
   probs = torch.full((16,), 0.5, dtype=torch.float64)
   goal = moose.atom("Goal", "a")
   print("exact", round(moose.compile(goal)(probs).item(), 4))
   for k in (2, 6, 8):
       pair = moose.compile(goal, ProofBounds(k), weights=probs)
       print(k, round(pair.lower(probs).item(), 4), round(pair.upper(probs).item(), 4),
             round(pair.gap(probs).item(), 4))
   bounds = moose.compile(goal, ProofBounds(6), weights=probs).gradient_bounds(probs)
   print(round(bounds.low[0].item(), 4), round(bounds.high[0].item(), 4))

.. testoutput::

   exact 0.8999
   2 0.4375 0.9912 0.5537
   6 0.822 0.9555 0.1335
   8 0.8999 0.8999 0.0
   -0.0593 0.2076

* The **lower** circuit is the ``k`` most probable proofs.
* The **upper** circuit keeps the same ``k`` proofs and replaces every other proof by its
  least probable atom. The replaced proof implies that atom, so the formula is implied by
  the exact provenance. The relaxed part is a disjunction of single atoms, so the circuit
  stays small.
* Under a negation the two change places (the lower bound of ``consistent`` comes from the
  upper bound of ``⊥``).
* Calling the compiled query gives the midpoint; ``lower``, ``upper`` and ``gap`` give the
  parts. :class:`~mowl.nesy.circuits.provenance.QueryLoss` learns from both circuits as two
  training instances (``mode="separate"``, equation 6 of the paper) or from the midpoint.
* ``gradient_bounds`` gives the interval of the paper's Theorem 1 for the gradient of the
  exact probability, and the radius of Corollary 1 around the mean of the two gradients:
  for an atom with probability ``w``, lower gradient ``l``, upper gradient ``u`` and gap
  ``g``, the exact gradient lies between ``(1-w) l + w u - g`` and ``w l + (1-w) u + g``.
  In the example the exact gradient for the first atom is 0.0667.

What differs from the paper. The paper obtains its pair from one interrupted search of a
model counter over a CNF: the lower circuit sums the models found, the upper circuit is one
minus the non-models found, and the search can be resumed. Proof-based provenance has no
CNF and enumerates no non-models, so that construction does not transfer; the pair here is
built from the proofs as described. The theorem itself transfers, because its proof uses
only that the three probabilities are multilinear in the atom probabilities and that
``lower ≤ exact ≤ upper`` holds for all probabilities, which is true for any pair of
formulas with ``lower ⊨ exact ⊨ upper`` over independent atoms. The bounds here are not
anytime: to tighten them, compile again with a larger ``k``. The upper bound can be loose
when many proofs are relaxed (it is at most the probability that one of the relaxed atoms is
true), as the example shows for ``k = 2``.

Scope and limits
----------------

* The Horn program is the one of the whole-theory route, with the same expressivity
  (:math:`\mathcal{ELH}(\circ)_\bot` with ABox) and the same incompleteness: a role chain
  through an anonymous successor is not derived.
* One compiled query answers one query. A loss over many queries compiles one circuit per
  query (or one for their conjunction).
* Probabilistic *axioms* (a network that scores ``C ⊑ D``) are not input atoms; inputs are
  class and role assertions.
* ``experiments/nesy/proof_compile_scaling.py`` reports atoms, circuit sizes and compile
  times of the routes on growing ABoxes and TBoxes and on the Gene Ontology. One run (one
  CPU node, 120 s limit per whole-theory compilation): with a transitive role over a chain
  of individuals the whole theory has 975 SDD nodes for 2 individuals (18 atoms), 10 million
  nodes and 94 s for 4 (52 atoms), and does not finish for 5; the proof-based circuit of a
  local query stays at 14 nodes up to 160 individuals (638 input atoms), that of ``⊥`` grows
  linearly (1638 nodes at 160). The reachability query has one proof per path: 987 proofs
  and 86 000 nodes at 16 individuals, more than 2000 proofs at 20; ``ProofBounds(10)``
  compiles 40 individuals in 5 s with a gap of 0.375. On the Gene Ontology (44 244 classes,
  saturated once in 21 s) with 100 individuals the whole theory would have 4.5 million
  atoms; a class query compiles to a 4-node circuit in about 2 s, most of it slicing.
