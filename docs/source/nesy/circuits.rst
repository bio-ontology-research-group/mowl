Circuits: compilation, evaluation engines and algebras
======================================================

Moose, DL-NeSy and Baobab share one back end, :mod:`mowl.nesy.circuits`: a ground theory is
compiled to a circuit (an SDD, with PySDD), and the circuit is evaluated on the
probabilities a network gives to the ground atoms. The back end has three parts that are
chosen independently of one another and of the method:

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - Part
     - Choices
     - Where
   * - Compilation
     - initial vtree; minimisation ``"adaptive"`` (default), ``"none"``, ``"final"``,
       ``"auto"``
     - :func:`~mowl.nesy.circuits.compile_theory`
   * - Evaluation engine
     - ``"layered"`` (default), ``"recursive"`` (the reference), or your own
     - :mod:`mowl.nesy.circuits.engines`
   * - Algebra
     - probability, log-probability, max-product, max-plus, Gödel, product, Łukasiewicz, or
       your own
     - :mod:`mowl.nesy.circuits.semiring`

:class:`~mowl.nesy.circuits.WmcLayer` puts them together. Every method object holds one
(``moose.layer``, ``alc.layer``, ``baobab.layer``) and can be given another.

.. testcode::

   import torch
   from mowl.nesy.circuits import (Atom, GroundTheory, Not, Or, WmcLayer, compile_theory)

   # (rain or sprinkler) and (not rain or wet) and (not sprinkler or wet); "cold" is free
   rain, sprinkler, wet = Atom("rain"), Atom("sprinkler"), Atom("wet")
   theory = GroundTheory(
       ["rain", "sprinkler", "wet", "cold"],
       [Or((rain, sprinkler)), Or((Not(rain), wet)), Or((Not(sprinkler), wet))])
   circuit = compile_theory(theory)
   layer = WmcLayer(circuit)                     # layered engine, probability semiring

   probs = torch.tensor([0.2, 0.5, 0.9, 0.3], dtype=torch.float64)
   print(round(layer(probs).item(), 4))                       # probability of the theory
   print(round(layer.semantic_loss(probs).item(), 4))         # -log of it, in log space
   print(round(layer.wmc_with_evidence(probs, {"wet": False}).item(), 4))
   print(round(layer.conditional_log_likelihood(probs, {"rain": True}).item(), 4))

.. testoutput::

   0.54
   0.6162
   0.0
   0.5108

Evaluation engines
------------------

The **layered** engine converts the SDD once into layers, after the knowledge layers of
KLay (Maene, Derkinderen and Zuidberg Dos Martires, 2024): the decision nodes of the SDD
are grouped by height; one layer gathers the values of all primes and subs of its nodes,
multiplies them elementwise and reduces the elements of each node with one segment
operation. A forward pass is as many tensor operations as the SDD is high (at most the
height of the vtree: about ``log2`` of the number of atoms for a balanced one), whatever
its size. It is batched over all leading dimensions, runs on the device of its input and
needs nothing but torch.

The **recursive** engine visits the SDD node by node in Python, as the layer did before.
It is kept as the reference: ``WmcLayer.legacy(circuit)`` is the layer as it was ported
(recursive walk, probabilities clamped to ``[tiny, 1 - tiny]``, loss as the logarithm of
the probability-space count), and the tests compare the two on random formulas and on
circuits of all three methods, values and gradients.

.. testcode::

   reference = WmcLayer.legacy(circuit)
   batch = torch.rand(8, 4, dtype=torch.float64)
   print(torch.allclose(layer(batch), reference(batch)))
   print(layer(batch).shape, layer(torch.rand(2, 3, 4)).shape)

.. testoutput::

   True
   torch.Size([8]) torch.Size([2, 3])

An engine is an object built from a circuit with ``evaluate(pos, neg, semiring, smooth)``
(labels of the positive and negative literals in, value out) and
``__call__(atom_probs, semiring, smooth)``;
:func:`~mowl.nesy.circuits.engines.register_engine` adds one under a name.

In probability space the labels are exactly ``p`` and ``1 - p``: an assignment of zeros
and ones that violates the theory has weight exactly 0. (The original layer clamped
probabilities to ``[tiny, 1 - tiny]``; the weight of a violated theory was then 0 or a
denormal number, depending on the shape of the circuit. The semiring
``"probability-clamped"`` keeps that labelling.)

Losses are computed in **log space** (logsumexp and sum). The weighted model count of a
circuit over a few hundred atoms is routinely smaller than the smallest float; in
probability space the loss is then the constant ``-log(tiny)`` with a zero gradient.
:meth:`~mowl.nesy.circuits.WmcLayer.semantic_loss`,
:meth:`~mowl.nesy.circuits.WmcLayer.log_wmc` and
:meth:`~mowl.nesy.circuits.WmcLayer.conditional_log_likelihood` use the log-probability
semiring; :meth:`~mowl.nesy.circuits.WmcLayer.log_wmc_from_logits` takes logits, so that
nothing is lost for probabilities close to 0 or 1. A probability of exactly 0 or 1 (hard
evidence) gets the logarithm of the smallest positive float instead of ``-inf``, which
keeps every gradient finite.

Algebras
--------

What a circuit computes depends on the algebra: the labels of the literals, the operation
at conjunctions (``times``) and the operation at disjunctions (``plus``). For a semiring
the result is the *algebraic model count*: ``plus`` over the models of the theory of
``times`` over the atoms of the label of the atom's value.

.. list-table::
   :header-rows: 1
   :widths: 18 14 14 54

   * - Name
     - plus
     - times
     - Value
   * - ``probability``
     - sum
     - product
     - probability that the theory holds (weighted model count)
   * - ``log``
     - logsumexp
     - sum
     - its logarithm, without underflow
   * - ``max-product``
     - max
     - product
     - probability of the most probable world that satisfies the theory (Viterbi)
   * - ``max-plus``
     - max
     - sum
     - its logarithm; the gradient is the world
   * - ``godel``
     - max
     - min
     - degree of the best model, a model being as good as its worst literal
   * - ``product-fuzzy``
     - a + b - ab
     - product
     - fuzzy truth degree of the circuit (not a semiring)
   * - ``lukasiewicz``
     - min(1, a + b)
     - max(0, a + b - 1)
     - fuzzy truth degree of the circuit (not a semiring)

.. testcode::

   print(round(layer.evaluate(probs, "max-product").item(), 4))
   value, world = layer.most_probable_world(probs)
   print(dict(zip(theory.atoms, world.tolist())), round(value.exp().item(), 4))
   print(round(layer.evaluate(probs, "godel").item(), 4))
   print(round(layer.evaluate(probs, "log", evidence={"rain": True}).exp().item(), 4))

.. testoutput::

   0.252
   {'rain': False, 'sprinkler': True, 'wet': True, 'cold': False} 0.252
   0.5
   0.9

What holds on an SDD, and what does not
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The SDDs of PySDD are *deterministic* (the branches of a disjunction exclude one another)
and *decomposable* (the two sides of a conjunction share no atom), but **not smooth**:
PySDD trims them, so the branches of a disjunction can mention different atoms.

* **Determinism** is what lets a sum count every model once. Sums need it (probability,
  log-probability); ``max`` does not.
* **Smoothness** matters exactly when ``plus(label(x), label(not x))`` is not the unit of
  ``times``. For probabilities ``p + (1 - p) = 1`` and nothing has to be done. For
  max-product, ``max(p, 1 - p)`` is not 1: an atom that a branch does not mention must
  still contribute the weight of its better value, or the result is the weight of no world
  at all. The engines therefore **smooth during evaluation** for the algebras that need it
  (``Semiring.smooth_by_default``): every element is multiplied by ``plus(pos, neg)`` of
  the atoms it skips. The circuit is not changed; the layered engine gets these products
  from a sparse table over the leaf order of the vtree, at the cost of one more gather and
  product per layer. With smoothing the value of every *semiring* is the algebraic model
  count and does not depend on the vtree or on minimisation (tested against enumeration
  of all assignments).
* **Negative literals.** A semiring has no subtraction, so the label of a negative literal
  is given, not computed from the positive one: ``1 - p``, ``log1p(-p)`` in log space
  (``logsigmoid(-z)`` from logits), and the standard negation ``1 - p`` for truth degrees.
* **Weights that do not sum to one** need smoothing in the probability semiring as well:
  ``engine.evaluate(pos, neg, "probability", smooth=True)``; with all labels 1 this is the
  number of models.
* **Fuzzy algebras that are not semirings** (product, Łukasiewicz) are not distributive,
  so there is no algebraic model count: the value depends on the form of the formula. On
  a circuit they give the truth degree *of the circuit read as a formula*. That agrees
  with Boolean logic for crisp inputs, but in between it is not the degree of the
  ontology's axioms and it changes with the vtree. For the fuzzy semantics of the ground
  theory itself, use :func:`~mowl.nesy.circuits.evaluate_formula`, which needs no
  compilation and is linear in the size of the theory:

.. testcode::

   from mowl.nesy.circuits import evaluate_formula

   index = {name: i for i, name in enumerate(theory.atoms)}
   for algebra in ("godel", "product-fuzzy", "lukasiewicz"):
       print(algebra, round(evaluate_formula(theory.clauses, probs, index, algebra).item(), 4))

.. testoutput::

   godel 0.5
   product-fuzzy 0.5586
   lukasiewicz 0.7

Gradients need no algebra of their own: every operation is a torch operation, so
backpropagation through an evaluation is the gradient semiring of Maene and De Raedt (2025)
for that algebra.

Your own algebra
^^^^^^^^^^^^^^^^

Subclass :class:`~mowl.nesy.circuits.Semiring` and give the neutral elements, the two
binary operations and the labels. The segment reductions of the layered engine are then
built from the binary operations; override ``sum_segments`` and ``prod_segments`` when
torch has a native scatter operation for them.

.. testcode::

   import math
   from mowl.nesy.circuits import Semiring, register_semiring

   class MinCost(Semiring):
       """Cost of the cheapest model; a literal costs -log of its probability."""
       name = "min-cost"
       zero, one = math.inf, 0.0
       idempotent_plus = True
       smooth_by_default = True          # min(cost(x), cost(not x)) is not 0

       def labels(self, probs):
           return -torch.log(probs), -torch.log1p(-probs)

       def plus(self, a, b):
           return torch.minimum(a, b)

       def times(self, a, b):
           return a + b

   register_semiring(MinCost())
   print(round(layer.evaluate(probs, "min-cost").item(), 4), round(-math.log(0.252), 4))

.. testoutput::

   1.3783 1.3783

Compilation options
-------------------

The size of an SDD depends on its vtree, the tree that fixes how the atoms are split.
:func:`~mowl.nesy.circuits.compile_theory` starts from a balanced vtree over the atoms in
the order of the grounder. ``vtree`` chooses another start (``"right"`` gives an OBDD);
``minimize`` lets PySDD search for a better vtree:

* ``"none"``: no search (what the compiler did before the option existed);
* ``"final"``: one search after compilation;
* ``"auto"``: PySDD's dynamic minimisation while the clauses are conjoined, which also
  keeps the intermediate results small;
* ``"adaptive"`` (default): as ``"none"`` until the SDD holds more than 500 elements per
  atom (and 20 000 in all), then as ``"auto"``.

The options change the size and shape of the circuit, never the function it represents
(tested: model count and weighted model count are preserved). Minimisation runs on a
thread with a large stack: a running JVM leaves the main thread about 1 MB of stack, which
PySDD's vtree search overflows from a few hundred atoms on.

.. testcode::

   for options in ({}, {"vtree": "right"}, {"minimize": "none"}, {"minimize": "auto"}):
       other = compile_theory(theory, **options)
       print(other.model_count(), round(WmcLayer(other)(probs).item(), 4))

.. testoutput::

   6 0.54
   6 0.54
   6 0.54
   6 0.54

Measurements
------------

``experiments/nesy/benchmark_wmc.py`` measures circuit size and the time of one training
step (forward and backward pass of the semantic loss, batch of 32, float32) on three
families of growing size: ``moose`` (an EL++ ontology grounded by Moose over 2 to 8
individuals), ``banded`` (random 3-clauses over neighbouring atoms) and ``labels`` (objects
with exactly one of five labels and a constraint between neighbours). The numbers below
are from one run on IBEX (AMD EPYC 9655, 8 threads, torch 2.15; the fastest of 15
repeats); "recursive" is the layer as it was ported, "layered" the default.

.. list-table:: Time per training step on the CPU, in milliseconds
   :header-rows: 1
   :widths: 22 12 16 12 16 16 12

   * - Problem
     - Atoms
     - SDD elements
     - Layers
     - Recursive
     - Layered
     - Speed-up
   * - moose, 2 individuals
     - 22
     - 518
     - 5
     - 5.4
     - 0.63
     - 8x
   * - moose, 4 individuals
     - 52
     - 10 637
     - 6
     - 90
     - 2.1
     - 44x
   * - moose, 6 individuals
     - 90
     - 470 837
     - 7
     - 5 283
     - 39
     - 136x
   * - banded, 800 atoms
     - 800
     - 27 559
     - 10
     - 279
     - 5.2
     - 54x
   * - banded, 3200 atoms
     - 3 200
     - 125 844
     - 12
     - 1 501
     - 15
     - 100x
   * - labels, 160 objects
     - 800
     - 44 364
     - 10
     - 465
     - 6.0
     - 78x
   * - labels, 3200 objects
     - 16 000
     - 1 064 949
     - 14
     - not run
     - 71
     -

GPU times are not in this table: the GPU job had not run when this page was written. The
script reports them in the same form (columns ``rec cuda ms`` and ``lay cuda ms``) when a
GPU is present.

The default of ``minimize`` follows from the second measurement. Where the balanced vtree
is already good (``banded``, ``labels``, small ``moose``), minimisation makes things worse:
the SDD gets about half as large, but its vtree gets deep, and the layered engine pays per
layer; compilation takes 10 to 400 times longer. Where the SDD blows up, minimisation is
the difference between feasible and not.

.. list-table:: Compile options: SDD elements / compile seconds / layered CPU ms per step
   :header-rows: 1
   :widths: 24 19 19 19 19

   * - Problem
     - ``none``
     - ``final``
     - ``auto``
     - ``adaptive``
   * - moose, 4 individuals
     - 10 637 / 0.08 / 2.1
     - 2 050 / 0.25 / 1.9
     - 655 / 0.08 / 1.8
     - 10 637 / 0.06 / 2.2
   * - moose, 6 individuals
     - 470 837 / 4.1 / 39
     - 28 152 / 23 / 5.8
     - 6 828 / 0.84 / 4.7
     - 6 408 / 1.9 / 3.8
   * - moose, 7 individuals
     - 14 031 336 / 300 / 1 508
     - not run
     - not run
     - 7 543 / 9.4 / 5.4
   * - moose, 8 individuals
     - not run
     - not run
     - 35 522 / 5.4 / 12
     - 85 737 / 22 / 17
   * - banded, 800 atoms
     - 27 559 / 0.09 / 5.2
     - 14 253 / 1.6 / 12
     - 15 221 / 38 / 6.4
     - 27 559 / 0.05 / 5.0
   * - labels, 160 objects
     - 44 364 / 0.09 / 6.0
     - 30 421 / 2.9 / 11
     - 21 202 / 6.3 / 24
     - 44 364 / 0.15 / 5.9

``"adaptive"`` is ``"none"`` on the problems where ``"none"`` is best and close to
``"auto"`` where the SDD blows up (at 7 individuals: 1 860 times fewer elements, 30 times
faster to compile, 280 times faster per step), which is why it is the default. It starts
late, so on a problem that is known to blow up ``"auto"`` is better still (8 individuals).
The largest difference of ``log WMC`` between the options over all problems was
``2e-13``.

What this does not change: compilation is still exponential in the worst case. The
engine removes the evaluation cost as the bottleneck, and minimisation moves the point
where compilation fails; neither removes it.

Making a theory smaller before it is compiled
---------------------------------------------

Two reductions in :mod:`mowl.nesy.circuits.decompose` leave the weighted model count
unchanged and can shrink the problem by orders of magnitude.

**Independent components.** Formulas that share no atom are independent, so the count of
their conjunction is the product of their counts.
:class:`~mowl.nesy.circuits.decompose.ComponentWmc` splits a theory into such components
and compiles each on its own; the cost is that of the hardest component.

**Merged disjunctions.** When a theory mentions its atoms only through disjunctions
:math:`D_X = \bigvee S_X` (for example "some individual of the group is an X", "some
subclass of X is asserted"), atoms that lie in the same sets cannot be told apart and are
replaced by one variable, their disjunction, with
:math:`1 - P = \prod (1 - p_{\text{atom}})`.
:class:`~mowl.nesy.circuits.decompose.MergedDisjunctions` computes the variables and
rewrites the disjunctions over them. Constraints about a group of individuals of the form
"some member has property X" lose their dependence on the number of members this way.

.. testcode::

   import torch
   from mowl.nesy.circuits import ComponentWmc, MergedDisjunctions, Not, Or

   # "some of the three individuals is a Cat" must imply "some is an Animal";
   # nobody may be a Unicorn.
   people = ["a", "b", "c"]
   atoms = [f"{c}({x})" for x in people for c in ("Cat", "Animal", "Unicorn")]
   some = MergedDisjunctions({c: [f"{c}({x})" for x in people]
                              for c in ("Cat", "Animal", "Unicorn")}, atoms)
   print(len(atoms), "atoms,", len(some.variables), "variables")

   class Theory:
       atoms = some.variables
       clauses = [Or((Not(some.formula("Cat")), some.formula("Animal"))),
                  Not(some.formula("Unicorn"))]

   count = ComponentWmc(Theory)
   print(count.size()["components"], "components")
   probs = torch.full((len(atoms),), 0.5, dtype=torch.float64)
   print(round(count(some.probabilities(probs)).item(), 6))

.. testoutput::

   9 atoms, 3 variables
   2 components
   0.111328
