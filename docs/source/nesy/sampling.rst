Sampling instead of compiling
=============================

The methods of this section compile a ground theory to a circuit and count its models
exactly. Compilation is exponential in the worst case and fails for expressive ontologies of
real size. :mod:`mowl.nesy.sampling` estimates the same probability, and its gradient with
respect to the atom probabilities, from samples; the symbolic side is only asked whether a
sampled world is consistent. Exact counting stays the default everywhere; sampling is an
option.

There are three independent parts. Any oracle can be combined with any estimator (within
the restrictions listed), and the result plugs into the existing losses. A method from the
literature is one combination, not a limit.

Oracles
-------

An oracle (:class:`~mowl.nesy.sampling.Oracle`) judges *worlds*. A world gives every atom
one of three states: true, false, or open (nothing is said). ``oracle.consistent(worlds)``
answers, for a batch, whether the literals of each world are consistent with the theory;
``oracle.entails(worlds, query)`` whether they entail the query literals. Answers are cached
per world, and the calls that reach the underlying procedure are counted
(``oracle.stats()``).

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Oracle
     - Decides
     - Needs
   * - :class:`~mowl.nesy.sampling.ClauseOracle`
     - whether a full assignment satisfies every clause
     - the ground theory; every atom sampled
   * - :class:`~mowl.nesy.sampling.CircuitOracle`
     - whether the literals have a model in the circuit
     - the compiled circuit (a reference for tests)
   * - :class:`~mowl.nesy.sampling.SatOracle`
     - whether the ground theory with the literals is satisfiable
     - the ground theory and python-sat (optional dependency)
   * - :class:`~mowl.nesy.sampling.ReasonerOracle`
     - whether the ontology with the literals as ABox assertions is consistent
     - the ontology and a reasoner of :mod:`mowl.reasoning` (ELK, HermiT, ...); no grounding

**Which probability is estimated** depends on the oracle and on what is sampled:

* *Every atom sampled, both truth values asserted.* The expectation of ``consistent`` is
  the weighted model count of the ground theory: exactly what the compiled circuit of Moose
  computes. All four oracles can be used this way.
* *Some atoms sampled, the others open.* The expectation is the probability that the
  sampled literals extend to a model: the count of the theory with the open atoms
  existentially quantified. This is what Baobab computes by default (its auxiliary atoms are
  quantified out). It is at least the full count. Not possible with the clause oracle.
* *Open world.* Only the atoms that come out true are asserted (``open_world=True``). The
  expectation is the probability that the sampled positive assertions are jointly
  consistent with the theory, which is at least the previous one.

The clause, circuit and SAT oracles work on the same ground theory and give the same answer
on every world. The reasoner works on the ontology itself, with the first-order semantics
of OWL: unnamed individuals may exist. It gives the same answers as a ground theory exactly
when that grounding is sound and complete for the sampled assertions. For Moose's grounding
this holds for :math:`\mathcal{ELH}_\bot` without role chains through unnamed individuals,
and is tested on random ontologies (``tests/nesy/test_sampling_reasoner.py``). For Baobab's
default grounding, which drops existential witnesses, the two differ, and the reasoner is
the one that is right about the ontology.

A false class atom is outside EL. With ELK it is expressed inside EL (membership in a fresh
class disjoint with the class). A false role atom cannot be expressed in EL: with ELK,
sample roles under the open world, or use ``reasoner="hermit"``.

Estimators
----------

An estimator (:class:`~mowl.nesy.sampling.Estimator`) returns an
:class:`~mowl.nesy.sampling.Estimate`: the value, the gradient, and the standard error of
both.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Estimator
     - Guarantee
     - Cost per estimate
   * - :class:`~mowl.nesy.sampling.ScoreFunction`
     - value and gradient unbiased (REINFORCE with a leave-one-out, constant or no baseline)
     - ``n`` oracle evaluations
   * - :class:`~mowl.nesy.sampling.IndeCateR`
     - value and gradient unbiased, lower variance than the score function; exact at
       probabilities 0 and 1
     - up to ``n · (atoms + 1)`` evaluations
   * - :class:`~mowl.nesy.sampling.WeightME`
     - gradient of ``log WMC`` unbiased with an exact model sampler; works when almost no
       world satisfies the theory
     - ``n`` models from a model sampler (with ``rao_blackwell=True``, a variance
       reduction that is not in the paper: ``n · atoms`` oracle evaluations more)
   * - :class:`~mowl.nesy.sampling.ISED`
     - biased, also in the limit of many samples
     - ``n`` evaluations
   * - :class:`~mowl.nesy.sampling.ExplanationBound`
     - a lower bound of the WMC from the sampled models (EXAL-style), biased
     - ``n`` models
   * - :class:`~mowl.nesy.sampling.ExactEnumeration`
     - exact (up to about 20 atoms; for tests)
     - all worlds

The score function, IndeCateR and ISED need satisfying worlds to turn up among plain
samples. Where none does (early in training with a tight theory, or for an example on which
the network is confidently wrong) the estimate is 0, there is no gradient, and the case is
counted (``layer.stats()["no_signal"]``). Such an example can stay without gradient for the
whole training. WeightME and the explanation bound sample *models* and do not have this
problem. The option ``floor="laplace"`` of the layer replaces an estimate of 0 by
``1 / (n + 2)``, which keeps the gradient of observed atoms in a joint loss alive.

Atoms are independent Bernoulli variables. Atoms that form one categorical variable (a
softmax over exclusive classes) are declared with ``groups``; the score function, IndeCateR
and ISED support them.

Model samplers
--------------

WeightME and the explanation bound need samples of models, drawn in proportion to their
probability.

* :class:`~mowl.nesy.sampling.CircuitModelSampler`: exact, from the compiled circuit. A
  reference.
* :class:`~mowl.nesy.sampling.RejectionModelSampler`: exact, with any oracle; needs on
  average ``1 / WMC`` oracle calls per model.
* :class:`~mowl.nesy.sampling.SequentialModelSampler`: with any oracle for partial worlds
  (SAT solver, reasoner). It assigns the atoms one by one and never picks a value the oracle
  rules out, so every draw is a model, at the price of at most one SAT call (two reasoner
  calls) per atom. With the SAT oracle it looks one step ahead: the atoms that unit
  propagation forces are assigned together with the chosen value, and a value is chosen in
  proportion to the probability of everything it forces.

**What the SAT-based sampler guarantees.** The WeightME paper assumes an exact sampler, or
an approximate one with an :math:`(\epsilon, \delta)` guarantee built from hashing, with a
logarithmic number of SAT calls. The sequential sampler is neither. Its draws follow a known
proposal distribution and carry exact importance weights. From this follow: the mean weight
is an unbiased estimate of the WMC; the weighted WeightME terms are an unbiased estimate of
the gradient of the WMC; the gradient of ``log WMC`` (a ratio of the two) is consistent with
a bias that shrinks like ``1/n``, not unbiased. There is no :math:`(\epsilon, \delta)` bound,
the variance grows when the weights are uneven (the effective sample size is reported), and
the number of SAT calls per model is linear in the number of atoms.

The layer
---------

:class:`~mowl.nesy.sampling.SamplingWmc` has the call shape of
:class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`: ``layer(probs)``, ``semantic_loss``,
``wmc_with_evidence`` and ``conditional_log_likelihood``. The tensors it returns carry the
estimated value and, on ``backward()``, the estimated gradient.
:func:`~mowl.nesy.sampling.sampling_layer` assembles one from names.

.. testcode::

   import torch
   from mowl.nesy.moose import NF1, NF2, BOTTOM, SemanticLoss, compile_axioms
   from mowl.nesy.moose.training import wmc_layer
   from mowl.nesy.sampling import ground_moose_axioms

   axioms = [NF1("Cat", "Animal"), NF1("Dog", "Animal"), NF2("Cat", "Dog", BOTTOM)]
   probs = torch.tensor([[0.5, 0.9, 0.8]], dtype=torch.float64)   # Animal, Cat, Dog of tom

   # Exact: compile, then count.
   moose = compile_axioms(axioms, ["tom"])
   exact = SemanticLoss(wmc_layer(moose))                 # the default, wmc="exact"
   print(round(exact(probs, [{}]).item(), 3))

   # Sampling: ground only, nothing is compiled. A SAT solver judges the worlds and
   # WeightME estimates the gradient from 2000 sampled models.
   ground = ground_moose_axioms(axioms, ["tom"])
   layer = wmc_layer(ground, "sampling", oracle="sat", estimator="weightme",
                     n_samples=2000, seed=0)
   sampled = SemanticLoss(layer)
   loss = sampled(probs, [{}])
   print(abs(loss.item() - exact(probs, [{}]).item()) < 0.15)

   # What it cost, and how precise it is.
   stats = layer.stats()
   print(stats["samples"], stats["oracle_calls"] <= 27)
   print(layer.last[0].value_se < 0.01)

.. testoutput::

   1.897
   True
   2000 True
   True

The same option exists for Baobab: ``mowl.nesy.baobab.training.wmc_layer(compiled_or_ground,
"sampling", ...)`` gives a layer to pass as ``semantic_loss(..., wmc=layer)``. By default it
samples the observable atoms and leaves the auxiliary ones open, which estimates the
probability Baobab's circuit computes. :func:`~mowl.nesy.sampling.ground_moose` and
:func:`~mowl.nesy.sampling.ground_baobab` produce the ground theory of an ontology without
compiling it.

With a reasoner there is no ground theory at all:

.. testcode::

   from mowl.owlapi import OWLAPIAdapter
   from mowl.nesy.sampling import ReasonerOracle, SamplingWmc, ScoreFunction

   adapter = OWLAPIAdapter()
   factory = adapter.data_factory
   ns = "http://example.org/pets-sampling#"
   ontology = adapter.create_ontology("http://example.org/pets-sampling")
   cat, dog = adapter.create_class(ns + "Cat"), adapter.create_class(ns + "Dog")
   adapter.owl_manager.addAxiom(ontology, adapter.create_subclass_of(
       adapter.create_object_intersection_of(cat, dog), factory.getOWLNothing()))

   # The atoms a network predicts, as assertions about the individual tom.
   assertions = {"Cat(tom)": ("class", ns + "Cat", ns + "tom"),
                 "Dog(tom)": ("class", ns + "Dog", ns + "tom")}
   oracle = ReasonerOracle(ontology, assertions, reasoner="elk")
   layer = SamplingWmc(oracle, ScoreFunction(n_samples=500), open_world=True, seed=0)

   # P(the asserted atoms are consistent) = 1 - 0.9 * 0.8
   estimate = layer(torch.tensor([0.9, 0.8], dtype=torch.float64))
   print(abs(estimate.item() - 0.28) < 4 * layer.last[0].value_se)
   print(oracle.stats()["calls"])        # four distinct worlds: four reasoner calls
   oracle.dispose()

.. testoutput::

   True
   4

Differences from the papers, and limits
---------------------------------------

* **WeightME** (Maene, Derkinderen and De Raedt, 2024): the estimator is the paper's. The
  model sampler is not (see above); with the circuit sampler the paper's unbiasedness holds
  and is tested. Probabilities of exactly 0 or 1 are outside the paper's assumption; the
  gradient entry of such an atom is 0. ``rao_blackwell=True`` (estimator name
  ``"weightme-rb"``) is an addition: the term of an atom is replaced by its expectation given
  the other atoms of the sampled model, which is 0 whenever the atom is free; same
  expectation, smaller variance, one more oracle evaluation per model and atom.
* **ISED** (Solko-Breslin et al., 2024): the oracle has two outputs (consistent or not),
  the aggregate is used as an estimate of the probability instead of being passed to a loss
  against a label, and the default normalisation is L1 (``normalize="l2"`` is the paper's).
  The estimator is biased and does not converge to the exact value; a test measures this.
* **EXAL** (Verreet et al., 2024): the bound and its reweighting are the paper's; the
  paper's diversity-seeking sampler (EXPLAIN) is replaced by whichever model sampler is used.
* **IndeCateR** (De Smet et al., 2023): the same samples are reused for every atom.
* At an atom whose probability is exactly 0 or 1, the score function and IndeCateR return
  the true partial derivative, while the exact layer returns 0 there (it clamps). Atoms
  clamped by evidence get no gradient in both.
* An amortised (learned) counter in the style of A-NeSI is not implemented.
* ``experiments/nesy_sampling/large_problem.py`` measures the estimators on a ground theory
  that the SDD compiler does not finish: samples, oracle calls, wall time and the standard
  error of the gradient.

What to expect at scale
-----------------------

Measured with that script on a random EL theory of 700 atoms and 3820 clauses (40 classes,
10 individuals), on one core. The SDD compiler was killed for memory (24 GB) after 405
seconds.

* **WeightME, 50 models from the SAT sampler:** 2 to 3 seconds and 10 000 to 14 000 SAT
  calls per gradient. With a nearly trained network (probabilities 0.98 / 0.02 around a
  model, WMC about 1e-4) the effective sample size was 40 of 50 and the standard error of a
  gradient entry 0.3, for entries of typical size 0.9; with Rao-Blackwellised terms 0.01, at
  twice the time.
* **The same with an untrained network** (probabilities between 0.3 and 0.7, WMC about
  1e-144): the importance weights degenerate. The effective sample size was 2 of 50, and
  the reported standard error (0.2) understates the spread between repeated estimates
  (0.7). The gradient still has the right order of magnitude, but check
  ``estimate.info["ess"]`` before trusting an error bar.
* **Score function, ISED, IndeCateR:** no satisfying world among 1000 samples in either of
  these regimes, so no gradient. They work once the network is confident (0.999 / 0.001).
* **Reasoner:** an ELK call on this ontology with a few hundred assertions took 2 to 7
  milliseconds, a SAT call 0.05 milliseconds; both gave the same answers on the same samples.
