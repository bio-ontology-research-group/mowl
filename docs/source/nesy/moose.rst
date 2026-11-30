Moose: EL++ to Horn to circuit
==============================

Moose compiles an EL++ ontology to a propositional circuit and computes, differentiably, the
probability that the ontology holds when a neural network gives probabilities to class and
role assertions about a finite set of individuals. It is the method of the Moose repository
of the Bio-Ontology Research Group (``bio-ontology-research-group/moose``, ported from commit
``d431c593b91643754626622baaf7752896fec88b``). Nothing is embedded: the network is yours;
Moose supplies the symbolic part and the loss.

Pipeline
--------

1. **Normalise.** mOWL's EL normaliser (:class:`mowl.ontology.normalize.ELNormalizer`) turns
   the TBox into the normal forms ``A ⊑ B``, ``A ⊓ B ⊑ C``, ``A ⊑ ∃r.B``, ``∃r.A ⊑ B`` and
   their ``⊥`` variants; role inclusions, role chains and transitivity come from
   :func:`mowl.ontology.normalize.extract_role_axioms`.
2. **Saturate** with the ELK completion calculus (:class:`mowl.nesy.moose.Completion`).
3. **Translate to a Horn program** (:func:`mowl.nesy.moose.to_horn`): a definite part
   (``B(x) ← A₁(x), …``) and an integrity part (``← A₁(x), …``, from ``⊑ ⊥`` and
   disjointness). Both are Horn, only the first is a definite program.
4. **Ground** over a finite domain of individuals (:func:`mowl.nesy.moose.ground`): atoms
   ``C(a)`` and ``r(a,b)``. Existentials on the right are open world and are not grounded.
5. **Compile** to an SDD (needs the optional dependency PySDD) and count: the
   :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer` computes the probability that the
   theory holds when every atom is true independently with the probability the network
   gives it.

Steps 1 to 5 are done by :func:`mowl.nesy.moose.compile_ontology`, which returns a
:class:`~mowl.nesy.moose.MooseCircuit`. Steps 2 to 5 alone are
:func:`mowl.nesy.moose.compile_axioms`, on axioms written directly in normal form.

Worked example
--------------

.. testcode::

   import torch
   from mowl.owlapi import OWLAPIAdapter
   from mowl.nesy.moose import compile_ontology, SemanticLoss

   adapter = OWLAPIAdapter()
   factory = adapter.data_factory
   ns = "http://example.org/pets#"
   ontology = adapter.create_ontology("http://example.org/pets")
   cat, dog, animal = (adapter.create_class(ns + n) for n in ("Cat", "Dog", "Animal"))
   tom = adapter.create_individual(ns + "tom")
   for axiom in [adapter.create_subclass_of(cat, animal),
                 adapter.create_subclass_of(
                     adapter.create_object_intersection_of(cat, dog), factory.getOWLNothing()),
                 factory.getOWLDeclarationAxiom(dog), factory.getOWLDeclarationAxiom(tom)]:
       adapter.owl_manager.addAxiom(ontology, axiom)

   moose = compile_ontology(ontology)            # the domain is {tom}
   Cat, Dog, Animal = (moose.atom(ns + n, ns + "tom") for n in ("Cat", "Dog", "Animal"))

   # Probability that the ontology holds when a network says Cat 0.9, Dog 0.8, Animal 0.5.
   probs = moose.probabilities({Cat: 0.9, Dog: 0.8, Animal: 0.5}, dtype=torch.float64)
   print(round(moose.consistency(probs).item(), 4))

   # Exact questions, no probabilities.
   print(moose.is_consistent({Cat: True, Dog: True}))      # Cat and Dog are disjoint
   print(moose.entails(Animal, True, {Cat: True}))         # Cat is a subclass of Animal

   # Semantic loss as a training step: the observation is Cat(tom).
   logits = torch.zeros(len(moose.atoms), requires_grad=True)
   optimizer = torch.optim.Adam([logits], lr=0.2)
   loss_fn = SemanticLoss(moose.layer)
   for _ in range(60):
       optimizer.zero_grad()
       loss = loss_fn(torch.sigmoid(logits).unsqueeze(0), [{Cat: True}])
       loss.backward()
       optimizer.step()
   learned = torch.sigmoid(logits)
   print(bool(learned[moose.index(Animal)] > 0.9), bool(learned[moose.index(Dog)] < 0.1))

.. testoutput::

   0.19
   False
   True
   True True

In a real use ``probs`` comes from a network: place its outputs at their atoms with
``moose.probabilities({atom_name: tensor, ...})`` (the gradient is kept); ABox assertions
are set to probability 1 unless ``abox=False``. A batch is a tensor of shape
``(batch, len(moose.atoms))``.

Training components
-------------------

:class:`~mowl.nesy.moose.SemanticLoss` is ``-log P(theory ∧ evidence)`` averaged over a
batch; the evidence of an example is a dict from atom name to bool (the observed axioms).
:class:`~mowl.nesy.moose.RsAwareLoss` is the reasoning-shortcut-aware objective of the
Moose paper: the semantic loss plus a hinge ``max(0, m + SL(truth) − SL(w))`` for every
reasoning-shortcut witness ``w``, that is every assignment that satisfies the theory and the
observed axioms but gives a target atom a wrong value. Witnesses are enumerated exactly on
the circuit with :func:`mowl.nesy.moose.enumerate_witnesses` (module
:mod:`mowl.nesy.moose.shortcuts`, with the metrics of the paper: witness count, witness
coverage, implicant collapse). Without witnesses the objective is the plain semantic loss.

Both include the probability of the observed atoms. The source repository clamps observed
atoms instead, so that the probability of the theory is conditional on the observations and
the network gets no gradient from them; ``joint=False`` gives that value.

Scope and limits
----------------

* **Expressivity:** :math:`\mathcal{ELH}(\circ)_\bot` with ABox: concept inclusions,
  conjunction, existential restrictions, ``⊥``, role inclusions, role chains (chains of more
  than two roles are split with fresh role names), class and role assertions. Nominals,
  inverse roles, unions, universals, cardinalities and concrete domains are dropped by the
  normaliser (with a warning). The grounding is sound; it is complete for reasoning on named
  individuals except role chains through an anonymous successor, which it does not derive.
  On random small ontologies, satisfiability, subsumption, ABox consistency and instance
  checking agree with ELK (``tests/nesy/test_moose.py``).
* **Scaling:** one atom per concept name and individual and one per role name and ordered
  pair of individuals. The SDD can grow exponentially; use small per-example domains.
  :doc:`circuits` describes the compile-time minimisation that delays this and the
  evaluation engines. Alternatively, compile only what a query depends on with
  :class:`~mowl.nesy.moose.MooseProofs` (:doc:`proofs`: proof-based compilation, top-k
  proofs, lower and upper bounds; note that it computes the probability that a query is
  derived, not the probability that the whole theory holds).
  :mod:`mowl.nesy.moose.modular` has the partitioning of a theory into modules that the
  source uses for its modular WMC.
* **Optional dependency:** PySDD (``pip install pysdd``, extra ``nesy``). Everything except
  compilation works without it.

Differences from the source repository
--------------------------------------

Fixed by default: the role hierarchy is a true transitive closure; role inclusions and role
compositions are grounded (the source documented this but did not do it); ``⊤ ⊑ B`` and
``∃r.A ⊑ ⊥`` are handled (the source dropped the first and crashed on the second); the
semantic loss includes the observed atoms (above). In the source, the RS-aware class is
commented out of ``moose/nesy/methods.py`` while its test still imports it; it is restored
from that block. The source's nominal normal forms are not ported (its saturation does not
use them).

Not ported, they stay in the Moose repository: perception networks, the MNIST, Pizzaiolo and
protein experiment drivers, the baselines (DeepProbLog, BEARS, NeSy-Diffusion, LTN), the
modular, sketched and hierarchical WMC layers, the SROIQ code (see ``mowl.nesy.baobab``),
the Lean 4 proofs, the papers and result files.
