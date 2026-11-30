ALC-to-circuit (DL-NeSy)
========================

:mod:`mowl.nesy.alc_circuit` compiles the :math:`\mathcal{ALC}` part of an OWL ontology into
a Sentential Decision Diagram (SDD). Weighted model counting (WMC) over the circuit gives, for
probabilities of class and role assertions that any network predicts, the *differentiable
probability that they are consistent with the TBox*. Its negative logarithm is the semantic
loss of Xu et al. (2018). The method is the ALC path of DL-NeSy (source repository
``neuro-symbolic-alc``, commit ``9e3e9014929c42eeac2fa5824a77a7e6750758d4``). It needs the
optional dependency PySDD: ``pip install pysdd`` (or ``pip install mowl-borg[nesy]``).

Nothing is learned in mOWL: the circuit is built exactly from the ontology. The network that
predicts the atom probabilities, the datasets (MNIST, CIFAR) and the baselines of the paper
stay in the source repository.

Pipeline
--------

1. **Reading.** :func:`~mowl.nesy.alc_circuit.alc_from_ontology` translates the class
   expressions of an OWL API ontology into the concept AST of
   :mod:`mowl.nesy.alc_circuit.concepts`: ``SubClassOf``, ``EquivalentClasses``,
   ``DisjointClasses``, domain and range, class and (negative) role assertions;
   named classes, :math:`\top`, :math:`\bot`, :math:`\neg`, :math:`\sqcap`, :math:`\sqcup`,
   :math:`\exists`, :math:`\forall`. Other axioms are listed in ``skipped``.
2. **Grounding.** :func:`~mowl.nesy.alc_circuit.ground_alc` makes one Boolean atom per
   (concept name, individual) and per (role name, individual, individual), and grounds
   every GCI :math:`C \sqsubseteq D` at every domain element as the formula of
   :math:`\mathrm{nnf}(\neg C \sqcup D)`, with
   :math:`(\exists r.C)(x) = \bigvee_y\, r(x,y) \wedge C(y)` and
   :math:`(\forall r.C)(x) = \bigwedge_y\, \neg r(x,y) \vee C(y)`.
3. **Compilation.** :func:`mowl.nesy.circuits.compile_theory` compiles the formulas to an
   SDD; :class:`mowl.nesy.circuits.WmcLayer` evaluates it as a torch function with exact
   gradients.

Worked example
--------------

An ALC ontology with disjunction, disjointness, an existential and a universal restriction:
an animal is a herbivore or a carnivore, which are disjoint, herbivores eat only plants and
animals and plants are disjoint.

.. testcode::

   import torch
   from java.util import HashSet
   from mowl.owlapi import OWLAPIAdapter
   from mowl.nesy.alc_circuit import ALCCircuit, Atom, Neg, Or

   ns = "http://example.org/eco#"
   ad = OWLAPIAdapter()
   ont = ad.create_ontology(ns + "eco")
   Animal, Plant, Herb, Carn = (ad.create_class(ns + n)
                                for n in ("Animal", "Plant", "Herbivore", "Carnivore"))
   eats = ad.create_object_property(ns + "eats")
   axioms = HashSet()
   axioms.add(ad.create_subclass_of(Animal, ad.create_object_union_of(Herb, Carn)))
   axioms.add(ad.create_disjoint_classes(Herb, Carn))
   axioms.add(ad.create_disjoint_classes(Animal, Plant))
   axioms.add(ad.create_subclass_of(Herb, ad.create_object_all_values_from(eats, Plant)))
   axioms.add(ad.create_class_assertion(Animal, ad.create_individual(ns + "rabbit")))
   axioms.add(ad.create_class_assertion(Plant, ad.create_individual(ns + "grass")))
   ad.owl_manager.addAxioms(ont, axioms)

   circuit = ALCCircuit.from_ontology(ont)       # domain: rabbit, grass
   print(circuit.n_atoms, "atoms,", circuit.model_count(), "consistent assignments")

   # Probabilities of the atoms from a network; here fixed numbers.
   p = circuit.probabilities(default=0.5)
   p[circuit.atom(ns + "Herbivore", ns + "rabbit")] = 0.9
   p[circuit.atom(ns + "Carnivore", ns + "rabbit")] = 0.9    # contradicts the disjointness
   p.requires_grad_(True)

   consistent = circuit(p)               # P(the TBox holds)
   loss = circuit.semantic_loss(p)       # -log of it
   loss.backward()
   assert p.grad.abs().sum() > 0

   # Hard 0/1 probabilities decide consistency exactly, like a reasoner would.
   ok = circuit.probabilities(default=0.0)
   ok[circuit.atom(ns + "Animal", ns + "rabbit")] = 1.0
   ok[circuit.atom(ns + "Herbivore", ns + "rabbit")] = 1.0
   ok[circuit.atom(ns + "Plant", ns + "grass")] = 1.0
   assert abs(circuit(ok).item() - 1.0) < 1e-5

   # Query: probability that the rabbit is a herbivore, given that the TBox holds.
   q = circuit.query_probability(circuit.probabilities(default=0.5), Atom(ns + "Herbivore"),
                                 ns + "rabbit")
   print(round(float(q), 3))

.. testoutput::

   12 atoms, 660 consistent assignments
   0.224

Training uses the semantic loss next to the supervised loss on the atoms that have labels;
:func:`~mowl.nesy.alc_circuit.semantic_loss_step` is that step for any network that returns
probabilities of shape ``(batch, n_atoms)``.

The tableau variant
-------------------

The DL-NeSy paper also gives a second compilation, from the ALC tableau. Every application
of the :math:`\sqcup`-rule is a Boolean choice variable, and the formula :math:`\psi(d)` is
true when following the choices :math:`d` reaches a clash-free completion tree.
:class:`~mowl.nesy.alc_circuit.ALCTableau` computes it:

.. testcode::

   from mowl.nesy.alc_circuit import ALCTableau, GCI, And, Atom, Bot, Exists, Or

   A, B, C = Atom("A"), Atom("B"), Atom("C")
   tableau = ALCTableau([GCI(B, Exists("r", Bot()))])   # B is unsatisfiable
   result = tableau.build(Or(B, C))
   assert result.is_satisfiable
   assert tableau.entails_subsumption(Or(B, C), C)
   assert not tableau.is_satisfiable(And(B, C))
   print(len(result.choice_points), "choice variables")
   print(result.circuit().model_count(), "open completion tree choice")

.. testoutput::

   2 choice variables
   1 open completion tree choice

Expressivity and limits
-----------------------

* **ALC with ABox.** Inverse roles, number restrictions, nominals, role axioms and data
  properties are not handled (SROIQ is the subject of the Baobab method, EL++ of Moose).
* **Finite-domain semantics.** The domain is the individuals plus ``n_witnesses`` anonymous
  elements. A satisfying assignment is a model of the TBox over that domain, so the circuit
  is sound for consistency; it is not complete when more fresh individuals are needed than
  the domain has (increase ``n_witnesses``). Without existential restrictions the witnesses
  are not needed.
* **Size.** The number of atoms is :math:`|N_C| |\Delta| + |N_R| |\Delta|^2` and the SDD grows
  steeply with the domain (on the ecology ontology of the source, 5 individuals give about
  :math:`10^4` nodes and 6 individuals about :math:`5 \cdot 10^4`, a factor of 4 to 5 per
  added individual); this is for small domains.
* **Independence.** Atoms are independent given the network, which is what the semantic loss
  assumes and what admits reasoning shortcuts. Methods that avoid it (diffusion, mixtures) are
  in the source repository.
* **Tableau variant.** Exponential in the worst case; capped by ``max_nodes`` and
  ``max_branches``.

What differs from the source
----------------------------

* The source tableau follows one branch of each :math:`\sqcup` and calls a concept satisfiable
  if any node of the tree has no clash; it does not produce :math:`\psi`. Here both branches
  are explored and :math:`\psi` is returned.
* The source grounded a few axiom shapes in code and left :math:`\sqcup` and :math:`\exists`
  to hand-written clauses in the experiment scripts; here every ALC axiom is grounded, and
  the ontology comes from the OWL API.
* The source's PySDD-based ``DLCircuit`` with a ``2n``-pass analytic gradient is replaced by
  the shared back end (:mod:`mowl.nesy.circuits`), which differentiates through the SDD.
* Not ported: EL++ completion, the SROIQ tableau and role automata, the diffusion models,
  reasoning-shortcut evaluation, the baselines and the MNIST/CIFAR experiment scripts.
