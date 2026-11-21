Baobab: neuro-symbolic learning over OWL 2 DL
=============================================

Baobab compiles an OWL 2 DL (SROIQ) ontology with a finite ABox into a Sentential
Decision Diagram (SDD) over *ground atoms*: one propositional variable ``C(a)`` for every
class ``C`` and named individual ``a``, and one ``r(a,b)`` for every object property ``r``
and pair of individuals. The weighted model count (WMC) of the SDD, when every atom is true
with a given probability and the atoms are independent, is the probability that the
ontology has a model. It is differentiable in the atom probabilities, so a neural network
that predicts the atoms can be trained against the ontology, with or without labels
(semantic loss). The catalogue key is ``baobab``; see the card in the :doc:`method catalogue
</methods/catalogue>` for the guarantees and limitations.

The method is the one of the Baobab repository
(``bio-ontology-research-group/baobab``, ported from commit
``fcd9846196b56a5b66ef3da4eda7641940751625``). In mOWL it is the package
:mod:`mowl.nesy.baobab`, on top of the circuit back end :mod:`mowl.nesy.circuits` (formulas,
SDD compilation and the differentiable WMC layer) that the model-counting methods share.
PySDD is an optional dependency, needed when a circuit is compiled::

    pip install PySDD

Pipeline
--------

1. The OWL API ontology is translated into SROIQ syntax
   (:func:`mowl.nesy.baobab.from_owlapi`). This replaces the py-horned-owl loader of the
   source repository and handles the same constructors: ``⊓ ⊔ ¬ ∃ ∀``, ``hasValue``,
   ``oneOf``, ``hasSelf``, qualified and unqualified number restrictions, inverse
   properties and the universal role in class expressions, domain and range, role
   hierarchies, role chains, transitive, symmetric, asymmetric, reflexive, irreflexive,
   functional and inverse functional properties, inverse and disjoint properties,
   and assertions (including negative role assertions, same and different individuals).
   What cannot be translated (datatypes, ``HasKey``, SWRL, anonymous individuals, an inverse
   property inside a role axiom) is counted in ``LoadResult.skipped``.
2. The syntax is normalised into DL-clauses (structural transformation).
3. Optionally, the TBox is saturated by consequence-based hyperresolution.
4. The clauses and the SROIQ extensions (nominals, number restrictions, role
   characteristics, chains, equality) are grounded over the finite set of named individuals.
5. The propositional theory is compiled to an SDD and wrapped in a WMC layer.

Worked example
--------------

An ontology says that a bird flies or is a penguin, and that penguins do not fly. A
network (here just a vector of logits) states probabilities for the atoms; the ontology
turns them into a probability that they are consistent.

.. testcode::

    import torch
    import mowl
    from mowl.owlapi import OWLAPIAdapter
    from org.semanticweb.owlapi.model import IRI
    from mowl.nesy.baobab import compile_ontology, semantic_loss

    ad = OWLAPIAdapter()
    ns = "http://example.org/birds#"
    ontology = ad.create_ontology("http://example.org/birds")
    bird, flying, penguin = (ad.create_class(ns + c) for c in ("Bird", "Flying", "Penguin"))
    tweety = ad.data_factory.getOWLNamedIndividual(IRI.create(ns + "tweety"))
    for axiom in (
            ad.create_subclass_of(bird, ad.create_object_union_of(flying, penguin)),
            ad.create_subclass_of(penguin, ad.create_complement_of(flying)),
            ad.data_factory.getOWLClassAssertionAxiom(bird, tweety)):
        ad.owl_manager.addAxiom(ontology, axiom)

    compiled = compile_ontology(ontology)        # grounded over the individual tweety
    print(compiled.observable)

    # Probability that the atoms are consistent with the ontology.
    probs = compiled.atom_probs({"Bird(tweety)": 1.0, "Flying(tweety)": 1.0,
                                 "Penguin(tweety)": 0.0})
    print(float(compiled.consistency_probability(probs)))
    probs = compiled.atom_probs({"Bird(tweety)": 1.0, "Flying(tweety)": 1.0,
                                 "Penguin(tweety)": 1.0})
    print(float(compiled.consistency_probability(probs)))

    # Probability of a query axiom given the ontology: if tweety is no penguin it flies.
    probs = compiled.atom_probs({"Bird(tweety)": 1.0, "Penguin(tweety)": 0.0})
    query = ad.data_factory.getOWLClassAssertionAxiom(flying, tweety)
    print(float(compiled.query_probability(probs, query)))

    # Training: start from logits that violate the ontology and minimise the semantic loss.
    logits = torch.full((compiled.n_atoms,), 2.0)
    logits[compiled.atom_index("Penguin(tweety)")] = 1.0      # break the symmetry
    logits.requires_grad_(True)
    optimiser = torch.optim.Adam([logits], lr=0.1)
    for _ in range(100):
        optimiser.zero_grad()
        loss = semantic_loss(compiled, torch.sigmoid(logits))
        loss.backward()
        optimiser.step()
    final = compiled.consistency_probability(torch.sigmoid(logits)).item()
    print(final > 0.9)

.. testoutput::

    ['Bird(tweety)', 'Flying(tweety)', 'Penguin(tweety)']
    1.0
    0.0
    1.0
    True

Atoms and probabilities
-----------------------

``compiled.atom_names`` lists all atoms in the order of the probability vectors, and
``compiled.atom_probs({name: p})`` builds a vector (atoms not given get 0.5). The atoms of
the signature are ``compiled.observable``; the normalisation also introduces *auxiliary*
atoms (fresh names for complex class expressions, nominals, inverse properties). They are
not uncertain: by default they are existentially quantified in the circuit
(``project_auxiliary=True``), so that the WMC is exactly the probability that the signature
atoms extend to a model. With ``project_auxiliary=False`` they are ordinary atoms, as in the
source repository. Atoms asserted in the ABox are forced to be true; their probability then
multiplies into the count.

Setting the probabilities of all signature atoms to 0 or 1 turns the WMC into a consistency
check: it is 1 if and only if the ontology together with that assignment is consistent
(under unique names, over the chosen domain). The tests compare this with HermiT.

Compiling
---------

.. autofunction:: mowl.nesy.baobab.compile_ontology

.. autoclass:: mowl.nesy.baobab.BaobabCircuit
   :members: atom_names, atom_index, concept_atom, role_atom, equality_atom, atom_probs,
      consistency_probability, semantic_loss, conditional_log_likelihood, query_probability,
      model_count

.. autofunction:: mowl.nesy.baobab.from_owlapi

Saturation or not
-----------------

``compile_ontology(..., saturate=True)`` runs the consequence-based saturation before
grounding. It is needed for consequences that go through an existential witness: with
``A ⊑ ∃r.B`` and ``B ⊑ ⊥``, ``A(a)`` is inconsistent, but without saturation the grounder
(which drops clauses that mention witnesses) does not see it. The saturation is a clause
closure, exponential in the worst case, and does not finish in reasonable time on larger
ontologies (the source repository's experiments never use it for their benchmark
ontologies); the default is ``saturate=False``.

Scaling and limits
------------------

* **Finite domain.** The theory is grounded over the named individuals given at compile
  time. Witnesses of existential restrictions are not domain elements. Unique names are
  assumed unless identity is asserted.
* **Circuit size.** There is one variable per class and individual, one per property and
  pair of individuals; the equality predicate (needed only for nominals, number
  restrictions, functional properties and identity axioms) and role chains are cubic in the
  domain size, and the SDD may be exponentially large. ``role_typing`` and
  ``closed_qexists`` shrink the circuit when the ontology allows it.
* **Queries.** ``query_probability`` reads class axioms over the finite domain and allows
  Boolean combinations of named classes.

Training
--------

The compiler and the WMC layer are the method. :func:`mowl.nesy.baobab.semantic_loss` is a
small training component, independent of them: the (conditional) negative log-likelihood of
the ontology and the observed atoms, for a batch of atom probabilities. The credal-set loss
of the source repository (:class:`mowl.nesy.baobab.credal_loss.CredalLoss`) is another such
component. The perception networks, the MNIST and Pizzaiolo experiment drivers, the
baselines (DeepProbLog, BEARS), the EL++ pipeline (Moose), the Lean development and the
result files live in the source repository and are not part of mOWL.
