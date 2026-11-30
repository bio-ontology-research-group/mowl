Neuro-symbolic learning by model counting
=========================================

Methods that compile an ontology into a logical circuit whose weighted model count is a
differentiable function of the probabilities of ground atoms, so that a neural network can
be trained with the ontology as a constraint. The three methods share one back end
(:doc:`circuits`), in which the way a circuit is compiled, the engine that evaluates it and
the algebra it is evaluated in are separate choices.

.. toctree::
   :maxdepth: 1

   moose
   proofs
   alc_circuit
   baobab
   circuits
   sampling
