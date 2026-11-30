"""Neuro-symbolic learning by weighted model counting.

An ontology is translated to a propositional theory over ground atoms (class and role
assertions about a finite set of individuals), compiled to a circuit (SDD), and the
probability that the theory holds is computed differentiably from per-atom probabilities
given by any neural network.

* :mod:`mowl.nesy.circuits`: shared back end (formulas, SDD compilation, differentiable
  weighted model counting). PySDD is an optional dependency (``pip install mowl-borg[nesy]``);
* :mod:`mowl.nesy.moose`: Moose, EL++ to Horn program (ELK completion calculus) to circuit;
* :mod:`mowl.nesy.alc_circuit`: DL-NeSy, ALC ontologies to circuits (finite-domain grounding
  and a tableau with choice variables);
* :mod:`mowl.nesy.baobab`: Baobab, SROIQ (OWL 2 DL) by consequence-based compilation.
"""
