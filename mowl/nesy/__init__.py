"""Neuro-symbolic learning by weighted model counting.

An ontology is translated to a propositional theory over ground atoms (class and role
assertions about a finite set of individuals), compiled to a circuit (SDD), and the
probability that the theory holds is computed differentiably from per-atom probabilities
given by any neural network.

* :mod:`mowl.nesy.circuits`: shared back end (formulas, SDD, WMC layer);
* :mod:`mowl.nesy.moose`: Moose, EL++ to Horn program (ELK completion) to circuit.
"""
