"""Shared back end of the model-counting neuro-symbolic methods.

* :mod:`mowl.nesy.circuits.formula`: propositional formulas (no dependencies);
* :mod:`mowl.nesy.circuits.circuit`: compilation of a ground theory to an SDD (needs the
  optional dependency PySDD, imported only when a theory is compiled);
* :mod:`mowl.nesy.circuits.wmc_layer`: differentiable weighted model counting in PyTorch.
"""
