"""Sampling-based estimation of the weighted model count, with the symbolic side as a
black box.

Compiling a ground theory to a circuit is exponential in the worst case and fails for
expressive ontologies of real size. The parts here estimate the probability that the
theory holds, and its gradient with respect to the atom probabilities, from samples; the
theory is only ever asked whether a sampled world is consistent. Three independent parts:

* **oracles** (:mod:`~mowl.nesy.sampling.oracles`, :mod:`~mowl.nesy.sampling.reasoner`):
  clause evaluation, the compiled circuit, a SAT solver, an OWL reasoner;
* **estimators** (:mod:`~mowl.nesy.sampling.estimators`) and the **model samplers**
  (:mod:`~mowl.nesy.sampling.samplers`) some of them need: score function, IndeCateR,
  WeightME, an ISED-style estimator, an EXAL-style bound;
* a **layer** (:mod:`~mowl.nesy.sampling.layer`) with the call shape of the exact
  :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`.

Any oracle can be combined with any estimator (with the restrictions the classes state);
a paper is one such combination. python-sat is an optional dependency, needed only by
:class:`SatOracle` (``pip install mowl-borg[nesy-sampling]``).
"""

from .distribution import AtomDistribution
from .estimators import (ISED, Estimate, Estimator, ExactEnumeration, ExplanationBound,
                         IndeCateR, ScoreFunction, WeightME)
from .layer import SamplingWmc, sampling_layer
from .oracles import CircuitOracle, ClauseOracle, Oracle, SatOracle, theory_to_cnf
from .reasoner import ReasonerOracle
from .samplers import (CircuitModelSampler, ModelSample, RejectionModelSampler,
                       SequentialModelSampler)
from .theories import (GroundOntology, baobab_assertions, ground_baobab, ground_moose,
                       ground_moose_axioms, moose_assertions)

__all__ = ["AtomDistribution", "Estimate", "Estimator", "ExactEnumeration", "ScoreFunction",
           "IndeCateR", "WeightME", "ISED", "ExplanationBound", "SamplingWmc",
           "sampling_layer", "Oracle", "ClauseOracle", "CircuitOracle", "SatOracle",
           "ReasonerOracle", "theory_to_cnf", "ModelSample", "CircuitModelSampler",
           "RejectionModelSampler", "SequentialModelSampler", "GroundOntology",
           "ground_moose", "ground_moose_axioms", "ground_baobab", "moose_assertions",
           "baobab_assertions"]
