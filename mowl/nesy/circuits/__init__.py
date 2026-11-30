"""Shared back end of the model-counting neuro-symbolic methods: propositional formulas,
SDD compilation (PySDD, optional dependency) and a differentiable weighted model counting
layer whose evaluation engine and algebra (semiring) are parameters."""

from .formula import And, Atom, Formula, Not, Or, atoms_in, conj, disj, implies
from .circuit import Circuit, GroundTheory, compile_theory
from .semiring import (Semiring, ProbabilitySemiring, LogProbabilitySemiring,
                       MaxProductSemiring, MaxPlusSemiring, GodelSemiring,
                       ProductFuzzyAlgebra, LukasiewiczAlgebra, evaluate_formula,
                       get_semiring, list_semirings, register_semiring)
from .engines import (LayeredCircuit, LayeredEngine, RecursiveEngine, list_engines,
                      make_engine, register_engine)
from .wmc_layer import WmcLayer
from .decompose import ComponentWmc, MergedDisjunctions, split_components

__all__ = ["And", "Atom", "Formula", "Not", "Or", "atoms_in", "conj", "disj", "implies",
           "Circuit", "GroundTheory", "compile_theory", "WmcLayer",
           "Semiring", "ProbabilitySemiring", "LogProbabilitySemiring",
           "MaxProductSemiring", "MaxPlusSemiring", "GodelSemiring",
           "ProductFuzzyAlgebra", "LukasiewiczAlgebra", "evaluate_formula",
           "get_semiring", "list_semirings", "register_semiring",
           "LayeredCircuit", "LayeredEngine", "RecursiveEngine", "list_engines",
           "make_engine", "register_engine",
           "ComponentWmc", "MergedDisjunctions", "split_components"]
