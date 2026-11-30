"""Moose: EL++ to Horn program (ELK completion calculus) to SDD to weighted model counting.

Port of the Moose method (Moose repository, commit d431c593b91643754626622baaf7752896fec88b)
to mOWL: ontologies come in as OWL API objects and are normalised by mOWL; the ELK-style
completion, the Horn translation, the finite-domain grounding, the reasoning-shortcut
tools and the RS-aware training objective are the method and are ported.

Main entry points: :func:`compile_ontology` (OWL API ontology) and :func:`compile_axioms`
(normalised axioms), both returning a :class:`MooseCircuit`; :class:`SemanticLoss` and
:class:`RsAwareLoss` as training components. Needs PySDD (optional) to compile.

:class:`MooseProofs` is the proof-based route: it compiles, for one query, only the
provenance of that query over the probabilistic assertions (exact, top-k proofs, or lower
and upper bounds; :mod:`mowl.nesy.circuits.provenance`, :mod:`mowl.nesy.circuits.bounds`).
"""

from mowl.nesy.moose.axioms import (BOTTOM, NF1, NF2, NF3, NF4, NF5, NF6, NF7, TOP)
from mowl.nesy.moose.completion import Completion, CompletionResult
from mowl.nesy.moose.compiler import MooseCircuit, compile_axioms, compile_ontology
from mowl.nesy.moose.domain import Domain, concept_atom, role_atom
from mowl.nesy.moose.ground_horn import GroundTheory, ground
from mowl.nesy.moose.horn import HornProgram, to_horn
from mowl.nesy.moose.proofs import MooseProofs
from mowl.nesy.moose.shortcuts import RsContext, enumerate_witnesses
from mowl.nesy.moose.training import RsAwareLoss, SemanticLoss

__all__ = ["TOP", "BOTTOM", "NF1", "NF2", "NF3", "NF4", "NF5", "NF6", "NF7", "Completion",
           "CompletionResult", "MooseCircuit", "compile_axioms", "compile_ontology", "Domain",
           "concept_atom", "role_atom", "GroundTheory", "ground", "HornProgram", "to_horn",
           "RsContext", "enumerate_witnesses", "RsAwareLoss", "SemanticLoss", "MooseProofs"]
