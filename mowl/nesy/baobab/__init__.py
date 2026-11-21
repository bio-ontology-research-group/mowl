"""Baobab: neuro-symbolic learning over OWL 2 DL (SROIQ) by consequence-based compilation
to differentiable circuits.

Ported from the Baobab repository (commit fcd9846196b56a5b66ef3da4eda7641940751625);
see the documentation page ``nesy/baobab`` for what is ported and what is not.

Public entry points:

* :func:`compile_ontology` compiles an OWL API ontology into a :class:`BaobabCircuit`
  (grounded theory, SDD circuit, differentiable WMC layer);
* :func:`semantic_loss` is the semantic-loss training component;
* :func:`from_owlapi` translates an OWL API ontology into the SROIQ syntax of
  :mod:`mowl.nesy.baobab.syntax`.

PySDD is an optional dependency, needed only when a circuit is compiled.
"""

from mowl.nesy.baobab.compiler import BaobabCircuit, compile_ontology
from mowl.nesy.baobab.owl_loader import LoadResult, from_owlapi
from mowl.nesy.baobab.training import semantic_loss

__all__ = ["BaobabCircuit", "compile_ontology", "from_owlapi", "LoadResult",
           "semantic_loss"]
