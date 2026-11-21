"""ALC-to-circuit neuro-symbolic learning (DL-NeSy): an ALC ontology is grounded to
propositional formulas over concept and role assertion atoms, compiled to an SDD, and
weighted model counting over it gives the differentiable probability that atom
probabilities (from any network) are consistent with the TBox.

Needs the optional dependency PySDD (``pip install pysdd``) for compilation.

Provenance: DL-NeSy repository (``neuro-symbolic-alc``), commit
9e3e9014929c42eeac2fa5824a77a7e6750758d4. See :mod:`.tableau`, :mod:`.grounding` and
:mod:`.circuit` for what is ported and what is changed.
"""

from .circuit import ALCCircuit
from .concepts import (GCI, And, Atom, Bot, Concept, Exists, ForAll, Neg, Or, Top, conjoin,
                       disjoin, nnf)
from .grounding import GroundALC, ground_alc
from .owl import ALCOntology, UnsupportedAxiom, alc_from_ontology, concept_from_owl
from .tableau import ALCTableau, ChoicePoint, TableauLimitError, TableauResult
from .training import semantic_loss_step

__all__ = ["ALCCircuit", "GCI", "And", "Atom", "Bot", "Concept", "Exists", "ForAll", "Neg",
           "Or", "Top", "conjoin", "disjoin", "nnf", "GroundALC", "ground_alc", "ALCOntology",
           "UnsupportedAxiom", "alc_from_ontology", "concept_from_owl", "ALCTableau",
           "ChoicePoint", "TableauLimitError", "TableauResult", "semantic_loss_step"]
