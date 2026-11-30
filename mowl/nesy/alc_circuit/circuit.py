"""Compiled ALC ontologies: the public entry point of the ALC-to-circuit method.

``ALCCircuit`` ties the three stages together: the ALC axioms of an OWL API ontology
(:mod:`.owl`), their grounding to propositional formulas over concept and role assertion
atoms (:mod:`.grounding`) and the SDD with its differentiable weighted model counting layer
(:mod:`mowl.nesy.circuits`). Given probabilities for the atoms, for example from a neural
network, it returns the probability that the atoms form a model of the TBox
(``P(consistent)``, the semantic loss is its negative logarithm) and the probability of a
query concept at an individual given that the TBox holds.

Provenance: DL-NeSy repository (``neuro-symbolic-alc``), commit
9e3e9014929c42eeac2fa5824a77a7e6750758d4: ``DLCircuit`` (``dl_nesy/circuit.py``),
``SemanticLossLayer`` (``dl_nesy/wmc_layer.py``) and the conditional WMC of
``dl_nesy/conditional_wmc.py``. The shared back end covers what the ALC grounding needs
(arbitrary-arity disjunctive clauses, exact autograd through the SDD, WMC under evidence), so
the ALC-specific PySDD-WMC ``DLCircuit`` with its 2n-pass analytic gradient is not ported;
the source's model enumeration and sampling helpers (used by its diffusion model) are not
ported either.
"""

from __future__ import annotations

from typing import Mapping

import torch

from mowl.nesy.circuits import Circuit, GroundTheory, WmcLayer, compile_theory

from .concepts import Concept
from .grounding import GroundALC, ground_alc
from .owl import ALCOntology, alc_from_ontology


class ALCCircuit:
    """An ALC TBox grounded over a finite domain and compiled to an SDD.

    Use :meth:`from_ontology` for OWL API ontologies and :meth:`from_axioms` for GCIs built
    with :mod:`mowl.nesy.alc_circuit.concepts`. The finite-domain semantics and its limits
    are described in :mod:`mowl.nesy.alc_circuit.grounding`.

    :param ground: The grounded theory.
    :param alc: The ALC content it was grounded from (for reference), or ``None``.
    """

    def __init__(self, ground: GroundALC, alc: ALCOntology | None = None):
        if not ground.atoms:
            raise ValueError("The grounded theory has no atoms: the ontology mentions no "
                             "concept or role names.")
        self.ground = ground
        self.alc = alc
        self.circuit: Circuit = compile_theory(GroundTheory(ground.atoms, ground.clauses))
        self.layer = WmcLayer(self.circuit)
        self._queries: dict = {}

    # -- construction -------------------------------------------------------

    @classmethod
    def from_ontology(cls, ontology, n_witnesses: int = 0, individuals=(),
                      abox_as_constraints: bool = False, strict: bool = False
                      ) -> "ALCCircuit":
        """Compile the ALC part of an OWL API ontology.

        :param ontology: An ``OWLOntology`` (e.g. ``dataset.ontology``).
        :param n_witnesses: Anonymous domain elements that can witness existential
            restrictions.
        :param individuals: IRIs of further domain individuals; the ABox individuals are
            always in the domain.
        :param abox_as_constraints: Add the ABox assertions of the ontology as hard
            constraints. By default they are not: the class and role assertion atoms are the
            uncertain inputs of the circuit.
        :param strict: Raise on axioms outside ALC instead of skipping them (they are listed
            in ``circuit.alc.skipped``).
        """
        alc = alc_from_ontology(ontology, strict=strict)
        ground = ground_alc(alc.tbox, individuals=list(alc.individuals) + list(individuals),
                            concept_names=alc.concept_names, role_names=alc.role_names,
                            n_witnesses=n_witnesses,
                            abox=alc if abox_as_constraints else None)
        return cls(ground, alc)

    @classmethod
    def from_axioms(cls, tbox, individuals, n_witnesses: int = 0, concept_names=(),
                    role_names=()) -> "ALCCircuit":
        """Compile GCIs given as :class:`~mowl.nesy.alc_circuit.concepts.GCI` objects over
        the given individuals."""
        return cls(ground_alc(tbox, individuals, concept_names, role_names, n_witnesses))

    # -- atoms --------------------------------------------------------------

    @property
    def atoms(self) -> list[str]:
        """Atom names in the order of the probability vector."""
        return self.ground.atoms

    @property
    def n_atoms(self) -> int:
        return len(self.ground.atoms)

    def atom(self, concept: str, individual: str) -> int:
        """Index of the atom "``individual`` is an instance of ``concept``"."""
        return self.circuit.atom_to_lit[self.ground.concept_atom(concept, individual)] - 1

    def role_atom(self, role: str, subject: str, obj: str) -> int:
        """Index of the atom ``role(subject, obj)``."""
        return self.circuit.atom_to_lit[self.ground.role_atom(role, subject, obj)] - 1

    def probabilities(self, values: Mapping[str, float] | None = None,
                      default: float = 0.5, dtype=torch.float32) -> torch.Tensor:
        """A probability vector from a ``{atom name: probability}`` dict."""
        p = torch.full((self.n_atoms,), float(default), dtype=dtype)
        for name, v in (values or {}).items():
            p[self.circuit.atom_to_lit[name] - 1] = float(v)
        return p

    # -- model counting -----------------------------------------------------

    def model_count(self) -> int:
        """Number of assignments of the atoms that satisfy the TBox."""
        return self.circuit.model_count()

    def wmc(self, probs: torch.Tensor) -> torch.Tensor:
        """``P(TBox holds)`` for independent atoms with probabilities ``probs`` of shape
        ``(..., n_atoms)``. Differentiable."""
        return self.layer(probs)

    __call__ = wmc

    def semantic_loss(self, probs: torch.Tensor) -> torch.Tensor:
        """``-log P(TBox holds)``."""
        return self.layer.semantic_loss(probs)

    def wmc_with_evidence(self, probs: torch.Tensor, evidence: Mapping[str, bool]):
        """``P(TBox holds ∧ evidence)`` with the atoms in ``evidence`` fixed."""
        return self.layer.wmc_with_evidence(probs, dict(evidence))

    def conditional_log_likelihood(self, probs: torch.Tensor, evidence: Mapping[str, bool]):
        """``log P(evidence | TBox holds)``-style ratio ``log(WMC(Φ ∧ e) / WMC(Φ))``."""
        return self.layer.conditional_log_likelihood(probs, dict(evidence))

    def info(self) -> dict:
        """Circuit statistics."""
        return {"n_atoms": self.n_atoms, "n_clauses": len(self.ground.clauses),
                "sdd_size": self.circuit.size(), "model_count": self.model_count()}

    # -- queries ------------------------------------------------------------

    def query_layer(self, concept: Concept, individual: str) -> WmcLayer:
        """Layer for ``P(TBox holds ∧ concept(individual))``, compiled once per query."""
        key = (concept, individual)
        if key not in self._queries:
            q = self.ground.ground_concept(concept, individual)
            theory = GroundTheory(self.ground.atoms, list(self.ground.clauses) + [q])
            self._queries[key] = WmcLayer(compile_theory(theory))
        return self._queries[key]

    def query_probability(self, probs: torch.Tensor, concept: Concept, individual: str
                          ) -> torch.Tensor:
        """``P(concept(individual) | TBox holds)`` for independent atoms: the ratio of the
        counts of ``Φ ∧ q`` and ``Φ``. ``nan`` if the TBox has probability 0. For the
        subsumption ``C ⊑ D`` at an individual use the concept ``Or(Neg(C), D)``."""
        return self.query_layer(concept, individual)(probs) / self(probs)
