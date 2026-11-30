"""Compile an EL++ ontology to a circuit, and a torch layer on top of it.

This is the public entry point of Moose (mOWL port of the method of the Moose repository,
commit d431c593b91643754626622baaf7752896fec88b): normalised EL++ axioms are saturated
with the ELK completion calculus (:mod:`mowl.nesy.moose.completion`), translated to a Horn
program (:mod:`mowl.nesy.moose.horn`), grounded over a finite set of individuals
(:mod:`mowl.nesy.moose.ground_horn`) and compiled to an SDD
(:mod:`mowl.nesy.circuits.circuit`, needs PySDD). The compiled :class:`MooseCircuit`
computes, differentiably in the atom probabilities, the probability that the theory holds
under independent Bernoulli atoms (weighted model counting).

Typical use::

    moose = compile_ontology(ontology)               # needs the JVM and PySDD
    probs = moose.probabilities({moose.atom(C, a): p_net})
    moose.consistency(probs)                         # P(theory holds), differentiable

For tests and hard queries use :meth:`MooseCircuit.is_consistent` and
:meth:`MooseCircuit.entails` (exact, no probabilities).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import torch

from mowl.nesy.circuits.circuit import Circuit, compile_theory
from mowl.nesy.circuits.formula import Atom, Formula, Not, Or, conj
from mowl.nesy.circuits.wmc_layer import WmcLayer

from .axioms import BOTTOM, TOP, Axiom
from .completion import Completion, CompletionResult
from .domain import Domain
from .evidence import evidence_factor, joint_wmc
from .ground_horn import GroundTheory, ground
from .horn import HornProgram, to_horn


@dataclass
class _ExtendedTheory:
    atoms: list
    clauses: list


@dataclass
class MooseCircuit:
    """A compiled Moose theory: ground theory, SDD and WMC layer.

    :param theory: The ground theory (atoms, clauses, domain).
    :param circuit: The SDD.
    :param program: The Horn program the theory was grounded from.
    :param completion: The ELK saturation of the TBox.
    :param abox: Hard evidence read from the ABox (atom name to ``True``); empty when the
        circuit was compiled from axioms only.
    """

    theory: GroundTheory
    circuit: Circuit
    program: HornProgram
    completion: CompletionResult
    abox: dict[str, bool] = field(default_factory=dict)

    def __post_init__(self):
        self.layer = WmcLayer(self.circuit)

    # ------------------------------------------------------------------ atoms

    @property
    def atoms(self) -> list[str]:
        """Atom names, in the order of the probability vectors."""
        return self.theory.atoms

    @property
    def individuals(self) -> tuple[str, ...]:
        return self.theory.domain.individuals

    def atom(self, concept: str, individual: str) -> str:
        """Name of the atom ``concept(individual)``."""
        return self.theory.concept_atoms[(concept, individual)]

    def role_atom(self, role: str, source: str, target: str) -> str:
        """Name of the atom ``role(source, target)``."""
        return self.theory.role_atoms[(role, source, target)]

    def index(self, atom: str) -> int:
        """Position of ``atom`` in the probability vectors."""
        return self.theory.atom_index[atom]

    def probabilities(self, values: Mapping[str, float] | None = None, default: float = 0.5,
                      abox: bool = True, dtype=torch.float32) -> torch.Tensor:
        """A probability vector over all atoms.

        Atoms start at ``default``; ABox atoms are set to 1 when ``abox`` is true; then
        ``values`` (atom name to a float or a 0-dim tensor, which keeps its gradient)
        overrides. Use it to place the outputs of a network at their atoms.
        """
        vec = [default] * len(self.atoms)
        if abox:
            for name in self.abox:
                vec[self.index(name)] = 1.0
        cols = [torch.tensor(v, dtype=dtype) for v in vec]
        for name, v in (values or {}).items():
            cols[self.index(name)] = torch.as_tensor(v, dtype=dtype).reshape(())
        return torch.stack(cols)

    # ------------------------------------------------------------ differentiable

    def consistency(self, atom_probs: torch.Tensor,
                    evidence: Mapping[str, bool] | None = None,
                    joint: bool = True) -> torch.Tensor:
        """Probability that the theory holds when each atom is true independently with
        probability ``atom_probs`` (shape ``(..., n_atoms)``). With 0/1 probabilities this
        is 1 exactly when the assignment is a model.

        With ``evidence`` (atom name to bool) it is ``P(theory ∧ evidence)``, including the
        probability of the observed atoms; ``joint=False`` clamps them instead and gives
        ``P(theory | evidence)`` (see :mod:`mowl.nesy.moose.evidence`)."""
        if evidence:
            return joint_wmc(self.layer, atom_probs, evidence, joint)
        return self.layer(atom_probs)

    def semantic_loss(self, atom_probs: torch.Tensor,
                      evidence: Mapping[str, bool] | None = None,
                      joint: bool = True) -> torch.Tensor:
        """``-log consistency``: the semantic loss of Xu et al. (2018)."""
        wmc = self.consistency(atom_probs, evidence, joint)
        return -torch.log(wmc.clamp_min(torch.finfo(atom_probs.dtype).tiny))

    def posterior(self, atom_probs: torch.Tensor, query: Mapping[str, bool],
                  evidence: Mapping[str, bool] | None = None) -> torch.Tensor:
        """``P(query | theory, evidence)`` under the independent atoms: the probability of
        the query atoms times the WMC with query and evidence clamped, divided by the WMC
        with the evidence clamped. ``nan`` (0/0) if the evidence contradicts the theory."""
        ev = dict(evidence or {})
        both = dict(ev)
        both.update(query)
        num = self.layer.wmc_with_evidence(atom_probs, both) * evidence_factor(
            self.layer, atom_probs, dict(query))
        den = self.layer.wmc_with_evidence(atom_probs, ev) if ev else self.layer(atom_probs)
        return num / den

    def formula_probability(self, atom_probs: torch.Tensor, formula: Formula,
                            evidence: Mapping[str, bool] | None = None) -> torch.Tensor:
        """``P(formula | theory, evidence)`` for an arbitrary formula over the atoms (for
        example :meth:`subsumption`). Compiles the theory with the formula added."""
        extended = compile_theory(_ExtendedTheory(self.atoms, self.theory.clauses + [formula]))
        ext_layer = WmcLayer(extended)
        ev = dict(evidence or {})
        num = ext_layer.wmc_with_evidence(atom_probs, ev) if ev else ext_layer(atom_probs)
        den = self.layer.wmc_with_evidence(atom_probs, ev) if ev else self.layer(atom_probs)
        return num / den

    def subsumption(self, sub: str, sup: str) -> Formula:
        """The formula ``⋀ₐ (sub(a) → sup(a))`` over all individuals: the query axiom
        ``sub ⊑ sup`` restricted to the domain. ``sub``/``sup`` may be ``⊤`` or ``⊥``."""
        def lit(c, a):
            if c == TOP:
                return None
            if c == BOTTOM:
                return False
            return Atom(self.atom(c, a))
        parts = []
        for a in self.individuals:
            left, right = lit(sub, a), lit(sup, a)
            if left is False or right is None:
                continue                       # ⊥ ⊑ X and X ⊑ ⊤ hold trivially
            if left is None:
                parts.append(right if right is not False else Or(()))
            elif right is False:
                parts.append(Not(left))
            else:
                parts.append(Or((Not(left), right)))
        return conj(parts)

    # ---------------------------------------------------------------- hard (exact)

    def _hard(self, evidence: Mapping[str, bool] | None, use_abox: bool):
        ev = dict(self.abox) if use_abox else {}
        ev.update(evidence or {})
        return {n: ((1.0, 0.0) if v else (0.0, 1.0)) for n, v in ev.items()}

    def is_consistent(self, evidence: Mapping[str, bool] | None = None,
                      abox: bool = True) -> bool:
        """Whether some model satisfies the theory, the ABox (if ``abox``) and ``evidence``
        (atom name to bool). Exact, no probabilities."""
        return self.circuit.wmc(self._hard(evidence, abox)) > 0

    def entails(self, atom: str, value: bool = True,
                evidence: Mapping[str, bool] | None = None, abox: bool = True) -> bool:
        """Whether every model of the theory, the ABox (if ``abox``) and ``evidence``
        gives ``atom`` the value ``value``. True for every atom if they are inconsistent."""
        w = self._hard(evidence, abox)
        if atom in w:
            if w[atom] == ((1.0, 0.0) if value else (0.0, 1.0)):
                return True
            return self.circuit.wmc(w) == 0        # contradicted by the evidence
        w[atom] = (0.0, 1.0) if value else (1.0, 0.0)
        return self.circuit.wmc(w) == 0

    def model_count(self) -> int:
        """Number of models of the theory over all atoms."""
        return self.circuit.model_count()

    def stats(self) -> dict:
        """Sizes: ``individuals``, ``atoms``, ``clauses``, ``sdd_nodes``."""
        return {"individuals": len(self.individuals), "atoms": len(self.atoms),
                "clauses": len(self.theory.clauses), "sdd_nodes": self.circuit.size()}


def compile_axioms(axioms: Iterable[Axiom], individuals: Sequence[str], *,
                   extra_concepts: Iterable[str] = (), extra_roles: Iterable[str] = (),
                   abox: Mapping[str, bool] | None = None) -> MooseCircuit:
    """Compile normalised axioms (:mod:`mowl.nesy.moose.axioms`) over ``individuals``.

    :param extra_concepts: Concept names that need atoms but occur in no axiom.
    :param extra_roles: Likewise for role names.
    :param abox: Hard evidence (atom name to bool) to remember as the ABox.
    """
    axioms = list(axioms)
    completion = Completion(axioms).saturate()
    program = to_horn(completion, axioms)
    theory = ground(program, Domain(tuple(individuals)), extra_concepts=extra_concepts,
                    extra_roles=extra_roles)
    return MooseCircuit(theory=theory, circuit=compile_theory(theory), program=program,
                        completion=completion, abox=dict(abox or {}))


def compile_ontology(ontology, individuals: Sequence[str] | None = None) -> MooseCircuit:
    """Compile an OWL API ontology (EL++, see :mod:`mowl.nesy.moose.from_owl`).

    The domain is the set of named individuals of the ABox plus ``individuals`` (IRIs). An
    ontology without ABox needs ``individuals``: one generic individual is enough to ask
    satisfiability and subsumption questions. Needs the JVM and PySDD.
    """
    from .from_owl import read_ontology
    data = read_ontology(ontology)
    domain = list(data.individuals)
    for ind in individuals or ():
        if ind not in domain:
            domain.append(ind)
    if not domain:
        raise ValueError("The ontology has no individuals: pass `individuals`, e.g. "
                         "['http://example.org/x'] (one generic individual).")
    extra_concepts = set(data.concepts) | {c for c, _ in data.class_assertions
                                           if c not in (TOP, BOTTOM)}
    extra_roles = set(data.roles) | {r for r, _, _ in data.role_assertions}
    return compile_axioms(data.axioms, domain, extra_concepts=extra_concepts,
                          extra_roles=extra_roles, abox=data.evidence())
