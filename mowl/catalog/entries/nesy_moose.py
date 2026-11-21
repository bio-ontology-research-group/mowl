"""Catalogue card of Moose (neuro-symbolic learning with EL++ by weighted model counting)."""

from mowl.catalog.card import (Family, Guarantee, GuaranteeKind as K, MethodCard, Origin,
                               Reference, Status)

_MOOSE = Reference(
    "moose",
    "Bio-Ontology Research Group (preprint). From EL++ to Horn: an ELK-based neuro-symbolic "
    "pipeline that addresses the independence assumption. Moose repository, "
    "commit d431c593b91643754626622baaf7752896fec88b.",
    "https://github.com/bio-ontology-research-group/moose")
_ELK = Reference(
    "kazakov2014",
    "Kazakov, Y., Krötzsch, M., Simančík, F. (2014). The Incredible ELK: From Polynomial "
    "Procedures to Efficient Reasoning with EL Ontologies. Journal of Automated Reasoning "
    "53(1):1-61.")
_XU = Reference(
    "xu2018",
    "Xu, J., Zhang, Z., Friedman, T., Liang, Y., Van den Broeck, G. (2018). A Semantic Loss "
    "Function for Deep Learning with Symbolic Knowledge. ICML 2018, PMLR 80.")

_T = "tests/nesy/test_moose.py::"

CARD = MethodCard(
    key="moose",
    name="Moose",
    family=Family.NEUROSYMBOLIC,
    region="sentential decision diagram (SDD) of a grounded Horn program",
    summary=(
        "An EL++ ontology is normalised, saturated with the ELK completion calculus and "
        "translated to a Horn program (a definite part and an integrity part for ⊑ ⊥ and "
        "disjointness). The program is grounded over a finite set of individuals, compiled "
        "to an SDD, and the probability that the theory holds under independent atom "
        "probabilities from any neural network is computed by differentiable weighted model "
        "counting. Used as a semantic loss, optionally with the reasoning-shortcut-aware "
        "margin objective. Nothing is embedded: the network supplies the probabilities of "
        "class and role assertions."),
    logic="EL++ without nominals and concrete domains: ELH(∘)⊥ with ABox, over a finite "
          "domain of named individuals",
    concepts="propositional atoms C(a), one per concept name and individual",
    roles="propositional atoms r(a,b), one per role name and ordered pair of individuals",
    individuals="the finite domain of the grounding (the named individuals of the ABox "
                "plus any the user adds)",
    status=Status.LEARNABLE,
    origin=Origin.REIMPLEMENTATION,
    implementation="mowl.nesy.moose.compiler.MooseCircuit",
    expressivity="ELH(∘)⊥ with ABox",
    tasks=(),
    axioms=("gci0", "gci1", "gci2", "gci3", "gci0_bot", "gci1_bot", "gci3_bot",
            "role_inclusion", "role_chain", "class_assertion", "object_property_assertion"),
    optional_dependencies=("pysdd",),
    references=(_MOOSE, _ELK, _XU),
    code_url="https://github.com/bio-ontology-research-group/moose",
    guarantees=(
        Guarantee(
            K.SOUNDNESS,
            "Every model of the ontology over the domain satisfies the grounded theory, so "
            "an unsatisfiable theory implies an inconsistent knowledge base, and an atom "
            "that holds in all models of the theory is entailed.",
            "moose, paper-neurips-old section 3 (soundness of the schematic translation)",
            condition="always",
            verified_in_mowl=_T + "test_abox_consistency_and_instances_agree_with_elk"),
        Guarantee(
            K.COMPLETENESS,
            "Satisfiability and subsumption of named classes (one generic individual) and "
            "consistency and instance checking with ABox agree with ELK; verified on random "
            "ontologies, not proved.",
            "tests in mOWL (no theorem in the source)",
            condition="no role chain passes through an anonymous witness (see limitations)",
            verified_in_mowl=_T + "test_tbox_satisfiability_and_subsumption_agree_with_elk"),
    ),
    limitations=(
        "Finite domain: the circuit has one atom per concept name and individual and one per "
        "role name and ordered pair of individuals; the SDD can grow exponentially with the "
        "number of atoms. Meant for small per-example domains (the source uses one or two "
        "individuals).",
        "Existentials on the right (A ⊑ ∃r.B) are open world and are not grounded: they "
        "enter through the saturated subsumptions only. Role chains that pass through an "
        "anonymous successor (r(a,b), B ⊑ ∃s.C, r ∘ s ⊑ t, ∃t.C ⊑ D) are not derived on "
        "named individuals: the grounded theory is incomplete there (marked xfail in the "
        "tests).",
        "Not supported: nominals, inverse roles, unions, universals, cardinalities, concrete "
        "domains (dropped by mOWL's EL normaliser). Role chains of more than two roles are "
        "split with fresh role names.",
        "Atoms are independent Bernoulli variables given the network output; that "
        "conditional independence is what the method studies, not a property it removes.",
    ),
    notes=(
        "Port of the Moose repository (commit d431c593b91643754626622baaf7752896fec88b): "
        "ELK completion, Horn translation, grounding, modular partition utilities, "
        "reasoning-shortcut enumeration and metrics, semantic loss and the RS-aware margin "
        "objective. The ontology loader is mOWL's EL normaliser (the source shells out to "
        "Groovy). Fixes against the source, on by default: the saturated role hierarchy is "
        "a true transitive closure; role inclusions and compositions are grounded (the "
        "source documented but did not emit them); axioms with ⊤ on the left and "
        "∃r.A ⊑ ⊥ are handled (the source dropped the first and crashed on the second); "
        "the semantic loss includes the probability of the observed atoms "
        "(joint=False gives the source's clamped-only value). The RS-aware class is "
        "commented out of the source's methods.py at this commit; it is restored from "
        "that block. Not ported: perception networks, MNIST / Pizzaiolo / protein drivers, "
        "baselines (DeepProbLog, BEARS, NeSy-Diffusion, LTN), the modular and sketched "
        "WMC layers, the SROIQ code (Baobab, mowl.nesy.baobab), Lean proofs, papers. "
        "tasks is empty: the method scores ground atoms for a network, it does not rank "
        "candidate axioms, so it takes part in no embedding benchmark."),
)
