"""Catalogue card of the ALC-to-circuit neuro-symbolic method (DL-NeSy)."""

from mowl.catalog.card import (Family, Guarantee, GuaranteeKind, MethodCard, Origin,
                               Reference, Status)

_PAPER = Reference(
    "dlnesy2025",
    "From Description Logic Tableaux to Neuro-Symbolic Learning via Weighted Model "
    "Counting / Neuro-symbolic learning with OWL ontologies (DL-NeSy), manuscript "
    "(anonymous), 2025. Source repository: neuro-symbolic-alc, commit "
    "9e3e9014929c42eeac2fa5824a77a7e6750758d4.")
_SEMLOSS = Reference(
    "xu2018semantic",
    "Xu, J., Zhang, Z., Friedman, T., Liang, Y., Van den Broeck, G. (2018). A Semantic "
    "Loss Function for Deep Learning with Symbolic Knowledge. ICML 2018.")
_SDD = Reference(
    "darwiche2011sdd",
    "Darwiche, A. (2011). SDD: A New Canonical Representation of Propositional Knowledge "
    "Bases. IJCAI 2011.")

_T = "tests/nesy/test_alc_circuit.py::"

CARDS = (
    MethodCard(
        key="alc_circuit",
        name="ALC-to-circuit (DL-NeSy)",
        family=Family.NEUROSYMBOLIC,
        region="sentential decision diagram (SDD) over concept and role assertion atoms",
        summary="An ALC TBox is grounded over a finite domain of individuals to "
                "propositional formulas whose atoms are the class and role assertions "
                "(or, for the tableau variant, the choice variables of the ⊔-rule), "
                "compiled to an SDD, and weighted model counting over it gives the "
                "differentiable probability that atom probabilities predicted by any "
                "network are consistent with the TBox (semantic loss = its negative "
                "logarithm) or that a query concept holds at an individual.",
        logic="ALC (SubClassOf, EquivalentClasses, DisjointClasses, ObjectPropertyDomain, "
              "ObjectPropertyRange; class, object property and negative object property "
              "assertions)",
        concepts="Boolean variable per (concept name, individual)",
        roles="Boolean variable per (role name, individual, individual)",
        individuals="the individuals of the ABox, plus optional anonymous witnesses",
        status=Status.CONSTRUCTIVE,
        origin=Origin.REIMPLEMENTATION,
        implementation="mowl.nesy.alc_circuit.ALCCircuit",
        guarantees=(
            Guarantee(
                GuaranteeKind.SOUNDNESS,
                "A satisfying assignment of the grounded formula is an interpretation "
                "over the finite domain that satisfies the TBox, so the ontology plus "
                "the corresponding assertions is consistent; hence a weighted model "
                "count that is positive for 0/1 atoms implies a reasoner finds the "
                "assertions consistent.",
                "mOWL (own argument for the finite-domain grounding; the paper's grounding "
                "is per-axiom and incomplete)",
                condition="always",
                verified_in_mowl=_T + "TestGroundingAgainstReasoner"),
            Guarantee(
                GuaranteeKind.COMPLETENESS,
                "The tableau formula ψ over the ⊔-choice variables is satisfiable iff "
                "the concept is satisfiable with respect to the TBox.",
                "dlnesy2025, Theorem (Correctness of tableau reduction); exhaustive ⊔-rule "
                "exploration is mOWL's, the source follows one branch",
                condition="completion tree within the node and branch limits",
                verified_in_mowl=_T + "TestTableau"),
        ),
        limitations=(
            "Finite-domain semantics: an ontology that needs more fresh individuals than "
            "the domain provides has no model over it (raise n_witnesses); open-world "
            "reasoning over unboundedly many individuals is not captured.",
            "The circuit has |concepts| · |Δ| + |roles| · |Δ|² atoms and the grounding of "
            "∃/∀ nests over Δ; it is meant for small domains (tens of individuals).",
            "Atoms are treated as independent (the independence assumption of semantic "
            "loss), which is known to admit reasoning shortcuts.",
            "Tableau variant: exponential in the worst case (ALC satisfiability is "
            "PSPACE-complete), capped by max_nodes and max_branches.",
            "Not ALC: inverse roles, number restrictions, nominals, role axioms, data "
            "properties (reported in ALCOntology.skipped).",
        ),
        references=(_PAPER, _SEMLOSS, _SDD),
        benchmarks=(),
        axioms=("subclass_of", "equivalent_classes", "disjoint_classes",
                "object_property_domain", "object_property_range", "class_assertion",
                "object_property_assertion", "negative_object_property_assertion"),
        optional_dependencies=("pysdd",),
        expressivity="ALC with ABox",
        tasks=(),
        notes="Not an embedding: nothing is learned in mOWL. The compiled circuit is the "
              "method; the perception network that produces atom probabilities is the "
              "user's. It gives the probability of consistency with the TBox and the "
              "probability of a query concept at an individual given the TBox, both "
              "differentiable, so it declares no rank-scoring inference task and does "
              "not take part in the common benchmarks. Ported: the concept AST and NNF, "
              "the tableau with choice-point extraction, the clause-to-SDD compilation "
              "and the semantic-loss layer (shared back end mowl.nesy.circuits, whose "
              "autograd traversal replaces the source's 2n-pass analytic gradient). "
              "Deviations: the source's tableau follows a single ⊔ branch and decides "
              "satisfiability unsoundly (any non-clashing node); here both branches are "
              "explored and the formula ψ of the paper is returned. The source's "
              "grounding handled a few axiom shapes and left ⊔ and ∃ to hand-written "
              "clauses in the experiment scripts; here every ALC axiom is grounded, role "
              "assertions are variables. Not ported: EL++ completion (see the Moose "
              "method), SROIQ tableau and role automata (Baobab), the diffusion models "
              "and RS evaluation, the neural baselines and the MNIST/CIFAR experiment "
              "scripts; they live in the source repository."),
)
