"""Baobab: neuro-symbolic learning over OWL 2 DL by compilation to differentiable circuits."""

from mowl.catalog.card import (Family, Guarantee, GuaranteeKind as K, MethodCard, Origin,
                               Reference, Status)

BAOBAB = Reference(
    "baobab",
    "Baobab: Neuro-Symbolic Learning over OWL 2 DL via Consequence-Based Compilation to "
    "Differentiable Circuits (manuscript; code and Lean development in the repository "
    "bio-ontology-research-group/baobab).",
    "https://github.com/bio-ontology-research-group/baobab")

TENA_CUCALA2019 = Reference(
    "tenacucala2019",
    "Tena Cucala, D. J. (2019). Consequence-Based Reasoning for the Description Logic "
    "SROIQ. DPhil thesis, University of Oxford.")

DARWICHE2011 = Reference(
    "darwiche2011",
    "Darwiche, A. (2011). SDD: A New Canonical Representation of Propositional Knowledge "
    "Bases. In Proceedings of IJCAI 2011, 819-826.",
    "https://doi.org/10.5591/978-1-57735-516-8/IJCAI11-143")

XU2018 = Reference(
    "xu2018",
    "Xu, J., Zhang, Z., Friedman, T., Liang, Y., Van den Broeck, G. (2018). A Semantic Loss "
    "Function for Deep Learning with Symbolic Knowledge. In Proceedings of ICML 2018, "
    "PMLR 80:5502-5511.",
    "https://proceedings.mlr.press/v80/xu18h.html")

CARD = MethodCard(
    key="baobab",
    name="Baobab",
    family=Family.NEUROSYMBOLIC,
    region="SDD circuit over ground atoms; weighted model count",
    expressivity="SROIQ with ABox",
    tasks=("consistency", "instance-checking", "role-assertion"),
    summary=(
        "Compiles an OWL 2 DL ontology with a finite ABox into a Sentential Decision "
        "Diagram over the ground class and role atoms of a finite set of named "
        "individuals. The ontology is normalised to DL-clauses; the ALCHOQ core is "
        "(optionally) saturated by consequence-based hyperresolution and grounded; "
        "nominals, qualified number restrictions, role characteristics, role chains and "
        "equality are grounded over the domain. The weighted model count under "
        "probabilities for the atoms (for example the output of a neural network) is the "
        "probability that the ontology holds, and is differentiable."),
    logic="SROIQ (OWL 2 DL without datatypes) with named individuals, over a finite domain",
    concepts="propositional atom C(a) per class and named individual",
    roles="propositional atom r(a,b) per object property and pair of named individuals",
    individuals="the finite domain the theory is grounded over",
    status=Status.CONSTRUCTIVE,
    origin=Origin.REIMPLEMENTATION,
    implementation="mowl.nesy.baobab.compiler.BaobabCircuit",
    axioms=("SubClassOf", "EquivalentClasses", "DisjointClasses", "DisjointUnion",
            "ObjectPropertyDomain", "ObjectPropertyRange", "SubObjectPropertyOf",
            "SubPropertyChainOf", "EquivalentObjectProperties", "DisjointObjectProperties",
            "InverseObjectProperties", "FunctionalObjectProperty",
            "InverseFunctionalObjectProperty", "TransitiveObjectProperty",
            "SymmetricObjectProperty", "AsymmetricObjectProperty",
            "ReflexiveObjectProperty", "IrreflexiveObjectProperty", "ClassAssertion",
            "ObjectPropertyAssertion", "NegativeObjectPropertyAssertion",
            "SameIndividual", "DifferentIndividuals"),
    optional_dependencies=("pysdd",),
    guarantees=(
        Guarantee(
            K.SOUNDNESS,
            "The weighted model count of the compiled SDD equals the world-sum "
            "(DISPONTE-style) over the saturation predicate of the SROIQ calculus: "
            "wmc_compileSatC_eq_disponteWMCSatC. Mechanised in Lean 4 for the "
            "verified calculus in the source repository; mOWL neither contains nor "
            "re-checks the Lean development, and the Python calculus it ports is "
            "related to it by the source repository's parity manifest "
            "(ELKSDD.SROIQPythonParity), not by a proof in mOWL.",
            "Baobab repository, lean/ELKSDD/SROIQCompilationWMC.lean (listed in "
            "lean/README.md)",
            condition="for the formalised calculus, not for this port"),
        Guarantee(
            K.LIMITATION,
            "The saturation is a unified clause pool closed under hyperresolution and "
            "subsumption (the 'first cut' of the source repository), not the full "
            "context-structure calculus: the Pred, Eq/Ineq and Nom rules are not part "
            "of it, and its own documentation says that completeness for ALC needs the "
            "Pred rule. Nominals, number restrictions and equality are handled by "
            "grounding over the finite domain instead.",
            "Baobab repository, baobab/sroiq/cb_saturation.py (module docstring, "
            "'Rules not yet implemented' and 'Soundness')",
            condition="always"),
    ),
    limitations=(
        "Finite domain: the theory is grounded over the named individuals given at "
        "compilation. Atoms exist for those individuals only; witnesses of existential "
        "restrictions are not elements of the domain (the clauses that mention them are "
        "dropped by the grounder, or their consequences derived first by "
        "saturate=True). Unique names are assumed unless identity is asserted. The "
        "circuit has one variable per class (and auxiliary name) and individual and one "
        "per property and pair of individuals; equality, transitivity and role chains "
        "are cubic in the domain size, and the SDD can be exponentially large.",
        "The saturation (saturate=True) is a clause closure that is exponential in the "
        "worst case. In mOWL's tests it finishes on ontologies of a few axioms, but did "
        "not finish within a minute on the 5-axiom kinship_chain fixture (role chain with "
        "domain and range) or on the disjunction fixture of the source repository; the "
        "default is therefore no saturation, as in the source repository's experiments.",
        "Datatypes, data properties, HasKey, SWRL rules, anonymous individuals and "
        "inverse properties in role axioms (an inverse in class expressions is "
        "supported) are not translated; they are counted in LoadResult.skipped.",
        "Class queries (query_probability) are read over the finite domain and allow "
        "Boolean combinations of named classes only.",
    ),
    related=("canonical_model",),
    references=(BAOBAB, TENA_CUCALA2019, DARWICHE2011, XU2018),
    code_url="https://github.com/bio-ontology-research-group/baobab",
    training=(),
    evaluation=(),
    notes=(
        "Ported from the Baobab repository (commit "
        "fcd9846196b56a5b66ef3da4eda7641940751625): SROIQ syntax, normalisation to "
        "DL-clauses, consequence-based saturation, the Tena Cucala context-structure "
        "reference encoding, finite-domain grounding, SDD compilation, the credal-set "
        "loss. Replaced: the py-horned-owl loader (by a loader from OWL API objects, "
        "mowl.nesy.baobab.owl_loader). Added: compile_ontology / BaobabCircuit, "
        "existential projection of the auxiliary atoms (project_auxiliary=True; the "
        "source counts them as ordinary atoms), query probabilities and the "
        "semantic-loss training component. Not ported (they stay in the source "
        "repository): the EL++ pipeline (Moose), the Pizzaiolo data loader and "
        "perception networks, the DeepProbLog comparison, the experiment drivers, the "
        "baselines and the Lean development. A compiled ontology is not an embedding: "
        "the method has no trainable parameters of its own; the network that supplies "
        "the atom probabilities is the user's."),
)
