"""Sampling estimators of the weighted model count on a theory too large to compile.

A random EL ontology (class hierarchy, disjointness, existential restrictions on the
left, a role inclusion) is grounded over a set of individuals with Moose's grounding.
The script

1. tries to compile the ground theory to an SDD in a separate process, with a time
   limit, and reports whether that finished;
2. estimates the WMC and the gradient of its logarithm with each estimator of
   ``mowl.nesy.sampling``, in two regimes of atom probabilities (an untrained network:
   uniform in [0.3, 0.7]; a nearly trained one: 0.98 / 0.02 around a model; a trained
   one: 0.999 / 0.001), and reports samples, oracle evaluations, oracle calls that missed the cache, wall time, the
   estimate with its standard error, and the standard error of the gradient;
3. with ``--reasoner``, runs the score function with ELK as the oracle under the open
   world and reports the number and the cost of reasoner calls.

Run (needs the JVM, python-sat; PySDD only for step 1)::

    python experiments/nesy_sampling/large_problem.py --classes 40 --individuals 10 \
        --compile-timeout 600 --reasoner --out results.json

This is a measurement script, not a test.
"""

import argparse
import json
import multiprocessing
import random
import time

import numpy as np


def build_ontology(n_classes, seed):
    """A random EL ontology: a class tree, disjoint siblings, ∃r.A ⊑ B axioms and r ⊑ s."""
    import mowl
    mowl.init_jvm("8g")
    from mowl.owlapi import OWLAPIAdapter
    rng = random.Random(seed)
    ns = "http://mowl.borg/nesy-sampling/large#"
    ad = OWLAPIAdapter()
    f = ad.data_factory
    ont = ad.create_ontology(f"http://mowl.borg/nesy-sampling/large/{n_classes}-{seed}")
    classes = [ad.create_class(f"{ns}C{i}") for i in range(n_classes)]
    roles = [ad.create_object_property(ns + r) for r in ("r", "s", "t")]
    axioms = []
    children = {}
    for i in range(1, n_classes):
        parent = rng.randrange(0, i)
        children.setdefault(parent, []).append(i)
        axioms.append(ad.create_subclass_of(classes[i], classes[parent]))
    for siblings in children.values():
        for a in range(len(siblings)):
            for b in range(a + 1, len(siblings)):
                if rng.random() < 0.7:
                    axioms.append(ad.create_subclass_of(
                        ad.create_object_intersection_of(classes[siblings[a]],
                                                         classes[siblings[b]]),
                        f.getOWLNothing()))
    for _ in range(n_classes // 2):
        a, b = rng.sample(range(n_classes), 2)
        axioms.append(ad.create_subclass_of(
            ad.create_object_some_values_from(rng.choice(roles), classes[a]), classes[b]))
    axioms.append(f.getOWLSubObjectPropertyOfAxiom(roles[0], roles[1]))
    for entity in classes + roles:
        axioms.append(f.getOWLDeclarationAxiom(entity))
    for ax in axioms:
        ad.owl_manager.addAxiom(ont, ax)
    return ont, ns


def _compile(theory, queue):
    from mowl.nesy.circuits.circuit import compile_theory
    start = time.perf_counter()
    circuit = compile_theory(theory)
    queue.put({"seconds": time.perf_counter() - start, "sdd_nodes": circuit.size()})


def try_compile(theory, timeout):
    """Compile in a child process; kill it after ``timeout`` seconds."""
    from mowl.nesy.circuits.circuit import GroundTheory
    plain = GroundTheory(atoms=list(theory.atoms), clauses=list(theory.clauses))
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_compile, args=(plain, queue))
    start = time.perf_counter()
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join()
        return {"finished": False, "seconds": time.perf_counter() - start,
                "note": f"killed after the time limit of {timeout} s"}
    if queue.empty():
        return {"finished": False, "seconds": time.perf_counter() - start,
                "note": f"compiler process died (exit code {process.exitcode})"}
    return dict(queue.get(), finished=True)


def measure(label, layer, probs, repeats):
    """Run ``repeats`` estimates of the semantic loss and its gradient."""
    import torch
    values, value_se, grad_se, grads, info, logs = [], [], [], [], [], []
    layer.oracle.reset_stats()
    start = time.perf_counter()
    for _ in range(repeats):
        p = torch.tensor(probs, dtype=torch.float64, requires_grad=True)
        layer.semantic_loss(p).backward()
        est = layer.last[0]
        values.append(est.value)
        logs.append(est.log_of_value())
        value_se.append(est.value_se)
        grad_se.append(layer.standard_errors()["log_grad"][0])
        grads.append(p.grad.numpy().copy())
        info.append(est.info)
    seconds = time.perf_counter() - start
    stats = layer.stats()
    grads, grad_se = np.array(grads), np.array(grad_se)
    spread = grads.std(axis=0, ddof=1) if repeats > 1 else np.full(grads.shape[1], np.nan)
    row = {
        "estimator": label,
        "estimates": repeats,
        "samples_per_estimate": stats["samples"] / stats["estimates"],
        "oracle_evaluations_per_estimate": stats["oracle_queries"] / repeats,
        "oracle_calls_per_estimate": stats["oracle_calls"] / repeats,
        "propagations_per_estimate": layer.oracle.stats().get("propagations", 0) / repeats,
        "wall_seconds_per_estimate": seconds / repeats,
        "oracle_seconds_per_estimate": stats["oracle_seconds"] / repeats,
        "wmc_estimate_mean": float(np.mean(values)),
        "log10_wmc_estimate_mean": float(np.mean(logs) / np.log(10)),
        "wmc_standard_error_mean": float(np.nanmean(value_se)) if np.isfinite(
            value_se).any() else float("nan"),
        "estimates_without_satisfying_sample": int(layer.no_signal),
        "grad_log_wmc_reported_se_mean_over_atoms": float(np.nanmean(grad_se)),
        "grad_log_wmc_reported_se_median_over_atoms": float(np.nanmedian(grad_se)),
        "grad_log_wmc_spread_over_repeats_mean_over_atoms": float(np.nanmean(spread)),
        "grad_log_wmc_rms": float(np.sqrt((grads.mean(axis=0) ** 2).mean())),
    }
    ess = [i["ess"] for i in info if "ess" in i]
    if ess:
        row["effective_sample_size_mean"] = float(np.mean(ess))
    layer.no_signal = layer.n_estimates = layer.n_samples = layer.n_evaluations = 0
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--classes", type=int, default=40)
    parser.add_argument("--individuals", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile-timeout", type=float, default=600.0,
                        help="seconds; 0 skips the compilation attempt")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--reasoner", action="store_true",
                        help="also run the score function with ELK as oracle")
    parser.add_argument("--reasoner-samples", type=int, default=200)
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()

    from mowl.nesy.sampling import (ISED, ClauseOracle, ExplanationBound, IndeCateR,
                                    ReasonerOracle, SamplingWmc, SatOracle, ScoreFunction,
                                    SequentialModelSampler, WeightME, ground_moose,
                                    moose_assertions)

    ontology, ns = build_ontology(args.classes, args.seed)
    individuals = [f"{ns}i{j}" for j in range(args.individuals)]
    start = time.perf_counter()
    ground = ground_moose(ontology, individuals)
    theory = ground.theory
    result = {"classes": args.classes, "individuals": args.individuals, "seed": args.seed,
              "atoms": len(theory.atoms), "clauses": len(theory.clauses),
              "grounding_seconds": time.perf_counter() - start, "regimes": {}}
    print(f"ground theory: {result['atoms']} atoms, {result['clauses']} clauses, "
          f"grounded in {result['grounding_seconds']:.1f} s", flush=True)

    if args.compile_timeout > 0:
        result["compilation"] = try_compile(theory, args.compile_timeout)
        print("SDD compilation:", json.dumps(result["compilation"]), flush=True)

    sat = SatOracle(theory)
    clauses = ClauseOracle(theory)
    rng = np.random.default_rng(args.seed)
    k = len(theory.atoms)
    model = SequentialModelSampler(sat).sample(np.full(k, 0.5), 1, rng).models[0]
    regimes = {
        "untrained (p uniform in [0.3, 0.7])": rng.uniform(0.3, 0.7, size=k),
        "nearly trained (p = 0.98 / 0.02 around a model)": np.where(model == 1, 0.98, 0.02),
        "trained (p = 0.999 / 0.001 around a model)": np.where(model == 1, 0.999, 0.001),
    }
    for regime, probs in regimes.items():
        print(f"\n== {regime} ==", flush=True)
        rows = []
        configurations = [
            ("score function (LOO baseline), 1000 samples, clause oracle",
             lambda: SamplingWmc(clauses, ScoreFunction(1000), seed=args.seed)),
            ("ISED (add-mult), 1000 samples, clause oracle",
             lambda: SamplingWmc(clauses, ISED(1000), seed=args.seed)),
            ("IndeCateR, 2 samples, clause oracle",
             lambda: SamplingWmc(clauses, IndeCateR(2), seed=args.seed)),
            ("WeightME, 50 models, sequential sampler on the SAT oracle",
             lambda: SamplingWmc(sat, WeightME(SequentialModelSampler(sat), 50),
                                 seed=args.seed)),
            ("WeightME with Rao-Blackwellised terms, 50 models, same sampler",
             lambda: SamplingWmc(sat, WeightME(SequentialModelSampler(sat), 50,
                                               rao_blackwell=True), seed=args.seed)),
            ("explanation bound, 50 models, sequential sampler on the SAT oracle",
             lambda: SamplingWmc(sat, ExplanationBound(SequentialModelSampler(sat), 50),
                                 seed=args.seed)),
        ]
        for label, make in configurations:
            clauses.clear_cache()
            sat.clear_cache()
            row = measure(label, make(), probs, args.repeats)
            rows.append(row)
            print(json.dumps(row), flush=True)
        if args.reasoner:
            assertions = moose_assertions(ground, ontology)
            oracle = ReasonerOracle(ontology, assertions, reasoner="elk")
            layer = SamplingWmc(oracle, ScoreFunction(args.reasoner_samples),
                                atom_order=theory.atoms, open_world=True, seed=args.seed)
            row = measure(f"score function, {args.reasoner_samples} samples, ELK oracle, "
                          f"open world (estimates P(asserted atoms consistent))",
                          layer, probs, 1)
            row["reasoner_seconds_per_call"] = oracle.seconds / max(oracle.calls, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
            # the same quantity with the SAT oracle, for the cost of a call
            sat.clear_cache()
            layer = SamplingWmc(sat, ScoreFunction(args.reasoner_samples),
                                atom_order=theory.atoms, sampled=oracle.atoms,
                                open_world=True, seed=args.seed)
            row = measure(f"score function, {args.reasoner_samples} samples, SAT oracle, "
                          f"open world (same samples)", layer, probs, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
            oracle.dispose()
        result["regimes"][regime] = rows

    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
