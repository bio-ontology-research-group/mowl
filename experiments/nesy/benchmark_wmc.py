"""Benchmark of circuit evaluation in mowl.nesy: circuit size and the time of one training
step (forward and backward pass of the semantic loss), original recursive evaluation
against the layered engine, on the CPU and (if present) the GPU, on problems of growing
size; and the effect of the compile-time minimisation options.

    python experiments/nesy/benchmark_wmc.py --out results.json
    python experiments/nesy/benchmark_wmc.py --families moose --sizes 2 4 --batch 64

Problem families (``--families``), each with a size parameter:

* ``moose``: an EL++ ontology (a taxonomy with disjoint siblings, an existential and its
  converse rule) grounded by Moose over ``size`` individuals;
* ``banded``: ``size`` atoms, random 3-clauses over atoms at most 4 apart (bounded
  treewidth, like constraints between neighbouring objects);
* ``labels``: ``size`` objects with exactly one of 5 labels each and a constraint between
  the labels of neighbouring objects (the structure of digit-sequence tasks).

Columns: ``atoms``; ``sdd`` (PySDD's size: number of elements); ``nodes`` / ``elems`` /
``layers`` of the layered form; then milliseconds per forward+backward pass of a batch
(fastest of the repeats, after a warm-up) for

* ``rec``: the original path (recursive walk, probability space, then the logarithm);
* ``lay``: the layered engine in log space (the default of ``WmcLayer.semantic_loss``);

and the speed-up ``rec / lay``. The recursive path is skipped (``-``) above
``--recursive-limit`` SDD elements, where it takes minutes. A second table compares the
compile options (``--minimize``): SDD size, compile time, layers and layered CPU time per
step, and reports the largest difference of ``log WMC`` between them (it must be rounding
error: the options do not change the function).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time

import torch

from mowl.nesy.circuits import (Atom, GroundTheory, LayeredCircuit, Not, Or, WmcLayer,
                                compile_theory)


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def moose_theory(size: int) -> GroundTheory:
    from mowl.nesy.moose import NF1, NF2, NF3, NF4, NF5
    from mowl.nesy.moose.completion import Completion
    from mowl.nesy.moose.domain import Domain
    from mowl.nesy.moose.ground_horn import ground
    from mowl.nesy.moose.horn import to_horn
    axioms = [NF1("Dog", "Mammal"), NF1("Cat", "Mammal"), NF1("Mammal", "Animal"),
              NF1("Bird", "Animal"), NF2("Dog", "Cat", "DogCat"), NF5("DogCat"),
              NF2("Mammal", "Bird", "MammalBird"), NF5("MammalBird"),
              NF3("Dog", "owner", "Person"), NF4("owner", "Person", "Pet"),
              NF1("Pet", "Animal")]
    program = to_horn(Completion(axioms).saturate(), axioms)
    return ground(program, Domain(tuple(f"i{k}" for k in range(size))))


def banded_theory(size: int, seed: int = 0) -> GroundTheory:
    rng = random.Random(seed)
    atoms = [f"a{i}" for i in range(size)]
    clauses = []
    for i in range(size - 4):
        picked = rng.sample(atoms[i:i + 5], 3)
        clauses.append(Or(tuple(Atom(a) if rng.random() < 0.5 else Not(Atom(a))
                                for a in picked)))
    return GroundTheory(atoms, clauses)


def labels_theory(size: int, n_labels: int = 5) -> GroundTheory:
    atoms = [f"l{i}_{k}" for i in range(size) for k in range(n_labels)]
    clauses = []
    for i in range(size):
        clauses.append(Or(tuple(Atom(f"l{i}_{k}") for k in range(n_labels))))
        for k in range(n_labels):
            for j in range(k + 1, n_labels):
                clauses.append(Or((Not(Atom(f"l{i}_{k}")), Not(Atom(f"l{i}_{j}")))))
    for i in range(size - 1):                      # neighbours do not share a label
        for k in range(n_labels):
            clauses.append(Or((Not(Atom(f"l{i}_{k}")), Not(Atom(f"l{i + 1}_{k}")))))
    return GroundTheory(atoms, clauses)


FAMILIES = {"moose": (moose_theory, [2, 3, 4, 6]),
            "banded": (banded_theory, [50, 200, 800]),
            "labels": (labels_theory, [10, 40, 160])}


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def step_time(loss_fn, n_atoms: int, batch: int, device: torch.device, repeats: int,
              budget: float) -> float:
    """Seconds of forward + backward of ``loss_fn`` on a batch of float32 logits: the
    fastest of the repeats (on a shared node single repeats, and sometimes most of them,
    are slowed down by other jobs)."""
    torch.manual_seed(0)
    logits = torch.randn(batch, n_atoms, device=device, requires_grad=True)

    def step() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        loss = loss_fn(torch.sigmoid(logits)).mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        logits.grad = None
        return time.perf_counter() - start

    first = step()                                  # warm-up (builds the layered form)
    times = []
    spent = first
    while len(times) < repeats and (spent < budget or not times):
        times.append(step())
        spent += times[-1]
    step_time.medians.append(statistics.median(times))
    return min(times)


step_time.medians = []


def compile_timed(theory, **options):
    start = time.perf_counter()
    circuit = compile_theory(theory, **options)
    return circuit, time.perf_counter() - start


def run(args) -> list[dict]:
    devices = [torch.device("cpu")]
    if torch.cuda.is_available() and not args.cpu_only:
        devices.append(torch.device("cuda"))
    rows = []
    for family in args.families:
        make, default_sizes = FAMILIES[family]
        for size in args.sizes or default_sizes:
            theory = make(size)
            row = {"family": family, "size": size, "atoms": len(theory.atoms),
                   "clauses": len(theory.clauses), "batch": args.batch}
            circuit = None
            torch.manual_seed(1)
            check = torch.rand(2, len(theory.atoms), dtype=torch.float64) * 0.2 + 0.8
            log_wmc = {}
            for mode in args.minimize:
                compiled, seconds = compile_timed(theory, minimize=mode)
                log_wmc[mode] = WmcLayer(compiled).log_wmc(check)
                row[f"compile_s_{mode}"] = seconds
                row[f"sdd_{mode}"] = compiled.size()
                start = time.perf_counter()
                layered = LayeredCircuit.from_circuit(compiled)
                row[f"layering_s_{mode}"] = time.perf_counter() - start
                row[f"layers_{mode}"] = layered.depth
                row[f"elems_{mode}"] = layered.n_elements
                if mode == args.evaluate_mode:
                    circuit = compiled
                    row.update(sdd=compiled.size(), nodes=layered.n_nodes,
                               elems=layered.n_elements, layers=layered.depth)
                if mode != args.evaluate_mode and not args.skip_minimized_timing:
                    row[f"lay_cpu_ms_{mode}"] = 1e3 * step_time(
                        WmcLayer(compiled).semantic_loss, len(theory.atoms), args.batch,
                        devices[0], args.repeats, args.budget)
            # the compile options must not change the function: largest difference of
            # log WMC between any two of them
            values = torch.stack(list(log_wmc.values()))
            row["modes_max_abs_diff"] = float((values.max(0).values - values.min(0).values).max())
            new = WmcLayer(circuit)
            old = WmcLayer.legacy(circuit)
            n = len(theory.atoms)
            for device in devices:
                tag = device.type
                row[f"lay_{tag}_ms"] = 1e3 * step_time(new.semantic_loss, n, args.batch, device,
                                                       args.repeats, args.budget)
                if circuit.size() <= args.recursive_limit:
                    row[f"rec_{tag}_ms"] = 1e3 * step_time(old.semantic_loss, n, args.batch,
                                                           device, args.repeats, args.budget)
                    row[f"speedup_{tag}"] = row[f"rec_{tag}_ms"] / row[f"lay_{tag}_ms"]
                # agreement of the two paths on this problem, where nothing underflows
                probs = torch.rand(2, n, dtype=torch.float64, device=device) * 0.2 + 0.8
                if circuit.size() <= args.recursive_limit:
                    a, b = new.log_wmc(probs), old.log_wmc(probs)
                    finite = b > -700
                    row[f"max_abs_diff_{tag}"] = float((a - b)[finite].abs().max()) \
                        if bool(finite.any()) else None
            rows.append(row)
            print(format_row(row, devices), flush=True)
    return rows


def format_row(row: dict, devices) -> str:
    def ms(key):
        return f"{row[key]:10.2f}" if key in row else f"{'-':>10}"

    def ratio(key):
        return f"{row[key]:8.1f}x" if key in row else f"{'-':>9}"

    text = (f"{row['family']:>7} {row['size']:>5} {row['atoms']:>6} {row['sdd']:>8} "
            f"{row['nodes']:>7} {row['elems']:>8} {row['layers']:>6}")
    for device in devices:
        tag = device.type
        text += f" | {ms(f'rec_{tag}_ms')} {ms(f'lay_{tag}_ms')} {ratio(f'speedup_{tag}')}"
    return text


def header(devices) -> str:
    text = (f"{'family':>7} {'size':>5} {'atoms':>6} {'sdd':>8} {'nodes':>7} {'elems':>8} "
            f"{'layers':>6}")
    for device in devices:
        tag = device.type
        text += f" | {'rec ' + tag + ' ms':>10} {'lay ' + tag + ' ms':>10} {'speed-up':>9}"
    return text


def minimisation_table(rows, modes) -> str:
    lines = ["", "Compile-time minimisation (SDD elements; compile seconds; layers; "
             "layered CPU ms/step)",
             f"{'family':>7} {'size':>5} " + " ".join(
                 f"{'sdd ' + m:>12} {'s ' + m:>10} {'lay ' + m:>12} {'ms ' + m:>11}"
                 for m in modes)]
    worst = max(row["modes_max_abs_diff"] for row in rows)
    lines.insert(1, f"largest difference of log WMC between compile options: {worst:.3g}")
    for row in rows:
        cells = []
        for m in modes:
            ms_key = f"lay_cpu_ms_{m}" if f"lay_cpu_ms_{m}" in row else "lay_cpu_ms"
            ms = f"{row[ms_key]:11.2f}" if ms_key in row else f"{'-':>11}"
            cells.append(f"{row[f'sdd_{m}']:>12} {row[f'compile_s_{m}']:10.2f} "
                         f"{row[f'layers_{m}']:>12} {ms}")
        lines.append(f"{row['family']:>7} {row['size']:>5} " + " ".join(cells))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    parser.add_argument("--sizes", nargs="+", type=int, default=None,
                        help="sizes for every chosen family (default: per family)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--budget", type=float, default=60.0,
                        help="seconds after which a timing stops repeating")
    modes = ["none", "final", "auto", "adaptive"]
    parser.add_argument("--minimize", nargs="+", default=modes, choices=modes,
                        help="compile options to compare")
    parser.add_argument("--evaluate-mode", default="none", choices=modes,
                        help="the circuit on which the engines are compared")
    parser.add_argument("--recursive-limit", type=int, default=600000)
    parser.add_argument("--skip-minimized-timing", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--out", default=None, help="write all numbers to this JSON file")
    args = parser.parse_args(argv)
    if args.evaluate_mode not in args.minimize:
        args.minimize.append(args.evaluate_mode)
    if args.threads:
        torch.set_num_threads(args.threads)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available() and not args.cpu_only:
        devices.append(torch.device("cuda"))
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, "
          f"GPU: {torch.cuda.get_device_name(0) if len(devices) > 1 else 'none'}, "
          f"batch {args.batch}, float32, forward+backward of the semantic loss")
    print(header(devices), flush=True)
    rows = run(args)
    print(minimisation_table(rows, args.minimize))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"torch": torch.__version__, "threads": torch.get_num_threads(),
                       "timing": "fastest repeat", "medians_ms_in_order_of_measurement":
                       [1e3 * m for m in step_time.medians],
                       "gpu": torch.cuda.get_device_name(0) if len(devices) > 1 else None,
                       "rows": rows}, handle, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
