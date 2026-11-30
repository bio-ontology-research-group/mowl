"""Scaling of whole-theory compilation against proof-based compilation (mowl.nesy.moose).

For growing ABoxes and TBoxes, and for one real EL ontology, report for every compilation
route: the number of ground atoms the circuit is over, the number of ground rule instances
and proofs, the size of the circuit (SDD nodes) and the time to compile (grounding,
provenance and SDD together, in seconds). The whole-theory route is run in a child process
with a time limit; after its first timeout in a family it is not tried on larger instances.

Usage (needs PySDD and torch; ``--real go`` and ``--real family`` also need the JVM)::

    python experiments/nesy/proof_compile_scaling.py --timeout 120 --real go --out scaling.tsv

Families:

* ``paths``: individuals x0 … x(n-1) with probabilistic role assertions r(xi, xi+1) and
  r(xi, xi+2), probabilistic class assertions A(xi), B(xi), Goal(x(n-1)); TBox
  ``A ⊓ B ⊑ ⊥``, ``∃r.B ⊑ C``, ``r ⊑ t``, ``t∘t ⊑ t``, ``∃t.Goal ⊑ Reach``.
  Queries: ``C(x0)`` (depends on four assertions whatever n is), ``⊥`` (n proofs of two
  atoms), ``Reach(x0)`` (one proof per path from x0 to the last individual: their number
  grows like the Fibonacci numbers, so the exact route gives out and top-k and the bounds
  take over).
* ``tree``: a binary tree of m classes (``C_i ⊑ C_(i//2)``), the two children of the root
  disjoint, two individuals with a probabilistic assertion for every leaf. Queries:
  ``C_2(a)`` and ``⊥``.
* ``real``: the training ontology of a builtin dataset with n synthetic individuals that
  have five probabilistic class assertions each.
"""

import argparse
import multiprocessing
import random
import time

import torch

from mowl.nesy.circuits.bounds import ProofBounds
from mowl.nesy.circuits.provenance import FALSUM, Proofs, TooManyProofs, TopKProofs
from mowl.nesy.moose import BOTTOM, NF1, NF2, NF4, NF6, NF7, MooseProofs, compile_axioms

COLUMNS = ["family", "size", "query", "route", "ground_atoms", "circuit_atoms",
           "rule_instances", "proofs", "sdd_nodes", "seconds", "value", "gap"]


def paths_problem(n):
    axioms = [NF2("A", "B", BOTTOM), NF4("r", "B", "C"), NF6("r", "t"), NF7("t", "t", "t"),
              NF4("t", "Goal", "Reach")]
    x = [f"x{i}" for i in range(n)]
    inputs = [(c, a) for a in x for c in ("A", "B")]
    inputs += [("r", x[i], x[i + 1]) for i in range(n - 1)]
    inputs += [("r", x[i], x[i + 2]) for i in range(n - 2)]
    inputs.append(("Goal", x[-1]))
    queries = {"C(x0)": ("C", "x0"), "bottom": None, "Reach(x0)": ("Reach", "x0")}
    return axioms, inputs, x, ["A", "B", "C", "Goal", "Reach"], ["r", "t"], queries


def tree_problem(m):
    axioms = [NF1(f"C{i}", f"C{i // 2}") for i in range(2, m + 1)]
    axioms.append(NF2("C2", "C3", BOTTOM))
    leaves = [f"C{i}" for i in range(m // 2 + 1, m + 1)]
    inds = ["a", "b"]
    inputs = [(c, a) for a in inds for c in leaves]
    queries = {"C2(a)": ("C2", "a"), "bottom": None}
    return axioms, inputs, inds, [f"C{i}" for i in range(1, m + 1)], [], queries


def _whole_worker(axioms, inds, classes, roles, queue):
    start = time.perf_counter()
    whole = compile_axioms(axioms, inds, extra_concepts=classes, extra_roles=roles)
    p = whole.probabilities(dtype=torch.float64)
    value = whole.consistency(p).item()
    queue.put((len(whole.atoms), whole.circuit.size(), time.perf_counter() - start, value))


def whole_theory(axioms, inds, classes, roles, timeout):
    """(atoms, sdd nodes, seconds, value) or None on timeout."""
    queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_whole_worker,
                                   args=(axioms, inds, classes, roles, queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return None
    return queue.get() if not queue.empty() else None


def proof_row(mp, query, route, name, max_seconds):
    """One proof-based compilation; ``None`` if the route was skipped."""
    p = torch.full((len(mp.input_atoms),), 0.5, dtype=torch.float64)
    start = time.perf_counter()
    q = mp.compile(query, route, weights=p)
    seconds = time.perf_counter() - start
    size = q.size()
    proofs = sum(q.formulas.stats.get("proofs", {}).values())
    gap = q.gap(p).item() if q.has_upper else float("nan")
    return dict(route=name, ground_atoms=len(mp.input_atoms),
                circuit_atoms=size["lower_atoms"],
                rule_instances=q.formulas.stats["ground_rules"], proofs=proofs,
                sdd_nodes=size["lower_nodes"] + size.get("upper_nodes", 0),
                seconds=seconds, value=q(p).item(), gap=gap)


def emit(rows, out, **row):
    rows.append(row)
    line = "\t".join(_fmt(row.get(c, "")) for c in COLUMNS)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def run_family(name, builder, sizes, args, rows, out):
    whole_alive = True
    exact_alive = {}
    for size in sizes:
        axioms, inputs, inds, classes, roles, queries = builder(size)
        n_atoms = len(classes) * len(inds) + len(roles) * len(inds) ** 2
        if whole_alive:
            result = whole_theory(axioms, inds, classes, roles, args.timeout)
            if result is None:
                whole_alive = False
                emit(rows, out, family=name, size=size, query="theory", route="whole",
                     ground_atoms=n_atoms, seconds=f">{args.timeout}")
            else:
                emit(rows, out, family=name, size=size, query="theory", route="whole",
                     ground_atoms=result[0], circuit_atoms=result[0], sdd_nodes=result[1],
                     seconds=result[2], value=result[3])
        else:
            emit(rows, out, family=name, size=size, query="theory", route="whole",
                 ground_atoms=n_atoms, seconds="not tried")
        mp = MooseProofs(axioms, inputs, individuals=inds)
        for qname, spec in queries.items():
            if qname.startswith("Reach") and size > args.reach_max:
                continue
            query = FALSUM if spec is None else mp.atom(*spec)
            routes = [("proofs", Proofs(max_proofs=args.max_proofs))]
            if qname.startswith("Reach"):
                routes += [("top-10", TopKProofs(10)), ("bounds-10", ProofBounds(10))]
            for rname, route in routes:
                if rname == "proofs" and not exact_alive.get(qname, True):
                    emit(rows, out, family=name, size=size, query=qname, route=rname,
                         ground_atoms=len(mp.input_atoms), seconds="not tried")
                    continue
                try:
                    row = proof_row(mp, query, route, rname, args.timeout)
                except TooManyProofs:
                    exact_alive[qname] = False
                    emit(rows, out, family=name, size=size, query=qname, route=rname,
                         ground_atoms=len(mp.input_atoms),
                         seconds=f">{args.max_proofs} proofs")
                    continue
                emit(rows, out, family=name, size=size, query=qname, **row)


def run_real(which, args, rows, out):
    import mowl
    mowl.init_jvm("8g")
    from mowl.datasets.builtin import FamilyDataset, GOSubsumptionDataset
    from mowl.nesy.moose.from_owl import read_ontology
    dataset = GOSubsumptionDataset() if which == "go" else FamilyDataset()
    start = time.perf_counter()
    data = read_ontology(dataset.ontology)
    read_seconds = time.perf_counter() - start
    classes = sorted({c for ax in data.axioms for c in vars(ax).values()
                      if isinstance(c, str)} & set(data.concepts))
    print(f"# real ontology {which}: {len(data.concepts)} classes, {len(data.roles)} roles, "
          f"{len(data.axioms)} normalised axioms, {data.num_dropped_axioms} dropped, "
          f"normalised in {read_seconds:.1f} s", flush=True)
    rng = random.Random(0)
    start = time.perf_counter()
    saturated = MooseProofs(data.axioms, [])
    print(f"# saturation and Horn program: {time.perf_counter() - start:.1f} s, "
          f"{len(saturated.program.definite)} definite and "
          f"{len(saturated.program.integrity)} integrity clauses (done once, shared by all "
          "sizes)", flush=True)
    for n in args.real_sizes:
        inds = [f"http://example.org/protein{i}" for i in range(n)]
        inputs = []
        for a in inds:
            inputs += [(c, a) for c in rng.sample(classes, min(5, len(classes)))]
        mp = saturated.with_assertions(inputs, individuals=inds)
        n_atoms = len(data.concepts) * n + len(data.roles) * n * n
        emit(rows, out, family=f"real-{which}", size=n, query="theory", route="whole",
             ground_atoms=n_atoms, seconds="not tried")
        # the superclass shared by most of the first individual's assertions
        mine = [c for c, a in inputs if a == inds[0]]
        counts = {}
        for c in mine:
            for d in mp.completion.sub_super.get(c, ()):
                if d not in ("⊤", "⊥") and d != c:
                    counts[d] = counts.get(d, 0) + 1
        queries = {"bottom": FALSUM}
        if counts:
            top = max(counts.values())
            # the most specific of the most shared superclasses
            target = min((d for d in counts if counts[d] == top),
                         key=lambda d: (-len(mp.completion.sub_super.get(d, ())), d))
            queries[f"{target.rsplit('/', 1)[-1]}(protein0)"] = mp.atom(target, inds[0])
        for qname, query in queries.items():
            row = proof_row(mp, query, Proofs(), "proofs", args.timeout)
            emit(rows, out, family=f"real-{which}", size=n, query=qname, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds allowed for one whole-theory compilation")
    parser.add_argument("--max-proofs", type=int, default=2000,
                        help="the exact proof route gives up beyond this many proofs of "
                             "one atom, and is then not tried on larger instances")
    parser.add_argument("--paths", type=int, nargs="*",
                        default=[2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 40, 80, 160])
    parser.add_argument("--reach-max", type=int, default=40,
                        help="largest paths instance on which Reach(x0) is compiled (its "
                             "ground rule instances grow with the cube of the size)")
    parser.add_argument("--tree", type=int, nargs="*", default=[7, 15, 31, 63, 127, 255, 511])
    parser.add_argument("--real", choices=["none", "family", "go"], default="none")
    parser.add_argument("--real-sizes", type=int, nargs="*", default=[1, 10, 100])
    parser.add_argument("--out", default=None, help="write the rows to this TSV file")
    args = parser.parse_args()
    out = open(args.out, "w") if args.out else None
    header = "\t".join(COLUMNS)
    print(header, flush=True)
    if out:
        out.write(header + "\n")
    rows = []
    run_family("paths", paths_problem, args.paths, args, rows, out)
    run_family("tree", tree_problem, args.tree, args, rows, out)
    if args.real != "none":
        run_real(args.real, args, rows, out)
    if out:
        out.close()


if __name__ == "__main__":
    main()
