"""Modular decomposition of a propositional theory for sketched WMC.

Provenance: ported unchanged (imports and docstrings aside) from the Moose repository
(``moose/grounding/modular.py``, commit d431c593b91643754626622baaf7752896fec88b). Only
the partitioning utilities are ported; the modular WMC layers built on them
(``moose/nesy/modular_wmc.py``, ``sketched_modular_wmc.py``, ``hierarchical_wmc.py``) stay in
the source repository.

A :class:`GroundTheory` is a list of clauses over a shared atom set. For
WMC we usually compile the whole theory into one SDD, which can be
exponential in the worst case. The *modular* approach partitions the
clauses into groups (modules) such that each group only shares a small
number of atoms with the rest. Per-module SDDs stay small; the cost of
gluing modules together depends on the size of the shared boundaries,
not on the global atom count.

This module exposes:

* :class:`Module` — a chunk of clauses, with the atoms split into
  ``interior`` (only mentioned by this module) and ``boundary``
  (also mentioned by at least one other module).
* :func:`partition_by_groups` — turn a coarse grouping of clauses into a
  list of :class:`Module` instances with boundary atoms detected
  automatically.
* :func:`partition_by_atom_partition` — turn a partition of atoms into
  a list of modules, assigning each clause to the module containing all
  of its strictly-interior atoms (and adding cross-module clauses to
  the module that owns most of their atoms).

The compilation of a module to an SDD is handled by
:mod:`mowl.nesy.circuits.circuit` — :class:`Module` exposes its clauses in
the same AST so the existing compiler can consume them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from mowl.nesy.circuits.formula import Formula, atoms_in


@dataclass
class Module:
    """A chunk of a propositional theory.

    The interior atoms are private to this module; the boundary atoms
    are shared with at least one neighbouring module. Compiling a
    module's clauses to an SDD yields a circuit over
    ``interior_atoms + boundary_atoms``; marginalising the interior
    leaves a tensor indexed only by the boundary.
    """

    name: str
    clauses: list[Formula] = field(default_factory=list)
    interior_atoms: list[str] = field(default_factory=list)
    boundary_atoms: list[str] = field(default_factory=list)

    @property
    def atoms(self) -> list[str]:
        """All atoms referenced by this module's clauses (interior + boundary).

        The order is interior-first followed by boundary, which keeps
        the boundary indices contiguous at the end — useful when we
        marginalise the interior out of the per-module SDD.
        """
        return self.interior_atoms + self.boundary_atoms

    def num_atoms(self) -> int:
        return len(self.interior_atoms) + len(self.boundary_atoms)

    def boundary_index(self) -> dict[str, int]:
        """Position of each boundary atom within ``boundary_atoms``."""
        return {a: i for i, a in enumerate(self.boundary_atoms)}


def _atoms_of_clause(clause: Formula) -> set[str]:
    return atoms_in(clause)


def partition_by_groups(
    clauses: Sequence[Formula],
    groups: Sequence[Sequence[int]],
    *,
    names: Sequence[str] | None = None,
) -> list[Module]:
    """Partition ``clauses`` into modules using an explicit grouping.

    ``groups[i]`` is the list of clause indices that belong to module
    ``i``. The grouping must be a partition (every clause index appears
    in exactly one group). Boundary atoms are detected automatically:
    an atom is a boundary atom for module ``i`` iff it is mentioned by
    clauses in module ``i`` *and* by clauses in any other module.
    """
    n = len(clauses)
    seen = [-1] * n
    for gi, g in enumerate(groups):
        for ci in g:
            if seen[ci] != -1:
                raise ValueError(f"clause {ci} appears in groups {seen[ci]} and {gi}")
            seen[ci] = gi
    if any(s == -1 for s in seen):
        missing = [i for i, s in enumerate(seen) if s == -1]
        raise ValueError(f"clause indices not assigned to any group: {missing}")

    # Atom -> set of group indices that mention it.
    atom_groups: dict[str, set[int]] = defaultdict(set)
    group_atoms: list[set[str]] = [set() for _ in groups]
    for ci, clause in enumerate(clauses):
        gi = seen[ci]
        for a in _atoms_of_clause(clause):
            atom_groups[a].add(gi)
            group_atoms[gi].add(a)

    if names is None:
        names = [f"M{i}" for i in range(len(groups))]
    else:
        if len(names) != len(groups):
            raise ValueError("len(names) must match len(groups)")

    modules: list[Module] = []
    for gi, g in enumerate(groups):
        atoms = group_atoms[gi]
        interior = sorted(a for a in atoms if len(atom_groups[a]) == 1)
        boundary = sorted(a for a in atoms if len(atom_groups[a]) > 1)
        mod_clauses = [clauses[ci] for ci in g]
        modules.append(
            Module(
                name=names[gi],
                clauses=mod_clauses,
                interior_atoms=interior,
                boundary_atoms=boundary,
            )
        )
    return modules


def partition_by_atom_partition(
    clauses: Sequence[Formula],
    atom_partition: Sequence[Sequence[str]],
    *,
    names: Sequence[str] | None = None,
) -> list[Module]:
    """Partition ``clauses`` by an atom partition.

    Each clause is assigned to the module that owns the largest number
    of its atoms (ties broken by lowest module index). Clauses whose
    atom-set is split across multiple modules then make those modules'
    boundary atoms nontrivial.
    """
    atom_to_group: dict[str, int] = {}
    for gi, group in enumerate(atom_partition):
        for a in group:
            if a in atom_to_group:
                raise ValueError(f"atom {a!r} listed in multiple groups")
            atom_to_group[a] = gi

    n_groups = len(atom_partition)
    groups: list[list[int]] = [[] for _ in range(n_groups)]
    for ci, clause in enumerate(clauses):
        atoms = _atoms_of_clause(clause)
        if not atoms:
            groups[0].append(ci)
            continue
        counts = [0] * n_groups
        for a in atoms:
            gi = atom_to_group.get(a)
            if gi is None:
                raise ValueError(f"clause {ci} mentions un-partitioned atom {a!r}")
            counts[gi] += 1
        best = max(range(n_groups), key=lambda i: (counts[i], -i))
        groups[best].append(ci)

    return partition_by_groups(clauses, groups, names=names)


def boundary_summary(modules: Iterable[Module]) -> dict[str, list[str]]:
    """Map each boundary atom to the names of modules that touch it.

    Useful for diagnosing whether a partition has wide boundaries
    (suggesting a higher contraction cost than necessary).
    """
    out: dict[str, list[str]] = defaultdict(list)
    for m in modules:
        for a in m.boundary_atoms:
            out[a].append(m.name)
    return dict(out)


__all__ = [
    "Module",
    "partition_by_groups",
    "partition_by_atom_partition",
    "boundary_summary",
]
