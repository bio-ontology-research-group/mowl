"""Two exact reductions that make a theory smaller before it is compiled.

**Independent components.** Formulas that share no atom are independent events when the
atoms are independent, so the weighted model count of their conjunction is the product of
their counts. :func:`split_components` partitions the formulas of a theory accordingly and
:class:`ComponentWmc` compiles every part on its own: the cost is that of the hardest part,
not that of the whole.

**Merged disjunctions.** Suppose a theory mentions its atoms only through a family of
disjunctions ``D_X = ⋁ S_X``, one per name ``X`` (for example ``has(F)``: "some subclass
of F is asserted", "some individual of the group has F"). Two atoms that lie in the same
sets ``S_X`` are never told apart by the theory, so all atoms with the same *signature*
``{X : atom ∈ S_X}`` can be replaced by one variable, their disjunction. The merged
variables are over disjoint sets of independent atoms, hence independent, with
``1 - P(variable) = ∏ (1 - p_atom)``. :class:`MergedDisjunctions` computes the variables,
rewrites every ``D_X`` as a disjunction of them, and maps atom probabilities to variable
probabilities. The number of variables is the number of distinct signatures, which can be
orders of magnitude below the number of atoms.

Both reductions are exact: the weighted model count is unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Collection, Mapping, Sequence

import torch

from .formula import Atom, Formula, Or, atoms_in

__all__ = ["split_components", "ComponentWmc", "MergedDisjunctions"]


def split_components(clauses: Sequence[Formula]) -> list[list[int]]:
    """Partition formulas into groups that share no atom: lists of indices into
    ``clauses``, largest group first. Formulas without atoms form groups of their own."""
    parent: dict[str, str] = {}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    used = [sorted(atoms_in(f)) for f in clauses]
    for names in used:
        for a in names:
            parent.setdefault(a, a)
        for a in names[1:]:
            parent[find(a)] = find(names[0])
    groups: dict = defaultdict(list)
    for i, names in enumerate(used):
        groups[find(names[0]) if names else ("constant", i)].append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


class _Part:
    def __init__(self, atoms, clauses):
        self.atoms, self.clauses = atoms, clauses


class ComponentWmc:
    """Weighted model count of a theory as the product of the counts of its independent
    components, each compiled on its own.

    :param theory: An object with ``atoms`` (the columns of the probability vectors) and
        ``clauses`` (formulas; their conjunction is the theory).
    :param compile: Turns an object with ``atoms`` and ``clauses`` into a circuit (default
        :func:`~mowl.nesy.circuits.circuit.compile_theory`).
    :param layer: Turns a circuit into a layer with ``log_wmc`` (default
        :class:`~mowl.nesy.circuits.wmc_layer.WmcLayer`).
    :ivar components: For every component the indices of its clauses.
    :ivar layers: For every component its layer and the columns it reads.

    Atoms in no clause are unconstrained and contribute the factor 1.
    """

    def __init__(self, theory, compile: Callable | None = None, layer: Callable | None = None):
        if compile is None:
            from .circuit import compile_theory as compile
        if layer is None:
            from .wmc_layer import WmcLayer as layer
        self.atoms = list(theory.atoms)
        clauses = list(theory.clauses)
        column = {a: i for i, a in enumerate(self.atoms)}
        self.components = split_components(clauses)
        self.layers = []
        for group in self.components:
            names = sorted({a for i in group for a in atoms_in(clauses[i])},
                           key=column.__getitem__)
            if not names:                           # constant formulas: keep one atom
                names = self.atoms[:1]
            circuit = compile(_Part(names, [clauses[i] for i in group]))
            self.layers.append((layer(circuit),
                                torch.tensor([column[a] for a in names], dtype=torch.long)))

    def log_wmc(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """``log WMC`` of the whole theory, shape ``(...)`` for probabilities of shape
        ``(..., n_atoms)``."""
        total = atom_probs.sum(dim=-1) * 0.0
        for layer, columns in self.layers:
            total = total + layer.log_wmc(
                atom_probs.index_select(-1, columns.to(atom_probs.device)))
        return total

    def __call__(self, atom_probs: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_wmc(atom_probs))

    def semantic_loss(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """``-log WMC``."""
        return -self.log_wmc(atom_probs)

    def size(self) -> dict:
        """Number of components, clauses of the largest one, and total circuit size."""
        sizes = [layer.circuit.size() for layer, _ in self.layers
                 if hasattr(getattr(layer, "circuit", None), "size")]
        return {"components": len(self.components),
                "largest_component": max((len(g) for g in self.components), default=0),
                "circuit_size": sum(sizes)}


class MergedDisjunctions:
    """Merge the atoms that a family of disjunctions cannot tell apart.

    :param sets: For every name ``X`` the atoms of the disjunction ``D_X``.
    :param atom_order: The atoms the probability vectors are over (atoms in no set are
        ignored; every atom of a set must be listed).
    :param prefix: Prefix of the names of the merged variables.
    :ivar variables: Names of the merged variables, the columns of :meth:`probabilities`.
    :ivar variable_of: For every atom of ``atom_order`` the index of its variable, or -1.
    """

    def __init__(self, sets: Mapping[str, Collection[str]], atom_order: Sequence[str],
                 prefix: str = "m"):
        self.atoms = list(atom_order)
        known = set(self.atoms)
        signature: dict[str, list] = defaultdict(list)
        for name, members in sets.items():
            for a in members:
                if a not in known:
                    raise KeyError(f"atom of {name!r} without a probability: {a!r}")
                signature[a].append(name)
        index: dict[frozenset, int] = {}
        variable_of = []
        for a in self.atoms:
            if a not in signature:
                variable_of.append(-1)
                continue
            variable_of.append(index.setdefault(frozenset(signature[a]), len(index)))
        self.variables = [f"{prefix}{i}" for i in range(len(index))]
        self.variable_of = torch.tensor(variable_of, dtype=torch.long)
        self.members: dict[str, list[str]] = {name: [] for name in sets}
        for names, i in index.items():
            for name in names:
                self.members[name].append(self.variables[i])
        self._kept = (self.variable_of >= 0).nonzero().reshape(-1)

    def formula(self, name: str) -> Formula:
        """``D_name`` over the merged variables (the empty disjunction, false, for an empty
        set)."""
        atoms = tuple(Atom(v) for v in self.members[name])
        return atoms[0] if len(atoms) == 1 else Or(atoms)

    def log_complements(self, log_not: torch.Tensor) -> torch.Tensor:
        """From ``log(1 - p)`` of the atoms, shape ``(..., n_atoms)``, to ``log(1 - P)`` of
        the merged variables, shape ``(..., n_variables)``. Use this form when the atom
        values are themselves sums of logarithms (atoms merged beforehand)."""
        kept = self._kept.to(log_not.device)
        target = self.variable_of.to(log_not.device).index_select(0, kept)
        out = log_not.new_zeros((*log_not.shape[:-1], len(self.variables)))
        return out.index_add(-1, target, log_not.index_select(-1, kept))

    def probabilities(self, atom_probs: torch.Tensor) -> torch.Tensor:
        """Probabilities of the merged variables, shape ``(..., n_variables)``."""
        eps = torch.finfo(atom_probs.dtype).eps
        return -torch.expm1(self.log_complements(torch.log1p(-atom_probs.clamp(max=1 - eps))))
