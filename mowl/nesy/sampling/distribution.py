"""The distribution a neural network puts on worlds: independent atoms.

A *world* is a vector over a list of atoms with entries 1 (true), 0 (false) and, where an
oracle allows it, -1 (not assigned). An :class:`AtomDistribution` is the product
distribution the estimators sample from: every atom is an independent Bernoulli variable
with the probability the network gives it, except atoms that are put in a *group*; a group
is one categorical variable (exactly one of its atoms is true, its probabilities sum to
one), which is how a softmax output over mutually exclusive classes enters.
"""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


class AtomDistribution:
    """Independent Bernoulli atoms and categorical groups of atoms.

    :param probs: Probability of each atom being true, shape ``(k,)``.
    :param groups: Disjoint lists of atom positions; each is one categorical variable.
        Their probabilities must sum to 1.

    Gradients are taken with respect to the entries of ``probs`` as free parameters. For
    a Bernoulli atom ``i`` this is ``E[f | xᵢ=1] − E[f | xᵢ=0]``; for a member ``i`` of a
    group it is ``E[f | the group takes value i]`` (the CatLog-derivative convention; the
    constraint that a group sums to one is handled by the chain rule of whatever produces
    the probabilities, for example a softmax).
    """

    def __init__(self, probs, groups: Sequence[Sequence[int]] = ()):
        self.probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        if np.isnan(self.probs).any() or (self.probs < 0).any() or (self.probs > 1).any():
            raise ValueError("Atom probabilities must lie in [0, 1].")
        self.k = self.probs.shape[0]
        self.groups = [np.asarray(g, dtype=np.int64) for g in groups]
        self.group_of = np.full(self.k, -1, dtype=np.int64)
        for gi, g in enumerate(self.groups):
            if len(g) == 0:
                raise ValueError("Empty group.")
            if (self.group_of[g] >= 0).any() or len(set(g.tolist())) != len(g):
                raise ValueError("Groups must be disjoint.")
            self.group_of[g] = gi
            total = self.probs[g].sum()
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"The probabilities of group {gi} sum to {total}, not 1.")
        self.bernoulli = np.flatnonzero(self.group_of < 0)

    # ------------------------------------------------------------------ sampling

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` worlds, an ``int8`` array of shape ``(n, k)`` with entries 0 and 1."""
        worlds = (rng.random((n, self.k)) < self.probs).astype(np.int8)
        for g in self.groups:
            p = self.probs[g] / self.probs[g].sum()
            choice = rng.choice(len(g), size=n, p=p)
            worlds[:, g] = 0
            worlds[np.arange(n), g[choice]] = 1
        return worlds

    def log_prob(self, worlds: np.ndarray) -> np.ndarray:
        """Log-probability of each world, shape ``(n,)`` (``-inf`` outside the support)."""
        worlds = np.asarray(worlds)
        factor = self._factors(worlds)
        with np.errstate(divide="ignore"):
            return np.log(factor).sum(axis=1)

    def _factors(self, worlds: np.ndarray) -> np.ndarray:
        """Per atom, the probability factor it contributes to the world (1 for the
        members of a group that are false)."""
        factor = np.where(worlds == 1, self.probs, 1.0 - self.probs)
        for g in self.groups:
            sub = worlds[:, g]
            factor[:, g] = np.where(sub == 1, self.probs[g], 1.0)
            factor[sub.sum(axis=1) != 1, g[0]] = 0.0          # not one-hot
        return factor

    # ------------------------------------------------------------------ gradients

    @property
    def deterministic(self) -> np.ndarray:
        """Atoms whose score is undefined: Bernoulli atoms at probability 0 or 1 and
        group members at probability 0."""
        det = (self.probs <= 0.0) | (self.probs >= 1.0)
        grouped = self.group_of >= 0
        det[grouped] = self.probs[grouped] <= 0.0
        return det

    def score(self, worlds: np.ndarray) -> np.ndarray:
        """``∂ log P(world) / ∂ probs``, shape ``(n, k)``; 0 at deterministic atoms."""
        worlds = np.asarray(worlds, dtype=np.float64)
        p = self.probs
        det = self.deterministic
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (worlds - p) / (p * (1.0 - p))
            grouped = self.group_of >= 0
            s[:, grouped] = worlds[:, grouped] / p[grouped]
        s[:, det] = 0.0
        return s

    @property
    def score_mean(self) -> np.ndarray:
        """Expectation of :meth:`score`: 0 for Bernoulli atoms, 1 for group members (the
        raw score of a categorical probability does not have mean zero)."""
        mean = (self.group_of >= 0).astype(np.float64)
        mean[self.deterministic] = 0.0
        return mean

    def with_atom(self, worlds: np.ndarray, i: int, value: int = 1) -> np.ndarray:
        """Copies of ``worlds`` with atom ``i`` set to ``value``. Setting a group member
        to 1 sets the other members of its group to 0."""
        out = np.array(worlds, dtype=np.int8, copy=True)
        gi = self.group_of[i]
        if gi >= 0:
            if value != 1:
                raise ValueError("A group member can only be set to true.")
            out[:, self.groups[gi]] = 0
        out[:, i] = value
        return out

    # ------------------------------------------------------------------ enumeration

    def enumerate(self):
        """All worlds of the support frame (every 0/1 combination of the Bernoulli atoms
        and every value of the groups) with their probabilities: ``(worlds, probs)``."""
        nb = len(self.bernoulli)
        sizes = [len(g) for g in self.groups]
        total = (2 ** nb) * int(np.prod(sizes)) if sizes else 2 ** nb
        if total > 2 ** 22:
            raise ValueError(f"{total} worlds are too many to enumerate.")
        worlds = np.zeros((total, self.k), dtype=np.int8)
        ranges = [(0, 1)] * nb + [range(s) for s in sizes]
        for r, combo in enumerate(itertools.product(*ranges)):
            worlds[r, self.bernoulli] = combo[:nb]
            for g, choice in zip(self.groups, combo[nb:]):
                worlds[r, g[choice]] = 1
        return worlds, np.exp(self.log_prob(worlds))
