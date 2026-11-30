"""Lower- and upper-bound circuits for proof-based compilation.

After Dierckx, Dubray and Nijssen, *Learning from Logical Constraints with Lower- and
Upper-Bound Arithmetic Circuits* (IJCAI 2025). Their framework compiles a formula partially
into two circuits, one that counts a subset of the models (lower bound) and one that counts
everything except a subset of the non-models (upper bound), learns from both, and bounds
the distance of the resulting gradient from the exact one by the gap between the bounds
(their Theorem 1 and Corollary 1).

What is the same here: a pair of circuits whose probabilities enclose the exact one for
*every* value of the atom probabilities, learning from the pair (:class:`QueryLoss`, modes
``"separate"`` and ``"mid"``), the gap as a reported quantity
(:meth:`~mowl.nesy.circuits.provenance.CompiledQuery.gap`) and the gradient interval of
Theorem 1 (:meth:`~mowl.nesy.circuits.provenance.CompiledQuery.gradient_bounds`). The
theorem needs only two facts, both true here: the exact, lower and upper probabilities are
multilinear in the atom probabilities (each is the weighted model count of a propositional
formula over independent atoms), and ``lower <= exact <= upper`` holds at every point of
the unit cube (because ``lower formula ⊨ exact formula ⊨ upper formula``).

What differs, precisely: the paper obtains its two circuits from one interrupted
DPLL-style search over a CNF (Schlandals with limited discrepancy search): the lower
circuit sums the explored models, the upper circuit is one minus the explored non-models.
That construction does not transfer to proof-based provenance, where the formula is a
monotone DNF that is never written down as a CNF and non-models are not enumerated. Here
the pair is built from the proofs instead:

* **lower**: the ``k`` most probable proofs (a subset of the proofs);
* **upper**: the same ``k`` proofs kept intact, and every *other* proof *relaxed* to its
  least probable atom (:class:`Relax`). A relaxed proof is implied by the proof it replaces,
  so the disjunction is implied by the exact provenance: a sound upper bound, never the
  trivial 1 unless a proof is empty. The relaxed part is a disjunction of single atoms, so
  the upper circuit stays small (at most ``k`` conjunctions and one clause).

Both are computed inside the provenance fixpoint (``scope="fact"``, nothing larger than
``k`` proofs and ``n`` single atoms per derived atom is ever built) or from the full set of
minimal proofs (``scope="query"``). Both equal the exact provenance once ``k`` reaches the
number of minimal proofs, and then the gap is 0. Under negation in a query (for example
"consistent" is ``¬⊥``) the two swap roles. The bounds are not anytime in the paper's sense:
tightening them means recompiling with a larger ``k``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .provenance import (CompiledQuery, GradientBounds, KeepTopK, Proof, QueryLoss,
                         _ProofRoute, minimise, proof_probability, rank)

__all__ = ["Relax", "ProofBounds", "CompiledQuery", "GradientBounds", "QueryLoss"]


@dataclass(frozen=True)
class Relax:
    """Keep the ``k`` most probable minimal proofs; replace every other proof by its least
    probable atom (ties: the first atom name). Proofs of one atom are already as weak as a
    relaxed proof and do not count towards ``k``. Every proof given has a subset in the
    result, so the result is implied by the disjunction of the proofs given (an upper
    bound)."""
    k: int

    def __call__(self, proofs, weights):
        kept = minimise(proofs)
        if len(kept) <= self.k:
            return kept
        short = [p for p in kept if len(p) <= 1]
        ranked = rank([p for p in kept if len(p) > 1], weights)
        relaxed = [Proof((min(p, key=lambda a: (proof_probability((a,), weights), a)),))
                   for p in ranked[self.k:]]
        return minimise(short + ranked[:self.k] + relaxed)


@dataclass(frozen=True)
class ProofBounds(_ProofRoute):
    """Lower- and upper-bound formulas from at most ``k`` proofs per atom.

    :param k: Number of proofs kept intact in both bounds.
    :param scope: ``"fact"`` (default) bounds every derived atom during the fixpoint;
        ``"query"`` computes all minimal proofs first and bounds only the query atoms (see
        :class:`~mowl.nesy.circuits.provenance.TopKProofs`).
    """

    k: int
    scope: str = "fact"

    def __post_init__(self):
        if self.k < 1:
            raise ValueError("k must be at least 1")
        if self.scope not in ("fact", "query"):
            raise ValueError("scope is 'fact' or 'query'")

    def _reducers(self):
        return KeepTopK(self.k), Relax(self.k)
