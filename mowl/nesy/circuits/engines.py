"""Evaluation engines: how a compiled circuit is turned into numbers.

Three choices are independent of one another:

* how the circuit is **compiled** (:func:`mowl.nesy.circuits.compile_theory` and its
  options, or any other route that returns a :class:`~mowl.nesy.circuits.Circuit`);
* which **engine** walks it (this module);
* in which **algebra** it is evaluated (:mod:`mowl.nesy.circuits.semiring`).

An engine is built from a circuit and provides
``evaluate(pos, neg, semiring, smooth=None)``, where ``pos`` and ``neg`` are tensors
``(..., n_atoms)`` with the labels of the positive and negative literals already in the
algebra, and ``__call__(atom_probs, semiring, smooth=None)``, which makes the labels from
probabilities first. Both return a tensor ``(...,)``.

:class:`LayeredEngine` (the default)
    Converts the SDD once into layers (the idea of KLay, Maene et al. 2024): decision
    nodes are grouped by height, and one layer is two indexed gathers (primes and subs),
    one elementwise ``times`` and one segment reduction with ``plus``. A forward pass is a
    short sequence of tensor operations whose number is the height of the SDD, not its
    size; it is batched over any leading dimensions and runs on the device of its input.
    Nothing but torch is needed.

:class:`RecursiveEngine`
    The original node-by-node walk in Python, kept as the reference: with the
    probability semiring it runs the code that the layer had before the engines existed
    (``WmcLayer.legacy(circuit)`` is that layer).

Smoothing
---------
PySDD's SDDs are trimmed, hence not smooth (see :mod:`mowl.nesy.circuits.semiring` for
when that matters). Both engines can smooth *during evaluation*: an element
``(prime, sub)`` of a decision node for the vtree node ``v`` is multiplied by
``plus(pos[x], neg[x])`` for every atom ``x`` below the left child of ``v`` that the prime
does not range over, and likewise for the sub and the right child; the root is completed
to all atoms. In a vtree the atoms below a node are a contiguous interval of the leaf
order, so every such gap is one or two intervals. The layered engine gets the products
over intervals from a sparse table (``log2(n)`` tensor operations to build), so that
smoothing adds one more gather and ``times`` per layer; the recursive engine multiplies
the atoms one by one. ``smooth=None`` follows
:attr:`~mowl.nesy.circuits.semiring.Semiring.smooth_by_default`; ``smooth=True`` with the
probability semiring gives weighted model counts for weights that do not sum to one (with
all labels 1: the number of models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from .semiring import PROBABILITY, ProbabilitySemiring, Semiring, get_semiring

if TYPE_CHECKING:  # pragma: no cover
    from pysdd.sdd import SddNode
    from .circuit import Circuit


# ---------------------------------------------------------------------------
# The original recursive WMC (probability space, no smoothing)
# ---------------------------------------------------------------------------


def _wmc_node(
    node: "SddNode",
    pos_weights: torch.Tensor,
    neg_weights: torch.Tensor,
    cache: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Recursive WMC of an SDD node.

    Parameters
    ----------
    node
        A PySDD ``SddNode``.
    pos_weights
        Tensor of shape ``(B, n_atoms)`` whose ``[:, i-1]`` entry is the
        probability of the positive literal of variable ``i``.
    neg_weights
        Tensor of shape ``(B, n_atoms)`` whose ``[:, i-1]`` entry is
        ``1 - pos_weights[:, i-1]``. We pass it pre-computed because
        the same negative weight is read by every literal node and
        we want to share the subtraction across the recursion.
    cache
        Memoisation map keyed by SDD node id, valued by the WMC tensor
        for that node.
    """
    nid = node.id
    if nid in cache:
        return cache[nid]

    if node.is_true():
        result = torch.ones((), dtype=pos_weights.dtype, device=pos_weights.device)
    elif node.is_false():
        result = torch.zeros((), dtype=pos_weights.dtype, device=pos_weights.device)
    elif node.is_literal():
        lit = node.literal
        idx = abs(lit) - 1
        if lit > 0:
            result = pos_weights[..., idx]
        else:
            result = neg_weights[..., idx]
    else:
        # Decision node: a partition of (prime_i, sub_i) pairs.
        terms = []
        for prime, sub in node.elements():
            wp = _wmc_node(prime, pos_weights, neg_weights, cache)
            ws = _wmc_node(sub, pos_weights, neg_weights, cache)
            terms.append(wp * ws)
        result = torch.stack(terms, dim=-1).sum(dim=-1)

    cache[nid] = result
    return result


# ---------------------------------------------------------------------------
# Vtree geometry (for smoothing)
# ---------------------------------------------------------------------------


class _VtreeIndex:
    """Leaf order of a vtree and, for every vtree node, the interval of leaves below it.

    ``order[rank]`` is the 0-based atom index of the ``rank``-th leaf; ``span[position]``
    is the half-open interval of leaf ranks below the vtree node at that in-order
    position; ``children[position]`` gives the positions of its two children.
    """

    def __init__(self, manager) -> None:
        self.order: list[int] = []
        self.span: dict[int, tuple[int, int]] = {}
        self.children: dict[int, tuple[int, int]] = {}
        stack = [(manager.vtree(), False)]
        while stack:
            v, done = stack.pop()
            position = v.position()
            if v.is_leaf():
                rank = len(self.order)
                self.span[position] = (rank, rank + 1)
                self.order.append(v.var() - 1)
            elif done:
                left, right = v.left().position(), v.right().position()
                self.span[position] = (self.span[left][0], self.span[right][1])
                self.children[position] = (left, right)
            else:
                stack.append((v, True))
                stack.append((v.right(), False))
                stack.append((v.left(), False))

    def gap(self, node: "SddNode", target: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        """Intervals of leaves in ``target`` that ``node`` does not range over."""
        a, b = target
        if node.is_true():
            return ((a, b),) if b > a else ()
        lo, hi = self.span[node.vtree().position()]
        return tuple(iv for iv in ((a, lo), (hi, b)) if iv[1] > iv[0])

    def element_spans(self, node: "SddNode") -> tuple[tuple[int, int], tuple[int, int]]:
        """Leaf intervals of the left and right child of the vtree node of a decision node."""
        left, right = self.children[node.vtree().position()]
        return self.span[left], self.span[right]


# ---------------------------------------------------------------------------
# Recursive engine (reference)
# ---------------------------------------------------------------------------


class RecursiveEngine:
    """Node-by-node evaluation in Python, memoised per SDD node: one small tensor
    operation per node on every forward pass. The reference implementation.

    With the probability semiring and without smoothing it runs the original recursive
    function (``_wmc_node``) unchanged; with the semiring ``"probability-clamped"`` the
    labels are the original ones as well. Every other combination uses the same walk written
    for an arbitrary algebra (with an explicit stack, so deep circuits do not hit Python's
    recursion limit).
    """

    name = "recursive"

    def __init__(self, circuit: "Circuit") -> None:
        self.circuit = circuit
        self._vtree: _VtreeIndex | None = None

    def __call__(self, atom_probs: torch.Tensor, semiring: "str | Semiring" = PROBABILITY,
                 smooth: bool | None = None) -> torch.Tensor:
        sr = get_semiring(semiring)
        pos, neg = sr.labels(atom_probs)
        return self.evaluate(pos, neg, sr, smooth)

    def evaluate(self, pos: torch.Tensor, neg: torch.Tensor,
                 semiring: "str | Semiring" = PROBABILITY,
                 smooth: bool | None = None) -> torch.Tensor:
        sr = get_semiring(semiring)
        if smooth is None:
            smooth = sr.smooth_by_default
        if isinstance(sr, ProbabilitySemiring) and not smooth:
            return _wmc_node(self.circuit.root, pos, neg, {})
        return self._generic(pos, neg, sr, smooth)

    def _generic(self, pos, neg, sr: Semiring, smooth: bool) -> torch.Tensor:
        batch = pos.shape[:-1]
        one = pos.new_full(batch, sr.one)
        zero = pos.new_full(batch, sr.zero)
        if smooth:
            if self._vtree is None:
                self._vtree = _VtreeIndex(self.circuit.manager)
            vt = self._vtree
            either = sr.plus(pos, neg)

            def gap_value(intervals) -> torch.Tensor:
                out = one
                for a, b in intervals:
                    for rank in range(a, b):
                        out = sr.times(out, either[..., vt.order[rank]])
                return out

        cache: dict[int, torch.Tensor] = {}
        stack = [(self.circuit.root, False)]
        while stack:
            node, expanded = stack.pop()
            nid = node.id
            if nid in cache:
                continue
            if node.is_true():
                cache[nid] = one
            elif node.is_false():
                cache[nid] = zero
            elif node.is_literal():
                lit = node.literal
                cache[nid] = (pos if lit > 0 else neg)[..., abs(lit) - 1]
            elif not expanded:
                stack.append((node, True))
                for prime, sub in node.elements():
                    stack.append((prime, False))
                    stack.append((sub, False))
            else:
                if smooth:
                    left, right = vt.element_spans(node)
                value = None
                for prime, sub in node.elements():
                    if sub.is_false():
                        continue
                    term = sr.times(cache[prime.id], cache[sub.id])
                    if smooth:
                        term = sr.times(term, gap_value(vt.gap(prime, left) + vt.gap(sub, right)))
                    value = term if value is None else sr.plus(value, term)
                cache[nid] = zero if value is None else value
        root = self.circuit.root
        out = cache[root.id]
        if smooth and not root.is_false():
            out = sr.times(out, gap_value(vt.gap(root, (0, len(vt.order)))))
        return out


# ---------------------------------------------------------------------------
# Layered form
# ---------------------------------------------------------------------------


@dataclass
class _Layer:
    prime: torch.Tensor      # (E,) positions in the value buffer
    sub: torch.Tensor        # (E,) positions in the value buffer
    gap: torch.Tensor        # (E,) index into the gap values (0: no gap)
    has_gap: bool
    segment: torch.Tensor    # (E,) node of the layer each element belongs to
    size: int                # number of decision nodes in the layer
    keep: torch.Tensor | None  # buffer positions carried on (None: all of them)

    def to(self, device) -> "_Layer":
        return _Layer(self.prime.to(device), self.sub.to(device), self.gap.to(device),
                      self.has_gap, self.segment.to(device), self.size,
                      None if self.keep is None else self.keep.to(device))


class LayeredCircuit:
    """An SDD rewritten as layers of index tensors.

    The value buffer starts as ``[one, pos_1..pos_n, neg_1..neg_n]``. Layer ``h`` holds
    the decision nodes of height ``h``; every element is ``times`` of two entries of the
    buffer (a ``True`` sub points at the ``one`` entry, elements with a ``False`` sub are
    dropped), the elements of a node are reduced with ``plus``, and the new values are
    appended. Entries that no later layer reads are dropped from the buffer when that
    saves at least a quarter of it, so that a deep circuit (a right-linear vtree has as
    many layers as atoms) does not copy all earlier values at every layer.

    Use :meth:`from_circuit`; :meth:`evaluate` is what :class:`LayeredEngine` calls.
    """

    def __init__(self, n_atoms: int, layers: list[_Layer], root: int | None,
                 root_gap: int, order: torch.Tensor, gap_block: torch.Tensor,
                 gap_segment: torch.Tensor, n_gaps: int, levels: int,
                 n_nodes: int, n_elements: int) -> None:
        self.n_atoms = n_atoms
        self.layers = layers
        self.root = root              # buffer position of the root; None: the circuit is False
        self.root_gap = root_gap
        self.order = order            # (n,) atom index of every vtree leaf, in leaf order
        self.gap_block = gap_block    # indices into the sparse table of interval products
        self.gap_segment = gap_segment
        self.n_gaps = n_gaps
        self.levels = levels
        self.n_nodes = n_nodes        # decision nodes
        self.n_elements = n_elements  # elements kept (those with a False sub are dropped)

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_circuit(cls, circuit: "Circuit") -> "LayeredCircuit":
        n = circuit.num_atoms()
        vt = _VtreeIndex(circuit.manager)
        root = circuit.root

        def gid_of_leaf(node) -> int:
            if node.is_true():
                return 0
            lit = node.literal
            return lit if lit > 0 else n - lit

        # Post-order walk: height of every decision node and its elements.
        height: dict[int, int] = {}
        elements: dict[int, list] = {}
        nodes: dict[int, "SddNode"] = {}
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            nid = node.id
            if nid in height:
                continue
            if not node.is_decision():
                height[nid] = 0
            elif not expanded:
                elems = [(p, s) for p, s in node.elements() if not s.is_false()]
                elements[nid] = elems
                nodes[nid] = node
                stack.append((node, True))
                for p, s in elems:
                    stack.append((p, False))
                    stack.append((s, False))
            else:
                height[nid] = 1 + max(
                    (max(height[p.id], height[s.id]) for p, s in elements[nid]), default=0)

        by_height: dict[int, list[int]] = {}
        for nid in elements:
            by_height.setdefault(height[nid], []).append(nid)
        heights = sorted(by_height)

        # Global ids: 0 one, 1..n positive literals, n+1..2n negative literals, then the
        # decision nodes in order of height.
        gid: dict[int, int] = {}
        next_gid = 2 * n + 1
        for h in heights:
            for nid in by_height[h]:
                gid[nid] = next_gid
                next_gid += 1

        def gid_of(node) -> int:
            return gid[node.id] if node.is_decision() else gid_of_leaf(node)

        gaps: dict[tuple, int] = {(): 0}

        def gap_id(intervals: tuple) -> int:
            if intervals not in gaps:
                gaps[intervals] = len(gaps)
            return gaps[intervals]

        raw = []           # per layer: prime gids, sub gids, gap ids, segments, size
        n_elements = 0
        for h in heights:
            primes, subs, gap_ids, segments = [], [], [], []
            for k, nid in enumerate(by_height[h]):
                left, right = vt.element_spans(nodes[nid])
                for p, s in elements[nid]:
                    primes.append(gid_of(p))
                    subs.append(gid_of(s))
                    gap_ids.append(gap_id(vt.gap(p, left) + vt.gap(s, right)))
                    segments.append(k)
            n_elements += len(primes)
            raw.append((np.asarray(primes, dtype=np.int64), np.asarray(subs, dtype=np.int64),
                        np.asarray(gap_ids, dtype=np.int64),
                        np.asarray(segments, dtype=np.int64), len(by_height[h])))

        if root.is_false():
            root_gid, root_gap = None, 0
        else:
            root_gid = gid_of(root)
            root_gap = gap_id(vt.gap(root, (0, n)))

        # Buffer positions, dropping entries after their last use.
        last_use = np.zeros(next_gid, dtype=np.int64)
        for i, (primes, subs, _, _, _) in enumerate(raw):
            last_use[primes] = i
            last_use[subs] = i
        if root_gid is not None:
            last_use[root_gid] = len(raw)
        last_use[0] = len(raw)
        current = np.arange(2 * n + 1, dtype=np.int64)       # gids in the buffer
        where = np.full(next_gid, -1, dtype=np.int64)
        where[current] = np.arange(current.size)
        layers = []
        first = 2 * n + 1
        for i, (primes, subs, gap_ids, segments, size) in enumerate(raw):
            prime_pos, sub_pos = where[primes], where[subs]
            alive = last_use[current] > i
            keep = None
            if alive.sum() <= 0.75 * current.size:
                keep = np.nonzero(alive)[0]
                current = current[keep]
            current = np.concatenate([current, np.arange(first, first + size)])
            first += size
            where[:] = -1
            where[current] = np.arange(current.size)
            layers.append(_Layer(
                torch.from_numpy(prime_pos), torch.from_numpy(sub_pos),
                torch.from_numpy(gap_ids), bool(gap_ids.any()), torch.from_numpy(segments),
                size, None if keep is None else torch.from_numpy(keep)))
        root_pos = None if root_gid is None else int(where[root_gid])

        # Gaps as products of blocks of the sparse table (level k, start i: 2**k leaves).
        level_len = [n]
        while level_len[-1] - (1 << (len(level_len) - 1)) > 0:
            level_len.append(n - (1 << len(level_len)) + 1)
        offsets = np.concatenate([[0], np.cumsum(level_len)])
        blocks, block_seg, levels = [], [], 0
        for intervals, g in gaps.items():
            for a, b in intervals:
                length, start = b - a, a
                for k in reversed(range(length.bit_length())):
                    if length >> k & 1:
                        blocks.append(offsets[k] + start)
                        block_seg.append(g - 1)
                        start += 1 << k
                        levels = max(levels, k)
        return cls(
            n_atoms=n, layers=layers, root=root_pos, root_gap=root_gap,
            order=torch.as_tensor(vt.order, dtype=torch.long),
            gap_block=torch.as_tensor(np.asarray(blocks, dtype=np.int64)),
            gap_segment=torch.as_tensor(np.asarray(block_seg, dtype=np.int64)),
            n_gaps=len(gaps) - 1, levels=levels, n_nodes=len(elements),
            n_elements=n_elements)

    def to(self, device) -> "LayeredCircuit":
        """A copy with the index tensors on ``device``."""
        return LayeredCircuit(
            self.n_atoms, [layer.to(device) for layer in self.layers], self.root,
            self.root_gap, self.order.to(device), self.gap_block.to(device),
            self.gap_segment.to(device), self.n_gaps, self.levels, self.n_nodes,
            self.n_elements)

    @property
    def depth(self) -> int:
        """Number of layers (the height of the SDD)."""
        return len(self.layers)

    # -- evaluation -----------------------------------------------------------
    def _gap_values(self, pos, neg, sr: Semiring) -> torch.Tensor:
        """``[one, value of gap 1, value of gap 2, ...]`` along the last dimension."""
        one = pos.new_full(pos.shape[:-1] + (1,), sr.one)
        if self.n_gaps == 0:
            return one
        level = sr.plus(pos, neg).index_select(-1, self.order)
        table = [level]
        for k in range(1, self.levels + 1):
            half = 1 << (k - 1)
            level = sr.times(level[..., :-half], level[..., half:])
            table.append(level)
        blocks = torch.cat(table, dim=-1).index_select(-1, self.gap_block)
        return torch.cat([one, sr.prod_segments(blocks, self.gap_segment, self.n_gaps)], dim=-1)

    def evaluate(self, pos: torch.Tensor, neg: torch.Tensor, sr: Semiring,
                 smooth: bool) -> torch.Tensor:
        batch = pos.shape[:-1]
        if self.root is None:
            return pos.new_full(batch, sr.zero)
        one = pos.new_full(batch + (1,), sr.one)
        buffer = torch.cat([one, pos, neg], dim=-1)
        gap_values = self._gap_values(pos, neg, sr) if smooth else None
        for layer in self.layers:
            value = sr.times(buffer.index_select(-1, layer.prime),
                             buffer.index_select(-1, layer.sub))
            if smooth and layer.has_gap:
                value = sr.times(value, gap_values.index_select(-1, layer.gap))
            new = sr.sum_segments(value, layer.segment, layer.size)
            if layer.keep is not None:
                buffer = buffer.index_select(-1, layer.keep)
            buffer = torch.cat([buffer, new], dim=-1)
        out = buffer[..., self.root]
        if smooth and self.root_gap:
            out = sr.times(out, gap_values[..., self.root_gap])
        return out


class LayeredEngine:
    """Vectorised evaluation of the layered form of the circuit (the default engine).

    The layered form is built at the first evaluation, from the SDD as it is then (so
    after any minimisation done at compile time), and is kept per device. Do not change
    the SDD manager of the circuit afterwards.
    """

    name = "layered"

    def __init__(self, circuit: "Circuit") -> None:
        self.circuit = circuit
        self._layered: LayeredCircuit | None = None
        self._on_device: dict[torch.device, LayeredCircuit] = {}

    @property
    def layered(self) -> LayeredCircuit:
        """The layered form (on the CPU)."""
        if self._layered is None:
            self._layered = LayeredCircuit.from_circuit(self.circuit)
        return self._layered

    def _for(self, device: torch.device) -> LayeredCircuit:
        if device not in self._on_device:
            self._on_device[device] = self.layered.to(device)
        return self._on_device[device]

    def __call__(self, atom_probs: torch.Tensor, semiring: "str | Semiring" = PROBABILITY,
                 smooth: bool | None = None) -> torch.Tensor:
        sr = get_semiring(semiring)
        pos, neg = sr.labels(atom_probs)
        return self.evaluate(pos, neg, sr, smooth)

    def evaluate(self, pos: torch.Tensor, neg: torch.Tensor,
                 semiring: "str | Semiring" = PROBABILITY,
                 smooth: bool | None = None) -> torch.Tensor:
        sr = get_semiring(semiring)
        if smooth is None:
            smooth = sr.smooth_by_default
        return self._for(pos.device).evaluate(pos, neg, sr, smooth)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ENGINES: dict[str, Callable] = {"layered": LayeredEngine, "recursive": RecursiveEngine}


def register_engine(name: str, factory: Callable) -> None:
    """Register an engine: ``factory(circuit)`` returns an object with ``evaluate`` and
    ``__call__`` as described in this module."""
    _ENGINES[name] = factory


def list_engines() -> list[str]:
    return sorted(_ENGINES)


def make_engine(engine, circuit: "Circuit"):
    """Build an engine for ``circuit`` from a registered name, a factory (class or
    function taking the circuit) or pass a ready engine through."""
    if isinstance(engine, str):
        try:
            return _ENGINES[engine](circuit)
        except KeyError:
            raise ValueError(f"unknown engine {engine!r}; known: {list_engines()}") from None
    if hasattr(engine, "evaluate"):
        if isinstance(engine, type):
            return engine(circuit)
        return engine
    if callable(engine):
        return engine(circuit)
    raise TypeError(f"cannot make an evaluation engine from {engine!r}")
