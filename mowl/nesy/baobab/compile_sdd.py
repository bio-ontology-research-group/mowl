"""SDD backend for baobab-SROIQ.

Re-uses :func:`mowl.nesy.circuits.circuit.compile_theory` directly — the
grounder in :mod:`mowl.nesy.baobab.grounding` produces the same
:class:`mowl.nesy.baobab.theory.GroundTheory` shape that the EL++
pipeline emits. This is the SDD entry point for the ALC / ALCH targets;
the d-DNNF backend planned for the full ALCHOQ target will live alongside
this one (``compile_d4.py``) once the calculus has been extended.

Provenance: ported from ``baobab/sroiq/compile_sdd.py`` of the Baobab repository (commit
fcd9846196b56a5b66ef3da4eda7641940751625);
import paths and docstring references changed, behaviour unchanged.
"""

from __future__ import annotations

from mowl.nesy.circuits.circuit import Circuit, compile_theory
from mowl.nesy.baobab.theory import GroundTheory


def compile_to_sdd(theory: GroundTheory) -> Circuit:
    """Compile a SROIQ-grounded theory to an SDD circuit."""
    return compile_theory(theory)
