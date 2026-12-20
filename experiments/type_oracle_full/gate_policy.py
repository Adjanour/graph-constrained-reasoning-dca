"""gate_policy.py — which TypeOracle gates a constraint applies.

The deployed policy applies **both** gates.  The journal ablation needs to vary
that independently, so the choice is made explicit here rather than through a
boolean.

Semantics (matching the historical deployed behaviour):

``BOTH``
    ``range_gate`` on every hop, then ``type_gate`` on the terminal hop.
``RANGE``
    ``range_gate`` on every hop; no terminal type check.
``TYPE``
    No range check; ``type_gate`` on the terminal hop only.  Intermediate hops
    are ungated.
``NONE``
    Admit every neighbour (DoG-proxy ablated control).

``gates_enabled`` booleans from older call sites are still accepted:
``True`` -> ``BOTH``, ``False`` -> ``NONE``.
"""

from enum import Enum


class GateMode(str, Enum):
    RANGE = "range"
    TYPE = "type"
    BOTH = "both"
    NONE = "none"


def coerce_gate_mode(value) -> GateMode:
    """Accept a ``GateMode``, a legacy bool, a string, or ``None``."""
    if isinstance(value, GateMode):
        return value
    if value is None:
        return GateMode.BOTH
    if value is True:
        return GateMode.BOTH
    if value is False:
        return GateMode.NONE
    return GateMode(str(value).strip().lower())


def path_admitted(gate_mode, oracle, path, answer_types) -> bool:
    """Return whether *path* survives the gates selected by *gate_mode*.

    ``path`` is a sequence of ``(head, relation, tail)`` tuples as produced by
    the graph DFS (``src.utils``).  Empty paths are admitted so callers do not
    have to special-case them.
    """
    mode = coerce_gate_mode(gate_mode)
    if mode is GateMode.NONE or not path:
        return True

    if mode in (GateMode.RANGE, GateMode.BOTH):
        for _, rel, tail in path:
            if not oracle.range_gate(rel, tail):
                return False

    if mode in (GateMode.TYPE, GateMode.BOTH):
        terminal = path[-1][2]
        if not oracle.type_gate(terminal, answer_types, len(path), len(path)):
            return False

    return True
