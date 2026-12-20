"""Public entry point for the dependency-free symbolic oracle.

The historical module path remains supported for research reproducibility.
"""

from approach3_symbolic.type_oracle import GateDecision, TypeOracle

__all__ = ["GateDecision", "TypeOracle"]
