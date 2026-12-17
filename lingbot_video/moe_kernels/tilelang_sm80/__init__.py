"""Reviewed TileLang SM80 v1 MoE training backend.

The runtime and custom ops stay lazy so standalone inference and the explicit
grouped-mm training fallback do not depend on TileLang. Accessing the public
TileLang expert function runs the host-runtime preflight before importing the
custom-op decorators.
"""

from .runtime import load_validated_tilelang_runtime


def __getattr__(name):
    if name == "build_expert_dispatch_metadata":
        from .dispatch import build_expert_dispatch_metadata

        globals()[name] = build_expert_dispatch_metadata
        return build_expert_dispatch_metadata
    if name == "tilelang_moe_experts":
        # op.py executes torch.library decorators at import time. Validate the
        # required Torch APIs and optional runtime first so incompatible hosts
        # fail with the preflight's actionable error instead of AttributeError.
        load_validated_tilelang_runtime()
        from .op import tilelang_moe_experts

        globals()[name] = tilelang_moe_experts
        return tilelang_moe_experts
    raise AttributeError(name)


__all__ = [
    "build_expert_dispatch_metadata",
    "load_validated_tilelang_runtime",
    "tilelang_moe_experts",
]
