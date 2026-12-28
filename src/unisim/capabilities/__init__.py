"""Declared and reviewed semantics of the engine adapters.

``declarations`` holds the SDK-free declaration and evidence types,
``inventory`` the reviewed per-adapter inventory behind them, ``inspection``
the detached configuration snapshot a constructed backend reports, and
``validation`` the strict construction checks that bind requirements to both.
"""

from __future__ import annotations

from .declarations import (
    CapabilityCondition,
    CapabilityDeclaration,
    CapabilityEvidence,
    CapabilityReport,
    CapabilityScope,
    SupportLevel,
    backend_capabilities,
    get_unsupported_interval_terms,
    get_unsupported_reset_terms,
)
from .inspection import (
    REPORT_FIELDS,
    ConfigurationField,
    ConfigurationProvenance,
    ConfigurationScope,
    ImportReport,
    compare_configuration,
    mujoco_actuator_configuration,
    mujoco_model_configuration,
)
from .validation import (
    SemanticRequirements,
    SemanticValidationError,
    validate_semantic_requirements,
)

__all__ = [
    "REPORT_FIELDS",
    "CapabilityCondition",
    "CapabilityDeclaration",
    "CapabilityEvidence",
    "CapabilityReport",
    "CapabilityScope",
    "ConfigurationField",
    "ConfigurationProvenance",
    "ConfigurationScope",
    "ImportReport",
    "SemanticRequirements",
    "SemanticValidationError",
    "SupportLevel",
    "backend_capabilities",
    "compare_configuration",
    "get_unsupported_interval_terms",
    "get_unsupported_reset_terms",
    "mujoco_actuator_configuration",
    "mujoco_model_configuration",
    "validate_semantic_requirements",
    # Resolved from ``inventory`` on first access; see ``__getattr__``.
    "FEATURES",
    "SOURCE_REVISION",
    "TensorPlatformProfile",
    "get_adapter_capabilities",
    "get_tensor_platform_profiles",
]

# The inventory reads the tensor-lifecycle enums of ``unisim.backend.base``,
# and that module imports this package. Resolving the inventory on first access
# keeps the two modules from importing each other at import time.
_INVENTORY_NAMES = frozenset(
    {
        "FEATURES",
        "SOURCE_REVISION",
        "TensorPlatformProfile",
        "get_adapter_capabilities",
        "get_tensor_platform_profiles",
    }
)


def __getattr__(name: str):
    if name in _INVENTORY_NAMES:
        from . import inventory

        return getattr(inventory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
