"""Declared identities of the engine adapters and the separately distributed plugins.

The manifest is intentionally descriptive. It does not claim runtime support;
an adapter is promoted only when its implementation and conformance child are
merged. Keeping identities here prevents benchmark and UniLab registries from
inventing divergent names during the staged migration. Every plugin contract
declares its own identities as :class:`PluginSpec` records; the factories in
:mod:`unisim.factory` resolve a declared identity to its adapter or package.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AdapterSpec:
    """Declared package identity and optional dependency for one engine."""

    name: str
    extra: str
    status: str


ADAPTER_SPECS: tuple[AdapterSpec, ...] = (
    AdapterSpec("mujoco", "mujoco", "available"),
    AdapterSpec("motrix", "motrix", "available"),
    AdapterSpec("motrix_gpu", "motrix-gpu", "available"),
    # All current UniLab identities have a public UniSim adapter boundary.
    # Runtime support is resolved lazily and fails closed with an actionable
    # dependency/worker diagnostic when the optional SDK is not installed.
    AdapterSpec("drake", "drake", "available"),
    AdapterSpec("mjwarp", "mjwarp", "available"),
    AdapterSpec("newton", "newton", "available"),
    AdapterSpec("superdex", "superdex", "available"),
    AdapterSpec("genesis", "genesis", "available"),
    AdapterSpec("isaacgym", "isaacgym", "available"),
    AdapterSpec("isaacsim", "isaacsim", "available"),
)


def adapter_spec(name: str) -> AdapterSpec:
    """Return one declared adapter identity or raise a stable ``KeyError``."""
    for spec in ADAPTER_SPECS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown UniSim adapter: {name!r}")


@dataclass(frozen=True, slots=True)
class PluginSpec:
    """Declared package identity of one plugin.

    ``status`` is ``available`` or ``planned``: a planned plugin's package is
    not released yet and the dispatch refuses to create it.
    """

    name: str
    package: str
    status: str


def find_plugin_spec(specs: Sequence[PluginSpec], kind: str, name: str) -> PluginSpec:
    """Return the declared plugin ``name`` of ``kind`` or raise a stable ``KeyError``."""
    for spec in specs:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown UniSim {kind}: {name!r}")


#: Identity of the in-package NumPy reference implementation of every family.
REFERENCE_PLUGIN = "fake"


__all__ = [
    "ADAPTER_SPECS",
    "REFERENCE_PLUGIN",
    "AdapterSpec",
    "PluginSpec",
    "adapter_spec",
    "find_plugin_spec",
]
