"""Declared identities of the engine adapters and the separately distributed plugins.

The manifest is intentionally descriptive. It does not claim runtime support;
an adapter is promoted only when its implementation and conformance child are
merged. Keeping identities here prevents benchmark and UniLab registries from
inventing divergent names during the staged migration. Every plugin contract
declares its own identities as :class:`PluginSpec` records; the factories in
:mod:`unisim.factory` resolve a declared identity to its adapter or package.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version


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
    AdapterSpec("enjade", "enjade", "available"),
    AdapterSpec("newton", "newton", "available"),
    AdapterSpec("libuipc", "libuipc", "available"),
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


# Deformable profiles share the same runtime identities as the rigid adapters.
DEFORMABLE_BACKEND_SPECS: tuple[AdapterSpec, ...] = (
    adapter_spec("newton"),
    adapter_spec("isaacsim"),
    adapter_spec("libuipc"),
    adapter_spec("superdex"),
)


@dataclass(frozen=True, slots=True)
class PluginSpec:
    """Declared package identity of one plugin.

    ``status`` is ``available`` or ``planned``: a planned plugin's package is
    not released yet and the dispatch refuses to create it.
    """

    name: str
    package: str
    status: str


#: Version of the perception plugin contract: the ``RayCaster`` and
#: ``BatchRenderer`` interfaces, the descriptors they consume, and the
#: body-pose plane both read. A plugin package declares the version it was
#: built against as its module attribute
#: :data:`PERCEPTION_CONTRACT_VERSION_ATTRIBUTE`, and the factory refuses a
#: plugin built against another version.
PERCEPTION_CONTRACT_VERSION = 1

#: Module attribute through which a plugin package declares its contract version.
PERCEPTION_CONTRACT_VERSION_ATTRIBUTE = "UNISIM_PERCEPTION_CONTRACT_VERSION"


@dataclass(frozen=True, slots=True)
class PluginDescription:
    """What a caller can learn about one plugin before constructing it.

    ``status`` is what this UniSim declares for the identity.
    ``installed_version`` is the version of the installed distribution and
    ``None`` when the package is not installed. ``contract_version`` is the
    perception contract version this UniSim serves. ``blocker`` is the error
    a creation would raise before any import, or ``None`` when nothing known
    blocks it; an installed plugin can still fail closed at creation on its
    entry point or its declared contract version.
    """

    name: str
    package: str
    status: str
    installed_version: str | None
    contract_version: int
    blocker: str | None

    @property
    def creatable(self) -> bool:
        """Return whether nothing known blocks a creation; not a runtime proof."""
        return self.blocker is None


def package_installed(package: str) -> bool:
    """Return whether ``package`` can be imported, without importing it.

    A module already in ``sys.modules`` counts, so a test can stand a package
    in or block it with ``None``.
    """
    if package in sys.modules:
        return sys.modules[package] is not None
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def plugin_blocker(spec: PluginSpec, *, kind: str) -> str | None:
    """Return why a factory would refuse ``spec`` before any import, or ``None``.

    ``kind`` is the noun used in the diagnostic, such as ``"ray caster"``.
    The factory raises this text as :class:`~unisim.errors.BackendError` for a
    plugin that is not released and as
    :class:`~unisim.errors.OptionalDependencyError` for a missing package.
    """
    if spec.status != "available":
        return (
            f"{kind} '{spec.name}' is declared with status {spec.status!r}; "
            "its plugin package is not released and it cannot be created"
        )
    if not package_installed(spec.package):
        return (
            f"{kind} '{spec.name}' requires the optional package '{spec.package}', which is "
            f"not installed; install it to use this {kind}"
        )
    return None


def describe_plugin(spec: PluginSpec, *, kind: str) -> PluginDescription:
    """Describe one declared plugin without importing it or constructing anything."""
    try:
        installed_version: str | None = version(spec.package)
    except PackageNotFoundError:
        installed_version = None
    return PluginDescription(
        name=spec.name,
        package=spec.package,
        status=spec.status,
        installed_version=installed_version,
        contract_version=PERCEPTION_CONTRACT_VERSION,
        blocker=plugin_blocker(spec, kind=kind),
    )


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
    "DEFORMABLE_BACKEND_SPECS",
    "PERCEPTION_CONTRACT_VERSION",
    "PERCEPTION_CONTRACT_VERSION_ATTRIBUTE",
    "REFERENCE_PLUGIN",
    "AdapterSpec",
    "PluginDescription",
    "PluginSpec",
    "adapter_spec",
    "describe_plugin",
    "find_plugin_spec",
    "package_installed",
    "plugin_blocker",
]
