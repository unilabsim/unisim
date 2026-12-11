"""Lazy plugin dispatch shared by UniSim plugin contracts.

Every plugin contract declares its plugin identities in a manifest, fixes the
output shape before anything is imported, resolves an available identity to a
separately distributed package, and fails closed when that package or its
entry point is missing. The ray-caster and batch-renderer manifests and
factories both run on the declarations and the dispatch defined here.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from .errors import BackendError
from .optional import OptionalDependencyError

#: Identity of the in-package NumPy reference implementation of every family.
REFERENCE_PLUGIN = "fake"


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


T = TypeVar("T")


@dataclass(frozen=True)
class PluginFamily(Generic[T]):
    """What one plugin contract needs from the shared dispatch.

    ``kind`` is the noun used in diagnostics, such as ``"ray caster"``.
    ``lookup`` resolves a declared identity and raises ``KeyError`` for an
    unknown one. ``base_type`` is the abstract contract every plugin of the
    family satisfies; it is only used for the type check and the diagnostics.
    ``fixed_shape`` names the keyword arguments that fix the output shape;
    each is validated before any plugin import and together they spell the
    plugin signature. ``echoed`` names the attributes a built plugin must
    report equal to its request.
    """

    kind: str
    lookup: Callable[[str], PluginSpec]
    base_type: type[Any]
    entry_point: str
    reference: Callable[..., T]
    fixed_shape: tuple[str, ...]
    echoed: tuple[str, ...] = ()


def plugin_signature(family: PluginFamily[Any]) -> str:
    """Spell the keyword signature every plugin of ``family`` has to expose."""
    return f"{', '.join(f'{name}=...' for name in family.fixed_shape)}, **kwargs"


def create_plugin(
    family: PluginFamily[T], plugin_type: str, shape: dict[str, Any], kwargs: dict[str, Any]
) -> T:
    """Construct one plugin of ``family`` without importing unrelated SDKs.

    ``"fake"`` selects the in-package NumPy reference implementation. Every
    other declared identity is a separately distributed plugin package that is
    imported lazily.
    """
    for name in family.fixed_shape:
        value = shape[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if plugin_type == REFERENCE_PLUGIN:
        return family.reference(**shape, **kwargs)
    try:
        spec = family.lookup(plugin_type)
    except KeyError:
        raise ValueError(f"unknown UniSim {family.kind}: {plugin_type!r}") from None
    if spec.status != "available":
        raise BackendError(
            f"{family.kind} '{plugin_type}' is declared with status {spec.status!r}; "
            "its plugin package is not released and it cannot be created"
        )
    try:
        module = importlib.import_module(spec.package)
    except ImportError as error:
        raise OptionalDependencyError(
            f"{family.kind} '{plugin_type}' requires the optional package "
            f"'{spec.package}', which is not installed; install it to use this {family.kind}"
        ) from error
    plugin_factory: Callable[..., T] | None = getattr(module, family.entry_point, None)
    if not callable(plugin_factory):
        raise OptionalDependencyError(
            f"{family.kind} package '{spec.package}' does not expose a callable "
            f"{family.entry_point} entry point; the plugin contract requires "
            f"{family.entry_point}({plugin_signature(family)}) -> {family.base_type.__name__}"
        )
    plugin = plugin_factory(**shape, **kwargs)
    if not isinstance(plugin, family.base_type):
        raise BackendError(
            f"{family.kind} '{plugin_type}' factory returned {type(plugin).__name__}, "
            f"which is not a unisim.{family.base_type.__name__}"
        )
    requested = {name: shape[name] for name in family.echoed}
    actual = {name: getattr(plugin, name) for name in family.echoed}
    if actual != requested:
        raise BackendError(
            f"{family.kind} '{plugin_type}' factory returned a plugin with "
            f"{actual}, which does not match the requested {requested}"
        )
    return plugin


__all__ = [
    "REFERENCE_PLUGIN",
    "PluginFamily",
    "PluginSpec",
    "create_plugin",
    "find_plugin_spec",
    "plugin_signature",
]
