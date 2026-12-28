"""Nodal selectors and derived sensors shared by SimBackend adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unisim.scene.deformables import DeformableMesh

DEFORMABLE_SENSOR_PREFIX = "deformable:"
VERTEX_SENSOR_PREFIX = "vertex:"
DEFORMABLE_SENSOR_WIDTH = 12
"""Width of the ``deformable:<mesh>`` sensor: centroid, mean velocity, min, max."""


def validate_deformable_selector(selector: Any, num_envs: int, device: Any) -> None:
    """Validate a non-null selector without copying it or reading device values."""
    import torch

    if not isinstance(selector, torch.Tensor) or selector.device != device:
        raise TypeError(f"Expected deformable selection on {device}")
    if selector.ndim != 1 or not selector.is_contiguous():
        raise ValueError("Deformable selection must be contiguous and one-dimensional")
    if selector.dtype == torch.bool:
        if selector.numel() != num_envs:
            raise ValueError("Deformable mask must have one entry per environment")
        return
    if selector.dtype != torch.int64:
        raise TypeError("Deformable selection must contain int64 indices or a bool mask")
    if selector.numel() > num_envs:
        raise ValueError("Deformable rows exceed environment count")


def deformable_tensor_rows(
    selector: Any,
    num_envs: int,
    device: Any,
    *,
    validate_indices: Callable[[Any], None] | None = None,
) -> Any:
    """Normalize a packed selection without transferring row IDs between devices.

    Only explicit indices need bounds and uniqueness checks. Adapters that
    validate values as part of their native commit can omit the callback.
    """
    import torch

    if selector is None:
        return torch.arange(num_envs, device=device)
    validate_deformable_selector(selector, num_envs, device)
    if selector.dtype == torch.bool:
        return selector.nonzero().flatten()
    if selector.numel() and validate_indices is not None:
        validate_indices(selector)
    return selector


def derived_deformable_sensor_names(
    mesh_names: Sequence[str], num_vertices: Mapping[str, int]
) -> tuple[str, ...]:
    """Return every derived deformable sensor name a backend with these meshes exposes.

    ``deformable:<mesh>`` publishes the 12-value summary and ``vertex:<mesh>:<i>``
    publishes one node position. The order is meshes in declaration order, each
    followed by its vertices, so inventories are deterministic.
    """
    names: list[str] = []
    for mesh in mesh_names:
        names.append(f"{DEFORMABLE_SENSOR_PREFIX}{mesh}")
        count = num_vertices[mesh]
        names.extend(f"{VERTEX_SENSOR_PREFIX}{mesh}:{index}" for index in range(count))
    return tuple(names)


def parse_derived_deformable_sensor(name: str) -> tuple[str, str, int | None] | None:
    """Split a derived sensor name into ``(kind, mesh, vertex)`` or ``None``.

    ``kind`` is ``"deformable"`` or ``"vertex"``. A malformed name returns ``None``
    so the caller falls through to its own sensor namespace instead of raising.
    """
    if name.startswith(DEFORMABLE_SENSOR_PREFIX):
        mesh = name[len(DEFORMABLE_SENSOR_PREFIX) :]
        return ("deformable", mesh, None) if mesh and ":" not in mesh else None
    if name.startswith(VERTEX_SENSOR_PREFIX):
        remainder = name[len(VERTEX_SENSOR_PREFIX) :]
        mesh, separator, index = remainder.rpartition(":")
        if (
            not separator
            or not mesh
            or ":" in mesh
            or not index.isascii()
            or not index.isdecimal()
            or len(index) > 19
            or (len(index) > 1 and index.startswith("0"))
        ):
            return None
        return ("vertex", mesh, int(index))
    return None


def summarize_deformable_views(views: Mapping[str, Any]) -> Any:
    """Stack the 12-value summary of one nodal view in EnJade ``deformable`` order.

    ``positions`` and ``velocities`` are ``(N, V, 3)`` tensors on the backend
    device. The result is a fresh ``(N, 12)`` tensor; callers that publish it on a
    hot path own the persistence.
    """
    import torch

    positions, velocities = views["positions"], views["velocities"]
    return torch.cat(
        (
            positions.mean(dim=1),
            velocities.mean(dim=1),
            positions.amin(dim=1),
            positions.amax(dim=1),
        ),
        dim=1,
    )


class DerivedDeformableSensors:
    """Persistent ``deformable:<mesh>`` / ``vertex:<mesh>:<i>`` sensor outputs.

    Adapters that expose ``get_deformable_views`` adopt one of these to serve the
    derived sensor namespace from the unified contract instead of a private one.
    Outputs are fixed-address device tensors because downstream read plans cache
    their ``data_ptr()``; ``refresh`` republishes in place and the ``vertex`` views
    alias the nodal buffer directly, so they need no copy.
    """

    def __init__(self, views: Mapping[str, Mapping[str, Any]], device: Any) -> None:
        import torch

        self._summaries: dict[str, Any] = {}
        self._pending: list[tuple[Mapping[str, Any], Any]] = []
        self._vertices: dict[str, Any] = {}
        self._sources: dict[str, Mapping[str, Any]] = {}
        for mesh, fields in views.items():
            positions = fields["positions"]
            if not isinstance(positions, torch.Tensor):
                raise TypeError(
                    f"deformable {mesh!r} positions must be a Torch tensor, "
                    f"not {type(positions).__name__}; the derived sensor namespace "
                    "requires device-resident nodal views"
                )
            if positions.device != device:
                raise ValueError(
                    f"deformable {mesh!r} views live on {positions.device}, not {device}"
                )
            self._sources[mesh] = fields

    @property
    def names(self) -> tuple[str, ...]:
        counts = {name: fields["positions"].shape[1] for name, fields in self._sources.items()}
        return derived_deformable_sensor_names(tuple(counts), counts)

    def resolve(self, name: str) -> Any | None:
        """Return the persistent output for a derived name, or ``None``.

        ``None`` means the name is not a derived deformable sensor or does not
        belong to this backend; the caller then resolves its own namespace. A
        summary is allocated only on first use. Subsequent publications update
        its storage even if compiled consumers never call resolve again.
        """
        parsed = parse_derived_deformable_sensor(name)
        if parsed is None:
            return None
        kind, mesh, vertex = parsed
        if kind == "deformable":
            if mesh in self._sources and mesh not in self._summaries:
                import torch

                with torch.inference_mode(False):
                    self._summaries[mesh] = summarize_deformable_views(self._sources[mesh])
                    self._pending.append((self._sources[mesh], self._summaries[mesh]))
            return self._summaries.get(mesh)
        assert vertex is not None
        if mesh not in self._sources:
            return None
        positions = self._sources[mesh]["positions"]
        if vertex >= positions.shape[1]:
            return None
        if name not in self._vertices:
            self._vertices[name] = positions[:, vertex]
        return self._vertices[name]

    def refresh(self) -> None:
        """Republish just the bound summaries in place, including during capture."""
        for fields, output in self._pending:
            output.copy_(summarize_deformable_views(fields))

    def mark_captured(self) -> None:
        """Leave only future bindings for eager refresh after graph capture."""
        self._pending.clear()


def deformable_slices(meshes: tuple[DeformableMesh, ...]) -> tuple[dict[str, slice], int]:
    """Pack device views in declaration order."""
    slices = {}
    offset = 0
    for mesh in meshes:
        slices[mesh.name] = slice(offset, offset + len(mesh.vertices))
        offset += len(mesh.vertices)
    return slices, offset
