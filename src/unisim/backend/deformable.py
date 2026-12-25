"""Shared lifecycle and host nodal state contract for deformable backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np

from unisim.capabilities.declarations import CapabilityReport
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.scene.deformables import DeformableSceneCfg, _positive

DEFORMABLE_SENSOR_PREFIX = "deformable:"
VERTEX_SENSOR_PREFIX = "vertex:"
DEFORMABLE_SENSOR_WIDTH = 12
"""Width of the ``deformable:<mesh>`` sensor: centroid, mean velocity, min, max."""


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
        if not separator or not mesh or not index.isdigit():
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
        self._vertices: dict[str, Any] = {}
        self._sources: dict[str, Mapping[str, Any]] = {}
        self._names: tuple[str, ...] = ()
        self._fresh = False
        names: list[str] = []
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
            self._summaries[mesh] = torch.empty(
                (positions.shape[0], DEFORMABLE_SENSOR_WIDTH),
                dtype=torch.float32,
                device=device,
            )
            names.append(f"{DEFORMABLE_SENSOR_PREFIX}{mesh}")
            for index in range(positions.shape[1]):
                self._vertices[f"{mesh}:{index}"] = positions[:, index]
                names.append(f"{VERTEX_SENSOR_PREFIX}{mesh}:{index}")
        self._names = tuple(names)

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def resolve(self, name: str) -> Any | None:
        """Return the persistent output for a derived name, or ``None``.

        ``None`` means the name is not a derived deformable sensor or does not
        belong to this backend; the caller then resolves its own namespace. A
        summary requested while stale is republished first, so a step boundary
        that only marks stale still serves current values; the refresh happens
        once per step, not once per reader.
        """
        parsed = parse_derived_deformable_sensor(name)
        if parsed is None:
            return None
        kind, mesh, vertex = parsed
        if kind == "deformable":
            if not self._fresh:
                self.refresh()
            return self._summaries.get(mesh)
        assert vertex is not None
        return self._vertices.get(f"{mesh}:{vertex}")

    def mark_stale(self) -> None:
        """Declare that the nodal views advanced; the next summary read republishes."""
        self._fresh = False

    def refresh(self) -> None:
        """Republish every summary from the current nodal views in place."""
        for mesh, fields in self._sources.items():
            self._summaries[mesh].copy_(summarize_deformable_views(fields))
        self._fresh = True


@dataclass(frozen=True)
class DeformableState:
    """Nodal positions and velocities, in metres and metres/second.

    Both arrays have shape (num_envs, num_vertices, 3) in environment world
    coordinates, using the vertex ordering of the declared mesh.
    """

    positions: np.ndarray
    velocities: np.ndarray


class DeformableBackend(ABC):
    """A replicated soft-body simulation with explicit host state boundaries."""

    backend_type: str

    def __init__(self, scene: DeformableSceneCfg, num_envs: int, sim_dt: float) -> None:
        if not isinstance(scene, DeformableSceneCfg):
            raise TypeError("scene must be DeformableSceneCfg")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self._scene = scene
        self._num_envs = num_envs
        self._sim_dt = _positive(sim_dt, "sim_dt")
        self._lock = RLock()
        self._meshes = {mesh.name: mesh for mesh in scene.meshes}
        self._closed = False
        self._faulted = False

    @property
    def scene(self) -> DeformableSceneCfg:
        return self._scene

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def sim_dt(self) -> float:
        return self._sim_dt

    def _require_open(self) -> None:
        if self._closed or self._faulted:
            raise RuntimeError("deformable backend is closed or faulted")

    def _rows(self, env_ids: Sequence[int] | np.ndarray | None) -> np.ndarray:
        if env_ids is None:
            return np.arange(self.num_envs, dtype=np.int64)
        if not isinstance(env_ids, np.ndarray) and any(
            isinstance(index, (bool, np.bool_)) for index in env_ids
        ):
            raise ValueError("env_ids must contain integer indices")
        rows = np.asarray(env_ids)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
            raise ValueError("env_ids must be a nonempty one-dimensional integer sequence")
        if rows.min() < 0 or rows.max() >= self.num_envs or len(np.unique(rows)) != len(rows):
            raise ValueError("env_ids must be unique valid environment indices")
        return rows.astype(np.int64)

    def get_capabilities(self) -> CapabilityReport:
        return get_deformable_capabilities(self.backend_type)

    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(self._meshes)

    def get_deformable_state_tensor(self, name: str) -> Mapping[str, Any]:
        """Return fresh device snapshots of the named nodal positions and velocities."""
        raise NotImplementedError(f"{self.backend_type} does not support tensor nodal snapshots")

    def set_deformable_nodal_force(
        self, name: str, forces: np.ndarray, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> None:
        """Set persistent host nodal forces for selected environments in newtons."""
        raise NotImplementedError(f"{self.backend_type} does not support host nodal forces")

    def get_deformable_state(self, name: str) -> DeformableState:
        """Return an independent host snapshot of authoritative nodal state."""
        with self._lock:
            self._require_open()
            if name not in self._meshes:
                raise KeyError(name)
            try:
                state = self._validated_state(name, self._read_state(name), self.num_envs)
            except BaseException:
                self._faulted = True
                raise
            return DeformableState(state.positions.copy(), state.velocities.copy())

    def _validated_state(self, name: str, state: DeformableState, count: int) -> DeformableState:
        mesh = self._meshes[name]
        if not isinstance(state, DeformableState):
            raise TypeError("state must be DeformableState")
        shape = (count, len(mesh.vertices), 3)
        arrays = []
        for values in (state.positions, state.velocities):
            values = np.asarray(values)
            if values.shape != shape or values.dtype.kind not in "fi":
                raise ValueError(f"nodal arrays must contain real numbers with shape {shape}")
            values = np.ascontiguousarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("nodal arrays must be finite float32 values")
            arrays.append(values)
        return DeformableState(*arrays)

    def set_deformable_state(
        self,
        states: Mapping[str, DeformableState],
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Commit selected environments atomically or fault the native backend."""
        with self._lock:
            self._require_open()
            rows = self._rows(env_ids)
            if not states:
                raise ValueError("states must contain at least one named deformable")
            validated = {
                name: self._validated_state(name, state, len(rows))
                for name, state in states.items()
            }
            try:
                self._write_states(rows, validated)
            except BaseException:
                self._faulted = True
                raise

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        """Restore declared rest positions and zero nodal velocities."""
        with self._lock:
            self._require_open()
            rows = self._rows(env_ids)
            states = {}
            for mesh in self.scene.meshes:
                positions = np.broadcast_to(mesh.vertices, (len(rows), *mesh.vertices.shape))
                states[mesh.name] = DeformableState(positions, np.zeros_like(positions))
            self.set_deformable_state(states, rows)

    def step(self, nsteps: int = 1) -> None:
        """Advance a positive number of fixed-duration substeps."""
        with self._lock:
            self._require_open()
            if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
                raise ValueError("nsteps must be a positive integer")
            try:
                self._advance(nsteps)
            except BaseException:
                self._faulted = True
                raise

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._close_native()

    def __enter__(self) -> DeformableBackend:
        self._require_open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @abstractmethod
    def _read_state(self, name: str) -> DeformableState: ...

    @abstractmethod
    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None: ...

    @abstractmethod
    def _advance(self, nsteps: int) -> None: ...

    @abstractmethod
    def _close_native(self) -> None: ...
