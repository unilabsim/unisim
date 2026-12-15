"""The minimal body-pose plane behind the perception contracts.

A ray caster and a batch renderer consume the same public pose view, so a
backend publishes that view once per physics boundary and both plugins read
it. This module holds what every backend shares: the resolution of a
requested body axis into rows physics poses at runtime and rows that never
move, and the device-resident source that publishes the tracked-body state of
a ``DEVICE_RESIDENT`` backend as stable pose tensors. Host-bridge adapters
publish the same plane through one packed packet in
:mod:`unisim.backend.body_pose_packet`.

Torch is a lazy runtime dependency: nothing here imports it at module import.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from unisim.perception.descriptors import PoseTensorView, unique_names
from unisim.perception.providers import BodyPoseSource, PoseTransfer

if TYPE_CHECKING:
    from unisim.backend.base import SimBackend

_POSE_WIDTHS = {"pos": 3, "quat": 4}
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class StaticBodyPose:
    """Environment-frame pose of one body that physics cannot move."""

    body_name: str
    pos: np.ndarray
    quat: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.body_name, str) or not self.body_name:
            raise TypeError("StaticBodyPose body_name must be a non-empty string")
        pos = np.array(self.pos, dtype=np.float64, copy=True)
        quat = np.array(self.quat, dtype=np.float64, copy=True)
        if pos.shape != (3,) or quat.shape != (4,):
            raise ValueError("StaticBodyPose pos/quat must have shape (3,) and (4,)")
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError("StaticBodyPose pos/quat must be finite")
        if not np.allclose(np.linalg.norm(quat), 1.0, rtol=1e-5, atol=1e-6):
            raise ValueError("StaticBodyPose quat must be a unit wxyz quaternion")
        pos.setflags(write=False)
        quat.setflags(write=False)
        object.__setattr__(self, "pos", pos)
        object.__setattr__(self, "quat", quat)


@dataclass(frozen=True)
class BodyPoseRows:
    """One requested body axis split into runtime rows and constant rows.

    ``body_names`` is the bound order. Every body named by ``static_poses``
    is a constant row written into its slot once at bind; ``runtime_names``
    holds the rest in bound order, and a backend publishes those rows from
    authoritative physics state.
    """

    body_names: tuple[str, ...]
    static_poses: tuple[StaticBodyPose, ...] = ()
    _static: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        names = unique_names(self.body_names, "body pose rows", "body_names")
        poses = tuple(self.static_poses)
        if any(not isinstance(pose, StaticBodyPose) for pose in poses):
            raise TypeError("BodyPoseRows static_poses must contain StaticBodyPose values")
        static_names = tuple(pose.body_name for pose in poses)
        if len(set(static_names)) != len(static_names):
            raise ValueError(f"BodyPoseRows static bodies must be unique: {static_names}")
        unknown = [name for name in static_names if name not in set(names)]
        if unknown:
            raise KeyError(f"BodyPoseRows static bodies are outside the body axis: {unknown}")
        object.__setattr__(self, "body_names", names)
        object.__setattr__(self, "static_poses", poses)
        object.__setattr__(self, "_static", frozenset(static_names))

    @property
    def static_names(self) -> tuple[str, ...]:
        """Return the bodies served by constant rows, in bound order."""
        return tuple(name for name in self.body_names if name in self._static)

    @property
    def runtime_names(self) -> tuple[str, ...]:
        """Return the bodies a backend publishes at runtime, in bound order."""
        return tuple(name for name in self.body_names if name not in self._static)

    @property
    def runtime_slots(self) -> np.ndarray:
        """Return the body-axis slots of the runtime rows, in runtime order."""
        static = self._static
        return np.asarray(
            [slot for slot, name in enumerate(self.body_names) if name not in static],
            dtype=np.intp,
        )

    @property
    def static_slots(self) -> np.ndarray:
        """Return the body-axis slots of the constant rows, in bound order."""
        static = self._static
        return np.asarray(
            [slot for slot, name in enumerate(self.body_names) if name in static],
            dtype=np.intp,
        )

    def static_rows(self, field: str, num_envs: int) -> np.ndarray:
        """Return the constant rows of ``field`` as a ``(num_envs, S, w)`` float32 table.

        ``field`` is ``pos`` or ``quat``. The table holds one row per
        environment because a packet block stores one row per environment.
        """
        poses = {pose.body_name: pose for pose in self.static_poses}
        values = np.empty((num_envs, len(self.static_slots), _POSE_WIDTHS[field]), np.float32)
        for index, name in enumerate(self.static_names):
            values[:, index] = np.asarray(getattr(poses[name], field), dtype=np.float32)
        return values


def identity_pose(body_name: str) -> StaticBodyPose:
    """Return the constant identity pose of one body, such as a world body."""
    return StaticBodyPose(body_name=body_name, pos=np.zeros(3), quat=_IDENTITY_QUAT)


class TrackedBodyPoseSource(BodyPoseSource):
    """Device-resident pose source published from a backend's tracked-body views.

    The source reads the backend's complete tracked namespace, which its
    tracked-body views serve as stable storage, and gathers the requested
    bodies once per read into tensors it owns. A read therefore allocates
    nothing and crosses no host boundary; a request that equals the tracked
    namespace is aliased without even the gather. Bodies physics cannot move
    are written once at bind.
    """

    def __init__(
        self,
        backend: SimBackend,
        rows: BodyPoseRows,
        *,
        device: Any | None = None,
    ) -> None:
        import torch

        super().__init__(rows.body_names, num_envs=backend.num_envs)
        tracked = backend.get_tracked_body_views(None, device)
        tracked_names = tuple(tracked.body_names)
        positions = {name: index for index, name in enumerate(tracked_names)}
        missing = [name for name in rows.runtime_names if name not in positions]
        if missing:
            raise KeyError(
                f"body pose axis requests bodies outside the tracked namespace: {missing}; "
                f"tracked={list(tracked_names)}"
            )
        reference = tracked.pos_w
        if reference.dtype != torch.float32 or tracked.quat_w.dtype != torch.float32:
            raise NotImplementedError(
                f"{backend.backend_type} tracked-body views must be float32 to feed the "
                "body-pose plane"
            )
        self._backend: Any = backend
        self._rows = rows
        self._tracked_names = tracked_names
        self._device_request = device
        self._device = reference.device
        self._reads = 0
        self._closed = False

        columns = [positions[name] for name in rows.runtime_names]
        count = len(self.body_names)
        runtime_count = len(columns)
        self._runtime_count = runtime_count
        self._static_count = len(rows.static_poses)
        # A request that is the whole tracked namespace, with no constant
        # row, is the backend's own view; anything else is gathered into
        # source-owned storage.
        self._alias = not rows.static_poses and columns == list(range(len(tracked_names)))
        self._index: Any = torch.tensor(columns, dtype=torch.int64, device=self._device)
        self._pos: Any = torch.zeros(
            (self.num_envs, count, 3), dtype=torch.float32, device=self._device
        )
        self._quat: Any = torch.zeros(
            (self.num_envs, count, 4), dtype=torch.float32, device=self._device
        )
        self._quat[..., 0] = 1.0
        for slot, name in zip(rows.static_slots.tolist(), rows.static_names, strict=True):
            pose = next(item for item in rows.static_poses if item.body_name == name)
            self._pos[:, slot] = torch.tensor(pose.pos, dtype=torch.float32, device=self._device)
            self._quat[:, slot] = torch.tensor(pose.quat, dtype=torch.float32, device=self._device)
        self._runtime_pos: Any = None
        self._runtime_quat: Any = None
        self._runtime_slots: Any = None
        if self._static_count and runtime_count:
            self._runtime_pos = torch.empty(
                (self.num_envs, runtime_count, 3), dtype=torch.float32, device=self._device
            )
            self._runtime_quat = torch.empty(
                (self.num_envs, runtime_count, 4), dtype=torch.float32, device=self._device
            )
            self._runtime_slots = torch.tensor(
                rows.runtime_slots.tolist(), dtype=torch.int64, device=self._device
            )

    @property
    def device(self) -> Any:
        """Return the Torch device of every published view."""
        return self._device

    @property
    def transfer(self) -> PoseTransfer:
        """Return how this source publishes its view."""
        return PoseTransfer.ALIASED

    @property
    def transfer_stats(self) -> Mapping[str, int]:
        """Return the cumulative read counter; this source transfers nothing."""
        return {
            "publication_count": self._reads,
            "h2d_count": 0,
            "h2d_bytes": 0,
            "d2h_count": 0,
            "d2h_bytes": 0,
            "synchronization_count": 0,
        }

    def pose_view(self) -> PoseTensorView:
        """Publish and return the pose view of the latest completed physics boundary."""
        self._require_open()
        import torch

        tracked = self._backend.get_tracked_body_views(None, self._device_request)
        if tracked.body_names != self._tracked_names:
            raise RuntimeError("the tracked-body namespace changed after this source was bound")
        self._reads += 1
        if self._alias:
            return PoseTensorView(self.body_names, tracked.pos_w, tracked.quat_w)
        if self._runtime_count:
            if not self._static_count:
                torch.index_select(tracked.pos_w, 1, self._index, out=self._pos)
                torch.index_select(tracked.quat_w, 1, self._index, out=self._quat)
            else:
                assert self._runtime_pos is not None and self._runtime_quat is not None
                assert self._runtime_slots is not None
                torch.index_select(tracked.pos_w, 1, self._index, out=self._runtime_pos)
                torch.index_select(tracked.quat_w, 1, self._index, out=self._runtime_quat)
                self._pos.index_copy_(1, self._runtime_slots, self._runtime_pos)
                self._quat.index_copy_(1, self._runtime_slots, self._runtime_quat)
        return PoseTensorView(self.body_names, self._pos, self._quat)

    def close(self) -> None:
        """Release the source; idempotent, and later reads fail."""
        if self._closed:
            return
        self._closed = True
        self._backend = None
        self._pos = None
        self._quat = None
        self._index = None
        self._runtime_pos = None
        self._runtime_quat = None
        self._runtime_slots = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("body pose source is closed")


PoseReader: TypeAlias = Callable[[tuple[str, ...]], tuple[np.ndarray, np.ndarray]]


class ArrayBodyPoseSource(BodyPoseSource):
    """CPU pose source whose runtime rows are refreshed from NumPy arrays.

    ``read`` receives the runtime body names of ``rows`` and returns the
    ``(num_envs, R, 3)`` positions and ``(num_envs, R, 4)`` unit ``wxyz``
    quaternions of those bodies; constant rows are written once at bind. A
    read copies the arrays into tensors the source owns, so the view storage
    is stable and nothing crosses a host-device boundary. The source is how a
    backend without a tensor lifecycle, such as the contract fake backend,
    publishes the pose plane.
    """

    def __init__(self, rows: BodyPoseRows, *, num_envs: int, read: PoseReader) -> None:
        import torch

        super().__init__(rows.body_names, num_envs=num_envs)
        if not callable(read):
            raise TypeError("an array body pose source needs a pose reader")
        self._rows = rows
        self._read: Any = read
        self._closed = False
        self._reads = 0
        self._pos: Any = torch.zeros((num_envs, len(rows.body_names), 3), dtype=torch.float32)
        self._quat: Any = torch.zeros((num_envs, len(rows.body_names), 4), dtype=torch.float32)
        self._quat[..., 0] = 1.0
        for pose in rows.static_poses:
            slot = rows.body_names.index(pose.body_name)
            self._pos[:, slot] = torch.tensor(pose.pos, dtype=torch.float32)
            self._quat[:, slot] = torch.tensor(pose.quat, dtype=torch.float32)

    @property
    def device(self) -> Any:
        """Return ``cpu``: this source never leaves the host."""
        import torch

        return torch.device("cpu")

    @property
    def transfer(self) -> PoseTransfer:
        """Return how this source publishes its view."""
        return PoseTransfer.ALIASED

    @property
    def transfer_stats(self) -> Mapping[str, int]:
        """Return the cumulative read counter; this source transfers nothing."""
        return {
            "publication_count": self._reads,
            "h2d_count": 0,
            "h2d_bytes": 0,
            "d2h_count": 0,
            "d2h_bytes": 0,
            "synchronization_count": 0,
        }

    def pose_view(self) -> PoseTensorView:
        """Refresh and return the pose view of the latest completed physics boundary."""
        self._require_open()
        import torch

        runtime = self._rows.runtime_names
        if runtime:
            positions, quaternions = self._read(runtime)
            positions = np.asarray(positions, dtype=np.float32)
            quaternions = np.asarray(quaternions, dtype=np.float32)
            expected = (self.num_envs, len(runtime))
            if positions.shape != (*expected, 3) or quaternions.shape != (*expected, 4):
                raise RuntimeError(
                    f"the pose reader returned shapes {positions.shape} and "
                    f"{quaternions.shape}; the runtime rows of {runtime} need "
                    f"{(*expected, 3)} and {(*expected, 4)}"
                )
            slots = torch.tensor(self._rows.runtime_slots, dtype=torch.int64)
            self._pos[:, slots] = torch.from_numpy(positions)
            self._quat[:, slots] = torch.from_numpy(quaternions)
        self._reads += 1
        return PoseTensorView(self.body_names, self._pos, self._quat)

    def close(self) -> None:
        """Release the source; idempotent, and later reads fail."""
        if self._closed:
            return
        self._closed = True
        self._read = None
        self._pos = None
        self._quat = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("body pose source is closed")


__all__ = [
    "ArrayBodyPoseSource",
    "BodyPoseRows",
    "PoseReader",
    "StaticBodyPose",
    "TrackedBodyPoseSource",
    "identity_pose",
]
