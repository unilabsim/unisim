"""Tensor inputs and the pose source of the fake reference implementations.

The fake ray caster and the fake batch renderer accept the same Torch
profile: CPU ``float32`` tensors whose type, device, dtype, shape, and
storage are validated before use. A pose view is validated without ever
calling ``contiguous()`` and is then aliased, never copied, so the caller
keeps ownership of its storage. Torch is a lazy runtime dependency of the
tensor path: callers import it and pass it in, and nothing here imports it.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from typing import Any

import numpy as np

from unisim.errors import BackendError
from unisim.scene.entity_state import selected_state_rows

from .descriptors import PoseTensorView

_POSE_RTOL = 1e-5
_POSE_ATOL = 1e-6


def validated_cpu_tensor(
    value: Any, name: str, torch: Any, *, allow_packed_strides: bool = False
) -> Any:
    """Validate the type, device, dtype, and storage of one CPU ``float32`` input tensor."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"tensor {name} must be a torch.Tensor")
    if value.device.type != "cpu":
        raise ValueError(f"tensor {name} must live on cpu, got {value.device}")
    if value.dtype != torch.float32:
        raise TypeError(f"tensor {name} must have dtype float32")
    if not allow_packed_strides and not bool(value.is_contiguous()):
        raise ValueError(f"tensor {name} must be contiguous; caller materialization required")
    return value


def require_tensor_shape(value: Any, name: str, expected_shape: tuple[int, ...]) -> None:
    """Fail closed on a tensor shape other than ``expected_shape``."""
    if tuple(value.shape) != expected_shape:
        raise ValueError(
            f"tensor {name} must have shape {expected_shape}, got {tuple(value.shape)}"
        )


def _require_disjoint_strides(value: Any, name: str) -> None:
    """Accept packed-strided columns while rejecting unsafe or unsupported storage."""

    strides = tuple(int(stride) for stride in value.stride())
    shape = tuple(int(size) for size in value.shape)
    if (
        not strides
        or min(strides) != 1
        or strides[-1] != 1
        or any(stride < 0 for stride in strides)
    ):
        raise ValueError(
            f"tensor {name} must have positive strides with innermost stride 1; "
            f"got {strides}"
        )

    # Positive strides do not imply non-overlap. A strided view is safe when
    # each axis owns a disjoint interval; sorted strides give a simple,
    # conservative test that accepts packet-column reshapes and rejects
    # transposes/expansions without materializing a copy.
    intervals = sorted(
        (stride, stride * extent)
        for extent, stride in zip(shape, strides)
        if extent > 1 and stride > 0
    )
    previous_start = -1
    previous_stop = 1
    for start, stop in intervals:
        if start == previous_start or start < previous_stop:
            raise ValueError(
                f"tensor {name} has unsupported overlapping strides "
                f"{strides} for shape {shape}"
            )
        previous_start = start
        previous_stop = stop


def validated_pose_tensor(
    value: Any, name: str, torch: Any, *, expected_shape: tuple[int, ...]
) -> Any:
    """Validate one caller-owned pose tensor, allowing packed-strided packet views."""
    value = validated_cpu_tensor(value, name, torch, allow_packed_strides=True)
    require_tensor_shape(value, name, expected_shape)
    _require_disjoint_strides(value, name)
    return value


def tensor_rows(env_ids: Any, num_envs: int, torch: Any) -> np.ndarray:
    """Return the rows a tensor ``env_ids`` selects, or every row when it is ``None``."""
    if env_ids is None:
        return np.arange(num_envs, dtype=np.intp)
    if not isinstance(env_ids, torch.Tensor):
        raise TypeError("tensor env_ids must be a torch.Tensor")
    if env_ids.dtype != torch.int64 or env_ids.ndim != 1 or not bool(env_ids.is_contiguous()):
        raise TypeError("tensor env_ids must be a contiguous 1-D int64 tensor")
    return selected_state_rows(env_ids.detach().cpu().numpy(), num_envs)


class FakePoseSource(abc.ABC):
    """The dynamic-body pose source shared by the fake reference implementations.

    Poses live in NumPy, one row per environment and one slot per dynamic body
    in the materialized scene's body order. ``update_pose`` writes selected
    rows. ``update_pose_tensor`` validates a caller-owned CPU view and aliases
    it without copying; the view then stays the pose source until the next
    tensor pose update or ``close``, as the contract states, and every query
    refreshes the NumPy arrays from it. An in-place write into the caller's
    storage is therefore observed by the next query, the host and tensor read
    paths always agree, and a host write in that window is shadowed.

    List the mixin before the contract base class, whose defaults fail closed,
    so these methods take their place.
    """

    _num_envs: int
    _pose_body_names: tuple[str, ...]
    _body_pos: np.ndarray
    _body_quat: np.ndarray
    _tensor_layout: tuple[str, ...] | None
    _tensor_pos: Any
    _tensor_quat: Any

    @abc.abstractmethod
    def _require_pose_source(self) -> None:
        """Fail closed unless the owner is open and carries a materialized scene."""

    def _bind_pose_source(self, body_names: Sequence[str]) -> None:
        """Adopt a scene's body order and reset every pose to the identity."""
        self._pose_body_names = tuple(body_names)
        count = len(self._pose_body_names)
        self._body_pos = np.zeros((self._num_envs, count, 3), dtype=np.float64)
        self._body_quat = np.zeros((self._num_envs, count, 4), dtype=np.float64)
        self._body_quat[..., 0] = 1.0
        self._release_pose_source()

    def _release_pose_source(self) -> None:
        """Drop the bound tensor layout and the aliased pose views."""
        self._tensor_layout = None
        self._tensor_pos = None
        self._tensor_quat = None

    def _adopt_pose_views(self) -> None:
        """Refresh the NumPy poses from the aliased caller-owned views."""
        if self._tensor_pos is not None:
            self._body_pos[...] = self._tensor_pos.detach().cpu().numpy()
            self._body_quat[...] = self._tensor_quat.detach().cpu().numpy()

    def update_pose(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self._require_pose_source()
        rows = selected_state_rows(env_ids, self._num_envs)
        pos = np.asarray(body_pos, dtype=np.float64)
        quat = np.asarray(body_quat, dtype=np.float64)
        for name, value in (("body_pos", pos), ("body_quat", quat)):
            expected = (rows.size, len(self._pose_body_names), 3 if name == "body_pos" else 4)
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {value.shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, rtol=_POSE_RTOL, atol=_POSE_ATOL):
            raise ValueError("body_quat requires unit wxyz quaternions")
        self._body_pos[rows] = pos
        self._body_quat[rows] = quat

    def bind_pose_layout(self, body_names: Sequence[str]) -> None:
        self._require_pose_source()
        if self._tensor_layout is not None:
            raise BackendError(f"{type(self).__name__} tensor pose layout is already bound")
        if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
            raise TypeError("tensor body_names must be a sequence of strings")
        names = tuple(body_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise TypeError("tensor body names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"tensor body_names must be unique: {names}")
        if names != self._pose_body_names:
            raise ValueError(
                f"tensor body_names must equal the scene body layout "
                f"{self._pose_body_names}, got {names}"
            )
        self._tensor_layout = names

    def update_pose_tensor(self, pose: PoseTensorView) -> None:
        import torch

        self._require_pose_source()
        layout = self._require_tensor_layout()
        if not isinstance(pose, PoseTensorView):
            raise TypeError("pose must be a PoseTensorView")
        if pose.body_names != layout:
            raise ValueError(
                f"tensor pose body order {pose.body_names} does not match bound layout {layout}"
            )
        pos_w = validated_pose_tensor(
            pose.pos_w, "pos_w", torch, expected_shape=(self._num_envs, len(layout), 3)
        )
        quat_w = validated_pose_tensor(
            pose.quat_w, "quat_w", torch, expected_shape=(self._num_envs, len(layout), 4)
        )
        self._tensor_pos = pos_w
        self._tensor_quat = quat_w

    def _require_tensor_layout(self) -> tuple[str, ...]:
        if self._tensor_layout is None:
            raise BackendError(
                f"{type(self).__name__} requires bind_pose_layout before tensor queries"
            )
        return self._tensor_layout


__all__ = [
    "FakePoseSource",
    "require_tensor_shape",
    "tensor_rows",
    "validated_cpu_tensor",
    "validated_pose_tensor",
]
