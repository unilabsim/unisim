"""Declarative SE(3) spring-damper servos for floating root bodies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from unisim.utils.math import np_quat_apply, np_quat_conjugate, np_quat_mul, np_quat_to_axis_angle

FLOATING_ROOT_SERVO_GAINS = ("kp_t", "kd_t", "kp_r", "kd_r")


@dataclass(frozen=True)
class FloatingRootServoGainRandomization:
    """Independent uniform reset ranges for the four isotropic gains."""

    kp_t: tuple[float, float] | None = None
    kd_t: tuple[float, float] | None = None
    kp_r: tuple[float, float] | None = None
    kd_r: tuple[float, float] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("floating-root servo randomization seed must be an integer")
        if self.seed < 0:
            raise ValueError("floating-root servo randomization seed must be non-negative")
        object.__setattr__(self, "seed", int(self.seed))
        for name in FLOATING_ROOT_SERVO_GAINS:
            bounds = getattr(self, name)
            if bounds is None:
                continue
            if (
                isinstance(bounds, (str, bytes))
                or not isinstance(bounds, tuple)
                or len(bounds) != 2
            ):
                raise TypeError(f"floating-root servo {name} range must be a (low, high) tuple")
            low, high = float(bounds[0]), float(bounds[1])
            if not np.isfinite([low, high]).all() or low < 0.0 or high < low:
                raise ValueError(
                    f"floating-root servo {name} range must be finite and satisfy 0 <= low <= high"
                )
            object.__setattr__(self, name, (low, high))


@dataclass(frozen=True)
class FloatingRootServoConfig:
    """Cold-path declaration of one floating-root pose servo.

    Force and torque limits bound their Euclidean norms. Omitted limits are
    infinite. The target starts at each environment's current root pose and is
    replaced through ``set_floating_root_servo_target``.
    """

    body_name: str
    kp_t: float = 0.0
    kd_t: float = 0.0
    kp_r: float = 0.0
    kd_r: float = 0.0
    max_force: float | None = None
    max_torque: float | None = None
    reset_randomization: FloatingRootServoGainRandomization | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.body_name, str) or not self.body_name:
            raise ValueError("floating-root servo body_name must be a non-empty string")
        for name in FLOATING_ROOT_SERVO_GAINS:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"floating-root servo {name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        for name in ("max_force", "max_torque"):
            value = getattr(self, name)
            if value is None:
                continue
            limit = float(value)
            if not np.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"floating-root servo {name} must be positive and finite")
            object.__setattr__(self, name, limit)
        if self.reset_randomization is not None and not isinstance(
            self.reset_randomization, FloatingRootServoGainRandomization
        ):
            raise TypeError(
                "floating-root servo reset_randomization must be "
                "FloatingRootServoGainRandomization or None"
            )


@dataclass(frozen=True)
class FloatingRootServoGainBatch:
    """Detached per-environment gain values in declaration order."""

    kp_t: Any
    kd_t: Any
    kp_r: Any
    kd_r: Any


@dataclass(frozen=True)
class FloatingRootServoWrench:
    """Last-substep world force at the root origin and body-frame torque."""

    force: Any
    torque: Any


def selected_servo_rows(env_ids: Any, num_envs: int) -> np.ndarray:
    """Validate a host selected-row request without silently reordering it."""
    if env_ids is None:
        return np.arange(num_envs, dtype=np.intp)
    rows = np.asarray(env_ids)
    if rows.ndim != 1 or rows.dtype.kind not in "iu":
        raise ValueError("env_ids must be a one-dimensional integer array")
    if np.any(rows < 0) or np.any(rows >= num_envs) or np.unique(rows).size != rows.size:
        raise ValueError(f"env_ids must contain unique values in [0, {num_envs})")
    return rows.astype(np.intp, copy=True)


def _selected_values(values: Any, rows: np.ndarray, width: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if width == 1 and array.ndim == 0:
        array = array.reshape(1)
    if width == 1 and array.shape == (rows.size,):
        array = array[:, None]
    if array.shape == (width,):
        array = np.broadcast_to(array, (rows.size, width)).copy()
    if array.shape != (rows.size, width):
        raise ValueError(
            f"{name} must have shape ({width},) or ({rows.size}, {width}); got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def clip_vector_norm(values: np.ndarray, limit: float | None) -> np.ndarray:
    """Clip row vectors to one Euclidean-norm limit without changing direction."""
    if limit is None:
        return values
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    scale = np.minimum(1.0, limit / np.maximum(norms, np.finfo(values.dtype).tiny))
    return values * scale


class FloatingRootServo:
    """Adapter-owned NumPy state and normative control law for conformance."""

    def __init__(
        self,
        config: FloatingRootServoConfig,
        *,
        num_envs: int,
        body_id: int,
        qpos_indices: tuple[int, ...],
        qvel_indices: tuple[int, ...],
        initial_pose: np.ndarray,
        dtype: Any,
    ) -> None:
        self.config = config
        self.body_name = config.body_name
        self.body_id = int(body_id)
        self.qpos_indices = tuple(int(index) for index in qpos_indices)
        self.qvel_indices = tuple(int(index) for index in qvel_indices)
        self.num_envs = int(num_envs)
        self.dtype = np.dtype(dtype)
        self.target = np.asarray(initial_pose, dtype=self.dtype).copy()
        self.gains = np.tile(
            np.asarray([getattr(config, name) for name in FLOATING_ROOT_SERVO_GAINS]),
            (self.num_envs, 1),
        ).astype(self.dtype)
        self.applied_force = np.zeros((self.num_envs, 3), dtype=self.dtype)
        self.applied_torque = np.zeros((self.num_envs, 3), dtype=self.dtype)
        seed = 0 if config.reset_randomization is None else config.reset_randomization.seed
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def set_target(self, rows: np.ndarray, pose: Any) -> None:
        values = _selected_values(pose, rows, 7, "floating-root servo target")
        quaternion_norm = np.linalg.norm(values[:, 3:7], axis=-1, keepdims=True)
        if np.any(quaternion_norm <= np.finfo(np.float64).tiny):
            raise ValueError("floating-root servo target quaternion must be non-zero")
        values[:, 3:7] /= quaternion_norm
        self.target[rows] = values.astype(self.dtype)

    def set_gains(self, rows: np.ndarray, values: dict[str, Any]) -> None:
        staged: dict[str, np.ndarray] = {}
        for name, value in values.items():
            array = _selected_values(value, rows, 1, f"floating-root servo {name}")[:, 0]
            if np.any(array < 0.0):
                raise ValueError(f"floating-root servo {name} must be non-negative")
            staged[name] = array
        for index, name in enumerate(FLOATING_ROOT_SERVO_GAINS):
            if name in staged:
                self.gains[rows, index] = staged[name].astype(self.dtype)

    def gain_batch(self) -> FloatingRootServoGainBatch:
        return FloatingRootServoGainBatch(
            *(self.gains[:, index].copy() for index in range(len(FLOATING_ROOT_SERVO_GAINS)))
        )

    def wrench(self) -> FloatingRootServoWrench:
        return FloatingRootServoWrench(self.applied_force.copy(), self.applied_torque.copy())

    def randomize(self, rows: np.ndarray) -> None:
        randomization = self.config.reset_randomization
        if randomization is None or rows.size == 0:
            return
        for index, name in enumerate(FLOATING_ROOT_SERVO_GAINS):
            bounds = getattr(randomization, name)
            if bounds is None:
                continue
            low, high = bounds
            self.gains[rows, index] = self._rng.uniform(low, high, rows.size).astype(self.dtype)

    def evaluate(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        body_ipos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return origin/body wrench and its equivalent world COM wrench."""
        root_pose = qpos[:, self.qpos_indices]
        root_velocity = qvel[:, self.qvel_indices]
        position = root_pose[:, :3]
        quaternion = root_pose[:, 3:7]
        quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
        target_position = self.target[:, :3]
        target_quaternion = self.target[:, 3:7]
        force = self.gains[:, 0:1] * (target_position - position)
        force -= self.gains[:, 1:2] * root_velocity[:, :3]
        relative = np_quat_mul(np_quat_conjugate(quaternion), target_quaternion)
        flip = relative[..., 0] < 0.0
        antipodal = relative[..., 0] == 0.0
        for component in range(1, 4):
            nonzero = relative[..., component] != 0.0
            flip |= antipodal & nonzero & (relative[..., component] < 0.0)
            antipodal &= ~nonzero
        relative = relative * np.where(flip[..., None], -1.0, 1.0)
        relative = np_quat_to_axis_angle(relative)
        torque = self.gains[:, 2:3] * relative - self.gains[:, 3:4] * root_velocity[:, 3:6]
        force = clip_vector_norm(force, self.config.max_force)
        torque = clip_vector_norm(torque, self.config.max_torque)
        self.applied_force[:] = force
        self.applied_torque[:] = torque

        torque_world = np_quat_apply(quaternion, torque)
        com_offset = np_quat_apply(quaternion, body_ipos[:, self.body_id])
        torque_world += np.cross(-com_offset, force)
        return force, torque, force, torque_world


def resolve_floating_root_servo_layout(
    backend: Any,
    body_name: str,
    qpos: np.ndarray,
    *,
    model: Any,
    entity_layout: Any | None,
) -> tuple[int, tuple[int, ...], tuple[int, ...], np.ndarray]:
    """Resolve public root columns and the body receiving the servo wrench."""
    body_id = int(backend.get_body_id(body_name))
    wrench_body_id = body_id
    try:
        layout = backend.get_root_state_layout(body_name)
        qpos_indices = tuple(layout.qpos_indices)
        qvel_indices = tuple(layout.qvel_indices)
        if entity_layout is not None:
            entity_name, separator, local_name = body_name.partition("/")
            if separator:
                entity = entity_layout.get_entity(entity_name)
                if local_name == entity.root_body and entity.root_joints:
                    terminal = entity.root_joints[-1]
                    wrench_body_id = int(
                        backend.get_body_id(f"{entity_name}/{terminal.body_name}")
                    )
    except (NotImplementedError, ValueError):
        from unisim.scene.mjcf_compiler import composite_floating_base_joints

        joints = composite_floating_base_joints(model, body_id)
        if not isinstance(joints, tuple):
            raise NotImplementedError(
                f"body {body_name!r} is not a free root or a canonical three-slide-plus-ball root"
            ) from None
        qpos_indices = tuple(int(model.jnt_qposadr[joint]) for joint in joints[:3]) + tuple(
            range(int(model.jnt_qposadr[joints[3]]), int(model.jnt_qposadr[joints[3]]) + 4)
        )
        qvel_indices = tuple(int(model.jnt_dofadr[joint]) for joint in joints[:3]) + tuple(
            range(int(model.jnt_dofadr[joints[3]]), int(model.jnt_dofadr[joints[3]]) + 3)
        )
        wrench_body_id = int(model.jnt_bodyid[joints[3]])
    initial_pose = np.asarray(qpos[:, qpos_indices]).copy()
    return wrench_body_id, qpos_indices, qvel_indices, initial_pose


__all__ = [
    "FLOATING_ROOT_SERVO_GAINS",
    "FloatingRootServo",
    "FloatingRootServoConfig",
    "FloatingRootServoGainBatch",
    "FloatingRootServoGainRandomization",
    "FloatingRootServoWrench",
    "clip_vector_norm",
    "resolve_floating_root_servo_layout",
    "selected_servo_rows",
]
