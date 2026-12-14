"""Small deterministic backend used by contract tests and examples.

With ``perception=True`` the backend also produces the canonical perception
scene of :mod:`unisim.perception.contract_scene`: it projects the ray and
render descriptors analytically and publishes the body-pose plane on the host
from its own joint coordinates. That makes it the engine-free producer every
perception plugin is checked against, and the same vectors then hold on a
real engine through ``CONTRACT_SCENE_XML``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from unisim.dr.types import DomainRandomizationCapabilities
from unisim.perception.batch_render import CameraSpec, RenderSceneDescription
from unisim.perception.contract_scene import (
    CONTRACT_BODIES,
    contract_pose,
    contract_ray_collision_description,
    contract_ray_scene_description,
    contract_render_cameras,
    contract_render_scene_description,
    contract_site_frames,
)
from unisim.perception.descriptors import SiteFrameDescription, select_body_names
from unisim.perception.ray_query import RayCollisionDescription, RaySceneDescription

from .base import SimBackend, validate_torch_device
from .body_pose import ArrayBodyPoseSource, BodyPoseRows, StaticBodyPose, identity_pose


class FakeBackend(SimBackend):
    """A dependency-free vectorized backend with deterministic state updates."""

    backend_type = "fake"

    def __init__(
        self,
        num_envs: int = 2,
        num_actuators: int = 1,
        *,
        perception: bool = False,
    ) -> None:
        if num_envs <= 0 or num_actuators <= 0:
            raise ValueError("num_envs and num_actuators must be positive")
        self._num_envs = num_envs
        self._num_actuators = num_actuators
        self._perception = perception
        self._qpos = np.zeros((num_envs, num_actuators), dtype=np.float64)
        self._qvel = np.zeros_like(self._qpos)
        self._ctrl = np.zeros_like(self._qpos)
        self._step_count = 0
        self._materialized = False

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def num_actuators(self) -> int:
        return self._num_actuators

    @property
    def model(self):
        return self

    @property
    def num_dof_vel(self) -> int:
        return self._num_actuators

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return np.full((self._num_actuators, 2), (-1.0, 1.0), dtype=np.float64)

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray:
        self._reject_named_joint_ranges(names, "joint ranges")
        return self.get_actuator_ctrl_range()

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        if name not in {"home", "stand"}:
            raise KeyError(name)
        return np.zeros(self._num_actuators, dtype=np.float64)

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros(self._num_actuators, dtype=np.float64)

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        return np.arange(len(tuple(names)), dtype=np.int32)

    def _zeros_body(self, body_ids: np.ndarray) -> np.ndarray:
        return np.zeros(
            (self._num_envs, len(np.asarray(body_ids).reshape(-1)), 3), dtype=np.float64
        )

    def _host_get_base_pos(self) -> np.ndarray:
        return np.zeros((self._num_envs, 3))

    def _host_get_base_quat(self) -> np.ndarray:
        out = np.zeros((self._num_envs, 4))
        out[:, 0] = 1.0
        return out

    def _host_get_base_lin_vel(self) -> np.ndarray:
        return np.zeros((self._num_envs, 3))

    def _host_get_base_ang_vel(self) -> np.ndarray:
        return np.zeros((self._num_envs, 3))

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._zeros_body(body_ids)

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        out = np.zeros((*self._zeros_body(body_ids).shape[:2], 4))
        out[..., 0] = 1.0
        return out

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._zeros_body(body_ids)

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._zeros_body(body_ids)

    def _host_read_sensor(self, name: str) -> np.ndarray:
        raise KeyError(name)

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        return DomainRandomizationCapabilities()

    def _require_perception(self) -> None:
        """Fail closed unless the backend was constructed with ``perception=True``."""
        if not self._perception:
            raise NotImplementedError(
                "fake does not expose perception geometry; construct it with perception=True "
                "to serve the canonical contract scene"
            )

    def _perception_limits(self) -> Mapping[str, str]:
        """Return the perception features this instance cannot serve, with reasons."""
        if not self._perception:
            return {
                feature: (
                    "fake does not expose perception geometry; construct it with "
                    "perception=True to serve the canonical contract scene"
                )
                for feature in ("ray_scene", "render_scene", "body_pose")
            }
        return {
            "ray_collision.mesh": "the canonical contract scene has no mesh asset",
            "ray_collision.heightfield": "the canonical contract scene has no heightfield",
        }

    def _perception_reason(self, feature: str) -> str:
        """Describe how the fake backend serves one perception feature."""
        if feature == "body_pose.transfer":
            return (
                "host: a read copies NumPy joint state into CPU tensors the source owns; "
                "nothing crosses a host-device boundary"
            )
        return super()._perception_reason(feature)

    def _body_pose_rows(self, body_names: Sequence[str] | None) -> BodyPoseRows:
        """Resolve the pose axis into the constant world and table rows and ``base``."""
        self._require_perception()
        names = select_body_names(CONTRACT_BODIES, body_names, subject="body pose")
        static = (
            identity_pose("world"),
            StaticBodyPose(
                body_name="table",
                pos=np.asarray((0.5, 0.0, 0.0)),
                quat=np.asarray((0.5**0.5, 0.0, 0.0, 0.5**0.5)),
            ),
        )
        return BodyPoseRows(names, tuple(pose for pose in static if pose.body_name in names))

    def _read_body_poses(self, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``(pos, wxyz quat)`` of the posed contract bodies from ``qpos``."""
        poses = contract_pose(self._qpos[:, :2])
        return (
            np.stack([poses[name][0] for name in names], axis=1),
            np.stack([poses[name][1] for name in names], axis=1),
        )

    def bind_body_pose(
        self,
        body_names: Sequence[str] | None = None,
        *,
        device: Any = None,
        packet: Any = None,
    ) -> ArrayBodyPoseSource:
        """Bind the pose plane of the canonical scene on the host."""
        if packet is not None:
            raise TypeError("fake takes no packet; its body poses are published on the host")
        if device is not None:
            validate_torch_device(("cpu",), device, label="fake body pose")
        return ArrayBodyPoseSource(
            self._body_pose_rows(body_names), num_envs=self.num_envs, read=self._read_body_poses
        )

    def get_ray_scene_description(
        self, body_names: Sequence[str] | None = None
    ) -> RaySceneDescription:
        """Return the contract ray primitives over the selected public body axis."""
        self._require_perception()
        return contract_ray_scene_description(body_names)

    def get_ray_collision_description(
        self, body_names: Sequence[str] | None = None
    ) -> RayCollisionDescription:
        """Return the contract collision geometry, identity, and tags."""
        self._require_perception()
        return contract_ray_collision_description(body_names)

    def get_ray_site_frames(self, site_names: Sequence[str]) -> tuple[SiteFrameDescription, ...]:
        """Return the contract site-to-body frames."""
        self._require_perception()
        return contract_site_frames(site_names)

    def get_render_scene_description(
        self,
        *,
        visual_groups: Sequence[int] = (0, 1, 2),
        textures: str = "reject",
    ) -> RenderSceneDescription:
        """Return the contract visual scene for the given geom groups."""
        self._require_perception()
        return contract_render_scene_description(visual_groups=visual_groups, textures=textures)

    def get_render_cameras(
        self,
        camera_names: Sequence[str],
        *,
        width: int,
        height: int,
        far: float = 50.0,
    ) -> tuple[CameraSpec, ...]:
        """Return the contract cameras as public fixed-camera specs."""
        self._require_perception()
        return contract_render_cameras(camera_names, width=width, height=height, far=far)

    def materialize(self) -> None:
        if self._materialized:
            return
        self._materialized = True

    def get_playback_model(self, env_index: int | None = None):
        return self

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> None:
        ctrl = np.asarray(ctrl, dtype=np.float64)
        if ctrl.shape != (self.num_envs, self.num_actuators):
            raise ValueError(
                f"ctrl shape {ctrl.shape} does not match ({self.num_envs}, {self.num_actuators})"
            )
        if nsteps < 1:
            raise ValueError("nsteps must be positive")
        self._ctrl[...] = ctrl
        self._qpos += ctrl * nsteps
        self._qvel[...] = ctrl
        self._step_count += nsteps

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        if env_ids is None:
            self._qpos.fill(0.0)
            self._qvel.fill(0.0)
            self._ctrl.fill(0.0)
            self._step_count = 0
            return
        ids = np.asarray(env_ids, dtype=np.intp)
        self._qpos[ids] = 0.0
        self._qvel[ids] = 0.0
        self._ctrl[ids] = 0.0

    def _host_get_state(
        self, fields: tuple[str, ...] | str | None = None
    ) -> Mapping[str, np.ndarray]:
        requested = (
            ("qpos", "qvel", "ctrl", "step_count")
            if fields is None
            else ((fields,) if isinstance(fields, str) else fields)
        )
        result: dict[str, np.ndarray] = {}
        for field in requested:
            if field == "qpos":
                result[field] = self._qpos.copy()
            elif field == "step_count":
                result[field] = np.asarray(self._step_count, dtype=np.int64)
            elif field == "qvel":
                result[field] = self._qvel.copy()
            elif field == "ctrl":
                result[field] = self._ctrl.copy()
            else:
                raise KeyError(f"unknown fake state field: {field}")
        return result

    def _host_set_state(self, env_indices, qpos=None, qvel=None, randomization=None) -> None:
        if randomization is not None and not randomization.is_empty():
            raise NotImplementedError("fake backend has no randomization")
        ids = np.asarray(env_indices, dtype=np.intp)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self._num_envs):
            raise ValueError("env_indices must be a one-dimensional in-range index array")
        if qpos is not None:
            values = np.asarray(qpos, dtype=np.float64)
            if values.shape == (ids.size, self._num_actuators):
                self._qpos[ids] = values
            elif values.shape == (ids.size, 7 + self._num_actuators):
                self._qpos[ids] = values[:, 7:]
            else:
                raise ValueError(f"qpos shape {values.shape} does not match selected state")
        if qvel is not None:
            values = np.asarray(qvel, dtype=np.float64)
            if values.shape == (ids.size, self._num_actuators):
                self._qvel[ids] = values
            elif values.shape == (ids.size, 6 + self._num_actuators):
                self._qvel[ids] = values[:, 6:]
            else:
                raise ValueError(f"qvel shape {values.shape} does not match selected state")
