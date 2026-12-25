"""Coupled fixed-base ABD articulations and FEM meshes in a CUDA libuipc world."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from unisim.backend.base import (
    PublicStateWidths,
    SelectedResetPublication,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
)
from unisim.backend.deformable import DeformableState
from unisim.capabilities.declarations import CapabilityReport
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.dr.types import (
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    TensorResetRandomizationPayload,
    validate_tensor_reset_payload,
)
from unisim.scene import SceneCfg, require_scene_composition_support
from unisim.scene.entity_state import entity_state_snapshot, selected_state_rows
from unisim.scene.layout import CompiledSceneLayout

from .articulation import Articulation
from .deformable import make_workspace, make_world, require_device
from .dependencies import LibuipcDependencyError, load_libuipc_dependencies
from .device_io import DeviceIO, require_device_features
from .fem import FemBatch


def classify_site_sensors(mj: Any, model: Any) -> dict[str, tuple[int, Any]]:
    """Return ``{name: (body_id, site_pos)}`` for every ``framepos`` site sensor.

    libuipc publishes affine body transforms for its joint state, so a
    ``framepos`` site sensor is a cheap projection of that state. Every other
    authored MJCF sensor kind fails closed with its name and kind.
    """
    sites: dict[str, tuple[int, Any]] = {}
    for sensor_id in range(model.nsensor):
        kind = mj.mjtSensor(int(model.sensor_type[sensor_id]))
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_SENSOR, sensor_id) or f"#{sensor_id}"
        if kind != mj.mjtSensor.mjSENS_FRAMEPOS:
            raise NotImplementedError(
                f"libuipc does not map MJCF sensor {name!r} of kind {kind.name}; "
                "only framepos site sensors are projected from body transforms"
            )
        site_id = int(model.sensor_objid[sensor_id])
        sites[name] = (
            int(model.site_bodyid[site_id]),
            np.asarray(model.site_pos[site_id], dtype=np.float32),
        )
    return sites


class LibuipcBackend(SimBackend):
    """Native CUDA ABD/FEM with an explicit host-mediated effort/reset boundary.

    The official SDK exports D2D native body and FEM state, but its state and
    joint effort setters consume host geometry attributes. Torch policy control
    and PD gains stay on CUDA; each substep stages one generalized effort packet
    onto the host. The SDK executes the coupled world on CUDA. Reset packets are
    selected and staged explicitly; public GPU state is republished in place.
    """

    backend_type = "libuipc"

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        device_id: int = 0,
        base_name: str | None = None,
        device_io: bool = False,
        workspace: str | Path | None = None,
        body_stiffness: float = 1e8,
        joint_strength: float = 1e6,
    ) -> None:
        require_scene_composition_support(scene, self.backend_type)
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        if not np.isfinite(sim_dt) or sim_dt <= 0:
            raise ValueError("sim_dt must be positive and finite")
        if scene.fixed_variant_plan is not None or scene.entity_variant is not None:
            raise NotImplementedError("libuipc does not support fixed source variants")
        if scene.terrain is not None or scene.visual_model_file is not None:
            raise NotImplementedError("libuipc does not support terrain or visual overrides")
        if any(asset.root_mode != "fixed" or asset.mirror_of for asset in scene.entity_assets):
            raise NotImplementedError("libuipc uses fixed-base physical MJCF entities")
        if not isinstance(device_io, bool):
            raise TypeError("libuipc device_io must be bool")
        self._sdk = load_libuipc_dependencies()
        self._native_device_features = require_device_features(self._sdk) if device_io else None
        self._device_io: DeviceIO | None = None
        require_device(device_id)
        try:
            import mujoco
            import torch
        except (ImportError, OSError) as exc:
            raise LibuipcDependencyError(
                "libuipc articulated training requires MuJoCo and CUDA Torch"
            ) from exc
        if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
            raise LibuipcDependencyError(f"Torch cannot access libuipc CUDA device {device_id}")
        self._torch = torch
        self._device = torch.device("cuda", device_id)
        self._num_envs = num_envs
        self._sim_dt = float(sim_dt)
        self._closed = False
        self._faulted = False
        self._composed: Any = None
        self._layout: CompiledSceneLayout | None = None
        self._engine: Any = None
        self._world: Any = None
        self._native_scene: Any = None
        self._articulation: Any = None
        self._fem: FemBatch | None = None
        self._workspace = make_workspace(workspace)
        self._stats = dict(
            d2h_count=0,
            h2d_count=0,
            d2h_bytes=0,
            h2d_bytes=0,
            d2d_count=0,
            d2d_bytes=0,
            synchronization_count=0,
        )
        try:
            if scene.entity_assets:
                from unisim.scene.mjcf_compiler import compose_scene

                self._composed = compose_scene(scene, num_envs, sim_dt)
                self._layout = self._composed.layout
                self._model = self._composed.model
            else:
                if scene.fragment_files:
                    raise NotImplementedError("libuipc raw MJCF scenes do not support fragments")
                self._model = mujoco.MjModel.from_xml_path(scene.model_file)
            self._build_metadata(mujoco, scene)
            if base_name is not None and base_name not in self._body_ids:
                raise ValueError(f"unknown libuipc base body {base_name!r}")
            self._articulation = Articulation(
                self._sdk,
                mujoco,
                self._model,
                num_envs,
                body_stiffness=body_stiffness,
                joint_strength=joint_strength,
                device_id=device_id,
            )
            self._fem = FemBatch(
                self._sdk, scene.deformable_meshes, num_envs, enable_force=device_io
            )
            self._create_world(device_id)
            self._bind_tensor_state()
            if self._native_device_features is not None:
                self._device_io = DeviceIO(self._native_device_features, self)
            rows = np.arange(num_envs, dtype=np.int64)
            self._articulation.set_state(
                rows,
                np.broadcast_to(self._default_qpos, (num_envs, self._model.nq)),
                np.broadcast_to(self._default_qvel, (num_envs, self._model.nv)),
            )
            self._publish_state()
        except BaseException:
            self.close()
            raise

    def _build_metadata(self, mj: Any, scene: SceneCfg) -> None:
        model = self._model
        self._site_sensors = classify_site_sensors(mj, model)
        if not model.nu:
            raise ValueError("libuipc articulated training requires position actuators")

        def names(kind: Any, count: int) -> tuple[str, ...]:
            return tuple(mj.mj_id2name(model, kind, i) for i in range(count))

        self._joint_names = names(mj.mjtObj.mjOBJ_JOINT, model.njnt)
        self._actuator_names = names(mj.mjtObj.mjOBJ_ACTUATOR, model.nu)
        self._body_names = names(mj.mjtObj.mjOBJ_BODY, model.nbody)
        if any(not name for name in (*self._joint_names, *self._actuator_names)):
            raise ValueError("libuipc requires named joints and actuators")
        joint_ids = np.asarray(model.actuator_trnid[:, 0], dtype=np.int64)
        if (
            np.any(model.actuator_trntype != int(mj.mjtTrn.mjTRN_JOINT))
            or np.any(model.actuator_dyntype != int(mj.mjtDyn.mjDYN_NONE))
            or np.any(model.actuator_gaintype != int(mj.mjtGain.mjGAIN_FIXED))
            or np.any(model.actuator_biastype != int(mj.mjtBias.mjBIAS_AFFINE))
            or len(set(joint_ids.tolist())) != model.nu
            or np.any(joint_ids < 0)
            or np.any(joint_ids >= model.njnt)
            or not np.allclose(model.actuator_gear[:, 0], 1.0)
            or np.any(model.actuator_gear[:, 1:])
        ):
            raise NotImplementedError(
                "libuipc requires one direct scalar position actuator per target joint"
            )
        self._kp_default = np.asarray(model.actuator_gainprm[:, 0], dtype=np.float32).copy()
        self._kd_default = -np.asarray(model.actuator_biasprm[:, 2], dtype=np.float32).copy()
        if (
            np.any(self._kp_default <= 0)
            or np.any(self._kd_default < 0)
            or not np.allclose(model.actuator_biasprm[:, 1], -self._kp_default)
            or np.any(model.actuator_biasprm[:, 0])
            or np.any(model.dof_armature)
            or np.any(model.dof_frictionloss)
            or np.any(model.jnt_stiffness)
        ):
            raise NotImplementedError(
                "unsupported libuipc actuator gain or passive joint parameters"
            )
        self._actuator_joints = joint_ids
        self._actuator_joint_names = tuple(self._joint_names[joint] for joint in joint_ids)
        self._joint_ids = {name: i for i, name in enumerate(self._joint_names)}
        self._body_ids = {name: i for i, name in enumerate(self._body_names) if name}
        self._ctrl_range = np.where(
            model.actuator_ctrllimited[:, None],
            model.actuator_ctrlrange,
            np.array([-np.inf, np.inf]),
        ).astype(np.float32)
        self._force_range = np.where(
            model.actuator_forcelimited[:, None],
            model.actuator_forcerange,
            np.array([-np.inf, np.inf]),
        ).astype(np.float32)
        self._keyframes = {
            mj.mj_id2name(model, mj.mjtObj.mjOBJ_KEY, i): np.array(
                model.key_qpos[i], dtype=np.float32
            )
            for i in range(model.nkey)
        }
        self._default_qpos = (
            np.asarray(model.qpos0, dtype=np.float32).copy()
            if scene.default_keyframe_name is None
            else self.get_keyframe_qpos(scene.default_keyframe_name)
        )
        self._default_qvel = np.zeros(model.nv, dtype=np.float32)
        data = mj.MjData(model)
        data.qpos[:] = self._default_qpos
        mj.mj_forward(model, data)
        self._root_defaults: dict[str, np.ndarray] = {}
        if self._layout is not None:
            for owner in self._layout.entities:
                body = owner.body_ids[owner.body_names.index(owner.root_body)]
                root = np.zeros(13, dtype=np.float32)
                root[:3], root[3:7] = data.xpos[body], data.xquat[body]
                self._root_defaults[owner.name] = root

    def _create_world(self, device_id: int) -> None:
        assert self._fem is not None
        sdk = self._sdk
        config = sdk.Scene.default_config()
        config["dt"] = self._sim_dt
        config["gravity"] = np.asarray(self._model.opt.gravity).reshape(3, 1).tolist()
        self._native_scene = sdk.Scene(config)
        subscenes = self._native_scene.subscene_tabular()
        for row in range(self._num_envs):
            group = subscenes.create(f"env_{row}")
            self._articulation.add_world(self._native_scene, group, row)
            self._fem.add_world(self._native_scene, group, row)
        self._engine, self._world = make_world(
            sdk, self._native_scene, device_id, self._workspace.name
        )
        self._articulation.bind(self._world)
        self._fem.bind(self._world)
        self._fem.bind_device(self._device)

    def _bind_tensor_state(self) -> None:
        torch = self._torch
        with torch.cuda.device(self._device), torch.inference_mode(False), torch.no_grad():

            def allocate(width: int) -> Any:
                return torch.zeros(
                    (self._num_envs, width), dtype=torch.float32, device=self._device
                )

            self._qpos = allocate(self._model.nq)
            self._qvel = allocate(self._model.nv)
            self._ctrl = allocate(self._model.nu)
            self._kp = (
                torch.tensor(self._kp_default, device=self._device)
                .expand(self._num_envs, -1)
                .clone()
            )
            self._kd = (
                torch.tensor(self._kd_default, device=self._device)
                .expand(self._num_envs, -1)
                .clone()
            )
            self._joint_columns = torch.tensor(self._actuator_joints, device=self._device)
            self._ctrl_bounds = torch.tensor(self._ctrl_range, device=self._device)
            self._force_bounds = torch.tensor(self._force_range, device=self._device)
            self._passive_damping = torch.tensor(
                np.asarray(self._model.dof_damping, dtype=np.float32), device=self._device
            )
            self._effort = allocate(self._model.nv)

    def _require_open(self) -> None:
        if self._closed or self._faulted:
            raise RuntimeError("libuipc backend is closed or faulted")

    def _require_device(self, device: Any | None) -> Any:
        torch = self._torch
        target = self._device if device is None else torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        if target != self._device:
            raise ValueError(f"libuipc expects CUDA tensors on {self._device}, got {target}")
        return target

    def _validate_tensor(
        self, tensor: Any, shape: tuple[int, ...], label: str, dtype: Any = None
    ) -> None:
        torch = self._torch
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{label} must be a Torch tensor")
        self._require_device(tensor.device)
        if (
            tensor.dtype != (torch.float32 if dtype is None else dtype)
            or not tensor.is_contiguous()
        ):
            raise TypeError(f"{label} must be contiguous with the declared dtype")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{label} must have shape {shape}, got {tuple(tensor.shape)}")

    def _download(self, values: Any) -> np.ndarray:
        self._stats["d2h_count"] += 1
        self._stats["d2h_bytes"] += values.numel() * values.element_size()
        self._stats["synchronization_count"] += 1
        return values.detach().cpu().numpy()

    def _upload(self, values: np.ndarray, dtype: Any = None) -> Any:
        self._stats["h2d_count"] += 1
        self._stats["h2d_bytes"] += values.nbytes
        return self._torch.as_tensor(values, device=self._device, dtype=dtype)

    def _publish_rigid(self) -> None:
        positions, velocities = self._articulation.get_state_tensor(self._device)
        self._qpos.copy_(positions)
        self._qvel.copy_(velocities)
        self._stats["d2d_count"] += 2
        self._stats["d2d_bytes"] += self._articulation._accessor.body_count() * 128 * 2
        self._stats["synchronization_count"] += 2

    def _publish_state(self) -> None:
        assert self._fem is not None
        with self._torch.no_grad():
            self._publish_rigid()
            if self._fem.meshes:
                self._fem.publish_device()
                self._stats["d2d_count"] += 2
                self._stats["d2d_bytes"] += self._fem.accessor.vertex_count() * 24 * 2
                self._stats["synchronization_count"] += 2
        self._mark_derived_deformable_sensors_stale()

    def _stage_control(self, ctrl: Any) -> None:
        self._require_open()
        self._validate_tensor(ctrl, tuple(self._ctrl.shape), "libuipc control")
        with self._torch.no_grad():
            self._ctrl.copy_(ctrl.clamp(self._ctrl_bounds[:, 0], self._ctrl_bounds[:, 1]))

    def _advance_staged(self, nsteps: int) -> dict[str, Any]:
        self._require_open()
        if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
            raise ValueError("nsteps must be a positive integer")
        assert self._fem is not None
        try:
            with self._torch.no_grad():
                for _ in range(nsteps):
                    pos = self._qpos[:, self._joint_columns]
                    vel = self._qvel[:, self._joint_columns]
                    action = self._kp * (self._ctrl - pos) - self._kd * vel
                    action = action.clamp(self._force_bounds[:, 0], self._force_bounds[:, 1])
                    self._effort.copy_(-self._passive_damping * self._qvel)
                    self._effort[:, self._joint_columns] += action
                    # The existing native joint reporter consumes host geometry effort attributes.
                    if self._device_io is None:
                        self._articulation.set_effort(self._download(self._effort))
                    else:
                        self._device_io.efforts(self._effort)
                    self._world.advance()
                    if not self._world.is_valid() or not self._engine.frame_stats()["converged"]:
                        raise RuntimeError("libuipc failed to converge a coupled substep")
                    self._publish_rigid()
                if self._fem.meshes:
                    self._fem.publish_device()
                    self._stats["d2d_count"] += 2
                    self._stats["d2d_bytes"] += self._fem.accessor.vertex_count() * 24 * 2
                    self._stats["synchronization_count"] += 2
        except BaseException:
            self._faulted = True
            raise
        return {}

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict[str, Any]:
        self._stage_control(ctrl)
        return self._advance_staged(nsteps)

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict[str, Any]:
        return self.step_tensor(self._upload(np.ascontiguousarray(ctrl, dtype=np.float32)), nsteps)

    def _reset_payload(
        self, randomization: TensorResetRandomizationPayload | None, count: int
    ) -> dict[str, Any]:
        if randomization is None:
            return {}
        validate_tensor_reset_payload(randomization, device=self._device)
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(f"libuipc unsupported reset terms {unsupported}")
        values = {}
        for field in (RESET_TERM_KP, RESET_TERM_KD):
            value = getattr(randomization, field)
            if value is not None:
                self._validate_tensor(value, (count, self._model.nu), field)
                values[field] = value
        return values

    def _commit_state(self, rows: np.ndarray, qpos: np.ndarray, qvel: np.ndarray) -> None:
        assert self._fem is not None
        self._articulation.set_state(rows, qpos, qvel)
        self._fem.reset(rows)
        if not self._world.is_valid():
            raise RuntimeError("libuipc coupled reset failed")
        self._publish_state()

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, Any]:
        self._require_open()
        torch = self._torch
        count = int(env_indices.shape[0])
        self._validate_tensor(env_indices, (count,), "libuipc reset rows", torch.int64)
        self._validate_tensor(qpos, (count, self._model.nq), "libuipc qpos")
        self._validate_tensor(qvel, (count, self._model.nv), "libuipc qvel")
        gains = self._reset_payload(randomization, count)
        if not count:
            return {}
        if self._device_io is not None:
            rows = selected_state_rows(self._download(env_indices), self._num_envs)
            try:
                with torch.no_grad():
                    for field, value in gains.items():
                        target = self._kp if field == RESET_TERM_KP else self._kd
                        target[env_indices] = value
                    self._device_io.write_rigid(rows, qpos, qvel)
                    self._device_io.reset_nodes(rows)
                    self._publish_state()
            except BaseException:
                self._faulted = True
                raise
            return {}
        # Preserve the integer row indices exactly in the same host packet.
        packet = torch.cat((env_indices[:, None].to(torch.float64), qpos, qvel), dim=1)
        host = self._download(packet)
        rows = selected_state_rows(host[:, 0].astype(np.int64), self._num_envs)
        positions, velocities = host[:, 1 : 1 + self._model.nq], host[:, 1 + self._model.nq :]
        if not np.isfinite(host).all():
            raise ValueError("libuipc reset state must be finite")
        try:
            with torch.no_grad():
                for field, value in gains.items():
                    target = self._kp if field == RESET_TERM_KP else self._kd
                    target[env_indices] = value
                self._commit_state(rows, positions, velocities)
        except BaseException:
            self._faulted = True
            raise
        return {}

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict[str, Any]:
        self._require_open()
        self._validate_tensor(reset_mask, (self._num_envs,), "libuipc reset mask", self._torch.bool)
        self._validate_tensor(qpos, tuple(self._qpos.shape), "libuipc mask qpos")
        self._validate_tensor(qvel, tuple(self._qvel.shape), "libuipc mask qvel")
        rows = reset_mask.nonzero(as_tuple=False).flatten()
        gains = self._reset_payload(randomization, self._num_envs)
        selected = (
            TensorResetRandomizationPayload(
                **{field: value[rows].contiguous() for field, value in gains.items()}
            )
            if gains
            else None
        )
        return self.set_state_tensor(
            rows, qpos[rows].contiguous(), qvel[rows].contiguous(), selected
        )

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, Any]:
        if randomization is not None and not randomization.is_empty():
            raise NotImplementedError("libuipc host reset randomization requires tensor reset")
        self._require_open()
        rows = selected_state_rows(env_indices, self._num_envs)
        if rows.size:
            try:
                self._commit_state(rows, np.asarray(qpos), np.asarray(qvel))
            except BaseException:
                self._faulted = True
                raise
        return {}

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        self._host_reset_default(env_ids)

    def _host_get_state(
        self, fields: tuple[str, ...] | str | None = None
    ) -> Mapping[str, np.ndarray]:
        return {
            name: self._download(value).copy()
            for name, value in self.get_state_views(fields, self._device).items()
        }

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        self._require_open()
        views = {"qpos": self._qpos, "qvel": self._qvel, "ctrl": self._ctrl}
        names = (
            tuple(views) if fields is None else ((fields,) if isinstance(fields, str) else fields)
        )
        if device is None and self._device_io is None:
            return {
                name: self._torch.from_numpy(self._download(views[name]).copy()) for name in names
            }
        self._require_device(device)
        return {name: views[name] for name in names}

    def get_deformable_names(self) -> tuple[str, ...]:
        return () if self._fem is None else tuple(self._fem.meshes)

    def get_deformable_capabilities(self) -> CapabilityReport:
        if not self.get_deformable_names():
            return super().get_deformable_capabilities()
        report = get_deformable_capabilities(self.backend_type, profile="coupled")
        if self._device_io is None:
            return report
        reasons = {
            "deformable.state.write_tensor": "Native D2D selected state writes",
            "deformable.force.tensor": "Native persistent CUDA nodal force writes",
        }
        return replace(
            report,
            declarations=tuple(
                replace(item, reason=reasons[item.feature]) if item.feature in reasons else item
                for item in report.declarations
            ),
        )

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        self._require_open()
        self._require_device(device)
        assert self._fem is not None
        return self._fem.device_views(name)

    def _nodal_rows(self, env_indices: Any | None) -> Any:
        torch = self._torch
        if env_indices is None:
            return torch.arange(self._num_envs, device=self._device)
        if isinstance(env_indices, torch.Tensor) and env_indices.dtype == torch.bool:
            self._validate_tensor(
                env_indices, (self._num_envs,), "deformable reset mask", torch.bool
            )
            return env_indices.nonzero().flatten()
        self._validate_tensor(
            env_indices, (int(env_indices.shape[0]),), "deformable rows", torch.int64
        )
        return env_indices

    def set_deformable_state_tensor(
        self, name: str, env_indices: Any, positions: Any, velocities: Any
    ) -> None:
        self._require_open()
        assert self._fem is not None
        mesh = self._fem.meshes[name]
        rows = self._nodal_rows(env_indices)
        count, vertices = int(rows.shape[0]), len(mesh.vertices)
        self._validate_tensor(positions, (count, vertices, 3), "nodal positions")
        self._validate_tensor(velocities, (count, vertices, 3), "nodal velocities")
        if not count:
            return
        if self._device_io is not None:
            selected = selected_state_rows(self._download(rows), self._num_envs)
            try:
                self._device_io.write_nodes(name, selected, positions, velocities)
                self._publish_state()
            except BaseException:
                self._faulted = True
                raise
            return
        packet = self._torch.cat(
            (
                rows[:, None].to(self._torch.float64),
                positions.reshape(count, -1),
                velocities.reshape(count, -1),
            ),
            dim=1,
        )
        host = self._download(packet)
        selected = selected_state_rows(host[:, 0].astype(np.int64), self._num_envs)
        if not np.isfinite(host).all():
            raise ValueError("libuipc nodal state must be finite")
        width = 3 * vertices
        try:
            self._fem.write(
                selected,
                {
                    name: DeformableState(
                        host[:, 1 : 1 + width].reshape(count, vertices, 3),
                        host[:, 1 + width :].reshape(count, vertices, 3),
                    )
                },
            )
            self._publish_state()
        except BaseException:
            self._faulted = True
            raise

    def reset_deformables_tensor(self, env_indices: Any | None = None) -> None:
        self._require_open()
        assert self._fem is not None
        rows = selected_state_rows(self._download(self._nodal_rows(env_indices)), self._num_envs)
        if rows.size:
            try:
                if self._device_io is None:
                    self._fem.reset(rows)
                else:
                    self._device_io.reset_nodes(rows)
                self._publish_state()
            except BaseException:
                self._faulted = True
                raise

    def set_deformable_force_tensor(self, name: str, forces: Any) -> None:
        self._require_open()
        assert self._fem is not None
        shape = (self._num_envs, len(self._fem.meshes[name].vertices), 3)
        self._validate_tensor(forces, shape, "nodal forces")
        if self._device_io is not None:
            try:
                self._device_io.force(name, forces)
            except BaseException:
                self._faulted = True
                raise
            return
        host = self._download(forces)
        if not np.isfinite(host).all():
            raise ValueError("libuipc nodal force must be finite")
        try:
            self._fem.set_force(name, np.arange(self._num_envs), host)
        except BaseException:
            self._faulted = True
            raise

    def get_tensor_execution(self) -> TensorExecution:
        return (
            TensorExecution.HOST_BRIDGE
            if self._device_io is None
            else TensorExecution.DEVICE_RESIDENT
        )

    def get_tensor_transfer_stats(self) -> Mapping[str, int]:
        return dict(self._stats)

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=self.get_tensor_execution(),
            state_views=True,
            state_fields=frozenset({"qpos", "qvel", "ctrl"}),
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            reset_randomization=True,
            device_reset_randomization=True,
            packed_reset=True,
            packed_reset_fields=frozenset({RESET_TERM_KP, RESET_TERM_KD}),
            packed_host_bridge=self._device_io is None,
            mask_selected_reset=True,
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.HOST_BRIDGE
            if self._device_io is None
            else TensorDataPlane.DIRECT,
            stream_event_ownership=(
                "Synchronous native CUDA state publication and explicit host effort/reset ingress"
                if self._device_io is None
                else "Synchronous native CUDA D2D payloads; host selected-row address metadata"
            ),
            torch_devices=("cuda",),
        )

    def bind_host_bridge_io(self, spec: TensorIOSpec) -> Any:
        from .tensor import LibuipcHostBridgeTransferPlan

        if self._device_io is not None:
            raise NotImplementedError("libuipc direct device profile uses native tensor methods")
        return LibuipcHostBridgeTransferPlan(self, spec)

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=self._require_device(device))

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        return DomainRandomizationCapabilities(
            supported_reset_terms=frozenset({RESET_TERM_KP, RESET_TERM_KD})
        )

    def get_reset_term_default(self, term: str) -> np.ndarray:
        if term == RESET_TERM_KP:
            return self._kp_default.copy()
        if term == RESET_TERM_KD:
            return self._kd_default.copy()
        return super().get_reset_term_default(term)

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> Any:
        """Canonical compiled MJCF metadata; the native CUDA world owns dynamics."""
        return self._model

    @property
    def num_actuators(self) -> int:
        return int(self._model.nu)

    @property
    def num_dof_vel(self) -> int:
        return int(self._model.nv)

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self._model.nq, nv=self._model.nv)

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return self._ctrl_range.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return self._actuator_joint_names

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self._body_ids[name] for name in names], dtype=np.int32)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self._joint_ids[name] for name in names], dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names)

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names)

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray:
        ranges = np.where(
            self._model.jnt_limited[:, None], self._model.jnt_range, [-np.inf, np.inf]
        )
        return ranges.copy() if names is None else ranges[self.get_joint_dof_indices(names)]

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        return self._keyframes[name].copy()

    def get_default_qpos(self) -> np.ndarray:
        return self._default_qpos.copy()

    def get_default_dof_pos(self) -> np.ndarray:
        return self.get_default_qpos()

    def get_init_qvel(self) -> np.ndarray:
        return self._default_qvel.copy()

    def get_gravity(self) -> np.ndarray:
        return np.asarray(self._model.opt.gravity).copy()

    def get_body_mass(self) -> np.ndarray:
        return np.asarray(self._model.body_mass).copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        defaults = np.asarray(self._model.body_ipos).copy()
        if env_ids is None:
            return defaults
        return np.broadcast_to(
            defaults, (len(selected_state_rows(env_ids, self._num_envs)), *defaults.shape)
        ).copy()

    def get_scene_layout(self) -> CompiledSceneLayout:
        if self._layout is None:
            return super().get_scene_layout()
        return self._layout

    def get_entity_names(self) -> tuple[str, ...]:
        return (
            tuple(entity.name for entity in self.get_scene_layout().entities)
            if self._layout is not None
            else ()
        )

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        owner = self.get_scene_layout().get_entity(entity)
        count = len(selected_state_rows(env_ids, self._num_envs))
        return entity_state_snapshot(
            owner,
            np.broadcast_to(self._default_qpos, (count, self._model.nq)),
            np.broadcast_to(self._default_qvel, (count, self._model.nv)),
            np.broadcast_to(self._root_defaults[entity], (count, 13)),
        )

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        owner = self.get_scene_layout().get_entity(entity)
        values = self._host_get_state(("qpos", "qvel"))
        return entity_state_snapshot(
            owner,
            values["qpos"],
            values["qvel"],
            np.broadcast_to(self._root_defaults[entity], (self._num_envs, 13)),
        )

    def get_sensor_names(self) -> tuple[str, ...]:
        """Authored ``framepos`` sites followed by the derived deformable namespace."""
        return (*self._site_sensors, *self._derived_deformable_sensor_names())

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return one ``framepos`` site or derived deformable sensor on the device.

        Site sensors are projected from the affine body transforms libuipc
        already publishes for joint state: ``world = R_body @ site_pos + p_body``.
        """
        self._require_open()
        self._require_device(device)
        site = self._site_sensors.get(name)
        if site is not None:
            body_id, offset = site
            transforms, _ = self._articulation.get_body_state_tensor(self._device)
            rotation = transforms[:, body_id, :3, :3].to(self._torch.float32)
            position = transforms[:, body_id, :3, 3].to(self._torch.float32)
            import torch

            offset_tensor = torch.as_tensor(offset, dtype=rotation.dtype, device=rotation.device)
            return rotation @ offset_tensor + position
        derived = self._derived_deformable_sensor(name)
        if derived is None:
            raise KeyError(
                f"unknown libuipc tensor sensor {name!r}; available sensors: "
                f"{', '.join(self.get_sensor_names()) or '<none>'}"
            )
        return derived

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Any:
        if any(
            name.startswith(("deformable:", "vertex:", "track_"))
            or name in self._site_sensors
            for name in names
        ):
            def read() -> np.ndarray:
                import torch

                values = [self.get_sensor_view(name) for name in names]
                return (
                    torch.cat([value.reshape(self.num_envs, -1) for value in values], dim=1)
                    .detach()
                    .cpu()
                    .numpy()
                )

            return read
        return super()._bind_sensor_data_reader(names)

    def materialize(self) -> None:
        self._require_open()

    def cleanup_scene_assets(self) -> None:
        composed = getattr(self, "_composed", None)
        if composed is not None:
            composed.close()
            self._composed = None
        super().cleanup_scene_assets()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._fem is not None:
            self._fem.close()
            self._fem = None
        self._device_io = None
        self._articulation = None
        self._world = self._native_scene = self._engine = None
        self._workspace.cleanup()
        self.cleanup_scene_assets()
