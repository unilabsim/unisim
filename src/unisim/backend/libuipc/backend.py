"""Coupled fixed-base ABD articulations and FEM meshes in a CUDA libuipc world."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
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
from unisim.backend.deformable import deformable_tensor_rows
from unisim.backend.mjcf_sites import world_site_positions
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity
from unisim.capabilities.inspection import ImportReport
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
from .dependencies import LibuipcDependencyError, load_libuipc_dependencies
from .device_io import DeviceIO, require_device_features
from .fem import FemBatch


def make_workspace(workspace: str | Path | None) -> TemporaryDirectory[str]:
    parent = Path(workspace or Path.home() / ".cache" / "unisim" / "libuipc")
    parent.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(prefix="worlds-", dir=parent)


def require_device(device_id: int) -> None:
    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        raise ValueError("device_id must be a nonnegative integer")
    try:
        get_device_identity(device_id)
    except CudaIpcError as exc:
        raise LibuipcDependencyError(f"libuipc cannot use CUDA device {device_id}: {exc}") from exc


def make_world(sdk: Any, native_scene: Any, device_id: int, workspace: str) -> tuple[Any, Any]:
    engine_cfg = sdk.Engine.default_config()
    engine_cfg["gpu"]["device"] = device_id
    engine_cfg["extras"]["gui"]["enable"] = False
    engine = sdk.Engine("cuda", workspace, engine_cfg)
    world = sdk.World(engine)
    world.init(native_scene)
    if not world.is_valid():
        raise RuntimeError("libuipc failed to initialize the CUDA world")
    return engine, world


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
        ignore_armature: bool = False,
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
        if any(
            asset.root_mode not in {"fixed", "prismatic"} or asset.mirror_of
            for asset in scene.entity_assets
        ):
            raise NotImplementedError("libuipc requires fixed or rail-mounted physical entities")
        if not isinstance(ignore_armature, bool):
            raise TypeError("libuipc ignore_armature must be bool")
        self._ignore_armature = ignore_armature
        if not isinstance(device_io, bool):
            raise TypeError("libuipc device_io must be bool")
        self._sdk = load_libuipc_dependencies()
        self._native_device_features = require_device_features(self._sdk) if device_io else None
        self._device_io: DeviceIO | None = None
        require_device(device_id)
        self._deformable_meshes = scene.deformable_meshes
        if self._deformable_meshes:
            self._import_report = ImportReport.unknown(
                self.backend_type, profile=scene.capability_profile
            )
        self._device_id = device_id
        self._num_envs = num_envs
        self._sim_dt = float(sim_dt)
        self._closed = False
        self._composed: Any = None
        self._layout: CompiledSceneLayout | None = None
        self._engine: Any = None
        self._world: Any = None
        self._native_scene: Any = None
        self._articulation: Any
        self._fem: FemBatch | None = None
        self._stats = dict(
            d2h_count=0,
            h2d_count=0,
            d2h_bytes=0,
            h2d_bytes=0,
            d2d_count=0,
            d2d_bytes=0,
            synchronization_count=0,
        )
        self._faulted = False
        self._model: Any
        self._workspace = make_workspace(workspace)
        try:
            self._build_articulation(scene, base_name, body_stiffness, joint_strength)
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

    def _build_articulation(
        self,
        scene: SceneCfg,
        base_name: str | None,
        body_stiffness: float,
        joint_strength: float,
    ) -> None:
        device_id = self._device_id
        num_envs, sim_dt = self._num_envs, self._sim_dt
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

    def _build_metadata(self, mj: Any, scene: SceneCfg) -> None:
        model = self._model
        self._site_sensors = world_site_positions(mj, model)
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
            or np.any(model.dof_frictionloss)
            or np.any(model.jnt_stiffness)
        ):
            raise NotImplementedError(
                "unsupported libuipc actuator gain or passive joint parameters"
            )
        if np.any(model.dof_armature):
            if not self._ignore_armature:
                raise NotImplementedError(
                    "libuipc cannot model joint armature. Set libuipc_ignore_armature=True "
                    "only if the missing reflected motor inertia is acceptable."
                )
            warnings.warn(
                "libuipc is ignoring nonzero joint armature by explicit request. "
                "Joint acceleration will differ from the authored dynamics.",
                RuntimeWarning,
                stacklevel=2,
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
        self._fem.configure_contact(config)
        config["gravity"] = self.get_gravity().reshape(3, 1).tolist()
        self._native_scene = sdk.Scene(config)
        subscenes = self._native_scene.subscene_tabular()
        for row in range(self._num_envs):
            group = subscenes.create(f"env_{row}")
            self._articulation.add_world(self._native_scene, group, row)
            self._fem.add_world(self._native_scene, group, row)
        self._engine, self._world = make_world(
            sdk, self._native_scene, device_id, self._workspace.name
        )
        self._fem.bind(self._world)
        self._articulation.bind(self._world)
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
            self._joint_columns = (
                None
                if np.array_equal(self._actuator_joints, np.arange(self._model.nv))
                else torch.tensor(self._actuator_joints, device=self._device)
            )
            self._ctrl_limits = torch.tensor(self._ctrl_range, device=self._device).unbind(1)
            self._force_limits = torch.tensor(self._force_range, device=self._device).unbind(1)
            self._negative_damping = -torch.tensor(
                np.asarray(self._model.dof_damping, dtype=np.float32), device=self._device
            )
            self._effort = allocate(self._model.nv)
            self._bind_spatial_sensors()

    def _bind_spatial_sensors(self) -> None:
        torch = self._torch
        self._body_positions = torch.empty(
            (self._num_envs, self._model.nbody, 3), device=self._device, dtype=torch.float32
        )
        self._spatial_sensors = {
            f"track_pos_w_{name}": self._body_positions[:, index]
            for name, index in self._body_ids.items()
        }
        if self._site_sensors:
            bodies, offsets = zip(*self._site_sensors.values(), strict=True)
            self._site_bodies = torch.tensor(bodies, device=self._device)
            self._site_offsets = torch.tensor(
                np.stack(offsets), device=self._device, dtype=torch.float64
            ).unsqueeze(-1)
            self._site_positions = torch.empty(
                (self._num_envs, len(bodies), 3), device=self._device, dtype=torch.float32
            )
            for i, name in enumerate(self._site_sensors):
                if name in self._spatial_sensors:
                    raise ValueError(f"libuipc site sensor shadows tracked body sensor {name!r}")
                self._spatial_sensors[name] = self._site_positions[:, i]

    def _publish_spatial_sensors(self, transforms: Any) -> None:
        self._body_positions.copy_(transforms[..., :3, 3])
        if self._site_sensors:
            sites = transforms.index_select(1, self._site_bodies)
            offsets = (sites[..., :3, :3] @ self._site_offsets).squeeze(-1)
            self._site_positions.copy_(sites[..., :3, 3] + offsets)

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

    def _validate_indices(self, rows: Any, label: str) -> int:
        if not isinstance(rows, self._torch.Tensor):
            raise TypeError(f"{label} must be a Torch tensor")
        self._validate_tensor(rows, (rows.numel(),), label, self._torch.int64)
        return int(rows.numel())

    def _download_reset_packet(
        self, payload: Any, positions: Any, velocities: Any, gains: dict[str, Any] | None = None
    ) -> np.ndarray:
        # Validate the original inputs, including unselected mask rows. Send
        # one flag with the existing row addresses or selected host payload.
        torch = self._torch
        valid = torch.isfinite(positions).all() & torch.isfinite(velocities).all()
        for value in (gains or {}).values():
            valid = valid & torch.isfinite(value).all() & (value >= 0).all()
        packet = self._download(torch.cat((payload.reshape(-1), valid.reshape(1))))
        if not packet[-1]:
            raise ValueError("libuipc reset state must be finite and gains finite and nonnegative")
        return packet[:-1].reshape(tuple(payload.shape))

    def _download(self, values: Any) -> np.ndarray:
        self._stats["d2h_count"] += 1
        self._stats["d2h_bytes"] += values.numel() * values.element_size()
        self._stats["synchronization_count"] += 1
        return values.detach().cpu().numpy()

    def _upload(self, values: np.ndarray, dtype: Any = None) -> Any:
        self._stats["h2d_count"] += 1
        self._stats["h2d_bytes"] += values.nbytes
        return self._torch.as_tensor(values, device=self._device, dtype=dtype)

    def _publish_rigid(self, *, publish_sensors: bool = True) -> None:
        positions, velocities, transforms = self._articulation.get_joint_and_body_tensors(
            self._device
        )
        if publish_sensors:
            self._publish_spatial_sensors(transforms)
        self._qpos.copy_(positions)
        self._qvel.copy_(velocities)
        self._stats["d2d_count"] += 2
        self._stats["d2d_bytes"] += self._articulation._accessor.body_count() * 128 * 2
        self._stats["synchronization_count"] += 2

    def _publish_state(self) -> None:
        with self._torch.no_grad():
            self._publish_rigid()
            self._publish_deformables()

    def _publish_deformables(self) -> None:
        assert self._fem is not None
        if not self._fem.meshes:
            return
        self._fem.publish_device()
        self._stats["d2d_count"] += 2
        self._stats["d2d_bytes"] += self._fem.accessor.vertex_count() * 24 * 2
        self._stats["synchronization_count"] += 2
        self._publish_deformable_sensors()

    def _stage_control(self, ctrl: Any) -> None:
        self._require_open()
        self._validate_tensor(ctrl, tuple(self._ctrl.shape), "libuipc control")
        # Check before clamping or publishing. Only one flag per control batch
        # crosses the device boundary, independent of the physics substep count.
        if not self._download(self._torch.isfinite(ctrl.abs().amax())):
            raise ValueError("libuipc control must be finite")
        with self._torch.no_grad():
            self._torch.clamp(ctrl, *self._ctrl_limits, out=self._ctrl)

    def _advance_world(self) -> None:
        self._world.advance()
        if not self._world.is_valid() or not self._engine.frame_stats()["converged"]:
            raise RuntimeError("libuipc failed to converge a substep")

    def _advance_staged(self, nsteps: int, ctrl: Any = None) -> dict[str, Any]:
        self._require_open()
        if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
            raise ValueError("nsteps must be a positive integer")
        if ctrl is not None:
            self._stage_control(ctrl)
        assert self._fem is not None
        try:
            with self._torch.no_grad():
                for substep in range(nsteps):
                    columns = self._joint_columns
                    pos = self._qpos if columns is None else self._qpos.index_select(1, columns)
                    vel = self._qvel if columns is None else self._qvel.index_select(1, columns)
                    action = self._kp * (self._ctrl - pos) - self._kd * vel
                    action.clamp_(*self._force_limits)
                    self._torch.mul(self._negative_damping, self._qvel, out=self._effort)
                    if columns is None:
                        self._effort.add_(action)
                    else:
                        # Joint IDs were validated as unique at import.
                        self._effort.index_add_(1, columns, action)
                    # The existing native joint reporter consumes host geometry effort attributes.
                    if self._device_io is None:
                        self._articulation.set_effort(self._download(self._effort))
                    else:
                        self._device_io.efforts(self._effort)
                    self._advance_world()
                    self._publish_rigid(publish_sensors=substep == nsteps - 1)
                self._publish_deformables()
        except BaseException:
            self._faulted = True
            raise
        return {}

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict[str, Any]:
        if ctrl is None:
            raise TypeError("libuipc control must be a Torch tensor")
        return self._advance_staged(nsteps, ctrl)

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
        count = self._validate_indices(env_indices, "libuipc reset rows")
        self._validate_tensor(qpos, (count, self._model.nq), "libuipc qpos")
        self._validate_tensor(qvel, (count, self._model.nv), "libuipc qvel")
        gains = self._reset_payload(randomization, count)
        if not count:
            return {}
        return self._write_state_rows(env_indices, qpos, qvel, gains, masked=False)

    def _write_state_rows(
        self, env_indices: Any, qpos: Any, qvel: Any, gains: dict[str, Any], *, masked: bool
    ) -> dict[str, Any]:
        torch = self._torch
        inputs = (qpos, qvel, gains)
        if masked:
            qpos = qpos[env_indices]
            qvel = qvel[env_indices]
            gains = {field: value[env_indices] for field, value in gains.items()}
        if self._device_io is not None:
            addresses = self._download_reset_packet(env_indices, *inputs)
            rows = selected_state_rows(addresses, self._num_envs)
        else:
            # Preserve integer row indices exactly in the same host packet.
            packet = torch.cat(
                (env_indices[:, None].to(torch.float64), qpos, qvel, *gains.values()), dim=1
            )
            offset = 1 + self._model.nq
            end = offset + self._model.nv
            if masked:
                host = self._download_reset_packet(packet, *inputs)
            else:
                host = self._download(packet)
                if np.any(host[:, end:] < 0):
                    raise ValueError("libuipc reset gains must be nonnegative")
                if not np.isfinite(host).all():
                    raise ValueError("libuipc reset state must be finite")
            rows = selected_state_rows(host[:, 0].astype(np.int64), self._num_envs)
            qpos, qvel = host[:, 1:offset], host[:, offset:end]
        if not rows.size:
            return {}
        try:
            with torch.no_grad():
                for field, value in gains.items():
                    target = self._kp if field == RESET_TERM_KP else self._kd
                    target[env_indices] = value
                if self._device_io is None:
                    self._commit_state(rows, qpos, qvel)
                else:
                    self._device_io.write_rigid(rows, qpos, qvel)
                    self._device_io.reset_nodes(rows)
                    self._publish_state()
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
        if full_refresh:
            raise NotImplementedError("libuipc supports selected-row mask resets only")
        self._validate_tensor(reset_mask, (self._num_envs,), "libuipc reset mask", self._torch.bool)
        self._validate_tensor(qpos, tuple(self._qpos.shape), "libuipc mask qpos")
        self._validate_tensor(qvel, tuple(self._qvel.shape), "libuipc mask qvel")
        rows = reset_mask.nonzero(as_tuple=False).flatten()
        gains = self._reset_payload(randomization, self._num_envs)
        return self._write_state_rows(rows, qpos, qvel, gains, masked=True)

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
        self._require_open()
        return {
            name: self._download(value).copy()
            for name, value in self._state_buffers(fields).items()
        }

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        self._require_open()
        if device is not None:
            self._require_device(device)
        views = self._state_buffers(fields)
        if self._device_io is not None:
            return views
        if device is None:
            return {
                name: self._torch.from_numpy(self._download(value).copy())
                for name, value in views.items()
            }
        self._stats["d2d_count"] += len(views)
        self._stats["d2d_bytes"] += sum(v.numel() * v.element_size() for v in views.values())
        return {name: value.clone() for name, value in views.items()}

    def _state_buffers(self, fields: tuple[str, ...] | str | None) -> dict[str, Any]:
        """Borrow the persistent publication buffers for internal packed I/O."""
        views = {"qpos": self._qpos, "qvel": self._qvel, "ctrl": self._ctrl}
        names = (
            tuple(views) if fields is None else ((fields,) if isinstance(fields, str) else fields)
        )
        return {name: views[name] for name in names}

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        self._require_open()
        self._require_device(device)
        assert self._fem is not None
        return self._fem.device_views(name)

    def _nodal_rows(self, env_indices: Any | None) -> Any:
        return deformable_tensor_rows(env_indices, self._num_envs, self._device)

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
            addresses = self._download_reset_packet(rows, positions, velocities)
            selected = selected_state_rows(addresses, self._num_envs)
            try:
                self._device_io.write_nodes(name, selected, positions, velocities)
                self._publish_deformables()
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
                name,
                selected,
                host[:, 1 : 1 + width].reshape(count, vertices, 3),
                host[:, 1 + width :].reshape(count, vertices, 3),
            )
            self._publish_deformables()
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
                self._publish_deformables()
            except BaseException:
                self._faulted = True
                raise

    def set_deformable_force_tensor(self, name: str, forces: Any) -> None:
        self._require_open()
        assert self._fem is not None
        shape = (self._num_envs, len(self._fem.meshes[name].vertices), 3)
        self._validate_tensor(forces, shape, "nodal forces")
        if self._device_io is not None:
            if not self._download(self._torch.isfinite(forces).all()):
                raise ValueError("libuipc nodal force must be finite")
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
            packed_scene_reset=bool(self._deformable_meshes),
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

        return PackedResetTransaction(
            self,
            device=self._require_device(device),
            committed_fields={RESET_TERM_KP: self._kp, RESET_TERM_KD: self._kd},
        )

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
        return len(self._actuator_names)

    @property
    def num_dof_vel(self) -> int:
        return len(self._default_qvel)

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=len(self._default_qpos), nv=len(self._default_qvel))

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return self._ctrl_range.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return self._actuator_joint_names

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        try:
            return np.array([self._body_ids[name] for name in names], dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f"Unknown libuipc body {exc.args[0]!r}") from exc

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
        """Tracked positions, authored world-frame sites and deformable sensors."""
        return (*self._spatial_sensors, *self._derived_deformable_sensor_names())

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return one ``framepos`` site or derived deformable sensor on the device.

        Site sensors are projected from the affine body transforms libuipc
        already publishes for joint state: ``world = R_body @ site_pos + p_body``.
        """
        self._require_open()
        self._require_device(device)
        if name in self._spatial_sensors:
            return self._spatial_sensors[name]
        derived = self._derived_deformable_sensor(name)
        if derived is None:
            raise KeyError(
                f"unknown libuipc tensor sensor {name!r}; available sensors: "
                f"{', '.join(self.get_sensor_names()) or '<none>'}"
            )
        return derived

    def _sensor_batch_to_host(self, packed: Any) -> np.ndarray:
        return self._download(packed)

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
        self._derived_deformable_sensors = None
        if self._fem is not None:
            self._fem.close()
            self._fem = None
        self._device_io = None
        self._articulation = None
        self._world = self._native_scene = self._engine = None
        self._workspace.cleanup()
        self.cleanup_scene_assets()
