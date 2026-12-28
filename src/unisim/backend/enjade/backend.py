"""Articulated URDF robots with optional EnJade cloth and contact planes."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from unisim.backend.base import (
    TRACKED_BODY_SENSOR_FIELDS,
    ContactWrenchViews,
    PlayRenderPlan,
    PreStepControlFn,
    PublicStateWidths,
    RootStateLayout,
    SelectedResetPublication,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TrackedBodyStateViews,
    normalize_play_render_mode,
    parse_tracked_body_sensor,
)
from unisim.capabilities.declarations import CapabilityReport, SupportLevel
from unisim.capabilities.inspection import (
    REPORT_FIELDS,
    ConfigurationField,
    ConfigurationProvenance,
    ImportReport,
)
from unisim.dr.types import DomainRandomizationCapabilities, TensorResetRandomizationPayload
from unisim.errors import BackendCapability, BackendError
from unisim.scene.config import SceneCfg, require_scene_composition_support

from . import dependencies
from .articulation import Articulation
from .sources import (
    mjcf_site_sensors,
    mjcf_static_poses,
    model_root,
    read_mjcf,
    resolve_source,
    simulation_config,
)
from .tensor_io import TensorIO

if TYPE_CHECKING:
    import enjade


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 < value < 2**31:
        raise ValueError(f"{name} must be a positive int32")
    return int(value)


class EnJadeBackend(SimBackend):
    """One control per moving joint, in EnJade model order."""

    backend_type = "enjade"

    def __init__(
        self,
        scene: SceneCfg | enjade.SceneCfg | enjade.Model,
        num_envs: int = 1,
        sim_dt: float | None = None,
        *,
        enjade_simulation_cfg: enjade.SimulationCfg | None = None,
        enjade_joint_io: bool = True,
        enjade_recover_world_errors: bool = False,
        enjade_ignore_armature: bool = False,
        enjade_model_variant: Callable[[int, Any], None] | None = None,
        enjade_cache_capacity: int = 0,
        enjade_controller: Any = None,
        enjade_record_frames: int = 0,
        body_state_required: bool = False,
        tracked_body_names: Sequence[str] | None = None,
        enjade_device: str = "cuda:0",
        enjade_analytic: bool | None = None,
        enjade_analytic_static_boxes: bool | None = None,
        enjade_affine_stiffness: float | None = None,
        enjade_self_collision: bool | None = None,
        enjade_fixed_base: bool | None = None,
        enjade_base_position: tuple[float, float, float] | None = None,
        enjade_base_quaternion: tuple[float, float, float, float] | None = None,
        enjade_control_mode: str = "position",
        enjade_kp: float | None = None,
        enjade_kd: float | None = None,
        enjade_sweeps: int | None = None,
        enjade_solver_inner: int | None = None,
        enjade_cloth: Mapping[str, Any] | None = None,
        enjade_planes: Mapping[str, Any] | None = None,
        enjade_sensors: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if not isinstance(enjade_ignore_armature, bool):
            raise TypeError("enjade_ignore_armature must be bool")
        if not isinstance(enjade_recover_world_errors, bool):
            raise TypeError("enjade_recover_world_errors must be bool")
        for key, option in (
            ("enjade_analytic", enjade_analytic),
            ("enjade_analytic_static_boxes", enjade_analytic_static_boxes),
            ("enjade_self_collision", enjade_self_collision),
        ):
            if option is not None and not isinstance(option, bool):
                raise TypeError(f"{key} must be a boolean or None")
        self._recover_world_errors = enjade_recover_world_errors
        self._trajectory = enjade_controller is not None
        if self._trajectory:
            if enjade_joint_io or enjade_control_mode != "position":
                raise ValueError("Native controllers require position mode without joint I/O")
            enjade_record_frames = _positive(enjade_record_frames, "enjade_record_frames")
        elif enjade_record_frames != 0:
            raise ValueError("Recording requires enjade_controller")
        if isinstance(enjade_cache_capacity, bool) or enjade_cache_capacity != 0:
            _positive(enjade_cache_capacity, "enjade_cache_capacity")
        if enjade_sensors and not enjade_joint_io:
            raise ValueError("EnJade sensors require enjade_joint_io=True")
        self._composed_scene: Any | None = None
        self._public_actuator_names: tuple[str, ...] | None = None
        if isinstance(scene, SceneCfg):
            require_scene_composition_support(scene, self.backend_type)
            self._deformable_meshes = scene.deformable_meshes
            if len(scene.deformable_meshes) > 1 and (
                scene.entity_assets or Path(scene.model_file).suffix.lower() == ".xml"
            ):
                raise NotImplementedError("EnJade MJCF accepts one deformable mesh")
        if isinstance(scene, SceneCfg) and not scene.model_file and scene.entity_assets:
            if any(entity.self_collision for entity in scene.entity_assets):
                if enjade_self_collision is False:
                    raise ValueError("enjade_self_collision conflicts with scene self_collision")
                enjade_self_collision = True
            from unisim.scene.mjcf_compiler import compose_scene

            # The supported composition has one articulation. Its collision
            # request is applied by the native loader after MJCF composition.
            self._composed_scene = compose_scene(
                scene,
                num_envs,
                float(sim_dt or 0.01),
                allow_self_collision=enjade_self_collision is True,
            )
            scene = replace(scene, model_file=self._composed_scene.model_file, entity_assets=())
        if isinstance(scene, SceneCfg):
            suffix = Path(scene.model_file).suffix.lower()
            if suffix not in {".urdf", ".xml", ".npz"}:
                raise ValueError(
                    "enjade requires SceneCfg(model_file=...) with a .urdf, .xml or .npz file"
                )
            if (
                scene.fragment_files
                or scene.terrain is not None
                or scene.visual_model_file is not None
                or scene.fixed_variant_plan is not None
            ):
                raise NotImplementedError(
                    "enjade supports one URDF, MJCF or native model without scene overrides"
                )
            if scene.default_keyframe_name is not None and suffix != ".xml":
                raise NotImplementedError(
                    "enjade keyframes are only available through MJCF scene bridging"
                )
            if suffix == ".xml" and enjade_fixed_base is False:
                raise NotImplementedError(
                    "EnJade MJCF bridging supports fixed-base articulations only"
                )
        if enjade_device not in ("cuda", "cuda:0"):
            raise ValueError("EnJade uses cuda:0; select the GPU with CUDA_VISIBLE_DEVICES")
        if enjade_control_mode not in ("position", "effort"):
            raise ValueError("enjade_control_mode must be position or effort")
        for gain in (enjade_kp, enjade_kd):
            if gain is not None and (
                not np.isfinite(gain) or not 0 <= gain <= np.finfo(np.float32).max
            ):
                raise ValueError("EnJade gains must be finite nonnegative float32 values")
        if sim_dt is not None and (not np.isfinite(sim_dt) or sim_dt <= 0):
            raise ValueError("sim_dt must be positive and finite")
        self._count = _positive(num_envs, "num_envs")
        if enjade_sweeps is not None:
            _positive(enjade_sweeps, "enjade_sweeps")
        if enjade_solver_inner is not None:
            _positive(enjade_solver_inner, "enjade_solver_inner")
        if not isinstance(enjade_joint_io, bool):
            raise TypeError("enjade_joint_io must be bool")
        if enjade_fixed_base is not None and not isinstance(enjade_fixed_base, bool):
            raise TypeError("enjade_fixed_base must be bool")
        if not enjade_joint_io and (
            enjade_fixed_base is False or body_state_required or tracked_body_names
        ):
            raise NotImplementedError("Floating roots and body tracking require enjade_joint_io")
        self._tracked_names = tuple(tracked_body_names) if tracked_body_names else None
        self._art: Articulation | None = None
        sdk, self._torch = dependencies.load_runtime(joint_io=enjade_joint_io)
        self._file: str | None
        self._keyframe_name: str | None = (
            scene.default_keyframe_name if isinstance(scene, SceneCfg) else None
        )
        self._ctrl_range: np.ndarray | None = None
        self._joint_range: np.ndarray | None = None
        self._site_ids: dict[str, int] = {}
        self._fixed_poses: dict[str, np.ndarray] = {}
        self._default_mounts: dict[str, np.ndarray] = {}
        self._closed = False
        # Long-lived buffers must remain writable when rollout and reset
        # alternate between inference mode and normal Torch execution.
        with self._torch.cuda.device(0), self._torch.inference_mode(False), self._torch.no_grad():
            cfg = simulation_config(
                sdk, enjade_simulation_cfg, sim_dt, enjade_sweeps, enjade_solver_inner
            )
            mjcf = None
            if isinstance(scene, SceneCfg) and Path(scene.model_file).suffix.lower() == ".xml":
                # Sites become EnJade link sensors before the articulation binds them.
                mjcf = (
                    self._composed_scene.model
                    if self._composed_scene is not None
                    else read_mjcf(scene.model_file)
                )
                self._fixed_poses = mjcf_static_poses(mjcf)
                if self._composed_scene is not None:
                    for entity in self._composed_scene.layout.entities:
                        body = mjcf.body(f"{entity.name}/{entity.root_body}")
                        self._default_mounts[entity.name] = np.r_[body.pos, body.quat]
                enjade_sensors = mjcf_site_sensors(mjcf, enjade_sensors)
            source, self._file, root = resolve_source(
                sdk,
                scene,
                enjade_fixed_base,
                enjade_base_position,
                enjade_base_quaternion,
                enjade_cloth,
                enjade_planes,
                mjcf=mjcf,
                analytic=enjade_analytic,
                analytic_static_boxes=enjade_analytic_static_boxes,
                affine_stiffness=enjade_affine_stiffness,
                self_collision=enjade_self_collision,
                position_control=enjade_control_mode == "position",
                ignore_armature=enjade_ignore_armature,
            )
            self._floating = root is not None
            if self._floating and not enjade_joint_io:
                raise NotImplementedError("Floating roots require enjade_joint_io")
            compiled = isinstance(source, sdk.Model)
            if cfg.solver.affine_bodies and (enjade_joint_io or not compiled):
                raise NotImplementedError(
                    "Affine bodies require a compiled model and enjade_joint_io=False"
                )
            self._compiled = compiled
            if not compiled:
                enjade_kp = 20.0 if enjade_kp is None else enjade_kp
                enjade_kd = 1.0 if enjade_kd is None else enjade_kd
            try:

                def variant(index: int) -> Any:
                    if enjade_model_variant is None:
                        return source
                    if not compiled or enjade_joint_io:
                        raise ValueError("Model variants require compiled models without joint I/O")
                    model = source.clone()
                    enjade_model_variant(index, model)
                    if (
                        model_root(model) != root
                        or tuple(model.joint_names) != tuple(source.joint_names)
                        or [b.name for b in model.bodies] != [b.name for b in source.bodies]
                        or model.rest.shape != source.rest.shape
                        or tuple(model.shell_names) != tuple(source.shell_names)
                        or model.soft_vertex_count != source.soft_vertex_count
                        or any(
                            model.vertex_slice(k) != source.vertex_slice(k)
                            for k in source.shell_names
                        )
                    ):
                        raise ValueError("EnJade variants must preserve the state layout")
                    return model

                self._sim = sdk.Simulation(
                    variant(0), cfg=cfg, num_envs=self._count, cache_capacity=enjade_cache_capacity
                )
                if enjade_model_variant is not None:
                    for index in range(1, self._count):
                        self._sim.replace_world(index, variant(index), None, None)
                self._contact_supported = not (
                    self.model.analytic_collision
                    or self.model.contact.reference_area
                    or self._sim.worlds[0].contact_sites is not None
                )
                self._names = tuple(self.model.joint_names)
                if not self._names or len(self._names) != len(self.model.joints):
                    raise ValueError("enjade requires named moving joints")
                self._body_ids = self._build_body_ids()
                if mjcf is not None:
                    self._site_ids = {
                        mjcf.site(i).name: i for i in range(mjcf.nsite) if mjcf.site(i).name
                    }
                    joints = [mjcf.joint(name).id for name in self._names]
                    self._joint_range = np.where(
                        mjcf.jnt_limited[joints, None], mjcf.jnt_range[joints], [-np.inf, np.inf]
                    ).astype(np.float32)
                if mjcf is not None and mjcf.nu:
                    ids = {mjcf.joint(j).name: i for i, j in enumerate(mjcf.actuator_trnid[:, 0])}
                    order = [ids[name] for name in self._names]
                    self._public_actuator_names = tuple(
                        mjcf.actuator(i).name or name
                        for i, name in zip(order, self._names, strict=True)
                    )
                    if enjade_control_mode == "position":
                        self._ctrl_range = np.where(
                            mjcf.actuator_ctrllimited[order, None],
                            mjcf.actuator_ctrlrange[order],
                            [-np.inf, np.inf],
                        ).astype(np.float32)
                for world in self._sim.worlds:
                    control = world.joint_control
                    if enjade_control_mode == "effort":
                        control[:, :2].zero_()
                        control[:, 3:].zero_()
                    elif enjade_joint_io or compiled:
                        if enjade_kp is not None:
                            control[:, 3].fill_(float(enjade_kp))
                        if enjade_kd is not None:
                            control[:, 4].fill_(float(enjade_kd))
                    if compiled and not enjade_joint_io:
                        # The legacy reset graph restores this snapshot, not joint I/O.
                        world.initial_control.copy_(control)
                if enjade_joint_io:
                    self._run = self._sim.capture_run(joint_io=enjade_control_mode)
                elif self._trajectory:
                    self._run = self._sim.capture_run(
                        controller=enjade_controller, record=enjade_record_frames
                    )
                else:
                    self._run = self._sim.capture_run()
                if enjade_joint_io and getattr(self._run, "joint_io", None) is None:
                    raise dependencies.EnJadeDependencyError("EnJade did not bind joint buffers")
                self._io = TensorIO(
                    self._torch,
                    self._sim,
                    self._run,
                    0 if enjade_control_mode == "position" else 2,
                    float(enjade_kp or 0),
                    float(enjade_kd or 0),
                    preserve_control=compiled and enjade_control_mode == "position",
                )
            except (OSError, ImportError) as exc:
                raise dependencies.EnJadeDependencyError(f"{dependencies.HINT} {exc}") from exc
            if enjade_joint_io:
                if not hasattr(self._run, "bind_articulation_reset") or not hasattr(
                    self.model, "link_frames"
                ):
                    raise dependencies.EnJadeDependencyError(
                        "Update EnJade to the articulation reset build"
                    )
                self._art = Articulation(
                    self._torch,
                    self._sim,
                    self._run,
                    self._io,
                    root,
                    enjade_sensors,
                    static_poses=self._fixed_poses,
                )
                self._derived_deformable_sensors = self._art.sensors.nodal
                self._default = self._art.home
                if body_state_required or tracked_body_names is not None:
                    self.get_tracked_body_views()
            else:
                self._default = self._io.views["qpos"][0].cpu().numpy().copy()
        self._import_report = ImportReport(
            self.backend_type,
            (
                ConfigurationField(
                    "dt",
                    float(cfg.dt),
                    self._sim.dt,
                    "exact",
                    (ConfigurationProvenance("engine_readback", "Simulation.dt"),),
                    unit="s",
                ),
                ConfigurationField(
                    "gravity",
                    requested=(0.0, 0.0, -9.81) if cfg.gravity is None else tuple(cfg.gravity),
                    effective=tuple(float(x) for x in self._sim.gravity),
                    difference="exact",
                    unit="m/s^2",
                    frame="world",
                    provenance=(ConfigurationProvenance("engine_readback", "Simulation.gravity"),),
                ),
                ConfigurationField(
                    "actuator_mapping",
                    enjade_control_mode,
                    enjade_control_mode,
                    "exact",
                    (ConfigurationProvenance("adapter_setting", "enjade_control_mode"),),
                ),
                ConfigurationField(
                    "enjade_joint_io",
                    enjade_joint_io,
                    getattr(self._run, "joint_io", None) is not None,
                    "exact",
                    (ConfigurationProvenance("engine_readback", "DeviceRunAlgo.joint_io"),),
                ),
                ConfigurationField(
                    "enjade_fixed_base",
                    not self._floating,
                    not self._floating,
                    "exact",
                    (ConfigurationProvenance("adapter_setting", "enjade_fixed_base"),),
                ),
                *(
                    ConfigurationField(name, reason="No EnJade readback for this field")
                    for name in REPORT_FIELDS
                    if name not in {"gravity", "dt", "actuator_mapping"}
                ),
            ),
            profile=scene.capability_profile if isinstance(scene, SceneCfg) else "default",
        )

    def _check_open(self) -> None:
        if self._closed:
            raise BackendError("EnJade backend is closed")

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
    ) -> PlayRenderPlan:
        """Allow clients to run headless policy evaluation without a renderer."""
        if normalize_play_render_mode(play_render_mode) not in {"none", "auto"}:
            raise NotImplementedError("EnJade supports headless evaluation only")
        return PlayRenderPlan(
            mode="none", headless=True, record_video=False, num_steps=play_steps, output_video=None
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if getattr(self._sim, "viewer", None) is not None:
                self._sim.close_viewer()
            self._derived_deformable_sensors = None
            self._art = None
            del self._io, self._run, self._sim
        if self._composed_scene is not None:
            self._composed_scene.close()
            self._composed_scene = None

    def get_scene_layout(self) -> Any:
        """Return the portable layout when an entity_assets scene was composed."""
        if self._composed_scene is not None:
            return self._composed_scene.layout
        raise NotImplementedError("EnJade native URDF scenes do not expose a composed layout")

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        """Return the bridged MJCF entity's default joint state for UniLab resets."""
        from unisim.scene.entity_state import entity_state_snapshot, selected_state_rows

        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        rows = selected_state_rows(env_ids, self._count)
        qpos = np.broadcast_to(self._default, (self._count, len(self._default))).copy()
        qvel = np.zeros_like(qpos)
        # A prismatic mount has no public root columns; its root state is the
        # fixed world mount, while the lift joint is in owner.joints.
        roots = np.zeros((self._count, 13), dtype=np.float32)
        roots[:, :7] = self._default_mounts[owner.name]
        return entity_state_snapshot(owner, qpos[rows], qvel[rows], roots[rows])

    @property
    def model(self) -> Any:
        self._check_open()
        return self._sim.worlds[0].model

    @property
    def publishes_simulation_errors(self) -> bool:
        return self._recover_world_errors

    @property
    def num_envs(self) -> int:
        return self._count

    @property
    def num_actuators(self) -> int:
        return len(self._names)

    @property
    def num_dof_vel(self) -> int:
        return len(self._names)

    @property
    def capability_flags(self) -> frozenset[BackendCapability]:
        return frozenset(
            {
                BackendCapability.RESET,
                BackendCapability.SELECTED_RESET,
                BackendCapability.STATE_READ,
                *([BackendCapability.STATE_WRITE] if self._art is not None else []),
            }
        )

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        enabled = self._art is not None
        return TensorLifecycleCapabilities(
            sensor_views=enabled,
            tracked_body_views=enabled,
            selected_reset=enabled,
            mask_selected_reset=enabled,
            mask_selected_reset_full_refresh=enabled,
            reset_randomization=enabled,
            device_reset_randomization=enabled,
            packed_reset=enabled,
            packed_scene_reset=enabled and bool(self._io.cloth),
            packed_reset_fields=self.get_dr_capabilities().supported_reset_terms,
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS
            if enabled
            else None,
            execution=self.get_tensor_execution(),
            data_plane=TensorDataPlane.DIRECT,
            torch_devices=("cuda",),
            state_views=True,
            stepping=not self._trajectory,
            state_fields=frozenset({"qpos", "qvel", "ctrl"}),
            stream_event_ownership="Caller Torch stream and EnJade run synchronized before return",
        )

    def bind_packed_reset(self, *, device: Any = None) -> Any:
        """Stage joint, root and randomized field writes on the simulation device."""
        from unisim.backend.packed_reset import PackedResetTransaction

        self._require_device(device)
        return PackedResetTransaction(
            self, device=self._io.device, committed_fields=self._articulation().current
        )

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(len(self._default), self.num_dof_vel + 6 * self._floating)

    def get_actuator_names(self) -> tuple[str, ...]:
        # In a composed MJCF scene, UniLab names actuators from the source
        # model (e.g. ``right_finger1_joint1_actuator``), while EnJade's URDF
        # controller is keyed by joint names. The alias list preserves the
        # source actuator namespace without changing the native control width.
        return self._public_actuator_names or self._names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return self._names

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        """The native articulation has one control and one coordinate per joint."""
        if isinstance(names, (str, bytes)):
            raise TypeError("Expected a sequence of joint names")
        return np.asarray([self._names.index(name) for name in names], dtype=np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_pos_indices(names)

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_pos_indices(names) + (7 if self._floating else 0)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_vel_indices(names) + (6 if self._floating else 0)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_state_qvel_indices(names)

    def get_actuator_ctrl_range(self) -> np.ndarray:
        if self._ctrl_range is not None:
            return self._ctrl_range.copy()
        return np.tile(np.array([-np.inf, np.inf], dtype=np.float32), (self.num_actuators, 1))

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        if names is None:
            return None if self._joint_range is None else self._joint_range.copy()
        indices = self.get_joint_dof_pos_indices(names)
        if self._joint_range is not None:
            return self._joint_range[indices]
        return np.full((len(indices), 2), [-np.inf, np.inf], dtype=np.float32)

    def _build_body_ids(self) -> dict[str, int]:
        model = self.model
        ids = {name: model.body_id(name) for name in model.body_names}
        # Preserve native indices used by contact reports. Composed scenes
        # additionally need distinct layout ids for merged link frames.
        next_id = len(model.bodies)
        if self._composed_scene is not None:
            native = {body.name for body in model.bodies}
            for name in ids:
                if name not in native:
                    ids[name] = next_id
                    next_id += 1
        for name in self._fixed_poses:
            if name not in ids:
                ids[name] = next_id
                next_id += 1
        return ids

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self._body_ids[name] for name in names], dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f"Unknown EnJade body {exc.args[0]!r}") from exc

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self._site_ids[name] for name in names], dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f"Unknown EnJade site {exc.args[0]!r}") from exc

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        # A native MJCF keyframe became the initial joint positions, so the
        # scene's declared keyframe is exactly the default state.
        if self._keyframe_name == name:
            return self._default.copy()
        if self._keyframe_name is None:
            raise NotImplementedError("URDF has no named keyframes")
        raise KeyError(f"EnJade bridged only keyframe {self._keyframe_name!r}, not {name!r}")

    def get_scene_model_file(self) -> str | None:
        return self._file

    def get_default_qpos(self) -> np.ndarray:
        return self._default.copy()

    def get_default_dof_pos(self) -> np.ndarray:
        return self._default[-self.num_actuators :].copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros(self.get_public_state_widths().nv, dtype=np.float32)

    def get_capabilities(self, *, profile: str = "default") -> CapabilityReport:
        report = super().get_capabilities(profile=profile)
        if report.scope.profile != self.get_import_report().profile:
            return report
        flags = {
            "root.fixed": not self._floating,
            "root.free": self._floating,
            "contact.query": self._art is not None and self._contact_supported,
            "reset.state": self._art is not None,
        }
        if self._compiled:
            flags["asset.urdf"] = False
        return replace(
            report,
            declarations=tuple(
                replace(
                    item,
                    support=SupportLevel.EXACT if flags[item.feature] else SupportLevel.UNSUPPORTED,
                    conditions=(),
                    reason="EnJade input, collision geometry and joint I/O configuration",
                )
                if item.feature in flags
                else item
                for item in report.declarations
            ),
        )

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        terms = frozenset(self._art.defaults) if self._art is not None else frozenset()
        return DomainRandomizationCapabilities(
            supported_reset_terms=terms, supports_actuator_gain_masks="kp" in terms
        )

    def _articulation(self) -> Articulation:
        self._check_open()
        if self._art is None:
            raise NotImplementedError("EnJade articulation state requires enjade_joint_io=True")
        return self._art

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if not self._floating or root_body_name != self._articulation().root:
            raise NotImplementedError(f"{root_body_name} is not a floating root")
        return RootStateLayout(tuple(range(7)), tuple(range(6)))

    def get_reset_term_default(self, term: str) -> np.ndarray:
        values = self._articulation().defaults
        if term not in values:
            raise NotImplementedError(f"Unsupported EnJade reset term {term}")
        return values[term][0].cpu().numpy().copy()

    def _current_term(self, term: str) -> np.ndarray:
        result = self._articulation().current[term].cpu().numpy()
        return result[0].copy() if np.all(result == result[:1]) else result.copy()

    def get_gravity(self) -> np.ndarray:
        return self._current_term("gravity")

    def get_body_mass(self) -> np.ndarray:
        return self._current_term("body_mass")

    def get_geom_names(self) -> tuple[str, ...]:
        return self._articulation().names

    def get_geom_body_ids(self) -> np.ndarray:
        return np.arange(len(self.get_geom_names()), dtype=np.int32)

    def get_tracked_body_views(
        self, body_names: Sequence[str] | None = None, device: Any = None
    ) -> TrackedBodyStateViews:
        self._require_device(device)
        art = self._articulation()
        if isinstance(body_names, (str, bytes)):
            raise TypeError("Expected a sequence of body names")
        names = (self._tracked_names or art.links) if body_names is None else tuple(body_names)
        with self._torch.cuda.device(0), self._torch.inference_mode(False), self._torch.no_grad():
            return art.tracked(names)

    def get_sensor_view(self, name: str, device: Any = None) -> Any:
        self._require_device(device)
        if self._art is not None:
            sensors = self._art.sensors
            # Explicitly configured summaries already run in the articulation graph.
            view = sensors.views.get(name)
            if view is not None:
                return view
        derived = self._derived_deformable_sensor(name)
        if derived is not None:
            return derived
        body_field, body_name = parse_tracked_body_sensor(name)
        if body_field is not None:
            if self._art is not None and body_name not in self._art.links:
                matches = [link for link in self._art.links if link.endswith("/" + body_name)]
                if len(matches) == 1:
                    body_name = matches[0]
            return getattr(self.get_tracked_body_views((body_name,), device), body_field)[:, 0]
        raise KeyError(f"Unknown EnJade sensor {name}")

    def get_sensor_names(self) -> tuple[str, ...]:
        """Configured EnJade sensors followed by the derived deformable sensor namespace."""
        authored = tuple(self._art.sensors.views) if self._art is not None else ()
        tracked_names = tuple(self._tracked_names or ())
        # The Manager may request entity-qualified body names from a composed
        # scene. EnJade's native articulation stores local names, so publish
        # both forms in the sensor namespace.
        local_names = tuple(self._art.links) if self._art is not None else ()
        tracked_names = tuple(dict.fromkeys((*tracked_names, *local_names)))
        tracked = tuple(
            f"{prefix}{name}" for name in tracked_names for prefix in TRACKED_BODY_SENSOR_FIELDS
        )
        return (*authored, *tracked, *self._derived_deformable_sensor_names())

    def get_contact_wrench_views(
        self, geom_body: Any = None, device: Any = None
    ) -> ContactWrenchViews:
        self._require_device(device)
        if not self._contact_supported:
            raise NotImplementedError("EnJade contact wrenches require uncompressed mesh contacts")
        with self._torch.cuda.device(0), self._torch.inference_mode(False), self._torch.no_grad():
            return self._articulation().contacts(geom_body)

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        self._write(env_indices, qpos, qvel, randomization, False)
        return None

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict | None:
        self._write(reset_mask, qpos, qvel, randomization, True)
        return None

    def _write(self, ids: Any, qpos: Any, qvel: Any, randomization: Any, masked: bool) -> None:
        art = self._articulation()
        with self._torch.cuda.device(0), self._torch.inference_mode(False), self._torch.no_grad():
            art.write(ids, qpos, qvel, randomization, masked)
            self._finish()

    def _require_device(self, device: Any | None) -> None:
        self._check_open()
        if device is not None:
            target = self._torch.device(device)
            if target.type == "cuda" and target.index is None:
                target = self._torch.device("cuda", self._torch.cuda.current_device())
            if target != self._io.device:
                raise ValueError(f"Expected {self._io.device}")

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        self._require_device(device)
        selected = (fields,) if isinstance(fields, str) else fields
        views = self._art.views if self._art is not None else self._io.views
        if selected is None:
            return dict(views)
        if set(selected) - views.keys():
            raise NotImplementedError(f"Unsupported EnJade state fields: {selected}")
        return {k: views[k] for k in selected}

    def get_deformable_names(self) -> tuple[str, ...]:
        self._check_open()
        return tuple(self._io.cloth)

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        """Return live CUDA positions and velocities of a named cloth or solid."""
        self._require_device(device)
        return dict(self._io.cloth[name])

    def _finish(self, *, stepping: bool = False) -> dict | None:
        status = self._run.result()
        if status["error"]:
            if not stepping or not self._recover_world_errors:
                raise BackendError(f"EnJade device run failed: {status}")
            clocks = status.get("worlds", [status])
            codes = [clock["error"] for clock in clocks]
            # Only numerical rejections are local. Capacity, recording and unknown
            # failures require operator intervention, even on independent clocks.
            if (
                len(clocks) != self.num_envs
                or (self.num_envs > 1 and not self._run.independent)
                or status["error"] & ~(2 | 16 | 32)
                or int(np.bitwise_or.reduce(codes)) != status["error"]
            ):
                raise BackendError(f"EnJade device run failed: {status}")
            # Never publish the rejected state. reset_default also verifies the
            # reset via a strict _finish and refreshes all bound tensor views.
            self.reset_default(np.flatnonzero(codes))
            return {
                key: self._torch.tensor(
                    [clock[field] for clock in clocks],
                    device=self._io.device,
                    dtype=self._torch.int32,
                )
                for key, field in (("simulation_error", "error"), ("failed_frame", "failed_frame"))
            }
        self._io.refresh()
        if self._art is not None:
            self._art.refresh()
        self._publish_deformable_sensors()
        return None

    def set_pre_step_control(self, fn: PreStepControlFn | None) -> None:
        if fn is not None:
            raise NotImplementedError("EnJade graph stepping cannot run host control callbacks")

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
        self._check_open()
        if self._trajectory:
            raise BackendError("Bound controller owns commands, use step_trajectory")
        steps = _positive(nsteps, "nsteps")
        with self._torch.cuda.device(0):
            self._io.upload(ctrl)
            self._run.launch(steps)
            return self._finish(stepping=True)

    def get_native_state(self) -> dict[str, Any]:
        """Snapshot native vertex positions, affine poses and joint triples on CUDA."""
        self._check_open()
        return self._io.native_state(self._sim.worlds)

    def get_trajectory_records(self) -> tuple[Any, ...]:
        """Borrow native recordings for a bound controller, valid until close."""
        self._check_open()
        if not self._trajectory:
            raise BackendError("No bound controller")
        return tuple(self._run.records)

    def step_trajectory(self, nsteps: int, *, active: Sequence[bool] | None = None) -> dict | None:
        """Run the bound controller on selected independent clocks."""
        self._check_open()
        if not self._trajectory:
            raise BackendError("No bound controller")
        return self._advance_selected(_positive(nsteps, "nsteps"), active)

    def step_joint_commands(
        self, commands: Any, *, active: Sequence[bool] | None = None
    ) -> dict | None:
        """Advance one frame with complete native position/velocity/feedforward/PD commands."""
        self._check_open()
        if self._trajectory:
            raise BackendError("Bound controller owns commands, use step_trajectory")
        if commands is None:
            raise ValueError("Expected joint commands")
        return self._advance_selected(1, active, commands)

    def _advance_selected(
        self, count: int, active: Sequence[bool] | None, commands: Any = None
    ) -> dict | None:
        steps: int | list[int] = count
        if active is not None:
            if len(active) != self.num_envs or not all(isinstance(x, bool) for x in active):
                raise ValueError("Expected one bool per world")
            if not any(active):
                return None
            if not all(active):
                if not self._run.independent:
                    raise BackendError("Partial stepping requires independent clocks")
                steps = [count if x else 0 for x in active]
        with self._torch.cuda.device(0):
            if commands is not None:
                self._io.upload_commands(commands, active)
            self._run.launch(steps)
            return self._finish(stepping=True)

    def reset_default(
        self, env_ids: Sequence[int] | np.ndarray | None = None, *, mask: Any = None
    ) -> None:
        """Restore selected initial episodes in place, including cloth and controller targets."""
        self._check_open()
        with self._torch.cuda.device(0):
            if mask is not None:
                torch = self._torch
                if (
                    env_ids is not None
                    or not isinstance(mask, torch.Tensor)
                    or mask.device != self._io.device
                    or mask.dtype != torch.bool
                    or mask.shape != (self.num_envs,)
                    or not mask.is_contiguous()
                ):
                    raise ValueError(
                        "Provide only a contiguous CUDA bool mask of shape (num_envs,)"
                    )
                self._io.mask.copy_(mask)
                torch.cuda.current_stream(self._io.device).synchronize()
                self._run.reset(mask=self._run.reset_mask)
            else:
                ids = None if env_ids is None else self._validate_env_ids(env_ids)
                self._run.reset(env_ids=ids)
                if self._art is not None:
                    mask = self._torch.ones(
                        self.num_envs, dtype=self._torch.bool, device=self._io.device
                    )
                    if ids is not None:
                        mask.zero_()
                        mask[self._torch.as_tensor(ids, device=self._io.device)] = True
            self._finish()
            if self._art is not None:
                self._art.restore(mask)

    def _host_reset_default(self, env_ids: np.ndarray | None = None) -> None:
        self.reset_default(env_ids)

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        self.reset_default(env_ids)
