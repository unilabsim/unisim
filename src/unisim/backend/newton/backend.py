"""Newton 1.5.1 adapter implementing the host-NumPy SimBackend profile.

All Newton/Warp transfers happen at explicit materialize, step, or set_state
barriers. Public getters return stable NumPy cache views and never inspect
MuJoCo's CPU data object. GPU execution is not bitwise deterministic; callers
and tests must use numerical tolerances.
"""

from __future__ import annotations

import gc
import logging
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np

from unisim.backend.base import (
    BodyPairContactBatch,
    BodyPairContactData,
    CameraCfg,
    DebugOverlayGetter,
    PhysicsStateLayout,
    PlayCapabilities,
    PlayRenderPlan,
    PublicStateWidths,
    RenderClosedError,
    RootStateLayout,
    SelectedResetPublication,
    SensorReadFn,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TensorRuntimeDiagnostic,
    TrackedBodyStateViews,
    normalize_play_render_mode,
)
from unisim.backend.playback import (
    run_offline_snapshot_playback,
    validate_offline_visual_model,
)
from unisim.capabilities.declarations import CapabilityReport
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.dr.types import (
    RESET_TERM_BODY_INERTIA,
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    TensorResetRandomizationPayload,
    _validate_reset_term,
    validate_tensor_reset_payload,
)
from unisim.scene import SceneCfg, require_scene_composition_support
from unisim.scene.deformables import _positive
from unisim.scene.entities import SceneResetRequest
from unisim.scene.entity_state import (
    entity_state_snapshot,
    prepare_scene_reset,
    selected_state_rows,
)
from unisim.scene.layout import CompiledSceneLayout
from unisim.utils.math import (
    np_quat_apply,
    np_quat_apply_inverse,
    np_quat_mul,
)

from .capacity import calibrate_capacity, validate_capacity_limits
from .coupled_deformable import CoupledDeformables
from .dependencies import (
    load_newton_dependencies,
    newton_render_dependencies_available,
    require_newton_render_dependencies,
    require_newton_viser_dependencies,
)
from .materialization import (
    NewtonSensorPlan,
    audit_newton_model,
    audit_newton_variant_model,
    build_assigned_world_builder,
    build_source_builder,
    compute_body_pair_contact_aggregates,
    compute_contact_found_flags,
    scan_newton_model_metadata,
    validate_newton_portable_metadata,
    validate_newton_variant_sources,
)
from .playback import (
    MAX_RENDER_WORLDS,
    MUJOCO_SNAPSHOT_RENDERER,
    NEWTON_NATIVE_RENDERER,
    display_available,
    run_newton_native_playback,
)
from .runtime import get_bound_newton_process_device

_WORLD_Z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
_NEWTON_DEFAULT_GROUND_COLOR = (0.125, 0.125, 0.15)
_GRAPH_CAPTURE_MIN_DRIVER = (12, 4)
_VECTORIZED_BODY_PAIR_CONTACT_MIN_PLANS = 8


@dataclass(frozen=True)
class _NewtonEntityRuntime:
    """Cold-path binding from one public entity to a Newton articulation view."""

    view: Any
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    view_body_indices: np.ndarray


def _cuda_graph_eligibility(warp: Any, device: Any) -> tuple[bool, str | None]:
    """Return the cold-path CUDA graph decision and a fallback diagnostic."""
    if not bool(device.is_cuda):
        return False, "active Warp device is not CUDA"

    try:
        driver_version = warp.get_cuda_driver_version()
    except Exception as exc:
        return False, f"CUDA driver query failed: {type(exc).__name__}: {exc}"
    if driver_version is None:
        return False, "CUDA driver version is unavailable"

    try:
        mempool_enabled = bool(warp.is_mempool_enabled(device))
    except Exception as exc:
        return False, f"CUDA mempool query failed: {type(exc).__name__}: {exc}"

    reasons: list[str] = []
    if tuple(driver_version) < _GRAPH_CAPTURE_MIN_DRIVER:
        reasons.append(f"CUDA driver {driver_version[0]}.{driver_version[1]} is older than 12.4")
    if not mempool_enabled:
        reasons.append("CUDA mempool is disabled")
    if reasons:
        return False, "; ".join(reasons)
    return True, None


logger = logging.getLogger(__name__)


def _prepare_newton_render_floor(builder: Any, newton: Any) -> bool:
    """Make authored world planes visible and report whether one exists.

    Newton's MJCF importer treats unclassified geoms as collision shapes.  If
    the imported model also contains visual meshes, those planes intentionally
    omit ``ShapeFlags.VISIBLE`` and therefore disappear in ``ViewerGL``.  The
    floor is a scene-level visual concern, so expose existing static planes
    without changing their collision behavior.  A separate, non-colliding
    floor is added by :meth:`NewtonBackend.materialize` when the scene has no
    static plane at all.
    """
    shape_types = getattr(builder, "shape_type", None)
    shape_bodies = getattr(builder, "shape_body", None)
    shape_flags = getattr(builder, "shape_flags", None)
    shape_colors = getattr(builder, "shape_color", None)
    if shape_types is None or shape_bodies is None or shape_flags is None:
        return False
    plane_type = getattr(getattr(newton, "GeoType", None), "PLANE", None)
    if plane_type is None:
        return False
    visible_flag = int(getattr(getattr(newton, "ShapeFlags", None), "VISIBLE", 1))
    plane_value = int(plane_type)
    has_plane = False
    for index, (shape_type, body) in enumerate(zip(shape_types, shape_bodies, strict=True)):
        if int(shape_type) != plane_value or int(body) != -1:
            continue
        has_plane = True
        if index < len(shape_flags) and not (int(shape_flags[index]) & visible_flag):
            shape_flags[index] = int(shape_flags[index]) | visible_flag
            # Collision-only planes have no visual material in Newton's
            # importer.  Use the same dark color as ``add_ground_plane`` so
            # an authored MJCF floor gets Newton's default appearance.
            if shape_colors is not None and index < len(shape_colors):
                shape_colors[index] = _NEWTON_DEFAULT_GROUND_COLOR
    return has_plane


def _add_newton_render_floor(builder: Any) -> None:
    """Add Newton's default-colored floor as a visual-only global shape."""
    cfg = builder.default_shape_cfg.copy()
    cfg.is_visible = True
    cfg.has_shape_collision = False
    cfg.has_particle_collision = False
    builder.add_ground_plane(cfg=cfg)


class NewtonBackend(SimBackend):
    """In-process Newton/SolverMuJoCo adapter with explicit device placement."""

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        base_name: str | None = None,
        device: str | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        capacity_check_steps: int = 1,
        use_cuda_graph: bool = False,
        deferred_contact_publication: bool = False,
        deformable_iterations: int = 10,
        deformable_contact_radius: float = 0.001,
        deformable_contact_margin: float = 0.05,
        **unexpected_kwargs: Any,
    ) -> None:
        require_scene_composition_support(scene, "newton")
        if unexpected_kwargs:
            names = ", ".join(sorted(unexpected_kwargs))
            raise TypeError(f"NewtonBackend does not accept backend options: {names}")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        if float(sim_dt) <= 0.0:
            raise ValueError(f"sim_dt must be positive, got {sim_dt!r}")
        if not isinstance(use_cuda_graph, bool):
            raise TypeError(
                f"NewtonBackend use_cuda_graph must be bool, got {type(use_cuda_graph).__name__}"
            )
        if not isinstance(deferred_contact_publication, bool):
            raise TypeError(
                "NewtonBackend deferred_contact_publication must be bool, got "
                f"{type(deferred_contact_publication).__name__}"
            )
        self._nconmax = self._capacity(nconmax, "nconmax", 512)
        self._njmax = self._capacity(njmax, "njmax", 512)
        self._capacity_check_steps = self._capacity(capacity_check_steps, "capacity_check_steps", 1)
        self._use_cuda_graph = use_cuda_graph
        self._deferred_contact_publication = deferred_contact_publication
        self._cuda_graphs: tuple[Any, Any] | None = None
        self._cuda_graph_input_states: tuple[Any, Any] | None = None
        self._cuda_graph_enabled = False
        self._cuda_graph_disable_reason: str | None = (
            "CUDA graph use was not requested"
            if not use_cuda_graph
            else "CUDA graph capture has not been initialized"
        )

        self._deps = load_newton_dependencies()
        selected_device = device or get_bound_newton_process_device()
        if selected_device is None:
            raise ValueError(
                "newton requires explicit device placement; pass newton_device='cuda:N' "
                "or call configure_backend_process_device before construction"
            )
        self._deps.warp.set_device(str(selected_device))
        resolved = self._deps.warp.get_device()
        if not bool(resolved.is_cuda):
            raise RuntimeError(f"newton backend requires a CUDA Warp device, got {resolved!s}")

        self.backend_type = "newton"
        self._pre_step_control_fn = None
        self._num_envs = num_envs
        self._sim_dt = float(sim_dt)
        self._device = str(resolved)
        self._coupled_deformables: CoupledDeformables | None = None
        if scene.deformable_meshes:
            iterations = self._capacity(deformable_iterations, "deformable_iterations", 10)
            radius = _positive(deformable_contact_radius, "deformable_contact_radius")
            margin = _positive(deformable_contact_margin, "deformable_contact_margin")
            if margin < 2 * radius:
                raise ValueError("deformable_contact_margin must cover twice contact radius")
            self._coupled_deformables = CoupledDeformables(
                scene.deformable_meshes,
                num_envs,
                self._deps.newton,
                self._deps.warp,
                self._device,
                iterations=iterations,
                radius=radius,
                margin=margin,
            )
        self._composed_scene: Any = None
        self._entity_layout: CompiledSceneLayout | None = None
        self._variant_metadata: tuple[Any, ...] | None = None
        self._variant_assignment: np.ndarray | None = None
        self._source_builders: tuple[Any, ...] | None = None
        self._entity_runtimes: dict[str, _NewtonEntityRuntime] = {}
        self._entity_faulted = False
        self._portable_mode = bool(scene.entity_assets)
        if self._portable_mode:
            from unisim.scene.mjcf_compiler import compose_scene

            composed = compose_scene(
                scene,
                num_envs,
                sim_dt,
                preserve_physical_kinematic_free_joint=True,
            )
            try:
                variant_plan = composed.variant_plan
                variant_files = (
                    tuple(item.model_file for item in variant_plan.variants)
                    if variant_plan is not None
                    else (composed.model_file,)
                )
                metadata = tuple(
                    scan_newton_model_metadata(
                        self._deps.mujoco, SceneCfg(model_file=str(model_file))
                    )
                    for model_file in variant_files
                )
                validate_newton_portable_metadata(metadata, composed.layout)
            except BaseException:
                composed.close()
                raise
            self._composed_scene = composed
            self._entity_layout = composed.layout
            self._variant_metadata = metadata
            self._variant_assignment = (
                np.asarray(variant_plan.assignment, dtype=np.int32).copy()
                if variant_plan is not None
                else np.zeros((num_envs,), dtype=np.int32)
            )
            self._metadata = metadata[0]
            self._scene_visual_model_file = variant_files[0]
            self._scene_cleanup_handle = None
            primary = next(
                (
                    index
                    for index, entity in enumerate(composed.layout.entities)
                    if entity.has_public_root_state
                ),
                0,
            )
            primary_entity = composed.layout.entities[primary]
            self._primary_entity_name = primary_entity.name
            authored_root_name = f"{primary_entity.name}/{primary_entity.root_body}"
        else:
            self._scene_visual_model_file = str(scene.visual_model_file or scene.model_file)
            self._metadata = scan_newton_model_metadata(self._deps.mujoco, scene)
            if not self._metadata.root_qpos_dim:
                raise NotImplementedError(
                    "newton backend currently requires a free root joint for the "
                    "SimBackend state contract"
                )
            self._scene_cleanup_handle = self._metadata.cleanup_handle
            self._variant_metadata = (self._metadata,)
            self._variant_assignment = np.zeros((num_envs,), dtype=np.int32)
            authored_root_name = str(
                next((name for name in self._metadata.body_names[1:] if name), None)
            )
            self._primary_entity_name = str(authored_root_name)
        if base_name is not None and base_name != authored_root_name:
            raise ValueError(
                f"newton base_name must identify the authored free root body {authored_root_name!r}"
            )
        self._base_name = base_name or authored_root_name
        self._body_names = self._metadata.body_names[1:]
        self._body_ids = {name: index for index, name in enumerate(self._body_names) if name}
        if self._base_name not in self._body_ids:
            raise ValueError(f"Base body {self._base_name!r} not found in newton model")
        self._base_body_id = self._body_ids[self._base_name]
        self._joint_ids = dict(
            zip(self._metadata.joint_names, range(len(self._metadata.joint_names)))
        )
        self._keyframes = dict(self._metadata.keyframes)
        self._sensor_slots: dict[str, tuple[int, int]] = {}
        address = 0
        for sensor_plan in self._metadata.sensor_plans:
            self._sensor_slots[sensor_plan.name] = (address, sensor_plan.dim)
            address += sensor_plan.dim

        # Engine objects are created by materialize() on the first state
        # access (``_require_state``); they stay None until then, so they are
        # annotated Any rather than carrying an uncheckable Optional engine
        # type.
        self._model: Any = None
        self._solver: Any = None
        self._state: Any = None
        self._state_out: Any = None
        self._control: Any = None
        self._contacts: Any = None
        self._view: Any = None
        self._tensor_qpos: Any = None
        self._tensor_qvel: Any = None
        self._tensor_ctrl: Any = None
        self._tensor_state_stale = False
        self._tensor_body_state_stale = False
        self._tensor_body_pos: Any = None
        self._tensor_body_quat: Any = None
        self._tensor_body_lin_vel: Any = None
        self._tensor_body_ang_vel: Any = None
        self._tensor_body_ipos: Any = None
        self._tensor_sensor_views: dict[str, Any] = {}
        self._tensor_contacts_stale = True
        self._tensor_contacts_allow_decode = True
        self._tensor_bound_contact_plans: list[NewtonSensorPlan] = []
        self._tensor_contact_shape_world: Any = None
        self._tensor_contact_shape_body: Any = None
        self._tensor_contact_ordinals: Any = None
        self._tensor_contact_execution_stream: Any = None
        self._tensor_contact_pairs: dict[str, tuple[Any, Any]] = {}
        self._tensor_contact_body_pairs: dict[str, tuple[Any, Any]] = {}
        self._tensor_contact_host_dirty: dict[str, Any] = {}
        self._tensor_body_pair_contact_plans: tuple[Any, ...] = ()
        self._tensor_body_pair_contact_a: Any = None
        self._tensor_body_pair_contact_keys: Any = None
        self._tensor_body_pair_contact_groups: Any = None
        self._tensor_body_pair_contact_group_a: Any = None
        self._tensor_body_pair_contact_group_b: Any = None
        self._tensor_body_pair_contact_stride: int = 1
        self._tensor_body_pair_contact_count: Any = None
        self._tensor_body_pair_contact_position: Any = None
        self._tensor_body_pair_contact_position_b: Any = None
        self._tensor_body_pair_contact_force: Any = None
        self._tensor_body_pair_contact_plan_count: Any = None
        self._tensor_body_pair_contact_plan_position: Any = None
        self._tensor_body_pair_contact_plan_position_b: Any = None
        self._tensor_body_pair_contact_plan_force: Any = None
        self._tensor_body_pair_contact_batches: dict[tuple[str, ...], BodyPairContactBatch] = {}
        self._tensor_tracked_body_views: dict[
            tuple[str, ...], tuple[Any, TrackedBodyStateViews]
        ] = {}
        self._tensor_sensor_constants: dict[str, tuple[Any, Any]] = {}
        self._tensor_root_ipos: Any = None
        self._tensor_raw_quat_indices: Any = None
        self._tensor_control_q_indices: Any = None
        self._tensor_control_qd_indices: Any = None
        self._tensor_control_q_staging: Any = None
        self._tensor_control_qd_staging: Any = None
        self._public_to_native_actuator_rows: np.ndarray | None = None
        self._tensor_portable_indices: dict[str, dict[str, Any]] | None = None
        self._tensor_portable_q_complete = False
        self._tensor_portable_v_complete = False
        self._tensor_reset_full_qpos: Any = None
        self._tensor_reset_full_qvel: Any = None
        self._tensor_reset_raw_qpos: Any = None
        self._tensor_reset_raw_qvel: Any = None
        self._tensor_reset_mask: Any = None
        self._tensor_reset_solver_mask: Any = None
        self._tensor_body_f_perm: Any = None
        self._tensor_body_f_inject: Any = None
        self._tensor_body_f_armed = False
        self._shape_world: np.ndarray | None = None
        self._shape_body: np.ndarray | None = None
        self._contact_sensor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._contact_sensor_body_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._playback_model_validated = False
        self._portable_playback_models_validated: set[int] = set()
        self._viewer: Any | None = None
        self._renderer_kind: str | None = None
        self._render_config: tuple[str, bool, bool] | None = None
        self._viser_kwargs: dict[str, Any] | None = None
        self._closed = False

        nbody = len(self._body_names)
        self._qpos_cache = np.zeros((num_envs, self._metadata.nq), dtype=np.float32)
        self._qvel_cache = np.zeros((num_envs, self._metadata.nv), dtype=np.float32)
        self._body_pos_cache = np.zeros((num_envs, nbody, 3), dtype=np.float32)
        self._body_quat_cache = np.zeros((num_envs, nbody, 4), dtype=np.float32)
        self._body_lin_vel_cache = np.zeros((num_envs, nbody, 3), dtype=np.float32)
        self._body_ang_vel_cache = np.zeros((num_envs, nbody, 3), dtype=np.float32)
        assert self._variant_metadata is not None
        assert self._variant_assignment is not None
        selected_metadata = tuple(
            self._variant_metadata[int(variant)] for variant in self._variant_assignment
        )
        self._body_ipos_cache = np.stack([item.body_ipos[1:] for item in selected_metadata]).astype(
            np.float32, copy=False
        )
        self._body_mass_cache = np.stack([item.body_mass[1:] for item in selected_metadata]).astype(
            np.float32, copy=False
        )
        self._control_cache = np.zeros((num_envs, self._metadata.nu), dtype=np.float32)
        self._control_q_cache = np.zeros((num_envs, self._metadata.nq), dtype=np.float32)
        self._control_qd_cache = np.zeros((num_envs, self._metadata.nv), dtype=np.float32)
        self._sensor_cache = np.zeros((num_envs, address), dtype=np.float32)
        self._previous_site_velocity: dict[str, np.ndarray] = {}
        self._time_cache = np.zeros((num_envs,), dtype=np.float32)

    @staticmethod
    def _capacity(value: int | None, name: str, default: int) -> int:
        resolved = default if value is None else value
        validate_capacity_limits(
            nconmax=resolved if name == "nconmax" else 1,
            njmax=resolved if name != "nconmax" else 1,
        )
        return int(resolved)

    def cleanup_scene_assets(self) -> None:
        composed = self._composed_scene
        # A materialized portable model no longer reads the generated MJCF, but
        # ``get_playback_model`` returns that path throughout the backend
        # lifetime. Failed construction has no native model and must release
        # immediately; ``close()`` marks the backend closed before cleanup.
        model = getattr(self, "_model", None)
        closed = getattr(self, "_closed", False)
        if composed is not None and (model is None or closed):
            composed.close()
            self._composed_scene = None
        super().cleanup_scene_assets()

    def _require_state(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"newton backend is closed; cannot run {operation}")
        if self._entity_faulted:
            raise RuntimeError("newton backend is faulted after native submission; reconstruct it")
        self.materialize()

    def materialize(self) -> None:
        if self._model is not None:
            return
        newton = self._deps.newton
        previous_layout = bool(newton.use_coord_layout_targets)
        newton.use_coord_layout_targets = True
        try:
            if self._portable_mode:
                assert self._variant_metadata is not None
                assert self._variant_assignment is not None
                source_builders = tuple(
                    build_source_builder(
                        newton,
                        item.source_model_file,
                        item.gravity,
                        metadata=item,
                        layout=self._entity_layout,
                    )
                    for item in self._variant_metadata
                )
                validate_newton_variant_sources(source_builders, self._variant_metadata)
                has_authored_floor = all(
                    _prepare_newton_render_floor(item, newton) for item in source_builders
                )
                if self._coupled_deformables is not None:
                    for source in source_builders:
                        self._coupled_deformables.augment_template(source)
                builder = build_assigned_world_builder(
                    newton,
                    source_builders,
                    self._variant_metadata,
                    self._variant_assignment,
                )
                self._source_builders = source_builders
            else:
                template = build_source_builder(
                    newton,
                    self._metadata.source_model_file,
                    self._metadata.gravity,
                    metadata=self._metadata,
                )
                has_authored_floor = _prepare_newton_render_floor(template, newton)
                if self._coupled_deformables is not None:
                    self._coupled_deformables.augment_template(template)
                builder = newton.ModelBuilder()
                builder.replicate(template, self._num_envs)
            if not has_authored_floor:
                _add_newton_render_floor(builder)
            if self._coupled_deformables is not None:
                builder.color(include_bending=True)
            self._model = builder.finalize(device=self._device)
        finally:
            newton.use_coord_layout_targets = previous_layout
            self.cleanup_scene_assets()

        if self._portable_mode:
            assert self._variant_metadata is not None
            assert self._variant_assignment is not None
            assert self._source_builders is not None
            assert self._entity_layout is not None
            audit_newton_variant_model(
                self._model,
                self._variant_metadata,
                self._source_builders,
                self._variant_assignment,
                self._entity_layout,
            )
        else:
            audit_newton_model(self._model, self._metadata, self._num_envs)
        if self._portable_mode:
            self._assign_portable_model_defaults()

        def create_rigid_solver(model: Any) -> Any:
            return newton.solvers.SolverMuJoCo(
                model,
                separate_worlds=True,
                nconmax=self._nconmax,
                njmax=self._njmax,
                solver="newton",
                integrator="implicitfast",
                use_mujoco_cpu=False,
                use_mujoco_contacts=True,
                update_data_interval=1,
            )

        if self._coupled_deformables is None:
            self._solver = create_rigid_solver(self._model)
        else:
            self._solver = self._coupled_deformables.create_solver(self._model, create_rigid_solver)
        actual_nconmax = int(self._solver.mjw_data.naconmax)
        actual_njmax = int(self._solver.mjw_data.njmax)
        if actual_nconmax < self._nconmax or actual_njmax < self._njmax:
            raise RuntimeError(
                "Newton compiled solver capacity below the requested explicit limit: "
                f"requested nconmax/njmax={self._nconmax}/{self._njmax}, "
                f"compiled {actual_nconmax}/{actual_njmax}"
            )
        # SolverMuJoCo may raise a requested capacity to the initial-state
        # requirement. Track the effective limits so every later check covers
        # the actual allocation and cannot miss a runtime truncation.
        self._nconmax = actual_nconmax
        self._njmax = actual_njmax
        if self._portable_mode:
            assert self._entity_layout is not None
            self._bind_entity_runtimes(self._entity_layout)
        else:
            self._view = newton.selection.ArticulationView(self._model, "*")
            if int(self._view.count_per_world) != 1:
                raise NotImplementedError(
                    "newton backend requires exactly one articulation per replicated world"
                )
        self._state = self._model.state()
        self._state_out = self._model.state()
        self._control = self._model.control()
        self._tensor_bind_control_view()
        # Persistent generalized-force injection buffer. CUDA graphs capture a
        # per-substep copy from this fixed address, so it must exist before
        # capture and must never be replaced (only assigned into).
        self._tensor_body_f_inject = self._deps.warp.zeros(
            int(self._model.body_count),
            dtype=self._deps.warp.spatial_vector,
            device=self._device,
        )
        body_pair_contacts = any(
            plan.kind == "body_pair_contact" for plan in self._metadata.sensor_plans
        )
        self._contacts = newton.Contacts(
            self._solver.get_max_contact_count(),
            0,
            device=self._device,
            requested_attributes={"force"} if body_pair_contacts else None,
        )
        self._shape_world = np.asarray(self._model.shape_world.numpy(), dtype=np.int64)
        self._shape_body = np.asarray(self._model.shape_body.numpy(), dtype=np.int64)
        self._contact_sensor_pairs = self._resolve_contact_sensor_pairs()
        self._contact_sensor_body_pairs = self._resolve_body_pair_contact_sensors()
        self._tensor_bind_contact_mappings()
        newton.eval_fk(self._model, self._state.joint_q, self._state.joint_qd, self._state)
        self._refresh_host_cache()
        calibrate_capacity(
            self._advance_capacity_probe,
            nconmax=self._nconmax,
            njmax=self._njmax,
            sample_steps=self._capacity_check_steps,
            context="Newton representative materialization rollout",
        )
        self._state = self._model.state()
        self._state_out = self._model.state()
        if self._coupled_deformables is not None:
            self._coupled_deformables.bind_state(self._state, self._state_out)
        self._reset_native_solver()
        newton.eval_fk(self._model, self._state.joint_q, self._state.joint_qd, self._state)
        self._refresh_host_cache()
        if self._use_cuda_graph:
            self._initialize_cuda_graphs()

    def _bind_entity_runtimes(self, layout: CompiledSceneLayout) -> None:
        """Bind one public entity to one native articulation view on the cold path."""
        runtimes: dict[str, _NewtonEntityRuntime] = {}
        for entity in layout.entities:
            pattern = "*" if len(layout.entities) == 1 else f"*/{entity.name}/{entity.root_body}"
            view = self._deps.newton.selection.ArticulationView(self._model, pattern)
            if int(view.count) != self._num_envs or int(view.count_per_world) != 1:
                raise RuntimeError(
                    f"newton entity {entity.name!r} does not own one articulation per world"
                )
            qpos_indices = np.asarray(entity.qpos_indices, dtype=np.intp)
            qvel_indices = np.asarray(entity.qvel_indices, dtype=np.intp)
            if int(view.joint_coord_count) != qpos_indices.size:
                raise RuntimeError(
                    f"newton entity {entity.name!r} qpos width differs from the public layout"
                )
            if int(view.joint_dof_count) != qvel_indices.size:
                raise RuntimeError(
                    f"newton entity {entity.name!r} qvel width differs from the public layout"
                )
            labels = tuple(str(label) for label in view.body_labels)
            native_slots: list[int] = []
            for local_name, public_body_id in zip(entity.body_names, entity.body_ids, strict=True):
                suffix = f"/{entity.name}/{local_name}"
                matches = [index for index, label in enumerate(labels) if label.endswith(suffix)]
                if len(matches) != 1:
                    raise RuntimeError(
                        f"newton entity {entity.name!r} body {local_name!r} is not uniquely "
                        f"represented by its articulation view"
                    )
                native_slots.append(matches[0])
            if len(native_slots) != int(view.link_count):
                raise RuntimeError(
                    f"newton entity {entity.name!r} body count differs from its view"
                )
            runtimes[entity.name] = _NewtonEntityRuntime(
                view=view,
                qpos_indices=qpos_indices,
                qvel_indices=qvel_indices,
                view_body_indices=np.asarray(native_slots, dtype=np.intp),
            )
        if not runtimes:
            raise RuntimeError("newton portable scene contains no physical entities")
        self._entity_runtimes = runtimes
        self._view = next(iter(runtimes.values())).view

    def _assign_portable_model_defaults(self) -> None:
        """Materialize per-world authored defaults into the native model."""
        assert self._entity_layout is not None
        assert self._variant_metadata is not None
        assert self._variant_assignment is not None
        selected_defaults = np.stack([item.default_qpos for item in self._variant_metadata])[
            self._variant_assignment
        ]
        raw_qpos = np.zeros((self._num_envs, self._entity_layout.nq), dtype=np.float32)
        for entity in self._entity_layout.entities:
            columns = np.asarray(entity.qpos_indices, dtype=np.intp)
            if columns.size == 0:
                continue
            values = np.ascontiguousarray(selected_defaults[:, columns])
            if entity.has_public_root_state and not entity.root_joints:
                values[:, 3:7] = self._wxyz_to_xyzw(values[:, 3:7])
            raw_qpos[:, columns] = values
            # A composite floating base carries its terminal ball (the root
            # orientation columns) in ``root_joints``; the same raw xyzw seeding
            # applies there.
            for joint in (*entity.joints, *entity.root_joints):
                if joint.kind != "ball":
                    continue
                qpos_adr = joint.qpos_indices[0]
                raw_qpos[:, qpos_adr : qpos_adr + 4] = self._wxyz_to_xyzw(
                    raw_qpos[:, qpos_adr : qpos_adr + 4]
                )
        self._model.joint_q.assign(np.ascontiguousarray(raw_qpos.reshape(-1)))

    def _disable_cuda_graphs(self, reason: str) -> None:
        """Select eager execution and release captured graph references."""
        self._cuda_graph_enabled = False
        self._cuda_graphs = None
        self._cuda_graph_input_states = None
        self._cuda_graph_disable_reason = reason

    def _initialize_cuda_graphs(self) -> None:
        """Capture both Newton state-buffer transitions, or retain eager steps."""
        self._disable_cuda_graphs("CUDA graph capture has not been initialized")
        device = self._deps.warp.get_device()
        eligible, reason = _cuda_graph_eligibility(self._deps.warp, device)
        if not eligible:
            assert reason is not None
            self._cuda_graph_disable_reason = reason
            warnings.warn(
                f"newton CUDA graphs disabled; using eager execution: {reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        try:
            # Compile both transition directions before capture. Lazy Newton and
            # MJWarp kernels or allocations cannot be introduced inside a graph.
            warmup_ctrl = np.zeros((self._num_envs, self.num_actuators), dtype=np.float32)
            for _ in range(2):
                self._physics_substep(warmup_ctrl)
            self._deps.warp.synchronize_device(self._device)

            state_a = self._state
            state_b = self._state_out
            gc_enabled = gc.isenabled()
            gc.disable()
            try:
                with self._deps.warp.ScopedDevice(device):
                    with self._deps.warp.ScopedCapture() as capture_ab:
                        state_a.clear_forces()
                        self._deps.warp.copy(state_a.body_f, self._tensor_body_f_inject)
                        self._solve_step(state_a, state_b, capturing=True)
                    with self._deps.warp.ScopedCapture() as capture_ba:
                        state_b.clear_forces()
                        self._deps.warp.copy(state_b.body_f, self._tensor_body_f_inject)
                        self._solve_step(state_b, state_a, capturing=True)
            finally:
                if gc_enabled:
                    gc.enable()
            graphs = (capture_ab.graph, capture_ba.graph)
        except Exception as exc:
            reason = f"capture failed: {type(exc).__name__}: {exc}"
            self._disable_cuda_graphs(reason)
            warnings.warn(
                f"newton CUDA graphs disabled; using eager execution: {reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        self._cuda_graphs = graphs
        self._cuda_graph_input_states = (state_a, state_b)
        self._cuda_graph_enabled = True
        self._cuda_graph_disable_reason = None

        # Warmup advanced the simulation. Restore the explicit initial state
        # without replacing either State object, so captured pointers stay valid.
        self._reset_native_solver()
        self._deps.newton.eval_fk(
            self._model, self._state.joint_q, self._state.joint_qd, self._state
        )
        self._deps.warp.synchronize_device(self._device)
        self._refresh_host_cache()

    def _advance_capacity_probe(self) -> tuple[int, int]:
        self._physics_substep(np.zeros((self._num_envs, self.num_actuators), np.float32))
        return self._read_solver_counts()

    def _read_solver_counts(self) -> tuple[int, int]:
        self._deps.warp.synchronize_device(self._device)
        ncon = int(np.max(np.asarray(self._solver.mjw_data.nacon.numpy())))
        nefc = int(np.max(np.asarray(self._solver.mjw_data.nefc.numpy())))
        return ncon, nefc

    def _set_control(self, ctrl: np.ndarray) -> None:
        ctrl_array = np.asarray(ctrl, dtype=np.float32).reshape(self._num_envs, -1)
        if ctrl_array.shape[1] != self._metadata.nu:
            raise ValueError(
                f"newton control width differs from the compiled model: {ctrl_array.shape[1]}"
            )
        self._control_cache[...] = ctrl_array
        self._control_q_cache.fill(0.0)
        self._control_qd_cache.fill(0.0)
        for actuator_id, kind in enumerate(self._metadata.actuator_target_kinds):
            if kind == "position":
                self._control_q_cache[:, self._metadata.actuator_target_qpos_adrs[actuator_id]] = (
                    ctrl_array[:, actuator_id]
                )
            elif kind == "velocity":
                self._control_qd_cache[:, self._metadata.actuator_target_qvel_adrs[actuator_id]] = (
                    ctrl_array[:, actuator_id]
                )
        self._upload_control_state()

    def _upload_control_state(self) -> None:
        namespace = getattr(self._control, "mujoco", None)
        target = getattr(namespace, "ctrl", None) if namespace is not None else None
        if target is not None:
            target.assign(np.ascontiguousarray(self._control_cache.reshape(-1)))
        target_q = getattr(self._control, "joint_target_q", None)
        target_qd = getattr(self._control, "joint_target_qd", None)
        if target_q is not None:
            target_q.assign(np.ascontiguousarray(self._control_q_cache.reshape(-1)))
        if target_qd is not None:
            target_qd.assign(np.ascontiguousarray(self._control_qd_cache.reshape(-1)))

    def _replay_cuda_graph_substep(self) -> None:
        assert self._cuda_graphs is not None
        assert self._cuda_graph_input_states is not None
        if self._state is self._cuda_graph_input_states[0]:
            graph = self._cuda_graphs[0]
        elif self._state is self._cuda_graph_input_states[1]:
            graph = self._cuda_graphs[1]
        else:
            raise RuntimeError("newton CUDA graph state pointers are stale")
        self._deps.warp.capture_launch(graph)
        self._state, self._state_out = self._state_out, self._state

    def _physics_substep(self, ctrl: np.ndarray) -> None:
        self._set_control(ctrl)
        self._physics_substep_current_control()

    def _physics_substep_current_control(self) -> None:
        self._state.clear_forces()
        if self._tensor_body_f_armed:
            self._deps.warp.copy(self._state.body_f, self._tensor_body_f_inject)
        self._solve_step(self._state, self._state_out)
        self._state, self._state_out = self._state_out, self._state

    def _solve_step(self, state: Any, state_out: Any, *, capturing: bool = False) -> None:
        coupled = self._coupled_deformables
        if coupled is None:
            self._solver.step(state, state_out, self._control, self._contacts, self._sim_dt)
        else:
            try:
                coupled.step(state, state_out, self._control, self._sim_dt)
            except BaseException:
                if not capturing:
                    self._entity_faulted = True
                raise

    def _reset_native_solver(
        self, mask: Any = None, flags: int | None = None, *, rows: Any = None
    ) -> None:
        coupled = self._coupled_deformables
        if coupled is None:
            self._solver.reset(self._state, world_mask=mask, flags=flags)
            return
        try:
            if rows is not None:
                import torch

                rows = torch.as_tensor(rows, device=self._tensor_device())
                coupled.restore_rows(rows)
                torch.cuda.current_stream(self._tensor_device()).synchronize()
            coupled.reset(self._state, world_mask=mask, flags=flags)
        except BaseException:
            self._entity_faulted = True
            raise

    def _tensor_device(self, requested: Any = None) -> Any:
        import torch

        default = torch.device(self._device)
        if requested is None:
            return default
        device = torch.device(requested)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", index=torch.cuda.current_device())
        if device != default:
            raise ValueError(f"Newton tensor device must be {default}, got {device}")
        return device

    def _tensor_refresh_state(self) -> None:
        import torch

        from unisim.utils import math as tensor_math

        if self._tensor_qpos is None or self._tensor_qvel is None:
            self._tensor_qpos = torch.empty(
                (self._num_envs, self._metadata.nq),
                dtype=torch.float32,
                device=self._tensor_device(),
            )
            self._tensor_qvel = torch.empty(
                (self._num_envs, self._metadata.nv),
                dtype=torch.float32,
                device=self._tensor_qpos.device,
            )
        if self._portable_multi_entity:
            self._tensor_refresh_portable_state()
            return
        self._tensor_refresh_body_state()
        qpos_raw = self._deps.warp.to_torch(self._view.get_dof_positions(self._state)).squeeze(1)
        qvel_raw = self._deps.warp.to_torch(self._view.get_dof_velocities(self._state)).squeeze(1)
        if self._metadata.root_qpos_dim:
            public_qpos = torch.cat(
                (
                    qpos_raw[:, :3],
                    qpos_raw[:, 6:7],
                    qpos_raw[:, 3:6],
                    qpos_raw[:, 7:],
                ),
                dim=1,
            ).contiguous()
        else:
            public_qpos = qpos_raw.clone()
        for qpos_adr, _ in self._metadata.ball_joint_addresses:
            public_qpos[:, qpos_adr : qpos_adr + 4] = torch.cat(
                (
                    qpos_raw[:, qpos_adr + 3 : qpos_adr + 4],
                    qpos_raw[:, qpos_adr : qpos_adr + 3],
                ),
                dim=1,
            )
        self._tensor_qpos.copy_(public_qpos)

        public_qvel = qvel_raw.clone()
        if self._metadata.root_qvel_dim:
            root_quat = self._tensor_body_quat[:, self._base_body_id]
            root_omega = self._tensor_body_ang_vel[:, self._base_body_id]
            if self._portable_mode:
                root_offset = tensor_math.quat_apply(
                    root_quat, self._tensor_body_ipos[:, self._base_body_id]
                )
            else:
                if self._tensor_root_ipos is None:
                    import torch as torch_module

                    self._tensor_root_ipos = torch_module.tensor(
                        self._metadata.body_ipos[self._base_body_id + 1],
                        dtype=torch.float32,
                        device=self._tensor_qpos.device,
                    )
                root_offset = tensor_math.quat_apply(root_quat, self._tensor_root_ipos)
            public_qvel[:, :3] = qvel_raw[:, :3] - torch.linalg.cross(root_omega, root_offset)
            public_qvel[:, 3:6] = tensor_math.quat_apply_inverse(root_quat, root_omega)
        for qpos_adr, qvel_adr in self._metadata.ball_joint_addresses:
            # Newton exposes ball joint velocities in the parent anchor frame;
            # the public MJCF layout carries body-frame angular velocity.
            ball_quat = public_qpos[:, qpos_adr : qpos_adr + 4]
            public_qvel[:, qvel_adr : qvel_adr + 3] = tensor_math.quat_apply_inverse(
                ball_quat, qvel_raw[:, qvel_adr : qvel_adr + 3]
            )
        self._tensor_qvel.copy_(public_qvel)
        self._tensor_state_stale = False
        self._tensor_body_state_stale = False
        self._mark_derived_deformable_sensors_stale()

    def _tensor_refresh_body_state(self) -> None:
        """Project public Newton link arrays into persistent Torch body state."""

        import torch

        from unisim.utils import math as tensor_math

        device = self._tensor_device()
        body_count = len(self._body_names)
        if self._tensor_body_pos is None:
            self._tensor_body_pos = torch.empty(
                (self._num_envs, body_count, 3), dtype=torch.float32, device=device
            )
            self._tensor_body_quat = torch.empty(
                (self._num_envs, body_count, 4), dtype=torch.float32, device=device
            )
            self._tensor_body_lin_vel = torch.empty_like(self._tensor_body_pos)
            self._tensor_body_ang_vel = torch.empty_like(self._tensor_body_pos)
            assert self._variant_metadata is not None
            assert self._variant_assignment is not None
            selected_metadata = tuple(
                self._variant_metadata[int(variant)] for variant in self._variant_assignment
            )
            self._tensor_body_ipos = torch.from_numpy(
                np.ascontiguousarray(
                    np.stack([item.body_ipos[1:] for item in selected_metadata]),
                    dtype=np.float32,
                )
            ).to(device)
        if self._portable_multi_entity:
            self._tensor_refresh_portable_body_state()
            return

        self._deps.warp.synchronize_device(self._device)
        link_q = self._deps.warp.to_torch(self._view.get_link_transforms(self._state)).squeeze(1)
        link_qd = self._deps.warp.to_torch(self._view.get_link_velocities(self._state)).squeeze(1)
        raw_quat = link_q[..., 3:7]
        public_quat = torch.cat(
            (raw_quat[..., 3:4], raw_quat[..., 0:3]),
            dim=-1,
        )
        offset_w = tensor_math.quat_apply(public_quat, self._tensor_body_ipos)
        omega_w = link_qd[..., 3:6]

        self._tensor_body_pos.copy_(link_q[..., :3])
        self._tensor_body_quat.copy_(public_quat)
        self._tensor_body_ang_vel.copy_(omega_w)
        self._tensor_body_lin_vel.copy_(link_qd[..., :3] - torch.linalg.cross(omega_w, offset_w))
        self._tensor_publish_tracked_body_views()
        self._tensor_body_state_stale = False

    def _tensor_publish_tracked_body_views(self) -> None:
        """Project every cold-bound body selection into its persistent public views."""
        if not self._tensor_tracked_body_views:
            return
        assert self._tensor_body_pos is not None
        assert self._tensor_body_quat is not None
        assert self._tensor_body_lin_vel is not None
        assert self._tensor_body_ang_vel is not None
        for columns, views in self._tensor_tracked_body_views.values():
            views.pos_w.copy_(self._tensor_body_pos.index_select(1, columns))
            views.quat_w.copy_(self._tensor_body_quat.index_select(1, columns))
            views.lin_vel_w.copy_(self._tensor_body_lin_vel.index_select(1, columns))
            views.ang_vel_w.copy_(self._tensor_body_ang_vel.index_select(1, columns))

    def _refresh_bound_tracked_body_views(self) -> None:
        if self._tensor_tracked_body_views:
            self._tensor_refresh_body_state()

    def _portable_tensor_layout(self) -> dict[str, dict[str, Any]]:
        """Build the device-resident per-entity column map for tensor paths."""
        import torch

        if self._tensor_portable_indices is not None:
            return self._tensor_portable_indices
        assert self._entity_layout is not None
        device = self._tensor_device()
        layout: dict[str, dict[str, Any]] = {}
        for entity in self._entity_layout.entities:
            balls = tuple(
                joint for joint in (*entity.joints, *entity.root_joints) if joint.kind == "ball"
            )
            entry: dict[str, Any] = {
                "q": torch.tensor(entity.qpos_indices, dtype=torch.int64, device=device),
                "v": torch.tensor(entity.qvel_indices, dtype=torch.int64, device=device),
                "body_rows": torch.tensor(
                    [body_id - 1 for body_id in entity.body_ids],
                    dtype=torch.int64,
                    device=device,
                ),
                "native_rows": torch.tensor(
                    self._entity_runtimes[entity.name].view_body_indices,
                    dtype=torch.int64,
                    device=device,
                ),
                # Ball joints need the same xyzw/parent-anchor to wxyz/
                # body-frame translation as the host paths; a composite
                # floating base carries its terminal ball in ``root_joints``.
                "ball_q": tuple(joint.qpos_indices[0] for joint in balls),
                "ball_v": tuple(joint.qvel_indices[0] for joint in balls),
                "ball_q_local": tuple(
                    entity.qpos_indices.index(joint.qpos_indices[0]) for joint in balls
                ),
                "ball_v_local": tuple(
                    entity.qvel_indices.index(joint.qvel_indices[0]) for joint in balls
                ),
                "root_quat": None,
                "root_v": None,
                "root_row": -1,
            }
            if entity.has_public_root_state and not entity.root_joints:
                entry["root_quat"] = torch.tensor(
                    entity.root_qpos_indices[3:7], dtype=torch.int64, device=device
                )
                entry["root_v"] = torch.tensor(
                    entity.root_qvel_indices, dtype=torch.int64, device=device
                )
                entry["root_row"] = entity.body_ids[0] - 1
            layout[entity.name] = entry

        def owns_all_columns(indices: list[int], width: int) -> bool:
            unique = set(indices)
            return len(indices) == len(unique) and unique == set(range(width))

        qpos_indices = [
            index for entity in self._entity_layout.entities for index in entity.qpos_indices
        ]
        qvel_indices = [
            index for entity in self._entity_layout.entities for index in entity.qvel_indices
        ]
        self._tensor_portable_q_complete = owns_all_columns(qpos_indices, self._metadata.nq)
        self._tensor_portable_v_complete = owns_all_columns(qvel_indices, self._metadata.nv)
        self._tensor_portable_indices = layout
        return layout

    def _tensor_refresh_portable_body_state(self) -> None:
        """Gather per-entity link arrays into full-scene Torch body state."""
        import torch

        from unisim.utils import math as tensor_math

        assert self._entity_layout is not None
        indices = self._portable_tensor_layout()
        self._deps.warp.synchronize_device(self._device)
        for entity_name, runtime in self._entity_runtimes.items():
            entry = indices[entity_name]
            body_rows = entry["body_rows"]
            native_rows = entry["native_rows"]
            link_q = (
                self._deps.warp.to_torch(runtime.view.get_link_transforms(self._state))
                .squeeze(1)
                .index_select(1, native_rows)
            )
            link_qd = (
                self._deps.warp.to_torch(runtime.view.get_link_velocities(self._state))
                .squeeze(1)
                .index_select(1, native_rows)
            )
            raw_quat = link_q[..., 3:7]
            public_quat = torch.cat((raw_quat[..., 3:4], raw_quat[..., 0:3]), dim=-1)
            omega_w = link_qd[..., 3:6]
            offset_w = tensor_math.quat_apply(public_quat, self._tensor_body_ipos[:, body_rows])
            self._tensor_body_pos[:, body_rows] = link_q[..., :3]
            self._tensor_body_quat[:, body_rows] = public_quat
            self._tensor_body_ang_vel[:, body_rows] = omega_w
            self._tensor_body_lin_vel[:, body_rows] = link_qd[..., :3] - torch.linalg.cross(
                omega_w, offset_w
            )
        self._tensor_publish_tracked_body_views()
        self._tensor_body_state_stale = False

    def _tensor_refresh_portable_state(self) -> None:
        """Gather per-entity dof arrays into full-scene public-layout state."""
        import torch

        from unisim.utils import math as tensor_math

        assert self._entity_layout is not None
        self._tensor_refresh_body_state()
        indices = self._portable_tensor_layout()
        if not self._tensor_portable_q_complete:
            self._tensor_qpos.zero_()
        if not self._tensor_portable_v_complete:
            self._tensor_qvel.zero_()
        for entity_name, runtime in self._entity_runtimes.items():
            entry = indices[entity_name]
            if entry["q"].numel():
                qpos_raw = self._deps.warp.to_torch(
                    runtime.view.get_dof_positions(self._state)
                ).squeeze(1)
                self._tensor_qpos[:, entry["q"]] = qpos_raw
                if entry["root_quat"] is not None:
                    xyzw = self._tensor_qpos[:, entry["root_quat"]]
                    self._tensor_qpos[:, entry["root_quat"]] = torch.cat(
                        (xyzw[:, 3:4], xyzw[:, 0:3]), dim=1
                    )
                for qpos_adr in entry["ball_q"]:
                    # Newton exposes ball coordinates as xyzw quaternions; the
                    # public MJCF layout is wxyz (mirrors the host cache).
                    xyzw = self._tensor_qpos[:, qpos_adr : qpos_adr + 4]
                    self._tensor_qpos[:, qpos_adr : qpos_adr + 4] = torch.cat(
                        (xyzw[:, 3:4], xyzw[:, 0:3]), dim=1
                    )
            if entry["v"].numel():
                qvel_raw = self._deps.warp.to_torch(
                    runtime.view.get_dof_velocities(self._state)
                ).squeeze(1)
                self._tensor_qvel[:, entry["v"]] = qvel_raw
        # Root velocities convert exactly like the portable host cache: each
        # free-root floating entity's public qvel carries link-origin linear
        # velocity and body-frame angular velocity, while Newton exposes
        # world-frame quantities at the COM. Composite bases skip this block:
        # their slide qvel is already the world-frame mount-origin velocity,
        # and the ball loop below owns the terminal ball's angular velocity.
        for entity_name in self._entity_runtimes:
            entry = indices[entity_name]
            if entry["root_v"] is None:
                continue
            root_row = entry["root_row"]
            root_quat = self._tensor_body_quat[:, root_row]
            root_omega = self._tensor_body_ang_vel[:, root_row]
            root_offset = tensor_math.quat_apply(root_quat, self._tensor_body_ipos[:, root_row])
            root_v = entry["root_v"]
            self._tensor_qvel[:, root_v[0:3]] = self._tensor_qvel[
                :, root_v[0:3]
            ] - torch.linalg.cross(root_omega, root_offset)
            self._tensor_qvel[:, root_v[3:6]] = tensor_math.quat_apply_inverse(
                root_quat, root_omega
            )
        for entity_name in self._entity_runtimes:
            entry = indices[entity_name]
            for qpos_adr, qvel_adr in zip(entry["ball_q"], entry["ball_v"], strict=True):
                # Newton exposes ball angular velocity in the parent anchor
                # frame; the public MJCF layout carries body-frame angular
                # velocity. The quaternion above is already public wxyz.
                ball_quat = self._tensor_qpos[:, qpos_adr : qpos_adr + 4]
                self._tensor_qvel[:, qvel_adr : qvel_adr + 3] = tensor_math.quat_apply_inverse(
                    ball_quat, self._tensor_qvel[:, qvel_adr : qvel_adr + 3]
                )
        self._tensor_state_stale = False
        self._tensor_body_state_stale = False

    def _tensor_ensure_state(self) -> None:
        self._require_state("tensor lifecycle")
        if self._tensor_qpos is None or self._tensor_qvel is None or self._tensor_state_stale:
            self._tensor_refresh_state()

    def _invalidate_tensor_state(self) -> None:
        """Invalidate the device mirror after an authoritative host-path write."""
        self._tensor_state_stale = True
        self._tensor_body_state_stale = True

    def _assign_warp_tensor(self, target: Any, values: Any) -> None:
        shape = tuple(int(size) for size in target.shape)
        if values.numel() != int(np.prod(shape, dtype=np.int64)):
            raise RuntimeError(
                f"Newton tensor upload shape {tuple(values.shape)} differs from {shape}"
            )
        if tuple(values.shape) != shape:
            values = values.reshape(shape)
        target.assign(self._deps.warp.from_torch(values.contiguous()))

    def _tensor_bind_control_view(self) -> None:
        """Bind public-order actuator controls once on the materialization path."""
        namespace = getattr(self._control, "mujoco", None)
        target = getattr(namespace, "ctrl", None) if namespace is not None else None
        if target is None:
            if self.num_actuators:
                raise RuntimeError("newton SolverMuJoCo does not expose public control storage")
            import torch

            self._tensor_ctrl = torch.empty(
                (self._num_envs, 0), dtype=torch.float32, device=self._tensor_device()
            )
            return
        expected = (self._num_envs * self.num_actuators,)
        if tuple(target.shape) != expected:
            raise RuntimeError(
                f"newton control storage shape {tuple(target.shape)} differs from {expected}"
            )
        self._tensor_ctrl = self._deps.warp.to_torch(target).reshape(
            self._num_envs, self.num_actuators
        )

    def _tensor_upload_control(self, ctrl: Any) -> None:
        import torch

        namespace = getattr(self._control, "mujoco", None)
        target = getattr(namespace, "ctrl", None) if namespace is not None else None
        if target is not None:
            self._assign_warp_tensor(target, ctrl)

        if self._tensor_control_q_indices is None:
            position_rows = [
                row
                for row, kind in enumerate(self._metadata.actuator_target_kinds)
                if kind == "position"
            ]
            position_columns = [
                int(self._metadata.actuator_target_qpos_adrs[row]) for row in position_rows
            ]
            velocity_rows = [
                row
                for row, kind in enumerate(self._metadata.actuator_target_kinds)
                if kind == "velocity"
            ]
            velocity_columns = [
                int(self._metadata.actuator_target_qvel_adrs[row]) for row in velocity_rows
            ]
            device = ctrl.device
            self._tensor_control_q_indices = (
                torch.tensor(position_rows, dtype=torch.int64, device=device),
                torch.tensor(position_columns, dtype=torch.int64, device=device),
            )
            self._tensor_control_qd_indices = (
                torch.tensor(velocity_rows, dtype=torch.int64, device=device),
                torch.tensor(velocity_columns, dtype=torch.int64, device=device),
            )

        target_q = getattr(self._control, "joint_target_q", None)
        target_qd = getattr(self._control, "joint_target_qd", None)
        if target_q is not None:
            rows, columns = self._tensor_control_q_indices
            if self._tensor_control_q_staging is None:
                self._tensor_control_q_staging = torch.zeros_like(self._tensor_qpos)
            values = self._tensor_control_q_staging
            values.zero_()
            if rows.numel():
                values[:, columns] = ctrl[:, rows]
            self._assign_warp_tensor(target_q, values)
        if target_qd is not None:
            rows, columns = self._tensor_control_qd_indices
            if self._tensor_control_qd_staging is None:
                self._tensor_control_qd_staging = torch.zeros_like(self._tensor_qvel)
            values = self._tensor_control_qd_staging
            values.zero_()
            if rows.numel():
                values[:, columns] = ctrl[:, rows]
            self._assign_warp_tensor(target_qd, values)

    def _view_array(self, value: Any, width: int) -> np.ndarray:
        self._deps.warp.synchronize_device(self._device)
        return np.asarray(value.numpy(), dtype=np.float32).reshape(self._num_envs, width)

    @staticmethod
    def _xyzw_to_wxyz(value: np.ndarray) -> np.ndarray:
        return value[..., [3, 0, 1, 2]]

    @staticmethod
    def _wxyz_to_xyzw(value: np.ndarray) -> np.ndarray:
        return value[..., [1, 2, 3, 0]]

    def _refresh_host_cache(
        self, *, sensor_dt: float | None = None, refresh_contacts: bool = True
    ) -> None:
        if self._portable_mode:
            self._refresh_portable_host_cache(
                sensor_dt=sensor_dt, refresh_contacts=refresh_contacts
            )
            return
        qpos_raw = self._view_array(self._view.get_dof_positions(self._state), self._metadata.nq)
        qvel_raw = self._view_array(self._view.get_dof_velocities(self._state), self._metadata.nv)
        link_q = self._view_array(
            self._view.get_link_transforms(self._state), len(self._body_names) * 7
        ).reshape(self._num_envs, len(self._body_names), 7)
        link_qd = self._view_array(
            self._view.get_link_velocities(self._state), len(self._body_names) * 6
        ).reshape(self._num_envs, len(self._body_names), 6)

        self._qpos_cache[...] = qpos_raw
        if self._metadata.root_qpos_dim:
            self._qpos_cache[:, 3:7] = self._xyzw_to_wxyz(qpos_raw[:, 3:7])
        self._body_pos_cache[...] = link_q[..., :3]
        self._body_quat_cache[...] = self._xyzw_to_wxyz(link_q[..., 3:7])
        self._body_ang_vel_cache[...] = link_qd[..., 3:6]
        ipos = np.broadcast_to(self._metadata.body_ipos[1:], self._body_pos_cache.shape)
        offset_w = np_quat_apply(self._body_quat_cache, ipos)
        self._body_lin_vel_cache[...] = link_qd[..., :3] - np.cross(
            self._body_ang_vel_cache, offset_w
        )
        self._qvel_cache[...] = qvel_raw
        if self._metadata.root_qvel_dim:
            root_quat = self._body_quat_cache[:, self._base_body_id]
            root_omega = self._body_ang_vel_cache[:, self._base_body_id]
            root_offset = offset_w[:, self._base_body_id]
            self._qvel_cache[:, :3] = qvel_raw[:, :3] - np.cross(root_omega, root_offset)
            self._qvel_cache[:, 3:6] = np_quat_apply_inverse(root_quat, root_omega)
        for qpos_adr, qvel_adr in self._metadata.ball_joint_addresses:
            # Newton exposes ball joint coordinates as an xyzw quaternion and
            # parent-anchor-frame angular velocity; the public MJCF layout is
            # a wxyz quaternion with body-frame angular velocity.
            ball_quat = self._xyzw_to_wxyz(qpos_raw[:, qpos_adr : qpos_adr + 4])
            self._qpos_cache[:, qpos_adr : qpos_adr + 4] = ball_quat
            self._qvel_cache[:, qvel_adr : qvel_adr + 3] = np_quat_apply_inverse(
                ball_quat, qvel_raw[:, qvel_adr : qvel_adr + 3]
            )
        self._refresh_sensor_cache(sensor_dt=sensor_dt, refresh_contacts=refresh_contacts)

    def _refresh_portable_host_cache(
        self, *, sensor_dt: float | None, refresh_contacts: bool = True
    ) -> None:
        assert self._entity_layout is not None
        self._qpos_cache.fill(0.0)
        self._qvel_cache.fill(0.0)
        self._body_pos_cache.fill(0.0)
        self._body_quat_cache.fill(0.0)
        self._body_lin_vel_cache.fill(0.0)
        self._body_ang_vel_cache.fill(0.0)
        link_velocities: dict[str, np.ndarray] = {}

        for entity_name, runtime in self._entity_runtimes.items():
            view = runtime.view
            qpos_width = runtime.qpos_indices.size
            if qpos_width:
                qpos_raw = self._view_array(view.get_dof_positions(self._state), qpos_width)
                self._qpos_cache[:, runtime.qpos_indices] = qpos_raw
                if int(view.root_joint_type) == int(self._deps.newton.JointType.FREE):
                    columns = runtime.qpos_indices
                    self._qpos_cache[:, columns[3:7]] = self._xyzw_to_wxyz(qpos_raw[:, 3:7])

            link_q = self._view_array(
                view.get_link_transforms(self._state),
                runtime.view_body_indices.size * 7,
            ).reshape(self._num_envs, runtime.view_body_indices.size, 7)
            link_qd = self._view_array(
                view.get_link_velocities(self._state),
                runtime.view_body_indices.size * 6,
            ).reshape(self._num_envs, runtime.view_body_indices.size, 6)
            entity = self._entity_layout.get_entity(entity_name)
            body_ids = entity.body_ids
            body_rows = np.asarray(body_ids, dtype=np.intp) - 1
            native_rows = runtime.view_body_indices
            self._body_pos_cache[:, body_rows] = link_q[:, native_rows, :3]
            self._body_quat_cache[:, body_rows] = self._xyzw_to_wxyz(link_q[:, native_rows, 3:7])
            self._body_ang_vel_cache[:, body_rows] = link_qd[:, native_rows, 3:6]
            link_velocities[entity_name] = link_qd

            qvel_width = runtime.qvel_indices.size
            if qvel_width:
                qvel_raw = self._view_array(view.get_dof_velocities(self._state), qvel_width)
                self._qvel_cache[:, runtime.qvel_indices] = qvel_raw

            # Same translation as the single-scene host refresh: Newton's view
            # exposes raw ball coordinates (xyzw quaternion, parent-anchor-frame
            # angular velocity) while the public MJCF layout carries wxyz with
            # body-frame angular velocity. A composite floating base carries its
            # terminal ball in ``root_joints``; its columns are the root state
            # columns, so the same loop covers the root pose/velocity there.
            for joint in (*entity.joints, *entity.root_joints):
                if joint.kind != "ball":
                    continue
                qpos_adr = joint.qpos_indices[0]
                qvel_adr = joint.qvel_indices[0]
                ball_quat = self._xyzw_to_wxyz(self._qpos_cache[:, qpos_adr : qpos_adr + 4])
                self._qpos_cache[:, qpos_adr : qpos_adr + 4] = ball_quat
                self._qvel_cache[:, qvel_adr : qvel_adr + 3] = np_quat_apply_inverse(
                    ball_quat, self._qvel_cache[:, qvel_adr : qvel_adr + 3]
                )

        offset_w = np_quat_apply(self._body_quat_cache, self._body_ipos_cache)
        self._body_lin_vel_cache[...] = self._body_ang_vel_cache.copy()
        for entity_name, runtime in self._entity_runtimes.items():
            entity = self._entity_layout.get_entity(entity_name)
            body_rows = np.asarray(entity.body_ids, dtype=np.intp) - 1
            native_rows = runtime.view_body_indices
            link_qd = link_velocities[entity_name]
            self._body_lin_vel_cache[:, body_rows] = link_qd[:, native_rows, :3] - np.cross(
                self._body_ang_vel_cache[:, body_rows], offset_w[:, body_rows]
            )
            if not entity.has_public_root_state or entity.root_joints:
                # A composite base needs no root-velocity correction: its slide
                # qvel is already the world-frame mount-origin velocity, and the
                # ball loop above already brought the terminal ball's angular
                # velocity into the palm body frame. The correction below would
                # read the identity-orientation slide dummy (zero angular
                # velocity) and zero the published root angular velocity.
                continue
            root_row = body_rows[0]
            root_quat = self._body_quat_cache[:, root_row]
            root_omega = self._body_ang_vel_cache[:, root_row]
            root_offset = offset_w[:, root_row]
            raw_velocity = self._qvel_cache[:, runtime.qvel_indices].copy()
            raw_velocity[:, :3] -= np.cross(root_omega, root_offset)
            raw_velocity[:, 3:6] = np_quat_apply_inverse(root_quat, root_omega)
            self._qvel_cache[:, runtime.qvel_indices] = raw_velocity

        self._refresh_sensor_cache(sensor_dt=sensor_dt, refresh_contacts=refresh_contacts)

    def _resolve_contact_sensor_pairs(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        plans = [plan for plan in self._metadata.sensor_plans if plan.kind == "contact"]
        if not plans:
            return {}
        mapping = getattr(self._solver, "mjc_geom_to_newton_shape", None)
        if mapping is None:
            raise RuntimeError(
                "newton SolverMuJoCo did not publish mjc_geom_to_newton_shape; "
                "contact sensors cannot be resolved against the compiled model"
            )
        mapping_np = np.asarray(mapping.numpy(), dtype=np.int64)
        collision_columns = np.flatnonzero(
            (self._metadata.geom_contype != 0) | (self._metadata.geom_conaffinity != 0)
        )
        if mapping_np.ndim != 2 or mapping_np.shape[0] != self._num_envs:
            raise RuntimeError(
                "newton compiled geom mapping does not match the requested worlds: "
                f"shape {mapping_np.shape}, num_envs {self._num_envs}"
            )
        if mapping_np.shape[1] != collision_columns.size:
            raise RuntimeError(
                "newton compiled collision-geom mapping differs from the authored MJCF: "
                f"compiled {mapping_np.shape[1]}, authored {collision_columns.size}"
            )
        pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for plan in plans:
            shape_columns: list[int] = []
            for geom_id in (plan.geom1_id, plan.geom2_id):
                location = np.searchsorted(collision_columns, geom_id)
                if (
                    location >= collision_columns.size
                    or int(collision_columns[location]) != geom_id
                ):
                    raise RuntimeError(
                        f"newton compiled model dropped geom id {geom_id} required by "
                        f"contact sensor {plan.name!r}"
                    )
                shape_columns.append(int(location))
            shape_a = mapping_np[:, shape_columns[0]].copy()
            shape_b = mapping_np[:, shape_columns[1]].copy()
            if np.any(shape_a < 0) or np.any(shape_b < 0):
                raise RuntimeError(
                    f"newton compiled model dropped geoms {plan.geom1_name!r}/"
                    f"{plan.geom2_name!r} required by contact sensor {plan.name!r}"
                )
            pairs[plan.name] = (shape_a, shape_b)
        return pairs

    def _resolve_body_pair_contact_sensors(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        plans = [plan for plan in self._metadata.sensor_plans if plan.kind == "body_pair_contact"]
        if not plans:
            return {}
        mapping = getattr(self._solver, "mjc_body_to_newton", None)
        if mapping is None:
            raise RuntimeError(
                "newton SolverMuJoCo did not publish mjc_body_to_newton; "
                "body-pair contact sensors cannot be resolved against the compiled model"
            )
        mapping_np = np.asarray(mapping.numpy(), dtype=np.int64)
        expected = (self._num_envs, self._metadata.nbody)
        if mapping_np.shape != expected:
            raise RuntimeError(
                "newton compiled body mapping differs from the authored MJCF: "
                f"expected {expected}, got {mapping_np.shape}"
            )
        pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for plan in plans:
            resolved = []
            for body_id in (plan.body1_id, plan.body2_id):
                if body_id == 0:
                    resolved.append(np.full((self._num_envs,), -1, dtype=np.int64))
                    continue
                native = mapping_np[:, body_id].copy()
                if np.any(native < 0):
                    raise RuntimeError(
                        f"newton compiled model dropped body id {body_id} required by "
                        f"contact sensor {plan.name!r}"
                    )
                resolved.append(native)
            body_a, body_b = resolved
            if np.any(body_a == body_b):
                raise RuntimeError(
                    f"newton compiled model collapsed bodies {plan.body1_name!r}/"
                    f"{plan.body2_name!r} required by contact sensor {plan.name!r}"
                )
            pairs[plan.name] = (body_a, body_b)
        return pairs

    def _refresh_contact_sensors(self, plans: list[NewtonSensorPlan]) -> None:
        if self._shape_world is None or self._shape_body is None:
            raise RuntimeError("newton backend is not materialized; cannot read contacts")
        for dirty in self._tensor_contact_host_dirty.values():
            dirty.zero_()
        self._tensor_contact_host_dirty.clear()
        self._solver.update_contacts(self._contacts)
        self._deps.warp.synchronize_device(self._device)
        count = int(np.asarray(self._contacts.rigid_contact_count.numpy())[0])
        shape0 = np.asarray(self._contacts.rigid_contact_shape0.numpy()[:count], dtype=np.int64)
        shape1 = np.asarray(self._contacts.rigid_contact_shape1.numpy()[:count], dtype=np.int64)
        body_pair_plans = [plan for plan in plans if plan.kind == "body_pair_contact"]
        if body_pair_plans:
            if self._contacts.force is None:
                raise RuntimeError("newton body-pair contacts lack the public force buffer")
            body0 = self._shape_body[shape0]
            body1 = self._shape_body[shape1]
            safe0 = np.maximum(body0, 0)
            safe1 = np.maximum(body1, 0)
            body_q = np.asarray(self._state.body_q.numpy(), dtype=np.float32)
            point0 = np.asarray(self._contacts.rigid_contact_point0.numpy()[:count])
            point1 = np.asarray(self._contacts.rigid_contact_point1.numpy()[:count])
            position0 = body_q[safe0, :3] + np_quat_apply(
                self._xyzw_to_wxyz(body_q[safe0, 3:7]), point0
            )
            position1 = body_q[safe1, :3] + np_quat_apply(
                self._xyzw_to_wxyz(body_q[safe1, 3:7]), point1
            )
            position0 = np.where((body0 >= 0)[:, None], position0, point0)
            position1 = np.where((body1 >= 0)[:, None], position1, point1)
            force0 = np.asarray(self._contacts.force.numpy()[:count, :3])
            world0 = self._shape_world[shape0]
            world1 = self._shape_world[shape1]
            for plan in body_pair_plans:
                body_a, body_b = self._contact_sensor_body_pairs[plan.name]
                contact_count, position, force = compute_body_pair_contact_aggregates(
                    world0, world1, body0, body1, position0, position1, force0, body_a, body_b
                )
                address, _ = self._sensor_slots[plan.name]
                self._sensor_cache[:, address] = (contact_count > 0).astype(np.float32)
                self._sensor_cache[:, address + 1 : address + 4] = force
                self._sensor_cache[:, address + 4 : address + 7] = position

        for plan in plans:
            if plan.kind != "contact":
                continue
            shape_a, shape_b = self._contact_sensor_pairs[plan.name]
            found = compute_contact_found_flags(self._shape_world, shape0, shape1, shape_a, shape_b)
            address, dim = self._sensor_slots[plan.name]
            self._sensor_cache[:, address : address + dim] = found[:, None]

    def _refresh_sensor_cache(
        self, *, sensor_dt: float | None, refresh_contacts: bool = True
    ) -> None:
        contact_plans = [
            plan
            for plan in self._metadata.sensor_plans
            if plan.kind in ("contact", "body_pair_contact")
        ]
        if contact_plans and refresh_contacts:
            self._refresh_contact_sensors(contact_plans)
        for plan in self._metadata.sensor_plans:
            if plan.kind in ("contact", "body_pair_contact"):
                continue
            body_id = plan.body_id - 1
            if body_id < 0:
                raise RuntimeError(f"sensor {plan.name!r} is attached to the world body")
            address, dim = self._sensor_slots[plan.name]
            out = self._sensor_cache[:, address : address + dim]
            body_quat = self._body_quat_cache[:, body_id]
            site_quat = np_quat_mul(body_quat, np.broadcast_to(plan.site_quat, body_quat.shape))
            offset_w = np_quat_apply(body_quat, np.broadcast_to(plan.site_pos, (self._num_envs, 3)))
            site_velocity = self._body_lin_vel_cache[:, body_id] + np.cross(
                self._body_ang_vel_cache[:, body_id], offset_w
            )
            if plan.kind == "gyro":
                out[...] = np_quat_apply_inverse(site_quat, self._body_ang_vel_cache[:, body_id])
            elif plan.kind == "velocimeter":
                out[...] = np_quat_apply_inverse(site_quat, site_velocity)
            elif plan.kind == "framepos":
                out[...] = self._body_pos_cache[:, body_id] + offset_w
            elif plan.kind == "framequat":
                out[...] = site_quat
            elif plan.kind == "framezaxis":
                out[...] = np_quat_apply(site_quat, np.broadcast_to(_WORLD_Z, (self._num_envs, 3)))
            elif plan.kind == "accelerometer":
                previous = self._previous_site_velocity.get(plan.name)
                acceleration = np.zeros_like(site_velocity)
                if previous is not None and sensor_dt is not None:
                    acceleration = (site_velocity - previous) / sensor_dt
                acceleration -= self._metadata.gravity
                out[...] = np_quat_apply_inverse(site_quat, acceleration)
            self._previous_site_velocity[plan.name] = site_velocity.copy()

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> Any:
        self._require_state("model")
        return self._model

    @property
    def num_actuators(self) -> int:
        return len(self._metadata.actuator_names)

    @property
    def num_dof_vel(self) -> int:
        if self._portable_mode:
            assert self._entity_layout is not None
            entity = self._entity_layout.get_entity(self._primary_entity_name)
            return sum(len(joint.qvel_indices) for joint in entity.joints)
        return self._metadata.nv - self._metadata.root_qvel_dim

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return self._metadata.actuator_ctrl_range.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._metadata.actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return self._metadata.actuator_joint_names

    def get_scene_model_file(self) -> str | None:
        return self._metadata.diagnostic_model_file

    def get_scene_visual_model_file(self) -> str | None:
        return self._scene_visual_model_file

    def get_scene_layout(self) -> CompiledSceneLayout:
        if self._entity_faulted:
            raise RuntimeError("newton backend is faulted after native submission")
        if self._entity_layout is None:
            return super().get_scene_layout()
        return self._entity_layout

    def get_entity_names(self) -> tuple[str, ...]:
        return tuple(entity.name for entity in self.get_scene_layout().entities)

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        ids = selected_state_rows(env_ids, self._num_envs)
        assert self._variant_assignment is not None
        assert self._variant_metadata is not None
        variants = self._variant_assignment[ids]
        qpos = np.stack([self._variant_metadata[int(variant)].default_qpos for variant in variants])
        qvel = np.zeros((ids.size, layout.nv), dtype=np.float32)
        roots = np.zeros((ids.size, 13), dtype=np.float32)
        for row, variant in enumerate(variants):
            metadata = self._variant_metadata[int(variant)]
            root_body_id = owner.body_ids[0]
            roots[row, :3] = metadata.body_pos[root_body_id]
            roots[row, 3:7] = metadata.body_quat[root_body_id]
        return entity_state_snapshot(owner, qpos, qvel, roots)

    def _entity_roots(self) -> np.ndarray:
        layout = self.get_scene_layout()
        roots = np.zeros((self._num_envs, len(layout.entities), 13), dtype=np.float32)
        for index, entity in enumerate(layout.entities):
            root_body_id = entity.body_ids[0] - 1
            roots[:, index, :3] = self._body_pos_cache[:, root_body_id]
            roots[:, index, 3:7] = self._body_quat_cache[:, root_body_id]
            if entity.has_public_root_state:
                state = entity_state_snapshot(entity, self._qpos_cache, self._qvel_cache)
                roots[:, index, 7:] = state["root_velocity"]
        return roots

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        if owner.has_public_root_state:
            return entity_state_snapshot(owner, self._qpos_cache, self._qvel_cache)
        root = np.zeros((self._num_envs, 13), dtype=np.float32)
        root_body_id = owner.body_ids[0] - 1
        root[:, :3] = self._body_pos_cache[:, root_body_id]
        root[:, 3:7] = self._body_quat_cache[:, root_body_id]
        return entity_state_snapshot(owner, self._qpos_cache, self._qvel_cache, root)

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        try:
            return self._keyframes[name].copy()
        except KeyError as exc:
            raise ValueError(f"Keyframe {name!r} not found") from exc

    def get_default_qpos(self) -> np.ndarray:
        return self._metadata.default_qpos.copy()

    def get_default_dof_pos(self) -> np.ndarray:
        return self._metadata.default_qpos[self._metadata.root_qpos_dim :].copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros((self._metadata.nv,), dtype=np.float32)

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if self._portable_mode:
            assert self._entity_layout is not None
            entity_name, separator, local_name = str(root_body_name).partition("/")
            if not separator:
                raise ValueError("portable Newton root names use entity/local_name")
            entity = self._entity_layout.get_entity(entity_name)
            if local_name != entity.root_body:
                raise ValueError(
                    f"root {root_body_name!r} is not entity {entity.name!r}'s root body"
                )
            if not entity.has_public_root_state:
                raise NotImplementedError(
                    f"portable Newton entity {entity.name!r} has no floating root state"
                )
            return RootStateLayout(tuple(entity.root_qpos_indices), tuple(entity.root_qvel_indices))
        if root_body_name != self._base_name or not self._metadata.root_qpos_dim:
            raise NotImplementedError(
                f"backend 'newton' requires {self._base_name!r} as its free root body"
            )
        return RootStateLayout(tuple(range(7)), tuple(range(6)))

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        try:
            return np.asarray([self._body_ids[str(name)] for name in names], dtype=np.int32)
        except KeyError as exc:
            raise ValueError(f"Body {exc.args[0]!r} not found in newton model") from exc

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        # Motion datasets use MuJoCo-style body ids, where worldbody is id 0;
        # ``_body_names`` drops worldbody, so get_body_ids is off by one.
        return self.get_body_ids(names) + 1

    def get_body_subtree_ids(self, root_body_id: int) -> np.ndarray:
        root = int(root_body_id)
        if root < 0 or root >= len(self._body_names):
            raise ValueError(f"root_body_id out of range: {root}")
        parents = self._metadata.body_parent_ids[1:] - 1
        descendants = {root}
        for body_id in range(root + 1, len(parents)):
            if int(parents[body_id]) in descendants:
                descendants.add(body_id)
        return np.asarray(sorted(descendants), dtype=np.int32)

    def get_gravity(self) -> np.ndarray:
        return self._metadata.gravity.copy()

    def get_body_mass(self) -> np.ndarray:
        if self._portable_mode:
            return self._body_mass_cache.copy()
        return self._metadata.body_mass.copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if env_ids is not None and not self._portable_mode:
            raise NotImplementedError("NewtonBackend does not expose per-environment body ipos")
        if env_ids is not None:
            ids = selected_state_rows(env_ids, self._num_envs)
            return self._body_ipos_cache[ids].copy()
        return self._metadata.body_ipos.copy()

    def get_dof_armature(self) -> np.ndarray:
        return self._metadata.dof_armature.copy()

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        if names is None:
            value = self._metadata.joint_range
            return None if value is None else value.copy()

        assert self._variant_metadata is not None
        assert self._variant_assignment is not None
        used_variants = np.unique(self._variant_assignment)
        default_model = self._variant_metadata[int(used_variants[0])].playback_model
        single_dof_types = {
            int(self._deps.mujoco.mjtJoint.mjJNT_HINGE),
            int(self._deps.mujoco.mjtJoint.mjJNT_SLIDE),
        }
        ranges: list[tuple[float, float]] = []
        for name in names:
            joint_id = int(
                self._deps.mujoco.mj_name2id(
                    self._metadata.playback_model,
                    self._deps.mujoco.mjtObj.mjOBJ_JOINT,
                    str(name),
                )
            )
            if joint_id < 0:
                raise ValueError(f"Joint {str(name)!r} not found in Newton model")
            joint_type = int(default_model.jnt_type[joint_id])
            if joint_type not in single_dof_types:
                raise ValueError(f"Joint {str(name)!r} is not a hinge or slide joint")
            limited = bool(default_model.jnt_limited[joint_id])
            default_range = np.asarray(default_model.jnt_range[joint_id], dtype=np.float32)
            for variant in used_variants[1:]:
                model = self._variant_metadata[int(variant)].playback_model
                if bool(model.jnt_limited[joint_id]) != limited or not np.array_equal(
                    np.asarray(model.jnt_range[joint_id], dtype=np.float32), default_range
                ):
                    raise NotImplementedError(
                        "Newton named joint ranges require identical defaults across used "
                        f"variants; joint {str(name)!r} differs and the public query has no "
                        "per-environment result shape"
                    )
            if limited:
                ranges.append((float(default_range[0]), float(default_range[1])))
            else:
                ranges.append((-np.inf, np.inf))
        return np.asarray(ranges, dtype=np.float32).reshape(len(ranges), 2)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [self._metadata.joint_dof_adrs[self._joint_ids[str(name)]] for name in names],
            dtype=np.int32,
        )

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        full = [self._metadata.joint_qpos_adrs[self._joint_ids[str(name)]] for name in names]
        return np.asarray(full, dtype=np.int32) - self._metadata.root_qpos_dim

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names) - self._metadata.root_qvel_dim

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_pos_indices(names) + self._metadata.root_qpos_dim

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_vel_indices(names) + self._metadata.root_qvel_dim

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        return self._metadata.actuator_kp.copy(), self._metadata.actuator_kd.copy()

    def _native_actuator_rows(self) -> np.ndarray:
        """Map public MuJoCo actuator rows to SolverMuJoCo parameter rows."""
        if self._public_to_native_actuator_rows is not None:
            return self._public_to_native_actuator_rows
        if self.num_actuators == 0:
            self._public_to_native_actuator_rows = np.empty(0, dtype=np.intp)
            return self._public_to_native_actuator_rows

        source_array = getattr(self._solver, "mjc_actuator_ctrl_source", None)
        mapping_array = getattr(self._solver, "mjc_actuator_to_newton_idx", None)
        if source_array is None or mapping_array is None:
            raise TypeError("Newton SolverMuJoCo actuator mapping is unavailable")
        source = np.asarray(source_array.numpy(), dtype=np.int32)
        mapping = np.asarray(mapping_array.numpy(), dtype=np.int32)
        if source.ndim != 1 or mapping.shape != source.shape or source.size != self.num_actuators:
            raise RuntimeError(
                "Newton MuJoCo actuator mapping differs from the public actuator table: "
                f"source={source.shape}, mapping={mapping.shape}, nu={self.num_actuators}"
            )

        rows: list[int] = []
        for public_row, kind in enumerate(self._metadata.actuator_target_kinds):
            if kind == "direct":
                matches = np.flatnonzero((source != 0) & (mapping == public_row))
                label = "direct"
            else:
                dof = int(self._metadata.actuator_target_qvel_adrs[public_row])
                encoded = dof if kind == "position" else -(dof + 2)
                matches = np.flatnonzero((source == 0) & (mapping == encoded))
                label = kind
            if matches.size != 1:
                raise RuntimeError(
                    f"public {label} actuator row {public_row} must map to exactly one "
                    f"Newton actuator, got {matches.tolist()}"
                )
            rows.append(int(matches[0]))

        result = np.asarray(rows, dtype=np.intp)
        if result.size != self.num_actuators or not np.array_equal(
            np.sort(result), np.arange(self.num_actuators, dtype=np.intp)
        ):
            raise RuntimeError(
                f"Newton MuJoCo actuator mapping is not a permutation: {result.tolist()}"
            )
        self._public_to_native_actuator_rows = result
        return result

    def set_actuator_gain_scale(
        self,
        actuator_ids: Sequence[int] | np.ndarray,
        scale: float,
        *,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        rows = selected_state_rows(env_ids, self._num_envs)
        actuators = np.asarray(actuator_ids)
        if actuators.ndim != 1 or (actuators.size and actuators.dtype.kind not in "iu"):
            raise ValueError("actuator_ids must be a one-dimensional integer selection")
        if (
            np.any(actuators < 0)
            or np.any(actuators >= self.num_actuators)
            or np.unique(actuators).size != actuators.size
        ):
            raise ValueError("actuator_ids must be distinct and in range")
        actuators = actuators.astype(np.intp)
        if isinstance(scale, bool):
            raise ValueError("actuator gain scale must be a finite nonnegative scalar")
        try:
            scale_value = float(scale)
        except (TypeError, ValueError) as exc:
            raise ValueError("actuator gain scale must be a finite nonnegative scalar") from exc
        if not np.isfinite(scale_value) or scale_value < 0.0:
            raise ValueError("actuator gain scale must be a finite nonnegative scalar")
        unsupported = [
            int(row)
            for row in actuators
            if self._metadata.actuator_target_kinds[int(row)] not in {"position", "velocity"}
        ]
        if unsupported:
            raise NotImplementedError(
                "Newton actuator gain scaling supports position/velocity actuators only; "
                f"unsupported public rows: {unsupported}"
            )
        selected_dofs = {int(self._metadata.actuator_target_qvel_adrs[row]) for row in actuators}
        for dof in selected_dofs:
            owned = {
                row
                for row, candidate in enumerate(self._metadata.actuator_target_qvel_adrs)
                if int(candidate) == dof
            }
            if any(self._metadata.actuator_target_kinds[row] == "direct" for row in owned):
                raise NotImplementedError(
                    f"Newton cannot scale a mixed direct/target actuator DOF {dof}"
                )
            if owned != set(actuators.tolist()) & owned:
                raise ValueError(
                    "Newton actuator gain scaling requires the complete position/velocity "
                    f"pair for DOF {dof}"
                )
        self._require_state("actuator gain scaling")
        if not rows.size or not actuators.size:
            return

        import torch

        assert self._variant_metadata is not None
        assert self._variant_assignment is not None
        native_rows = self._native_actuator_rows()[actuators]
        env_rows = torch.as_tensor(rows, dtype=torch.int64, device=self._tensor_device())
        gainprm = self._deps.warp.to_torch(self._solver.mjw_model.actuator_gainprm)
        biasprm = self._deps.warp.to_torch(self._solver.mjw_model.actuator_biasprm)
        target_ke = self._deps.warp.to_torch(self._model.joint_target_ke)
        target_kd = self._deps.warp.to_torch(self._model.joint_target_kd)
        authored = {
            term: np.stack([getattr(item, f"actuator_{term}") for item in self._variant_metadata])[
                self._variant_assignment
            ]
            for term in ("kp", "kd")
        }

        def selected_values(term: str, public_row: int) -> Any:
            return torch.as_tensor(
                np.ascontiguousarray(authored[term][rows, public_row]),
                dtype=torch.float32,
                device=env_rows.device,
            )

        for dof in selected_dofs:
            position_row = next(
                (
                    row
                    for row in actuators
                    if self._metadata.actuator_target_qvel_adrs[row] == dof
                    and self._metadata.actuator_target_kinds[row] == "position"
                ),
                None,
            )
            damping_row = (
                next(
                    row
                    for row in actuators
                    if self._metadata.actuator_target_qvel_adrs[row] == dof
                    and self._metadata.actuator_target_kinds[row] == "velocity"
                )
                if any(
                    self._metadata.actuator_target_qvel_adrs[row] == dof
                    and self._metadata.actuator_target_kinds[row] == "velocity"
                    for row in actuators
                )
                else position_row
            )
            assert damping_row is not None
            model_rows = env_rows * self._metadata.nv + dof
            if position_row is not None:
                target_ke[model_rows] = scale_value * selected_values("kp", position_row)
            target_kd[model_rows] = scale_value * selected_values("kd", damping_row)

        for public_row, native_row in zip(actuators, native_rows, strict=True):
            kind = self._metadata.actuator_target_kinds[public_row]
            terms = ("kp", "kd") if kind == "position" else ("kd",)
            for term in terms:
                values = selected_values(term, int(public_row))
                if term == "kp":
                    gainprm[env_rows, int(native_row), 0] = scale_value * values
                    biasprm[env_rows, int(native_row), 1] = -scale_value * values
                else:
                    if kind == "velocity":
                        gainprm[env_rows, int(native_row), 0] = scale_value * values
                    biasprm[env_rows, int(native_row), 2] = -scale_value * values
        self._deps.warp.synchronize_device(self._device)

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT

    def get_deformable_names(self) -> tuple[str, ...]:
        coupled = self._coupled_deformables
        return () if coupled is None else tuple(mesh.name for mesh in coupled.meshes)

    def get_deformable_capabilities(self) -> CapabilityReport:
        if self._coupled_deformables is None:
            return super().get_deformable_capabilities()
        return get_deformable_capabilities(self.backend_type, profile="coupled")

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        self._require_state("deformable state views")
        coupled = self._coupled_deformables
        if coupled is None:
            return super().get_deformable_views(name, device)
        self._tensor_device(device)
        return coupled.get_views(name)

    def _deformable_reset_indices(self, env_indices: Any) -> Any:
        import torch

        device = self._tensor_device()
        if env_indices is None:
            return torch.arange(self._num_envs, dtype=torch.int64, device=device)
        if not isinstance(env_indices, torch.Tensor) or env_indices.device != device:
            raise TypeError(f"Newton deformable indices must be a tensor on {device}")
        if env_indices.ndim != 1 or not env_indices.is_contiguous():
            raise ValueError("Newton deformable indices must be contiguous and one-dimensional")
        if env_indices.dtype == torch.bool:
            if tuple(env_indices.shape) != (self._num_envs,):
                raise ValueError("Newton deformable mask must match num_envs")
            return env_indices.nonzero().flatten()
        if env_indices.dtype != torch.int64:
            raise TypeError("Newton deformable indices must be int64 or bool")
        if env_indices.numel():
            self._validate_torch_reset_rows(env_indices)
        return env_indices

    def _reset_coupled_history(self, rows: Any) -> None:
        import torch

        mask = torch.zeros(self._num_envs + 1, dtype=torch.bool, device=self._tensor_device())
        mask[rows] = True
        torch.cuda.current_stream(self._tensor_device()).synchronize()
        self._reset_native_solver(self._deps.warp.from_torch(mask), flags=0)
        self._deps.warp.synchronize_device(self._device)

    def set_deformable_state_tensor(
        self, name: str, env_indices: Any, positions: Any, velocities: Any
    ) -> None:
        self._require_state("deformable tensor state commit")
        coupled = self._coupled_deformables
        if coupled is None:
            super().set_deformable_state_tensor(name, env_indices, positions, velocities)
            return
        rows = self._deformable_reset_indices(env_indices)
        views = coupled.get_views(name)
        expected = (int(rows.numel()), int(views["positions"].shape[1]), 3)
        self._validate_generalized_force_tensor(positions, expected, "nodal positions")
        self._validate_generalized_force_tensor(velocities, expected, "nodal velocities")
        if rows.numel():
            try:
                coupled.write_rows(name, rows, positions, velocities)
                self._reset_coupled_history(rows)
            except BaseException:
                self._entity_faulted = True
                raise

    def set_deformable_force_tensor(self, name: str, forces: Any) -> None:
        import torch

        self._require_state("deformable tensor force")
        coupled = self._coupled_deformables
        if coupled is None:
            super().set_deformable_force_tensor(name, forces)
            return
        target = coupled.forces[name]
        self._validate_generalized_force_tensor(forces, tuple(target.shape), "nodal force")
        with torch.no_grad():
            target.copy_(forces)
        torch.cuda.current_stream(self._tensor_device()).synchronize()

    def reset_deformables_tensor(self, env_indices: Any | None = None) -> None:
        self._require_state("deformable tensor reset")
        coupled = self._coupled_deformables
        if coupled is None:
            super().reset_deformables_tensor(env_indices)
            return
        rows = self._deformable_reset_indices(env_indices)
        if rows.numel():
            try:
                coupled.restore_rows(rows)
                self._reset_coupled_history(rows)
            except BaseException:
                self._entity_faulted = True
                raise

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=frozenset({"qpos", "qvel", "ctrl"}),
            sensor_views=True,
            stepping=True,
            generalized_force_injection=True,
            actuator_gain_scaling=True,
            selected_reset=True,
            reset_randomization=True,
            device_reset_randomization=True,
            packed_reset=True,
            packed_reset_fields=frozenset({RESET_TERM_KP, RESET_TERM_KD}),
            mask_selected_reset=True,
            tracked_body_views=True,
            batched_body_pair_contacts=True,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership=(
                "backend synchronizes Newton's device stream before returning; "
                "caller owns subsequent Torch stream ordering"
            ),
            # Declare the Torch family; ``_tensor_device`` validates the exact
            # backend-bound CUDA index at the tensor-method boundary.
            torch_devices=(self._device.split(":", 1)[0],),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
        )

    def get_tensor_runtime_diagnostics(self) -> dict[str, TensorRuntimeDiagnostic]:
        return {
            "cuda_graph": TensorRuntimeDiagnostic(
                requested=self._use_cuda_graph,
                enabled=self._cuda_graph_enabled,
                disable_reason=self._cuda_graph_disable_reason,
            )
        }

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self._metadata.nq, nv=self._metadata.nv)

    @property
    def _portable_entity_count(self) -> int:
        if self._entity_layout is not None:
            return len(self._entity_layout.entities)
        return len(self._entity_runtimes)

    @property
    def _portable_multi_entity(self) -> bool:
        # Single-entity portable scenes keep the whole-model tensor paths: their
        # one articulation view covers the model, so the per-entity
        # gather/scatter below only engages for genuinely multi-entity scenes.
        return self._portable_mode and self._portable_entity_count > 1

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        requested = (fields,) if isinstance(fields, str) else fields
        supported = {"qpos", "qvel", "ctrl"}
        selected = supported if requested is None else set(requested)
        unsupported = selected - supported
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise NotImplementedError(f"Newton tensor state fields are unsupported: {names}")
        resolved_device = self._tensor_device(device)
        self._tensor_ensure_state()
        assert self._tensor_qpos is not None
        assert self._tensor_qvel is not None
        if self._tensor_qpos.device != resolved_device:
            raise ValueError(
                f"Newton tensor state lives on {self._tensor_qpos.device}, not {resolved_device}"
            )
        result: dict[str, Any] = {}
        if "qpos" in selected:
            result["qpos"] = self._tensor_qpos
        if "qvel" in selected:
            result["qvel"] = self._tensor_qvel
        if "ctrl" in selected:
            assert self._tensor_ctrl is not None
            result["ctrl"] = self._tensor_ctrl
        return result

    def get_sensor_names(self) -> tuple[str, ...]:
        """Authored sensor plans followed by the derived deformable sensor namespace."""
        authored = tuple(plan.name for plan in self._metadata.sensor_plans)
        aliases = tuple(
            f"{self._composed_scene.layout.entities[0].name}/{name}"
            for name in authored
        ) if self._composed_scene is not None and self._composed_scene.layout.entities else ()
        derived = self._derived_deformable_sensor_names()
        if self._coupled_deformables is not None and not derived:
            from unisim.backend.deformable import derived_deformable_sensor_names

            mesh_names = tuple(mesh.name for mesh in self._coupled_deformables.meshes)
            mesh_counts = {
                mesh.name: len(mesh.vertices) for mesh in self._coupled_deformables.meshes
            }
            derived = derived_deformable_sensor_names(mesh_names, mesh_counts)
        tracked = tuple(
            f"track_{field}_{name}"
            for name in self._body_ids
            for field in ("pos_w_", "quat_w_", "linvel_w_", "angvel_w_")
        )
        return (*authored, *aliases, *tracked, *derived)

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        """Resolve authored frame sensors used as UniLab site selectors."""
        available = set(self.get_sensor_names())
        result: list[int] = []
        for index, name in enumerate(names):
            local = str(name).split("/", 1)[-1]
            if local not in available:
                raise KeyError(f"unknown Newton site sensor {name!r}")
            result.append(index)
        return np.asarray(result, dtype=np.int32)

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return a live device view for the negotiated G1 sensor subset."""

        local_name = str(name).split("/", 1)[-1]
        if local_name in {plan.name for plan in self._metadata.sensor_plans}:
            name = local_name
        elif str(name).startswith("track_"):
            prefix, body_name = self._tensor_tracked_body_request(str(name))
            if prefix is not None:
                candidate = local_name if local_name in self._body_ids else body_name
                name = prefix + candidate
        derived = self._derived_deformable_sensor(name)
        if derived is not None:
            self._tensor_device(device)
            return derived
        resolved_device = self._tensor_device(device)
        self._resolve_tensor_sensor_request(name)
        self._tensor_ensure_state()
        if self._tensor_body_state_stale:
            self._tensor_refresh_body_state()
        assert self._tensor_body_pos is not None
        assert self._tensor_body_quat is not None
        assert self._tensor_body_lin_vel is not None
        assert self._tensor_body_ang_vel is not None
        if self._tensor_body_pos.device != resolved_device:
            raise ValueError(
                f"Newton tensor sensors live on {self._tensor_body_pos.device}, "
                f"not {resolved_device}"
            )

        prefix, body_name = self._tensor_tracked_body_request(name)
        if prefix is not None:
            try:
                body_id = self._body_ids[body_name]
            except KeyError as exc:
                raise KeyError(f"unknown Newton tensor tracked body {body_name!r}") from exc
            if prefix == "track_pos_w_":
                return self._tensor_body_pos[:, body_id]
            if prefix == "track_quat_w_":
                return self._tensor_body_quat[:, body_id]
            if prefix == "track_linvel_w_":
                return self._tensor_body_lin_vel[:, body_id]
            if prefix == "track_angvel_w_":
                return self._tensor_body_ang_vel[:, body_id]

        plan = self._tensor_named_sensor_plan(name)
        if plan.kind in ("contact", "body_pair_contact"):
            new_binding = name not in self._tensor_sensor_views
            self._tensor_bind_contact_view(plan)
            if self._tensor_contacts_stale or (new_binding and self._tensor_contacts_allow_decode):
                self._tensor_refresh_contact_views()
        elif plan.kind in ("framepos", "framequat"):
            self._tensor_refresh_frame_sensor(plan)
        else:
            self._tensor_refresh_named_sensor(plan)
        return self._tensor_sensor_views[name]

    def get_tracked_body_views(
        self,
        body_names: Sequence[str] | None = None,
        device: Any | None = None,
    ) -> TrackedBodyStateViews:
        """Return persistent ordered selections of the public Newton body state."""
        import torch

        declared = tuple(self._body_ids)
        if body_names is None:
            names = declared
        else:
            if isinstance(body_names, (str, bytes)):
                raise TypeError("Newton tracked-body view names must be a sequence of strings")
            names = tuple(body_names)
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise TypeError("Newton tracked-body view names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"Newton tracked-body view names must be unique: {names}")
        missing = [name for name in names if name not in self._body_ids]
        if missing:
            raise ValueError(
                f"Newton tracked-body views requested unknown bodies {missing}; "
                f"available={list(declared)}"
            )

        resolved_device = self._tensor_device(device)
        self._tensor_ensure_state()
        if self._tensor_body_state_stale:
            self._tensor_refresh_body_state()
        assert self._tensor_body_pos is not None
        if self._tensor_body_pos.device != resolved_device:
            raise ValueError(
                f"Newton tracked-body views live on {self._tensor_body_pos.device}, "
                f"not {resolved_device}"
            )
        binding = self._tensor_tracked_body_views.get(names)
        if binding is None:
            columns = torch.tensor(
                [self._body_ids[name] for name in names],
                dtype=torch.int64,
                device=resolved_device,
            )
            views = TrackedBodyStateViews(
                body_names=names,
                pos_w=torch.empty(
                    (self._num_envs, len(names), 3),
                    dtype=torch.float32,
                    device=resolved_device,
                ),
                quat_w=torch.empty(
                    (self._num_envs, len(names), 4),
                    dtype=torch.float32,
                    device=resolved_device,
                ),
                lin_vel_w=torch.empty(
                    (self._num_envs, len(names), 3),
                    dtype=torch.float32,
                    device=resolved_device,
                ),
                ang_vel_w=torch.empty(
                    (self._num_envs, len(names), 3),
                    dtype=torch.float32,
                    device=resolved_device,
                ),
            )
            binding = (columns, views)
            self._tensor_tracked_body_views[names] = binding
        self._tensor_publish_tracked_body_views()
        return binding[1]

    def bind_body_pair_contact_views(
        self, names: Sequence[str], device: Any | None = None
    ) -> BodyPairContactBatch:
        """Bind one persistent, caller-ordered body-pair contact slot block."""
        import torch

        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError("Newton body-pair contact names must be a sequence of strings")
        requested = tuple(names)
        if not requested or any(not isinstance(name, str) or not name for name in requested):
            raise TypeError("Newton body-pair contact names must be non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError(f"Newton body-pair contact names must be unique: {requested}")
        resolved_device = self._tensor_device(device)
        plans: list[NewtonSensorPlan] = []
        for name in requested:
            plan = self._tensor_named_sensor_plan(name)
            if plan.kind != "body_pair_contact":
                raise ValueError(
                    f"Newton sensor {name!r} is not an ordered body-pair contact sensor"
                )
            plans.append(plan)

        cached = self._tensor_body_pair_contact_batches.get(requested)
        if cached is not None:
            if cached.active.device != resolved_device:
                raise ValueError(
                    f"Newton body-pair contact batch lives on {cached.active.device}, "
                    f"not {resolved_device}"
                )
            self.refresh_body_pair_contact_views(requested)
            return cached

        self._tensor_ensure_state()
        batch = BodyPairContactBatch(
            sensor_names=requested,
            active=torch.zeros(
                (self._num_envs, len(requested)), dtype=torch.bool, device=resolved_device
            ),
            count=torch.zeros(
                (self._num_envs, len(requested)), dtype=torch.int32, device=resolved_device
            ),
            position_w=torch.zeros(
                (self._num_envs, len(requested), 3), dtype=torch.float32, device=resolved_device
            ),
            force_w=torch.zeros(
                (self._num_envs, len(requested), 3), dtype=torch.float32, device=resolved_device
            ),
        )
        self._tensor_body_pair_contact_batches[requested] = batch
        newly_bound: list[NewtonSensorPlan] = []
        for slot, (name, plan) in enumerate(zip(requested, plans, strict=True)):
            existing = self._tensor_sensor_views.get(name)
            if existing is not None:
                batch.active[:, slot].copy_(existing.active)
                batch.count[:, slot].copy_(existing.count)
                batch.position_w[:, slot].copy_(existing.position_w)
                batch.force_w[:, slot].copy_(existing.force_w)
                continue
            self._tensor_sensor_views[name] = BodyPairContactData(
                active=batch.active[:, slot],
                count=batch.count[:, slot],
                position_w=batch.position_w[:, slot],
                force_w=batch.force_w[:, slot],
            )
            self._tensor_bound_contact_plans.append(plan)
            newly_bound.append(plan)
        if newly_bound:
            self._tensor_rebuild_body_pair_contact_index()
            self._tensor_contacts_stale = True
        if not self._deferred_contact_publication and (
            self._tensor_contacts_allow_decode and (self._tensor_contacts_stale or newly_bound)
        ):
            self._tensor_refresh_contact_views()
        elif not newly_bound:
            self._tensor_publish_body_pair_contact_batches()
        return batch

    def refresh_body_pair_contact_views(self, names: Sequence[str] | None = None) -> None:
        """Publish the latest completed Newton contacts to whole slot groups."""
        requested = (
            tuple(
                dict.fromkeys(
                    name
                    for batch_names in self._tensor_body_pair_contact_batches
                    for name in batch_names
                )
            )
            if names is None
            else tuple(names)
        )
        if isinstance(names, (str, bytes)):
            raise TypeError("Newton body-pair refresh names must be a sequence of strings")
        if not requested:
            return
        for name in requested:
            plan = self._tensor_named_sensor_plan(name)
            if plan.kind != "body_pair_contact":
                raise ValueError(
                    f"Newton sensor {name!r} is not an ordered body-pair contact sensor"
                )
            if name not in self._tensor_sensor_views:
                self._tensor_bind_contact_view(plan)
        if self._tensor_contacts_stale:
            self._tensor_refresh_contact_views()
        else:
            self._tensor_publish_body_pair_contact_batches()

    def _tensor_tracked_body_request(self, name: str) -> tuple[str | None, str]:
        for prefix in (
            "track_pos_w_",
            "track_quat_w_",
            "track_linvel_w_",
            "track_angvel_w_",
        ):
            if name.startswith(prefix):
                return prefix, name[len(prefix) :]
        return None, name

    def _resolve_tensor_sensor_request(self, name: str) -> None:
        """Validate a negotiated request before allocating or refreshing state."""

        prefix, body_name = self._tensor_tracked_body_request(name)
        if prefix is None:
            self._tensor_named_sensor_plan(name)
            return
        if not body_name:
            raise KeyError("Newton tensor tracked body name must not be empty")
        try:
            self._body_ids[body_name]
        except KeyError as exc:
            raise KeyError(f"unknown Newton tensor tracked body {body_name!r}") from exc
        return

    def _tensor_named_sensor_plan(self, name: str) -> Any:
        expected = {
            "pelvis_local_linvel": "velocimeter",
            "torso_gyro": "gyro",
            "torso_upvector": "framezaxis",
        }
        tensor_kinds = {
            "velocimeter": "velocimeter",
            "gyro": "gyro",
            "framezaxis": "framezaxis",
            "framepos": "framepos",
            "framequat": "framequat",
            "framelinvel": "framelinvel",
            "frameangvel": "frameangvel",
            "contact": "contact",
            "body_pair_contact": "body_pair_contact",
        }
        for plan in self._metadata.sensor_plans:
            if plan.name != name:
                continue
            expected_kind = expected.get(name) or tensor_kinds.get(plan.kind)
            expected_dim = 4 if plan.kind == "framequat" else 3
            if plan.kind == "contact":
                expected_dim = 1
            elif plan.kind == "body_pair_contact":
                expected_dim = 7
            if expected_kind != plan.kind or plan.dim != expected_dim:
                raise NotImplementedError(
                    f"Newton tensor sensor {name!r} has unsupported kind {plan.kind!r}"
                )
            return plan
        supported = sorted(set(expected) | set(tensor_kinds))
        raise NotImplementedError(
            f"Newton tensor sensor view is unsupported: {name!r}; supported kinds: "
            f"{', '.join(supported)}"
        )

    def _tensor_refresh_named_sensor(self, plan: Any) -> None:
        """Project one site-local sensor from device-resident body state."""

        import torch

        from unisim.utils import math as tensor_math

        name = str(plan.name)
        row = int(plan.body_id) - 1
        if row < 0 or row >= len(self._body_names):
            raise RuntimeError(f"Newton tensor sensor {name!r} has an invalid body binding")
        constants = self._tensor_sensor_constants.get(name)
        if constants is None:
            device = self._tensor_body_pos.device
            constants = (
                torch.from_numpy(np.ascontiguousarray(plan.site_pos, dtype=np.float32)).to(device),
                torch.from_numpy(np.ascontiguousarray(plan.site_quat, dtype=np.float32)).to(device),
            )
            self._tensor_sensor_constants[name] = constants
        site_pos, site_quat = constants

        body_quat = self._tensor_body_quat[:, row]
        world_from_site = tensor_math.quat_mul(body_quat, site_quat)
        if plan.kind == "framezaxis":
            world_z = torch.zeros_like(body_quat[..., :3])
            world_z[..., 2] = 1.0
            values = tensor_math.quat_apply(world_from_site, world_z)
            output = self._tensor_sensor_views.get(name)
            if output is None:
                output = torch.empty_like(values)
                self._tensor_sensor_views[name] = output
            output.copy_(values)
            return

        body_lin_vel = self._tensor_body_lin_vel[:, row]
        body_ang_vel = self._tensor_body_ang_vel[:, row]
        if plan.kind == "gyro":
            values = tensor_math.quat_apply_inverse(world_from_site, body_ang_vel)
        else:
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            site_velocity = body_lin_vel + torch.linalg.cross(body_ang_vel, offset_w)
            values = tensor_math.quat_apply_inverse(world_from_site, site_velocity)

        output = self._tensor_sensor_views.get(name)
        if output is None:
            output = torch.empty_like(values)
            self._tensor_sensor_views[name] = output
        output.copy_(values)

    def _tensor_refresh_frame_sensor(self, plan: Any) -> None:
        """Publish one world-referenced frame sensor from stable body mirrors."""

        import torch

        from unisim.utils import math as tensor_math

        name = str(plan.name)
        row = int(plan.body_id) - 1
        if row < 0 or row >= len(self._body_names):
            raise RuntimeError(f"Newton tensor sensor {name!r} has an invalid body binding")
        constants = self._tensor_sensor_constants.get(name)
        if constants is None:
            if plan.site_pos is None or plan.site_quat is None:
                raise NotImplementedError(
                    f"Newton tensor frame sensor {name!r} lacks site-local identity"
                )
            device = self._tensor_body_pos.device
            constants = (
                torch.from_numpy(np.ascontiguousarray(plan.site_pos, dtype=np.float32)).to(device),
                torch.from_numpy(np.ascontiguousarray(plan.site_quat, dtype=np.float32)).to(device),
            )
            self._tensor_sensor_constants[name] = constants
        site_pos, site_quat = constants
        body_pos = self._tensor_body_pos[:, row]
        body_quat = self._tensor_body_quat[:, row]
        body_lin_vel = self._tensor_body_lin_vel[:, row]
        body_ang_vel = self._tensor_body_ang_vel[:, row]
        world_from_site = tensor_math.quat_mul(body_quat, site_quat)
        if plan.kind == "framepos":
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            values = body_pos + offset_w
        elif plan.kind == "framequat":
            values = world_from_site
        elif plan.kind == "framelinvel":
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            values = body_lin_vel + torch.linalg.cross(body_ang_vel, offset_w)
        elif plan.kind == "frameangvel":
            values = body_ang_vel
        else:  # pragma: no cover - guarded by _tensor_named_sensor_plan
            raise NotImplementedError(
                f"Newton tensor sensor {name!r} has unsupported kind {plan.kind!r}"
            )
        output = self._tensor_sensor_views.get(name)
        if output is None or tuple(output.shape) != tuple(values.shape):
            output = torch.empty_like(values)
            self._tensor_sensor_views[name] = output
        output.copy_(values)

    def _tensor_bind_contact_mappings(self) -> None:
        """Upload immutable contact mappings once on the materialization path."""
        import torch

        if self._shape_world is None or self._shape_body is None:
            raise RuntimeError("newton backend is not materialized; cannot bind contacts")
        device = self._tensor_device()
        self._tensor_contact_shape_world = torch.as_tensor(
            self._shape_world, device=device, dtype=torch.int64
        )
        self._tensor_contact_shape_body = torch.as_tensor(
            self._shape_body, device=device, dtype=torch.int64
        )
        self._tensor_contact_ordinals = torch.arange(
            int(self._contacts.rigid_contact_shape0.shape[0]),
            device=device,
            dtype=torch.int64,
        )
        warp_device = self._deps.warp.get_device(self._device)
        self._tensor_contact_execution_stream = torch.cuda.ExternalStream(
            int(warp_device.stream.cuda_stream), device=device
        )
        self._tensor_contact_pairs = {
            name: (
                torch.as_tensor(pair[0], device=device, dtype=torch.int64),
                torch.as_tensor(pair[1], device=device, dtype=torch.int64),
            )
            for name, pair in self._contact_sensor_pairs.items()
        }
        self._tensor_contact_body_pairs = {
            name: (
                torch.as_tensor(pair[0], device=device, dtype=torch.int64),
                torch.as_tensor(pair[1], device=device, dtype=torch.int64),
            )
            for name, pair in self._contact_sensor_body_pairs.items()
        }

    def _tensor_bind_contact_view(self, plan: NewtonSensorPlan) -> None:
        """Allocate one persistent contact view without decoding a stale manifold."""
        import torch

        name = str(plan.name)
        if name in self._tensor_sensor_views:
            return
        device = self._tensor_device()
        if plan.kind == "contact":
            output = torch.zeros((self._num_envs,), dtype=torch.bool, device=device)
        else:
            output = BodyPairContactData(
                active=torch.zeros((self._num_envs,), dtype=torch.bool, device=device),
                count=torch.zeros((self._num_envs,), dtype=torch.int32, device=device),
                position_w=torch.zeros((self._num_envs, 3), dtype=torch.float32, device=device),
                force_w=torch.zeros((self._num_envs, 3), dtype=torch.float32, device=device),
            )
        self._tensor_sensor_views[name] = output
        self._tensor_bound_contact_plans.append(plan)
        self._tensor_rebuild_body_pair_contact_index()

    def _tensor_rebuild_body_pair_contact_index(self) -> None:
        """Build an immutable unique-pair lookup with ordered-plan fan-out."""
        import torch

        plans = tuple(
            plan for plan in self._tensor_bound_contact_plans if plan.kind == "body_pair_contact"
        )
        self._tensor_body_pair_contact_plans = plans
        self._tensor_body_pair_contact_a = None
        self._tensor_body_pair_contact_keys = None
        self._tensor_body_pair_contact_groups = None
        self._tensor_body_pair_contact_group_a = None
        self._tensor_body_pair_contact_group_b = None
        self._tensor_body_pair_contact_count = None
        self._tensor_body_pair_contact_position = None
        self._tensor_body_pair_contact_position_b = None
        self._tensor_body_pair_contact_force = None
        self._tensor_body_pair_contact_plan_count = None
        self._tensor_body_pair_contact_plan_position = None
        self._tensor_body_pair_contact_plan_position_b = None
        self._tensor_body_pair_contact_plan_force = None
        if len(plans) < _VECTORIZED_BODY_PAIR_CONTACT_MIN_PLANS:
            return

        try:
            pairs = [self._tensor_contact_body_pairs[str(plan.name)] for plan in plans]
            host_pairs = [self._contact_sensor_body_pairs[str(plan.name)] for plan in plans]
        except KeyError as exc:
            raise RuntimeError(
                f"newton body-pair contact sensor lacks a public body mapping: {exc.args[0]}"
            ) from exc

        body_a = torch.stack([pair[0] for pair in pairs])
        body_b = torch.stack([pair[1] for pair in pairs])
        stride = int(max(np.asarray(pair).max() for pair in host_pairs)) + 1
        maximum_key = ((self._num_envs - 1) * stride + stride - 1) * stride + (stride - 1)
        if maximum_key > np.iinfo(np.int64).max:
            raise NotImplementedError("newton body-pair contact lookup exceeds int64 key capacity")
        worlds = torch.arange(self._num_envs, device=body_a.device, dtype=torch.int64)
        flat_keys = (
            (worlds[None, :] * stride + torch.minimum(body_a, body_b)) * stride
            + torch.maximum(body_a, body_b)
        ).reshape(-1)
        sorted_keys, order = flat_keys.sort()
        keys, sorted_groups = torch.unique_consecutive(sorted_keys, return_inverse=True)
        groups = torch.empty_like(order)
        groups[order] = sorted_groups
        group_count = keys.numel()
        canonical_a = torch.minimum(body_a, body_b).reshape(-1)
        canonical_b = torch.maximum(body_a, body_b).reshape(-1)
        group_a = torch.empty(group_count, dtype=body_a.dtype, device=body_a.device)
        group_b = torch.empty_like(group_a)
        group_a[groups] = canonical_a
        group_b[groups] = canonical_b
        output_size = len(plans) * self._num_envs
        self._tensor_body_pair_contact_a = body_a
        self._tensor_body_pair_contact_keys = keys
        self._tensor_body_pair_contact_groups = groups
        self._tensor_body_pair_contact_group_a = group_a
        self._tensor_body_pair_contact_group_b = group_b
        self._tensor_body_pair_contact_stride = stride
        self._tensor_body_pair_contact_count = torch.zeros(
            (group_count + 1,), dtype=torch.int32, device=body_a.device
        )
        self._tensor_body_pair_contact_position = torch.zeros(
            (group_count + 1, 3), dtype=torch.float32, device=body_a.device
        )
        self._tensor_body_pair_contact_position_b = torch.zeros_like(
            self._tensor_body_pair_contact_position
        )
        self._tensor_body_pair_contact_force = torch.zeros(
            (group_count + 1, 3), dtype=torch.float32, device=body_a.device
        )
        self._tensor_body_pair_contact_plan_count = torch.zeros(
            (output_size,), dtype=torch.int32, device=body_a.device
        )
        self._tensor_body_pair_contact_plan_position = torch.zeros(
            (output_size, 3), dtype=torch.float32, device=body_a.device
        )
        self._tensor_body_pair_contact_plan_position_b = torch.zeros_like(
            self._tensor_body_pair_contact_plan_position
        )
        self._tensor_body_pair_contact_plan_force = torch.zeros(
            (output_size, 3), dtype=torch.float32, device=body_a.device
        )

    def _tensor_decode_contacts(self) -> dict[str, Any]:
        """Decode fixed-capacity native contacts without a scalar host readback."""
        import torch

        from unisim.utils import math as tensor_math

        self._solver.update_contacts(self._contacts)
        shape0 = self._deps.warp.to_torch(self._contacts.rigid_contact_shape0)
        shape1 = self._deps.warp.to_torch(self._contacts.rigid_contact_shape1)
        shape_world = self._tensor_contact_shape_world
        shape_body = self._tensor_contact_shape_body
        safe_shape0 = shape0.clamp(min=0)
        safe_shape1 = shape1.clamp(min=0)
        world0 = shape_world[safe_shape0]
        world1 = shape_world[safe_shape1]
        world = torch.maximum(world0, world1)
        safe_world = world.clamp(min=0, max=self._num_envs - 1)
        contact_count = self._deps.warp.to_torch(self._contacts.rigid_contact_count)
        if contact_count.numel() == 1:
            within_count = self._tensor_contact_ordinals < contact_count[0]
        else:
            within_count = self._tensor_contact_ordinals < contact_count[safe_world]
        valid = (
            within_count
            & ((world0 == world1) | (world0 < 0) | (world1 < 0))
            & (world >= 0)
            & (world < self._num_envs)
        )
        body0 = shape_body[safe_shape0]
        body1 = shape_body[safe_shape1]
        body_q = self._deps.warp.to_torch(self._state.body_q)
        transform0 = body_q[body0.clamp(min=0)]
        transform1 = body_q[body1.clamp(min=0)]
        quat0 = torch.cat((transform0[:, 6:7], transform0[:, 3:6]), dim=1)
        quat1 = torch.cat((transform1[:, 6:7], transform1[:, 3:6]), dim=1)
        local0 = self._deps.warp.to_torch(self._contacts.rigid_contact_point0)
        local1 = self._deps.warp.to_torch(self._contacts.rigid_contact_point1)
        position0 = transform0[:, :3] + tensor_math.quat_apply(quat0, local0)
        position1 = transform1[:, :3] + tensor_math.quat_apply(quat1, local1)
        position0 = torch.where((body0 >= 0)[:, None], position0, local0)
        position1 = torch.where((body1 >= 0)[:, None], position1, local1)
        force0 = (
            None
            if self._contacts.force is None
            else self._deps.warp.to_torch(self._contacts.force)[:, :3]
        )
        return {
            "shape0": shape0,
            "shape1": shape1,
            "safe_shape0": safe_shape0,
            "safe_shape1": safe_shape1,
            "body0": body0,
            "body1": body1,
            "world": world,
            "safe_world": safe_world,
            "valid": valid,
            "position0": position0,
            "position1": position1,
            "force0": force0,
        }

    def _tensor_refresh_contact_views(self) -> None:
        """Decode once, then fan out one snapshot to bound contact views only."""
        import torch

        if not self._tensor_bound_contact_plans:
            self._tensor_contacts_stale = False
            return
        stream = self._tensor_contact_execution_stream
        with torch.cuda.stream(stream):
            snapshot = self._tensor_decode_contacts()
            if len(self._tensor_body_pair_contact_plans) >= (
                _VECTORIZED_BODY_PAIR_CONTACT_MIN_PLANS
            ):
                self._tensor_refresh_vectorized_body_pair_contacts(snapshot)
                for plan in self._tensor_bound_contact_plans:
                    if plan.kind == "contact":
                        self._tensor_refresh_contact_sensor(plan, snapshot)
                self._tensor_publish_body_pair_contact_batches()
                torch.cuda.current_stream(self._tensor_device()).wait_stream(stream)
                self._tensor_contacts_stale = False
                return
            for plan in self._tensor_bound_contact_plans:
                if plan.kind == "contact":
                    self._tensor_refresh_contact_sensor(plan, snapshot)
                else:
                    self._tensor_refresh_body_pair_contact_sensor(plan, snapshot)
            self._tensor_publish_body_pair_contact_batches()
        torch.cuda.current_stream(self._tensor_device()).wait_stream(stream)
        self._tensor_contacts_stale = False

    def _tensor_publish_body_pair_contact_batches(self) -> None:
        """Fan stable single-sensor fields into every public batch slot block."""
        for names, batch in self._tensor_body_pair_contact_batches.items():
            for slot, name in enumerate(names):
                output = self._tensor_sensor_views.get(name)
                if output is None:
                    raise RuntimeError(
                        f"Newton batched body-pair sensor {name!r} lost its bound view"
                    )
                batch.active[:, slot].copy_(output.active)
                batch.count[:, slot].copy_(output.count)
                batch.position_w[:, slot].copy_(output.position_w)
                batch.force_w[:, slot].copy_(output.force_w)

    def _tensor_refresh_vectorized_body_pair_contacts(self, snapshot: dict[str, Any]) -> None:
        """Aggregate each unordered pair once, then fan out to ordered plans."""
        import torch

        plans = self._tensor_body_pair_contact_plans
        indices = snapshot["valid"].nonzero(as_tuple=False).flatten()
        world = snapshot["world"][indices]
        body0 = snapshot["body0"][indices]
        body1 = snapshot["body1"][indices]
        contact_a = torch.minimum(body0, body1)
        contact_b = torch.maximum(body0, body1)
        stride = self._tensor_body_pair_contact_stride
        contact_keys = (world * stride + contact_a) * stride + contact_b
        sorted_keys = self._tensor_body_pair_contact_keys
        group_rows = torch.searchsorted(sorted_keys, contact_keys)
        group_rows = group_rows.clamp(max=sorted_keys.numel() - 1)
        key_matched = sorted_keys[group_rows] == contact_keys
        matched = (
            key_matched
            & (self._tensor_body_pair_contact_group_a[group_rows] == contact_a)
            & (self._tensor_body_pair_contact_group_b[group_rows] == contact_b)
        )
        group_rows = torch.where(
            matched, group_rows, torch.full_like(group_rows, sorted_keys.numel())
        )

        canonical_forward = body0 <= body1
        canonical_a_position = torch.where(
            canonical_forward[:, None],
            snapshot["position0"][indices],
            snapshot["position1"][indices],
        )
        canonical_b_position = torch.where(
            canonical_forward[:, None],
            snapshot["position1"][indices],
            snapshot["position0"][indices],
        )
        force = (
            snapshot["force0"][indices]
            * torch.where(canonical_forward, 1.0, -1.0).to(dtype=torch.float32)[:, None]
        )

        count = self._tensor_body_pair_contact_count
        position_a = self._tensor_body_pair_contact_position
        position_b = self._tensor_body_pair_contact_position_b
        force_sum = self._tensor_body_pair_contact_force
        count.zero_()
        position_a.zero_()
        position_b.zero_()
        force_sum.zero_()
        # The extra sink row discards unmatched contacts without a dynamic-shape
        # boolean gather in the per-substep hot path.
        count.index_add_(0, group_rows, matched.to(dtype=torch.int32))
        position_a.index_add_(
            0,
            group_rows,
            torch.where(matched[:, None], canonical_a_position, 0.0),
        )
        position_b.index_add_(
            0,
            group_rows,
            torch.where(matched[:, None], canonical_b_position, 0.0),
        )
        force_sum.index_add_(
            0,
            group_rows,
            torch.where(matched[:, None], force, 0.0),
        )

        groups = self._tensor_body_pair_contact_groups
        plan_count = self._tensor_body_pair_contact_plan_count
        plan_position_a = self._tensor_body_pair_contact_plan_position
        plan_position_b = self._tensor_body_pair_contact_plan_position_b
        plan_force = self._tensor_body_pair_contact_plan_force
        plan_group_a = self._tensor_body_pair_contact_group_a.index_select(0, groups)
        torch.index_select(count, 0, groups, out=plan_count)
        torch.index_select(position_a, 0, groups, out=plan_position_a)
        torch.index_select(position_b, 0, groups, out=plan_position_b)
        torch.index_select(force_sum, 0, groups, out=plan_force)
        body_a = self._tensor_body_pair_contact_a.reshape(-1)
        first_is_canonical_a = body_a == plan_group_a
        direction = torch.where(first_is_canonical_a, 1.0, -1.0).to(dtype=torch.float32)[:, None]
        plan_force.mul_(direction)

        count = plan_count.reshape(len(plans), self._num_envs)
        position_a = plan_position_a.reshape(len(plans), self._num_envs, 3)
        position_b = plan_position_b.reshape(len(plans), self._num_envs, 3)
        position = torch.where(
            first_is_canonical_a.reshape(len(plans), self._num_envs, 1, 1),
            position_a.unsqueeze(2),
            position_b.unsqueeze(2),
        ).squeeze(2)
        force_sum = plan_force.reshape(len(plans), self._num_envs, 3)
        denominator = count.clamp_min(1).to(dtype=torch.float32)[..., None]
        for plan_index, plan in enumerate(plans):
            output = self._tensor_sensor_views[str(plan.name)]
            output.count.copy_(count[plan_index])
            output.position_w.copy_(position[plan_index] / denominator[plan_index])
            output.force_w.copy_(force_sum[plan_index])
            output.active.copy_(count[plan_index] > 0)

    @staticmethod
    def _contact_plan_entity_names(plan: NewtonSensorPlan) -> set[str]:
        names = (plan.geom1_name, plan.geom2_name, plan.body1_name, plan.body2_name)
        return {name.split("/", 1)[0] for name in names if "/" in name}

    def _clear_contact_views(self, rows: Any, *, entity_names: set[str] | None = None) -> None:
        """Clear only reset rows and affected sensors without decoding contacts."""
        import torch

        if isinstance(rows, np.ndarray):
            device_rows = torch.as_tensor(rows, device=self._tensor_device(), dtype=torch.int64)
        else:
            device_rows = rows
        for plan in self._metadata.sensor_plans:
            if plan.kind not in ("contact", "body_pair_contact"):
                continue
            if entity_names is not None and self._contact_plan_entity_names(plan).isdisjoint(
                entity_names
            ):
                continue
            dirty = self._tensor_contact_host_dirty.setdefault(
                str(plan.name),
                torch.zeros((self._num_envs,), dtype=torch.bool, device=self._tensor_device()),
            )
            dirty.index_fill_(0, device_rows, True)
            output = self._tensor_sensor_views.get(plan.name)
            if output is None:
                continue
            if plan.kind == "contact":
                output.index_fill_(0, device_rows, 0)
            else:
                output.active.index_fill_(0, device_rows, 0)
                output.count.index_fill_(0, device_rows, 0)
                output.position_w.index_fill_(0, device_rows, 0)
                output.force_w.index_fill_(0, device_rows, 0)
        self._tensor_publish_body_pair_contact_batches()
        self._tensor_contacts_stale = False
        self._tensor_contacts_allow_decode = False

    def _tensor_refresh_contact_sensor(self, plan: Any, snapshot: dict[str, Any]) -> None:
        """Publish one exact geom-pair found tensor sensor from Newton contacts."""
        import torch

        name = str(plan.name)
        pair = self._tensor_contact_pairs.get(name)
        if pair is None:
            raise NotImplementedError(
                f"Newton tensor contact sensor {name!r} lacks a public geom-pair binding"
            )
        shape_a, shape_b = pair
        valid = snapshot["valid"]
        world = snapshot["world"][valid]
        shape0 = snapshot["shape0"][valid]
        shape1 = snapshot["shape1"][valid]
        pair_a = shape_a[world]
        pair_b = shape_b[world]
        matched = ((shape0 == pair_a) & (shape1 == pair_b)) | (
            (shape0 == pair_b) & (shape1 == pair_a)
        )
        found = torch.zeros((self._num_envs,), dtype=torch.bool, device=self._tensor_device())
        found[world[matched]] = True
        self._tensor_sensor_views[name].copy_(found)

    def _tensor_refresh_body_pair_contact_sensor(self, plan: Any, snapshot: dict[str, Any]) -> None:
        """Publish one ordered body-pair aggregate from the latest substep."""
        import torch

        name = str(plan.name)
        pair = self._tensor_contact_body_pairs.get(name)
        if pair is None:
            raise NotImplementedError(
                f"Newton tensor contact sensor {name!r} lacks a public body-pair binding"
            )
        if self._contacts.force is None:
            raise RuntimeError("newton body-pair contacts lack the public force buffer")
        body_a, body_b = pair
        device = self._tensor_device()
        world = snapshot["world"]
        safe_world = snapshot["safe_world"]
        body0 = snapshot["body0"]
        body1 = snapshot["body1"]
        pair_a = body_a[safe_world]
        pair_b = body_b[safe_world]
        forward = (body0 == pair_a) & (body1 == pair_b)
        reverse = (body0 == pair_b) & (body1 == pair_a)
        matched = snapshot["valid"] & (forward | reverse)

        position0 = snapshot["position0"]
        position1 = snapshot["position1"]
        first_body_position = torch.where(forward[:, None], position0, position1)
        force0 = snapshot["force0"]
        direction = torch.where(forward, 1.0, -1.0).to(dtype=force0.dtype)[:, None]

        matched_world = world[matched]
        count = torch.zeros((self._num_envs,), dtype=torch.int32, device=device)
        position = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=device)
        force = torch.zeros_like(position)
        count.index_add_(0, matched_world, torch.ones_like(matched_world, dtype=torch.int32))
        position.index_add_(0, matched_world, first_body_position[matched])
        force.index_add_(0, matched_world, force0[matched] * direction[matched])
        position = position / count.clamp_min(1).to(dtype=position.dtype)[:, None]

        output = self._tensor_sensor_views[name]
        output.active.copy_(count > 0)
        output.count.copy_(count)
        output.position_w.copy_(position)
        output.force_w.copy_(force)

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
        import torch

        self._require_state("tensor step")
        if self._pre_step_control_fn is not None:
            raise NotImplementedError(
                "Newton tensor stepping does not support host pre-step control callbacks"
            )
        if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
            raise ValueError(f"nsteps must be a positive integer, got {nsteps!r}")
        expected = (self._num_envs, self.num_actuators)
        if not isinstance(ctrl, torch.Tensor):
            raise TypeError("Newton tensor ctrl must be a torch.Tensor")
        if tuple(ctrl.shape) != expected:
            raise ValueError(
                f"Newton tensor ctrl must have shape {expected}, got {tuple(ctrl.shape)}"
            )
        if ctrl.dtype != torch.float32 or not bool(ctrl.is_contiguous()):
            raise TypeError("Newton tensor ctrl must be contiguous float32")
        self._tensor_device(ctrl.device)
        self._tensor_ensure_state()
        self._tensor_upload_control(ctrl)
        started = time.perf_counter()
        if self._cuda_graph_enabled:
            for _ in range(nsteps):
                self._replay_cuda_graph_substep()
        else:
            for _ in range(nsteps):
                self._physics_substep_current_control()
        self._time_cache += np.float32(nsteps * self._sim_dt)
        # The refresh contains the one device synchronization required to make
        # Warp state visible to Torch. Capacity was calibrated on the cold-path
        # materialization rollout; a per-step ``max(...).item()`` check would add
        # avoidable D2H scalar synchronizations to the device-resident hot path.
        self._tensor_refresh_state()
        if self._deferred_contact_publication:
            self._tensor_contacts_stale = True
        else:
            self._tensor_contacts_allow_decode = True
            if self._tensor_bound_contact_plans:
                self._tensor_refresh_contact_views()
            else:
                self._tensor_contacts_stale = True
        physics_ms = (time.perf_counter() - started) * 1000.0
        return {"timing": {"tensor_physics_ms": physics_ms, "tensor_host_cache_refresh_ms": 0.0}}

    def _validate_generalized_force_tensor(
        self, values: Any, expected: tuple[int, ...], name: str
    ) -> None:
        import torch

        if not isinstance(values, torch.Tensor):
            raise TypeError(f"Newton tensor {name} must be a torch.Tensor")
        if tuple(values.shape) != expected:
            raise ValueError(
                f"Newton tensor {name} must have shape {expected}, got {tuple(values.shape)}"
            )
        if values.dtype != torch.float32 or not bool(values.is_contiguous()):
            raise TypeError(f"Newton tensor {name} must be contiguous float32")
        self._tensor_device(values.device)

    def set_generalized_force_tensor(
        self,
        *,
        joint_f: Any | None = None,
        body_f: Any | None = None,
    ) -> None:
        """Inject persistent generalized forces consumed at every physics substep.

        ``joint_f`` is a contiguous float32 Torch tensor with shape
        ``(num_envs, nv)`` in public qvel column order. It is uploaded into
        Newton's ``Control.joint_f`` once and the solver consumes it at every
        substep until overwritten; ``state.clear_forces()`` never touches
        control arrays, and tensor/host resets do not clear it either.

        Free-joint columns are world force at the body origin followed by
        body-frame torque, dual to public qvel. They convert once at injection
        time into Newton's COM-origin linear velocity / world-angular-velocity
        dual: the force is unchanged and the native COM torque is
        ``R * torque_body - cross(R * body_ipos, force_world)``.

        Ball-joint torque columns inside ``joint_f`` are interpreted in the
        body frame, dual to the public qvel layout, and rotate into Newton's
        parent anchor frame with the ball's current orientation at injection
        time (mirroring the state write path). The resident wrench or torque is
        not re-transformed as the pose evolves afterwards; consumers tracking
        the pose, such as a per-substep wrist PD servo, rewrite the channel
        every substep.

        ``body_f`` is a contiguous float32 Torch tensor with shape
        ``(num_envs, num_bodies, 6)`` in public body order; each row is the
        world-frame spatial wrench ``(f_x, f_y, f_z, t_x, t_y, t_z)`` with the
        linear force applied at the body center of mass, matching
        ``State.body_f``. The adapter clears ``state.body_f`` through
        ``state.clear_forces()`` at the start of every substep and then
        re-applies this adapter-owned persistent buffer, so one write is
        consumed by every substep of ``step_tensor(nsteps=k)`` and by later
        eager or CUDA-graph steps until overwritten.

        A ``None`` channel is left unchanged; write all-zeros to clear a
        channel. Both channels compose with actuator controls uploaded by
        ``step_tensor``.
        """
        self._require_state("generalized force injection")
        if joint_f is None and body_f is None:
            raise ValueError("Newton generalized-force injection requires joint_f or body_f")
        if joint_f is not None:
            self._validate_generalized_force_tensor(
                joint_f, (self._num_envs, self._metadata.nv), "joint_f"
            )
            if self._portable_mode:
                self._inject_portable_joint_f(joint_f)
            else:
                self._assign_warp_tensor(
                    self._control.joint_f, self._joint_f_engine_layout(joint_f)
                )
        if body_f is not None:
            body_count = len(self._body_names)
            if int(self._model.body_count) != self._num_envs * body_count:
                raise RuntimeError(
                    "newton model body layout differs from the public body table: "
                    f"{int(self._model.body_count)} bodies for {self._num_envs} worlds of "
                    f"{body_count}"
                )
            self._validate_generalized_force_tensor(
                body_f, (self._num_envs, body_count, 6), "body_f"
            )
            flat = body_f.reshape(self._num_envs * body_count, 6)
            if self._portable_mode:
                flat = flat.index_select(0, self._portable_body_f_permutation())
            self._tensor_body_f_inject.assign(
                self._deps.warp.from_torch(flat, dtype=self._deps.warp.spatial_vector)
            )
            self._tensor_body_f_armed = True

    def _joint_f_engine_layout(self, joint_f: Any) -> Any:
        """Convert public-qvel-dual forces into Newton's native coordinates.

        A native free root uses COM-origin linear velocity and world angular
        velocity, unlike the public body-origin/body-frame pair. Its native
        torque therefore rotates the public body torque and subtracts the
        moment ``cross(root_offset_w, force_world)`` that moves the force from
        the body origin to the COM. Ball torques rotate into the parent anchor
        frame. Both conversions use the live pose only at injection time.
        """

        addresses = self._metadata.ball_joint_addresses
        if not addresses and not self._metadata.root_qvel_dim:
            return joint_f
        import torch

        from unisim.utils import math as tensor_math

        qpos_raw = self._deps.warp.to_torch(self._view.get_dof_positions(self._state)).squeeze(1)
        converted = joint_f.clone()
        if self._metadata.root_qvel_dim:
            xyzw = qpos_raw[:, 3:7]
            root_quat = torch.cat((xyzw[:, 3:4], xyzw[:, 0:3]), dim=1)
            if self._portable_mode:
                if self._tensor_body_ipos is None:
                    self._tensor_refresh_body_state()
                root_ipos = self._tensor_body_ipos[:, self._base_body_id]
            else:
                if self._tensor_root_ipos is None:
                    self._tensor_root_ipos = torch.tensor(
                        self._metadata.body_ipos[self._base_body_id + 1],
                        dtype=torch.float32,
                        device=joint_f.device,
                    )
                root_ipos = self._tensor_root_ipos
            root_offset = tensor_math.quat_apply(root_quat, root_ipos)
            converted[:, 3:6] = tensor_math.quat_apply(
                root_quat, joint_f[:, 3:6]
            ) - torch.linalg.cross(root_offset, joint_f[:, :3])
        for qpos_adr, qvel_adr in addresses:
            # Newton exposes ball coordinates as xyzw quaternions; the public
            # layout and the torch quat helpers are wxyz.
            xyzw = qpos_raw[:, qpos_adr : qpos_adr + 4]
            ball_quat = torch.cat((xyzw[:, 3:4], xyzw[:, 0:3]), dim=1)
            converted[:, qvel_adr : qvel_adr + 3] = tensor_math.quat_apply(
                ball_quat, joint_f[:, qvel_adr : qvel_adr + 3]
            )
        return converted

    def _inject_portable_joint_f(self, joint_f: Any) -> None:
        """Scatter public-qvel-dual forces through per-entity control views.

        Native free roots receive the same origin-to-COM wrench conversion as
        ``_joint_f_engine_layout``. Composite slide-plus-ball roots need no COM
        shift: their native coordinates already match the public mount-origin
        linear velocity, and only the terminal ball torque rotates frames.
        """

        import torch

        from unisim.utils import math as tensor_math

        indices = self._portable_tensor_layout()
        for entity_name, runtime in self._entity_runtimes.items():
            entry = indices[entity_name]
            v_columns = entry["v"]
            # Zero-DoF static entities own no generalized-force columns.
            if not v_columns.numel():
                continue
            # Advanced indexing copies, so the caller's tensor is never mutated.
            block = joint_f[:, v_columns]
            qpos_raw = None
            if entry["root_v"] is not None or entry["ball_v_local"]:
                qpos_raw = self._deps.warp.to_torch(
                    runtime.view.get_dof_positions(self._state)
                ).squeeze(1)
            if entry["root_v"] is not None:
                assert qpos_raw is not None
                xyzw = qpos_raw[:, 3:7]
                root_quat = torch.cat((xyzw[:, 3:4], xyzw[:, 0:3]), dim=1)
                if self._tensor_body_ipos is None:
                    self._tensor_refresh_body_state()
                root_ipos = self._tensor_body_ipos[:, entry["root_row"]]
                root_offset = tensor_math.quat_apply(root_quat, root_ipos)
                block[:, 3:6] = tensor_math.quat_apply(
                    root_quat, block[:, 3:6]
                ) - torch.linalg.cross(root_offset, block[:, :3])
            if entry["ball_v_local"]:
                assert qpos_raw is not None
                for local_q, local_v in zip(
                    entry["ball_q_local"], entry["ball_v_local"], strict=True
                ):
                    xyzw = qpos_raw[:, local_q : local_q + 4]
                    ball_quat = torch.cat((xyzw[:, 3:4], xyzw[:, 0:3]), dim=1)
                    block[:, local_v : local_v + 3] = tensor_math.quat_apply(
                        ball_quat, block[:, local_v : local_v + 3]
                    )
            runtime.view.set_dof_forces(
                self._control,
                self._deps.warp.from_torch(block.unsqueeze(1).contiguous()),
            )

    def _portable_body_f_permutation(self) -> Any:
        """Build the cached public-body-order to native flat-body row permutation."""

        import torch

        if self._tensor_body_f_perm is not None:
            return self._tensor_body_f_perm
        assert self._entity_layout is not None
        body_count = len(self._body_names)
        # World 0 holds one copy of every public body; entity view labels are
        # the same global template labels the composed model publishes.
        world_labels = list(self._model.body_label)[:body_count]
        local_native = [0] * body_count
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            view_labels = list(runtime.view.body_labels)
            for position, slot in enumerate(runtime.view_body_indices):
                public_row = entity.body_ids[position] - 1
                local_native[public_row] = world_labels.index(view_labels[int(slot)])
        inverse = [0] * body_count
        for public_row, native_slot in enumerate(local_native):
            inverse[native_slot] = public_row
        permutation = [
            world * body_count + inverse[native_slot]
            for world in range(self._num_envs)
            for native_slot in range(body_count)
        ]
        self._tensor_body_f_perm = torch.tensor(
            permutation, dtype=torch.int64, device=self._tensor_device()
        )
        return self._tensor_body_f_perm

    def _validate_tensor_reset_payload(
        self,
        randomization: TensorResetRandomizationPayload | None,
        *,
        row_count: int,
    ) -> TensorResetRandomizationPayload | None:
        """Validate selected-row or full-width device PD gain tables."""

        if randomization is None:
            return None
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError(
                "newton tensor reset randomization requires a TensorResetRandomizationPayload"
            )
        if randomization.is_empty():
            return None
        validate_tensor_reset_payload(randomization, device=self._device)
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(
                "newton tensor reset randomization does not support device terms: "
                + ", ".join(sorted(unsupported))
            )
        import torch

        for term in (RESET_TERM_KP, RESET_TERM_KD):
            value = getattr(randomization, term)
            if value is None:
                continue
            expected = (row_count, self.num_actuators)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"newton tensor reset {term} must be a torch.Tensor")
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"newton tensor reset {term} must have shape {expected}, "
                    f"got {tuple(value.shape)}"
                )
            if value.dtype != torch.float32 or not bool(value.is_contiguous()):
                raise TypeError(f"newton tensor reset {term} must be contiguous float32")
            try:
                self._tensor_device(value.device)
            except ValueError:
                raise ValueError(
                    f"newton tensor reset {term} must live on the device plane "
                    f"({self._tensor_device()}), got {value.device}"
                ) from None
            if not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"newton tensor reset {term} values must be finite")
            if bool((value < 0.0).any().item()):
                raise ValueError(f"newton tensor reset {term} values must be nonnegative")
        return randomization

    def _apply_tensor_reset_randomization(
        self,
        rows: Any,
        randomization: TensorResetRandomizationPayload,
    ) -> None:
        """Write selected public-order MuJoCo-family PD gains into Newton."""

        import torch

        warp = self._deps.warp
        gainprm = warp.to_torch(self._solver.mjw_model.actuator_gainprm)
        biasprm = warp.to_torch(self._solver.mjw_model.actuator_biasprm)
        public_native_rows = np.asarray(self._native_actuator_rows(), dtype=np.intp)
        mirrors = getattr(self, "_dr_actuator_gain_defaults", None)
        if mirrors is None:
            current_gainprm = self._solver.mjw_model.actuator_gainprm.numpy()
            current_biasprm = self._solver.mjw_model.actuator_biasprm.numpy()
            mirrors = {
                RESET_TERM_KP: current_gainprm[:, public_native_rows, 0].copy(),
                RESET_TERM_KD: -current_biasprm[:, public_native_rows, 2].copy(),
            }
            self._dr_actuator_gain_defaults = mirrors
        native_rows = torch.as_tensor(
            self._native_actuator_rows(), device=gainprm.device, dtype=torch.int64
        )
        selected_rows = rows.reshape(-1, 1)
        parameter_indices = (selected_rows, native_rows.unsqueeze(0))
        if randomization.kp is not None:
            gainprm[parameter_indices + (0,)] = randomization.kp
            biasprm[parameter_indices + (1,)] = -randomization.kp
        if randomization.kd is not None:
            biasprm[parameter_indices + (2,)] = -randomization.kd

        target_ke = warp.to_torch(self._model.joint_target_ke)
        target_kd = warp.to_torch(self._model.joint_target_kd)
        target_dofs = set(self._metadata.actuator_target_qvel_adrs)
        for dof in target_dofs:
            position_row = next(
                (
                    row
                    for row, kind in enumerate(self._metadata.actuator_target_kinds)
                    if self._metadata.actuator_target_qvel_adrs[row] == dof and kind == "position"
                ),
                None,
            )
            damping_row = next(
                (
                    row
                    for row, kind in enumerate(self._metadata.actuator_target_kinds)
                    if self._metadata.actuator_target_qvel_adrs[row] == dof and kind == "velocity"
                ),
                position_row,
            )
            model_rows = rows * self._metadata.nv + dof
            if randomization.kp is not None and position_row is not None:
                target_ke[model_rows] = randomization.kp[:, position_row]
            if randomization.kd is not None and damping_row is not None:
                target_kd[model_rows] = randomization.kd[:, damping_row]
        warp.synchronize_device(self._device)
        rows_host = rows.detach().cpu().numpy()
        for term in (RESET_TERM_KP, RESET_TERM_KD):
            values = getattr(randomization, term)
            if values is not None:
                mirrors[term][rows_host] = values.detach().cpu().numpy()

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        import torch

        self._require_state("tensor reset")
        values = {"env_indices": env_indices, "qpos": qpos, "qvel": qvel}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Newton tensor reset {name} must be a torch.Tensor")
            if not bool(value.is_contiguous()):
                raise ValueError(f"Newton tensor reset {name} must be contiguous")
        if env_indices.ndim != 1 or env_indices.dtype != torch.int64:
            raise TypeError("Newton tensor reset env_indices must be a contiguous 1-D int64 tensor")
        count = int(env_indices.shape[0])
        expected_qpos = (count, self._metadata.nq)
        expected_qvel = (count, self._metadata.nv)
        if tuple(qpos.shape) != expected_qpos:
            raise ValueError(f"Newton tensor reset qpos must have shape {expected_qpos}")
        if tuple(qvel.shape) != expected_qvel:
            raise ValueError(f"Newton tensor reset qvel must have shape {expected_qvel}")
        if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
            raise TypeError("Newton tensor reset qpos and qvel must be float32")
        device = self._tensor_device(env_indices.device)
        if qpos.device != device or qvel.device != device:
            raise ValueError("Newton tensor reset tensors must share one device")
        tensor_randomization = self._validate_tensor_reset_payload(randomization, row_count=count)
        if count:
            self._validate_torch_reset_rows(env_indices)
        if count == 0:
            return {"timing": {"tensor_reset_ms": 0.0}}

        self._tensor_ensure_state()
        assert self._tensor_qpos is not None
        assert self._tensor_qvel is not None
        started = time.perf_counter()
        if tensor_randomization is not None:
            self._apply_tensor_reset_randomization(env_indices, tensor_randomization)
        if self._portable_multi_entity:
            self._commit_portable_tensor_reset(env_indices, qpos, qvel)
        else:
            full_qpos, full_qvel, raw_qpos, raw_qvel, mask, solver_mask = (
                self._prepare_tensor_reset(env_indices, qpos, qvel)
            )
            self._view.set_dof_positions(
                self._state,
                self._deps.warp.from_torch(raw_qpos.unsqueeze(1).contiguous()),
                mask=mask,
            )
            self._view.set_dof_velocities(
                self._state,
                self._deps.warp.from_torch(raw_qvel.unsqueeze(1).contiguous()),
                mask=mask,
            )
            self._deps.newton.eval_fk(
                self._model, self._state.joint_q, self._state.joint_qd, self._state
            )
            self._reset_native_solver(
                self._deps.warp.from_torch(solver_mask), flags=0, rows=env_indices
            )
            self._publish_tensor_reset(full_qpos, full_qvel, env_indices)
        return {
            "timing": {
                "tensor_reset_ms": (time.perf_counter() - started) * 1000.0,
                "tensor_host_cache_refresh_ms": 0.0,
            }
        }

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict | None:
        """Commit full-width state selected by a backend-owned boolean mask."""

        import torch

        if full_refresh:
            raise NotImplementedError("newton tensor mask reset is a selected-row boundary")
        self._require_state("tensor mask reset")
        values = {"reset_mask": reset_mask, "qpos": qpos, "qvel": qvel}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"newton tensor mask reset {name} must be a torch.Tensor")
            if not bool(value.is_contiguous()):
                raise ValueError(f"newton tensor mask reset {name} must be contiguous")
        if reset_mask.ndim != 1 or reset_mask.dtype != torch.bool:
            raise TypeError("newton tensor mask reset_mask must be a contiguous 1-D bool tensor")
        if tuple(reset_mask.shape) != (self._num_envs,):
            raise ValueError(f"newton tensor mask reset_mask must have shape {(self._num_envs,)}")
        if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
            raise TypeError("newton tensor mask reset qpos and qvel must be float32")
        expected_qpos = (self._num_envs, self._metadata.nq)
        expected_qvel = (self._num_envs, self._metadata.nv)
        if tuple(qpos.shape) != expected_qpos:
            raise ValueError(f"newton tensor mask reset qpos must have shape {expected_qpos}")
        if tuple(qvel.shape) != expected_qvel:
            raise ValueError(f"newton tensor mask reset qvel must have shape {expected_qvel}")
        device = self._tensor_device(reset_mask.device)
        if qpos.device != device or qvel.device != device:
            raise ValueError("newton tensor mask reset tensors must share one device")
        tensor_randomization = self._validate_tensor_reset_payload(
            randomization, row_count=self._num_envs
        )
        if not bool(reset_mask.any().item()):
            return {"timing": {"set_state_tensor_mask_ms": 0.0}}

        rows = reset_mask.nonzero(as_tuple=False).flatten()
        selected_payload: TensorResetRandomizationPayload | None = None
        if tensor_randomization is not None:
            selected_values = {
                term: getattr(tensor_randomization, term).index_select(0, rows)
                for term in (RESET_TERM_KP, RESET_TERM_KD)
                if getattr(tensor_randomization, term) is not None
            }
            selected_payload = TensorResetRandomizationPayload(**selected_values)
        return self.set_state_tensor(
            rows,
            qpos.index_select(0, rows).contiguous(),
            qvel.index_select(0, rows).contiguous(),
            selected_payload,
        )

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a device-resident packed reset transaction."""

        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def _validate_torch_reset_rows(self, env_indices: Any) -> None:
        """Validate selected rows with one bounded device-to-host reduction."""

        import torch

        # Collapse range and duplicate checks into one small device tensor.
        # ``tolist()`` is the sole bounded scalar synchronization performed by
        # row validation; finiteness is producer-owned per the tensor ADR.
        ordered = torch.sort(env_indices).values
        duplicate = (ordered[1:] == ordered[:-1]).any()
        valid = (env_indices >= 0) & (env_indices < self._num_envs) & ~duplicate
        if not bool(valid.all().item()):
            checks = torch.stack(
                (
                    env_indices.min(),
                    env_indices.max(),
                    duplicate.to(dtype=torch.int64),
                )
            ).tolist()
            if checks[0] < 0 or checks[1] >= self._num_envs:
                raise ValueError("Newton tensor reset env_indices are out of range")
            if checks[2]:
                raise ValueError("Newton tensor reset env_indices must be unique")

    def _prepare_tensor_reset(
        self, env_indices: Any, qpos: Any, qvel: Any
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Build reset tensors without adapter-owned host round trips."""

        import torch

        from unisim.utils import math as tensor_math

        assert self._tensor_qpos is not None
        assert self._tensor_qvel is not None
        if self._tensor_reset_full_qpos is None:
            self._tensor_reset_full_qpos = torch.empty_like(self._tensor_qpos)
            self._tensor_reset_full_qvel = torch.empty_like(self._tensor_qvel)
            self._tensor_reset_raw_qpos = torch.empty_like(self._tensor_qpos)
            self._tensor_reset_raw_qvel = torch.empty_like(self._tensor_qvel)
            self._tensor_reset_mask = torch.empty(
                (self._num_envs,), dtype=torch.bool, device=env_indices.device
            )
            self._tensor_reset_solver_mask = torch.empty(
                (self._num_envs + 1,),
                dtype=torch.bool,
                device=env_indices.device,
            )
        full_qpos = self._tensor_reset_full_qpos
        full_qvel = self._tensor_reset_full_qvel
        raw_qpos = self._tensor_reset_raw_qpos
        raw_qvel = self._tensor_reset_raw_qvel
        full_qpos.copy_(self._tensor_qpos)
        full_qvel.copy_(self._tensor_qvel)
        full_qpos[env_indices] = qpos
        full_qvel[env_indices] = qvel
        raw_qpos.copy_(full_qpos)
        raw_qvel.copy_(full_qvel)
        if self._metadata.root_qpos_dim:
            # Keep the permutation index device-resident. Python-list advanced
            # indexing uploads a tiny pageable index on every selected reset.
            if self._tensor_raw_quat_indices is None:
                self._tensor_raw_quat_indices = torch.tensor(
                    (1, 2, 3, 0),
                    dtype=torch.int64,
                    device=env_indices.device,
                )
            raw_quat = raw_qpos[:, 3:7]
            raw_qpos[:, 3:7].copy_(raw_quat.index_select(1, self._tensor_raw_quat_indices))
            omega_world = tensor_math.quat_apply(qpos[:, 3:7], qvel[:, 3:6])
            if self._portable_mode:
                offset_w = tensor_math.quat_apply(
                    qpos[:, 3:7],
                    self._tensor_body_ipos[env_indices, self._base_body_id],
                )
            else:
                if self._tensor_root_ipos is None:
                    self._tensor_root_ipos = torch.tensor(
                        self._metadata.body_ipos[self._base_body_id + 1],
                        dtype=torch.float32,
                        device=env_indices.device,
                    )
                offset_w = tensor_math.quat_apply(qpos[:, 3:7], self._tensor_root_ipos)
            raw_qvel[env_indices, :3] = qvel[:, :3] + torch.linalg.cross(omega_world, offset_w)
            raw_qvel[env_indices, 3:6] = omega_world
        for qpos_adr, qvel_adr in self._metadata.ball_joint_addresses:
            ball_quat = qpos[:, qpos_adr : qpos_adr + 4]
            raw_qpos[env_indices, qpos_adr : qpos_adr + 4] = torch.cat(
                (ball_quat[:, 1:4], ball_quat[:, 0:1]), dim=1
            )
            raw_qvel[env_indices, qvel_adr : qvel_adr + 3] = tensor_math.quat_apply(
                ball_quat, qvel[:, qvel_adr : qvel_adr + 3]
            )

        # A scalar boolean index_put also creates a pageable H2D transfer;
        # scatter from a device boolean tensor keeps the reset path resident.
        mask = self._tensor_reset_mask
        mask.zero_()
        mask.scatter_(
            0,
            env_indices,
            torch.ones_like(env_indices, dtype=torch.bool),
        )
        solver_mask = self._tensor_reset_solver_mask
        solver_mask.zero_()
        solver_mask[: self._num_envs].copy_(mask)
        return full_qpos, full_qvel, raw_qpos, raw_qvel, mask, solver_mask

    def _publish_tensor_reset(self, full_qpos: Any, full_qvel: Any, rows: Any) -> None:
        """Publish reset state after vendor calls complete."""

        self._deps.warp.synchronize_device(self._device)
        assert self._tensor_qpos is not None
        assert self._tensor_qvel is not None
        self._tensor_qpos.copy_(full_qpos)
        self._tensor_qvel.copy_(full_qvel)
        if self._tensor_reset_mask is not None:
            self._tensor_reset_mask.zero_()
        if self._tensor_reset_solver_mask is not None:
            self._tensor_reset_solver_mask.zero_()
        self._tensor_body_state_stale = True
        self._refresh_bound_tracked_body_views()
        self._clear_contact_views(rows)

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict[str, dict[str, float]]:
        self._require_state("step")
        if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
            raise ValueError(f"nsteps must be a positive integer, got {nsteps!r}")
        ctrl_array = np.asarray(ctrl, dtype=np.float32)
        expected = (self._num_envs, self.num_actuators)
        if ctrl_array.shape != expected:
            raise ValueError(f"ctrl must have shape {expected}, got {ctrl_array.shape}")
        t0 = time.perf_counter()
        self._invalidate_tensor_state()
        if self._cuda_graph_enabled and self._pre_step_control_fn is None:
            self._set_control(ctrl_array)
            for _ in range(nsteps):
                self._replay_cuda_graph_substep()
        else:
            for _ in range(nsteps):
                native_ctrl = self._apply_pre_step_control(ctrl_array)
                self._physics_substep(native_ctrl)
        self._deps.warp.synchronize_device(self._device)
        physics_ms = (time.perf_counter() - t0) * 1000.0
        ncon, nefc = self._read_solver_counts()
        validate_capacity_limits(
            nconmax=self._nconmax,
            njmax=self._njmax,
            peak_ncon=ncon,
            peak_nefc=nefc,
            context="Newton runtime step",
        )
        t0 = time.perf_counter()
        self._refresh_host_cache(sensor_dt=nsteps * self._sim_dt)
        self._time_cache += np.float32(nsteps * self._sim_dt)
        self._refresh_bound_tracked_body_views()
        self._tensor_contacts_allow_decode = True
        if self._tensor_bound_contact_plans:
            self._tensor_refresh_contact_views()
        else:
            self._tensor_contacts_stale = True
        cache_ms = (time.perf_counter() - t0) * 1000.0
        return {"timing": {"physics_ms": physics_ms, "host_cache_refresh_ms": cache_ms}}

    def _raw_state_from_public(
        self, qpos: np.ndarray, qvel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_qpos = np.zeros_like(qpos, dtype=np.float32)
        raw_qvel = np.zeros_like(qvel, dtype=np.float32)
        assert self._entity_layout is not None
        for entity_name, runtime in self._entity_runtimes.items():
            entity = self._entity_layout.get_entity(entity_name)
            q_columns = runtime.qpos_indices
            v_columns = runtime.qvel_indices
            raw_qpos[:, q_columns] = qpos[:, q_columns]
            raw_qvel[:, v_columns] = qvel[:, v_columns]
            for joint in (*entity.joints, *entity.root_joints):
                if joint.kind != "ball":
                    continue
                # Inverse of the portable host-cache refresh, valid for fixed
                # and floating roots alike: public wxyz quaternions become raw
                # xyzw, and public body-frame angular velocity rotates into
                # Newton's parent anchor frame with the ball's own orientation.
                # A composite floating base carries its terminal ball (and thus
                # the root orientation/angular-velocity columns) in
                # ``root_joints``.
                qpos_adr = joint.qpos_indices[0]
                qvel_adr = joint.qvel_indices[0]
                ball_quat = qpos[:, qpos_adr : qpos_adr + 4]
                raw_qpos[:, qpos_adr : qpos_adr + 4] = self._wxyz_to_xyzw(ball_quat)
                raw_qvel[:, qvel_adr : qvel_adr + 3] = np_quat_apply(
                    ball_quat, qvel[:, qvel_adr : qvel_adr + 3]
                )
            if not entity.has_public_root_state or entity.root_joints:
                # Composite bases pass slide positions/velocities straight
                # through (world-frame mount-origin state, no COM correction)
                # and the ball loop above owns the root quaternion and angular
                # velocity translation.
                continue
            raw_qpos[:, q_columns[3:7]] = self._wxyz_to_xyzw(qpos[:, q_columns[3:7]])
            pose_quat = qpos[:, q_columns[3:7]]
            public_velocity = qvel[:, v_columns]
            # ``_qvel_cache`` carries body-frame angular velocity, while the
            # Newton free-root qvel uses world-frame angular velocity and a
            # COM-origin linear component.
            omega_world = np_quat_apply(pose_quat, public_velocity[:, 3:6])
            root_body_id = entity.body_ids[0] - 1
            offset_w = np_quat_apply(pose_quat, self._body_ipos_cache[:, root_body_id])
            raw_qvel[:, v_columns[:3]] = public_velocity[:, :3] + np.cross(omega_world, offset_w)
            raw_qvel[:, v_columns[3:6]] = omega_world
        return raw_qpos, raw_qvel

    def _commit_portable_state(
        self,
        raw_qpos: np.ndarray,
        raw_qvel: np.ndarray,
        rows: np.ndarray,
        entity_names: set[str] | None = None,
    ) -> None:
        selected_names = set(self._entity_runtimes) if entity_names is None else entity_names
        mask = np.zeros((self._num_envs,), dtype=np.bool_)
        mask[rows] = True
        for entity_name in selected_names:
            runtime = self._entity_runtimes[entity_name]
            q_columns = runtime.qpos_indices
            v_columns = runtime.qvel_indices
            # Newton's public selection views index zero-width slices as 0:0,
            # which Warp rejects. A no-DoF static articulation has no state to
            # submit or forward, so avoid the no-op calls at the owner boundary.
            if q_columns.size:
                runtime.view.set_dof_positions(
                    self._state,
                    np.ascontiguousarray(raw_qpos[:, None, q_columns]),
                    mask=mask,
                )
            if v_columns.size:
                runtime.view.set_dof_velocities(
                    self._state,
                    np.ascontiguousarray(raw_qvel[:, None, v_columns]),
                    mask=mask,
                )
            if q_columns.size or v_columns.size:
                runtime.view.eval_fk(self._state, mask=mask)
        warp_mask = self._deps.warp.array(
            np.concatenate((mask, (False,))),
            dtype=self._deps.warp.bool,
            device=self._device,
        )
        self._reset_native_solver(warp_mask, flags=0, rows=rows if entity_names is None else None)
        self._upload_control_state()

    def _commit_portable_tensor_reset(self, env_indices: Any, qpos: Any, qvel: Any) -> None:
        """Commit a selected-row tensor reset through per-entity articulation views."""

        import torch

        from unisim.utils import math as tensor_math

        assert self._tensor_qpos is not None
        assert self._tensor_qvel is not None
        full_qpos = self._tensor_qpos.clone()
        full_qvel = self._tensor_qvel.clone()
        full_qpos[env_indices] = qpos
        full_qvel[env_indices] = qvel
        # Same device-resident mask construction as ``_prepare_tensor_reset``;
        # per-entity views select one articulation per world with it.
        mask = torch.zeros((self._num_envs,), dtype=torch.bool, device=env_indices.device)
        mask.scatter_(
            0,
            env_indices,
            torch.ones_like(env_indices, dtype=torch.bool),
        )
        solver_mask = torch.zeros(
            (self._num_envs + 1,), dtype=torch.bool, device=env_indices.device
        )
        solver_mask[: self._num_envs].copy_(mask)
        warp = self._deps.warp
        warp_mask = warp.from_torch(mask)
        indices = self._portable_tensor_layout()
        for entity_name, runtime in self._entity_runtimes.items():
            entry = indices[entity_name]
            q_columns = entry["q"]
            v_columns = entry["v"]
            # Zero-DoF static entities own no state; skip their views exactly
            # like the host-path ``_commit_portable_state``.
            if q_columns.numel():
                block_q = full_qpos[:, q_columns]
                if entry["root_quat"] is not None:
                    # Public wxyz root quat to Newton's native xyzw, matching
                    # ``_wxyz_to_xyzw`` on the host path.
                    block_q = torch.cat(
                        (
                            block_q[:, :3],
                            block_q[:, 4:7],
                            block_q[:, 3:4],
                            block_q[:, 7:],
                        ),
                        dim=1,
                    )
                for local, qpos_adr in zip(entry["ball_q_local"], entry["ball_q"], strict=True):
                    # Public wxyz ball quat to Newton's native xyzw; covers the
                    # composite-base terminal ball carried in ``root_joints``.
                    wxyz = full_qpos[:, qpos_adr : qpos_adr + 4]
                    block_q[:, local : local + 4] = torch.cat((wxyz[:, 1:4], wxyz[:, 0:1]), dim=1)
                runtime.view.set_dof_positions(
                    self._state,
                    warp.from_torch(block_q.unsqueeze(1).contiguous()),
                    mask=warp_mask,
                )
            if v_columns.numel():
                block_v = full_qvel[:, v_columns]
                if entry["root_v"] is not None:
                    # Public root velocity is link-origin linear plus body-frame
                    # angular; Newton stores world-frame angular and COM-origin
                    # linear (mirror of ``_raw_state_from_public``). Composite
                    # bases skip this block: slide velocities pass through and
                    # the ball loop below owns the terminal ball conversion.
                    quat = full_qpos[:, entry["root_quat"]]
                    omega_world = tensor_math.quat_apply(quat, block_v[:, 3:6])
                    offset_w = tensor_math.quat_apply(
                        quat, self._tensor_body_ipos[:, entry["root_row"]]
                    )
                    block_v = torch.cat(
                        (
                            block_v[:, :3] + torch.linalg.cross(omega_world, offset_w),
                            omega_world,
                            block_v[:, 6:],
                        ),
                        dim=1,
                    )
                for local, qpos_adr, qvel_adr in zip(
                    entry["ball_v_local"], entry["ball_q"], entry["ball_v"], strict=True
                ):
                    # Public body-frame angular velocity rotates into Newton's
                    # parent anchor frame with the ball's own (public wxyz)
                    # orientation, mirroring ``_raw_state_from_public``.
                    ball_quat = full_qpos[:, qpos_adr : qpos_adr + 4]
                    block_v[:, local : local + 3] = tensor_math.quat_apply(
                        ball_quat, full_qvel[:, qvel_adr : qvel_adr + 3]
                    )
                runtime.view.set_dof_velocities(
                    self._state,
                    warp.from_torch(block_v.unsqueeze(1).contiguous()),
                    mask=warp_mask,
                )
            if q_columns.numel() or v_columns.numel():
                runtime.view.eval_fk(self._state, mask=warp_mask)
        self._reset_native_solver(warp.from_torch(solver_mask), flags=0, rows=env_indices)
        # Tensor resets preserve the device control state, matching the
        # single-articulation tensor path, so no control upload happens here.
        self._publish_tensor_reset(full_qpos, full_qvel, env_indices)

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, dict[str, float]]:
        self._require_state("set_state")
        rows = np.asarray(env_indices, dtype=np.intp)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError("env_indices must be a one-dimensional in-range index array")
        if np.unique(rows).size != rows.size:
            raise ValueError("env_indices must not contain duplicates")
        qpos_array = np.asarray(qpos, dtype=np.float32)
        qvel_array = np.asarray(qvel, dtype=np.float32)
        if qpos_array.shape != (rows.size, self._metadata.nq):
            raise ValueError("qpos shape does not match selected Newton worlds")
        if qvel_array.shape != (rows.size, self._metadata.nv):
            raise ValueError("qvel shape does not match selected Newton worlds")
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "newton reset randomization must be a TensorResetRandomizationPayload or None"
                )
            if not randomization.is_empty():
                raise NotImplementedError(
                    "newton host-plane reset randomization is unsupported; use a device-plane "
                    "payload with set_state_tensor"
                )
        if not rows.size:
            return {"timing": {"set_state_upload_ms": 0.0, "set_state_cache_ms": 0.0}}

        t0 = time.perf_counter()
        self._invalidate_tensor_state()
        full_qpos = self._qpos_cache.copy()
        full_qvel = self._qvel_cache.copy()
        full_qpos[rows] = qpos_array
        full_qvel[rows] = qvel_array
        if self._portable_mode:
            raw_qpos, raw_qvel = self._raw_state_from_public(full_qpos, full_qvel)
            try:
                self._commit_portable_state(raw_qpos, raw_qvel, rows)
            except BaseException:
                self._entity_faulted = True
                raise
            upload_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            self._refresh_host_cache(refresh_contacts=False)
            self._time_cache[rows] = 0.0
            self._refresh_bound_tracked_body_views()
            self._clear_contact_views(rows)
            cache_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "timing": {
                    "set_state_upload_ms": upload_ms,
                    "set_state_cache_ms": cache_ms,
                }
            }
        if self._metadata.root_qpos_dim:
            full_qpos[:, 3:7] = self._wxyz_to_xyzw(full_qpos[:, 3:7])
            root_quat = qpos_array[:, 3:7]
            omega_world = np_quat_apply(root_quat, qvel_array[:, 3:6])
            ipos = np.broadcast_to(self._metadata.body_ipos[self._base_body_id + 1], (rows.size, 3))
            offset_w = np_quat_apply(root_quat, ipos)
            full_qvel[rows, :3] = qvel_array[:, :3] + np.cross(omega_world, offset_w)
            full_qvel[rows, 3:6] = omega_world
        for qpos_adr, qvel_adr in self._metadata.ball_joint_addresses:
            # Inverse of the host-cache refresh: public wxyz quaternions become
            # raw xyzw, and public body-frame angular velocity rotates into
            # Newton's parent anchor frame with the ball's own orientation.
            ball_quat = qpos_array[:, qpos_adr : qpos_adr + 4]
            full_qpos[rows, qpos_adr : qpos_adr + 4] = self._wxyz_to_xyzw(ball_quat)
            full_qvel[rows, qvel_adr : qvel_adr + 3] = np_quat_apply(
                ball_quat, qvel_array[:, qvel_adr : qvel_adr + 3]
            )
        mask = np.zeros((self._num_envs,), dtype=np.bool_)
        mask[rows] = True
        warp_mask = self._deps.warp.array(
            np.concatenate((mask, (False,))),
            dtype=self._deps.warp.bool,
            device=self._device,
        )
        qpos_device = self._deps.warp.array(
            full_qpos[:, None, :], dtype=self._deps.warp.float32, device=self._device
        )
        qvel_device = self._deps.warp.array(
            full_qvel[:, None, :], dtype=self._deps.warp.float32, device=self._device
        )
        self._view.set_dof_positions(self._state, qpos_device, mask=mask)
        self._view.set_dof_velocities(self._state, qvel_device, mask=mask)
        self._deps.newton.eval_fk(
            self._model, self._state.joint_q, self._state.joint_qd, self._state
        )
        # flags=0 clears MuJoCo's persistent solver buffers without reverting
        # joint_q/joint_qd to model defaults. update_data_interval=1 performs
        # the subsequent public state-to-MJWarp synchronization on step.
        self._reset_native_solver(warp_mask, flags=0, rows=rows)
        upload_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        self._refresh_host_cache(refresh_contacts=False)
        self._time_cache[rows] = 0.0
        self._refresh_bound_tracked_body_views()
        self._clear_contact_views(rows)
        cache_ms = (time.perf_counter() - t0) * 1000.0
        return {"timing": {"set_state_upload_ms": upload_ms, "set_state_cache_ms": cache_ms}}

    def reset_entities(self, request: SceneResetRequest) -> None:
        if not self._portable_mode:
            super().reset_entities(request)
            return
        self._require_state("reset_entities")
        if request.restore_default_controls:
            raise NotImplementedError(
                "portable Newton entity reset does not support "
                "restore_default_controls; selected controls are cleared while "
                "unselected controls persist"
            )
        layout = self.get_scene_layout()
        prepared = prepare_scene_reset(
            layout,
            request,
            self._qpos_cache,
            self._qvel_cache,
            self._entity_roots(),
        )
        rows = prepared.env_ids
        qpos = self._qpos_cache.copy()
        qvel = self._qvel_cache.copy()
        qcols = np.flatnonzero(prepared.qpos_mask)
        vcols = np.flatnonzero(prepared.qvel_mask)
        qpos[np.ix_(rows, qcols)] = prepared.qpos[:, qcols]
        qvel[np.ix_(rows, vcols)] = prepared.qvel[:, vcols]
        self._invalidate_tensor_state()

        # A selected reset clears only selected entity controls. Controls for
        # untouched entities and environments are uploaded back after the
        # solver's selected-world reset barrier.
        for entity_name in prepared.entity_names:
            entity = layout.get_entity(entity_name)
            actuator_indices = np.asarray(entity.actuator_indices, dtype=np.intp)
            self._control_cache[np.ix_(rows, actuator_indices)] = 0.0
            for actuator_id in actuator_indices.tolist():
                kind = self._metadata.actuator_target_kinds[actuator_id]
                if kind == "position":
                    self._control_q_cache[
                        rows, self._metadata.actuator_target_qpos_adrs[actuator_id]
                    ] = 0.0
                elif kind == "velocity":
                    self._control_qd_cache[
                        rows, self._metadata.actuator_target_qvel_adrs[actuator_id]
                    ] = 0.0

        raw_qpos, raw_qvel = self._raw_state_from_public(qpos, qvel)
        try:
            self._commit_portable_state(raw_qpos, raw_qvel, rows, set(prepared.entity_names))
            self._refresh_host_cache(refresh_contacts=False)
            self._time_cache[rows] = 0.0
            self._refresh_bound_tracked_body_views()
            self._clear_contact_views(rows, entity_names=set(prepared.entity_names))
        except BaseException:
            self._entity_faulted = True
            raise

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        # The private host path still rejects randomization on both scene profiles.
        return DomainRandomizationCapabilities(
            supported_reset_terms=frozenset({RESET_TERM_KP, RESET_TERM_KD})
        )

    def _principal_inertia_defaults(self) -> np.ndarray:
        self._require_state("body_inertia default read")
        self._deps.warp.synchronize_device(self._device)
        body_count = len(self._body_names)
        full = np.asarray(self._model.body_inertia.numpy(), dtype=np.float64)
        expected = (self._num_envs * body_count, 3, 3)
        if full.shape != expected:
            raise RuntimeError(
                "newton native body-inertia layout differs from the public body table: "
                f"expected {expected}, got {full.shape}"
            )
        principal = np.linalg.eigvalsh(full.reshape(self._num_envs, body_count, 3, 3)).astype(
            np.float32
        )
        if not self._portable_mode:
            if not np.allclose(principal, principal[:1], rtol=0.0, atol=0.0):
                raise RuntimeError("non-portable Newton body inertia differs across environments")
            principal = principal[0]
        principal.setflags(write=False)
        return principal

    def get_reset_term_default(self, term: str) -> np.ndarray:
        _validate_reset_term(term)
        if term == RESET_TERM_BODY_INERTIA:
            return self._principal_inertia_defaults()
        if term in (RESET_TERM_KP, RESET_TERM_KD):
            mirrors = getattr(self, "_dr_actuator_gain_defaults", None)
            values = None if mirrors is None else mirrors.get(term)
            if values is None:
                field = "actuator_kp" if term == RESET_TERM_KP else "actuator_kd"
                if not self._portable_mode:
                    return getattr(self._metadata, field).copy()
                assert self._variant_metadata is not None
                assert self._variant_assignment is not None
                variants = np.stack([getattr(item, field) for item in self._variant_metadata])
                return variants[self._variant_assignment].copy()
            if (
                not self._portable_mode
                and values.ndim > 1
                and np.allclose(values, values[:1], rtol=0.0, atol=0.0)
            ):
                values = values[0]
            return values.copy()
        raise NotImplementedError(f"NewtonBackend does not support reset term {term!r}")

    def get_play_capabilities(self) -> PlayCapabilities:
        native = newton_render_dependencies_available()
        return PlayCapabilities(
            supports_native_interactive_renderer=native,
            supports_physics_state_playback=True,
            supports_native_video_capture=native,
            supports_debug_overlay=True,
        )

    # Static so the plan resolves without a backend instance (class-level
    # calls in tests); instance calls keep working.  The base declares an
    # instance method, hence the override ignores.
    @staticmethod
    def resolve_play_render_plan(  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
    ) -> PlayRenderPlan:
        """Resolve playback modes, selecting the concrete renderer.

        ``record`` uses the native ViewerGL offscreen renderer (the normal
        ``newton`` install includes its viewer dependencies) and falls back to
        the offline MuJoCo snapshot pipeline only for an incomplete runtime.
        ``interactive`` requires both the viewer dependencies and a reachable
        display and fails closed otherwise.
        ``auto`` resolves to ``interactive`` with a display and ``record``
        without one.  A staticmethod so the semantics stay testable without a
        CUDA runtime.
        """
        mode = normalize_play_render_mode(play_render_mode)
        if mode == "none":
            return PlayRenderPlan(
                mode="none",
                headless=True,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        if mode == "auto":
            mode = "interactive" if display_available() else "record"
        if mode == "interactive":
            if not newton_render_dependencies_available():
                raise NotImplementedError(
                    "newton interactive playback requires the native viewer dependencies "
                    "(pyglet>=2.1.6,<3, imgui-bundle>=1.92.0); install them with "
                    "`uv sync --extra newton`, or select "
                    "training.play_render_mode=record or none."
                )
            if not display_available():
                raise NotImplementedError(
                    "newton interactive playback requires a reachable display "
                    "(DISPLAY or WAYLAND_DISPLAY); on headless hosts select "
                    "training.play_render_mode=record (offscreen GL needs EGL via "
                    "PYOPENGL_PLATFORM=egl, or GLX under Wayland)."
                )
            return PlayRenderPlan(
                mode="interactive",
                headless=False,
                record_video=False,
                num_steps=None,
                output_video=None,
                renderer=NEWTON_NATIVE_RENDERER,
            )
        if isinstance(play_steps, bool) or play_steps is None or int(play_steps) <= 0:
            raise ValueError(
                "newton record playback requires a positive finite training.play_steps value."
            )
        if output_video is None:
            raise ValueError("newton record playback requires an output video path.")
        renderer = (
            NEWTON_NATIVE_RENDERER
            if newton_render_dependencies_available()
            else MUJOCO_SNAPSHOT_RENDERER
        )
        return PlayRenderPlan(
            mode="record",
            headless=True,
            record_video=True,
            num_steps=int(play_steps),
            output_video=output_video,
            renderer=renderer,
        )

    def run_playback(
        self,
        *,
        env: Any,
        initialize: Any,
        step: Any,
        num_steps: int | None,
        output_video: str | PathLike[str] | None = None,
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        headless: bool | None = None,
        record_video: bool | None = None,
        frame_state_getter: Any = None,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        debug_overlay_getter: DebugOverlayGetter | None = None,
        on_frame: Any = None,
    ) -> str | None:
        del render_offset_mode
        camera = CameraCfg.from_kwargs(camera_kwargs)
        should_record = bool(record_video) if record_video is not None else output_video is not None
        should_run_headless = bool(headless) if headless is not None else should_record
        if not should_run_headless and not should_record:
            if debug_overlay_getter is not None or on_frame is not None:
                raise NotImplementedError(
                    "newton interactive playback supports neither debug overlay primitives "
                    "nor on_frame callbacks; use play_render_mode=record"
                )
            try:
                return run_newton_native_playback(
                    backend=self,
                    env=env,
                    initialize=initialize,
                    step=step,
                    num_steps=num_steps,
                    output_video=None,
                    render_spacing=render_spacing,
                    headless=False,
                    record_video=False,
                    camera_kwargs=camera,
                )
            except RenderClosedError:
                logger.info("Render window closed.")
                return None
        if debug_overlay_getter is not None or on_frame is not None:
            # The native ViewerGL renderer can neither inject user geoms nor
            # post-process frames; overlays and on_frame route to the offline
            # MuJoCo snapshot pipeline even when the native viewer
            # dependencies are installed.
            return run_offline_snapshot_playback(
                backend=self,
                env=env,
                initialize=initialize,
                step=step,
                num_steps=num_steps,
                output_video=output_video,
                render_spacing=render_spacing,
                headless=should_run_headless,
                record_video=should_record,
                snapshot_shape=(self._num_envs, 1 + self._metadata.nq + self._metadata.nv),
                frame_state_getter=frame_state_getter,
                camera_kwargs=camera,
                backend_label="newton",
                debug_overlay_getter=debug_overlay_getter,
                on_frame=on_frame,
            )
        if newton_render_dependencies_available():
            return run_newton_native_playback(
                backend=self,
                env=env,
                initialize=initialize,
                step=step,
                num_steps=num_steps,
                output_video=output_video,
                render_spacing=render_spacing,
                headless=should_run_headless,
                record_video=should_record,
                camera_kwargs=camera,
            )
        return run_offline_snapshot_playback(
            backend=self,
            env=env,
            initialize=initialize,
            step=step,
            num_steps=num_steps,
            output_video=output_video,
            render_spacing=render_spacing,
            headless=should_run_headless,
            record_video=should_record,
            snapshot_shape=(self._num_envs, 1 + self._metadata.nq + self._metadata.nv),
            frame_state_getter=frame_state_getter,
            camera_kwargs=camera,
            backend_label="newton",
            on_frame=on_frame,
        )

    def bind_renderer(
        self,
        spacing: float = 1.0,
        *,
        offset_mode: str = "grid",
        headless: bool = False,
        capture: bool = False,
        width: int = 1280,
        height: int = 720,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        renderer: str = "gl",
        viser_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Attach ViewerGL by default or an explicit browser-based ViewerViser."""
        del offset_mode
        if renderer not in {"gl", "viser"}:
            raise ValueError(f"newton renderer must be 'gl' or 'viser', got {renderer!r}")
        options = dict(viser_kwargs or {})
        if renderer == "gl" and options:
            raise ValueError("viser_kwargs are valid only with renderer='viser'")
        if renderer == "viser":
            if headless or capture:
                raise ValueError("newton Viser requires headless=False and capture=False")
            if camera_kwargs is not None:
                raise ValueError("camera_kwargs are not supported by newton Viser")
            if width != 1280 or height != 720:
                raise ValueError("width/height are not supported by newton Viser")
        else:
            CameraCfg.from_kwargs(camera_kwargs)
        config = (renderer, bool(headless), bool(capture))
        if self._viewer is not None:
            if self._render_config != config or (
                renderer == "viser" and options != self._viser_kwargs
            ):
                raise RuntimeError(
                    f"newton renderer is already initialized with {self._render_config}, "
                    f"requested {config}"
                )
            return
        if renderer == "viser":
            require_newton_viser_dependencies()
        else:
            require_newton_render_dependencies()
        self._require_state("bind_renderer")
        viewer: Any = None
        try:
            if renderer == "viser":
                from newton.viewer import ViewerViser

                viewer = ViewerViser(**options)
            else:
                from newton.viewer import ViewerGL

                viewer = ViewerGL(width=int(width), height=int(height), headless=bool(headless))
            viewer.set_model(self._model)
            if self._num_envs > MAX_RENDER_WORLDS:
                viewer.set_visible_worlds(list(range(MAX_RENDER_WORLDS)))
            viewer.set_world_offsets((float(spacing), float(spacing), 0.0))
        except Exception as exc:
            if viewer is not None:
                viewer.close()
            if renderer == "viser":
                raise RuntimeError(
                    f"newton Viser initialization failed: {type(exc).__name__}: {exc}"
                ) from exc
            raise RuntimeError(
                "newton native viewer could not create an OpenGL context "
                f"({type(exc).__name__}: {exc}); interactive mode needs a reachable "
                "display (DISPLAY or WAYLAND_DISPLAY), headless offscreen mode needs "
                "EGL (PYOPENGL_PLATFORM=egl) or GLX under Wayland."
            ) from exc
        self._viewer = viewer
        self._renderer_kind = renderer
        self._render_config = config
        self._viser_kwargs = options if renderer == "viser" else None

    def _require_viewer(self, operation: str) -> Any:
        if self._viewer is None:
            raise RuntimeError(f"newton {operation} requires bind_renderer first")
        return self._viewer

    def get_viser_server(self) -> Any:
        """Return the official Viser server for GUI composition on the cold path."""
        viewer = self._require_viewer("Viser server access")
        if self._renderer_kind != "viser":
            raise RuntimeError("newton Viser server access requires renderer='viser'")
        return viewer._server

    def _render_viewer_frame(self, viewer: Any) -> None:
        self._require_state("render")
        viewer.begin_frame(float(self._time_cache[0]))
        viewer.log_state(self._state)
        viewer.end_frame()

    def render(self) -> None:
        viewer = self._require_viewer("render")
        self._render_viewer_frame(viewer)
        if not viewer.is_running():
            raise RenderClosedError("newton render window was closed")

    def capture_video_frame(self) -> np.ndarray:
        viewer = self._require_viewer("capture_video_frame")
        if self._renderer_kind != "gl":
            raise NotImplementedError("newton Viser does not support GL frame capture")
        self._render_viewer_frame(viewer)
        return np.asarray(viewer.get_frame().numpy(), dtype=np.uint8)

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        """Return the ``[time, qpos, qvel]`` snapshot layout (no mocap bodies)."""
        return PhysicsStateLayout(nq=self._metadata.nq, nv=self._metadata.nv)

    def get_physics_state(self) -> np.ndarray:
        self._require_state("get_physics_state")
        if self._tensor_qpos is not None:
            self._refresh_host_cache(refresh_contacts=False)
        nq = self._metadata.nq
        nv = self._metadata.nv
        state = np.empty((self._num_envs, 1 + nq + nv), dtype=np.float32)
        state[:, 0] = self._time_cache
        state[:, 1 : 1 + nq] = self._qpos_cache
        state[:, 1 + nq :] = self._qvel_cache
        return state

    def set_physics_state(self, state: np.ndarray) -> None:
        """Restore a ``get_physics_state`` snapshot through the set_state path."""
        self._require_state("set_physics_state")
        nq = self._metadata.nq
        nv = self._metadata.nv
        state_array = np.asarray(state, dtype=np.float32)
        expected = (self._num_envs, 1 + nq + nv)
        if state_array.shape != expected:
            raise ValueError(
                f"newton physics snapshot must use [time, qpos, qvel] layout with shape "
                f"{expected}, got {state_array.shape}"
            )
        self._host_set_state(
            np.arange(self._num_envs, dtype=np.intp),
            state_array[:, 1 : 1 + nq],
            state_array[:, 1 + nq :],
        )
        self._time_cache[...] = state_array[:, 0]

    def get_playback_model(self, env_index: int | None = None) -> str:
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= self._num_envs:
                raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
        if self._portable_mode:
            assert self._variant_assignment is not None
            assert self._variant_metadata is not None
            index = 0 if env_index is None else int(env_index)
            variant = int(self._variant_assignment[index])
            if variant not in self._portable_playback_models_validated:
                validate_offline_visual_model(
                    mujoco=self._deps.mujoco,
                    physics_model=self._variant_metadata[variant].playback_model,
                    model_file=self._variant_metadata[variant].source_model_file,
                    backend_label="newton",
                )
                self._portable_playback_models_validated.add(variant)
            return str(self._variant_metadata[variant].source_model_file)
        if not self._playback_model_validated:
            self._scene_visual_model_file = validate_offline_visual_model(
                mujoco=self._deps.mujoco,
                physics_model=self._metadata.playback_model,
                model_file=self._scene_visual_model_file,
                backend_label="newton",
            )
            self._playback_model_validated = True
        return self._scene_visual_model_file

    def _host_get_base_pos(self) -> np.ndarray:
        self._require_state("get_base_pos")
        if self._portable_mode:
            assert self._entity_layout is not None
            entity = self._entity_layout.get_entity(self._primary_entity_name)
            if not entity.has_public_root_state:
                raise NotImplementedError("newton fixed-root scenes use entity state APIs")
            return self._qpos_cache[:, entity.root_qpos_indices[:3]]
        return self._qpos_cache[:, :3]

    def _host_get_base_quat(self) -> np.ndarray:
        self._require_state("get_base_quat")
        if self._portable_mode:
            assert self._entity_layout is not None
            entity = self._entity_layout.get_entity(self._primary_entity_name)
            if not entity.has_public_root_state:
                raise NotImplementedError("newton fixed-root scenes use entity state APIs")
            return self._qpos_cache[:, entity.root_qpos_indices[3:7]]
        return self._qpos_cache[:, 3:7]

    def _host_get_base_lin_vel(self) -> np.ndarray:
        self._require_state("get_base_lin_vel")
        if self._portable_mode:
            assert self._entity_layout is not None
            entity = self._entity_layout.get_entity(self._primary_entity_name)
            if not entity.has_public_root_state:
                raise NotImplementedError("newton fixed-root scenes use entity state APIs")
            return self._qvel_cache[:, entity.root_qvel_indices[:3]]
        return self._qvel_cache[:, :3]

    def _host_get_base_ang_vel(self) -> np.ndarray:
        self._require_state("get_base_ang_vel")
        if self._portable_mode:
            assert self._entity_layout is not None
            entity = self._entity_layout.get_entity(self._primary_entity_name)
            if not entity.has_public_root_state:
                raise NotImplementedError("newton fixed-root scenes use entity state APIs")
            return np_quat_apply(
                self._qpos_cache[:, entity.root_qpos_indices[3:7]],
                self._qvel_cache[:, entity.root_qvel_indices[3:6]],
            )
        quat = self._qpos_cache[:, 3:7]
        return np_quat_apply(quat, self._qvel_cache[:, 3:6])

    def _ids(self, body_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(body_ids, dtype=np.intp)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(self._body_names)):
            raise ValueError("body_ids must be one-dimensional and in range")
        return ids

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_pos_w")
        return self._body_pos_cache[:, self._ids(body_ids)]

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_quat_w")
        return self._body_quat_cache[:, self._ids(body_ids)]

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_lin_vel_w")
        return self._body_lin_vel_cache[:, self._ids(body_ids)]

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_ang_vel_w")
        return self._body_ang_vel_cache[:, self._ids(body_ids)]

    def _host_dirty_rows(self, name: str) -> np.ndarray | None:
        dirty = self._tensor_contact_host_dirty.pop(name, None)
        if dirty is None:
            return None
        return dirty.detach().cpu().numpy().nonzero()[0]

    def _host_read_sensor(self, name: str) -> np.ndarray:
        self._require_state("get_sensor_data")
        try:
            address, dim = self._sensor_slots[name]
        except KeyError as exc:
            raise KeyError(f"Sensor {name!r} not found in newton model") from exc
        host_rows = self._host_dirty_rows(name)
        if host_rows is not None:
            self._sensor_cache[host_rows, address : address + dim] = 0.0
        return self._sensor_cache[:, address : address + dim]

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> SensorReadFn:
        if any(name.startswith(("deformable:", "vertex:", "track_")) for name in names):
            def read_derived() -> np.ndarray:
                import torch
                values = [self.get_sensor_view(name) for name in names]
                return (
                    torch.cat(
                        [value.reshape(self._num_envs, -1) for value in values], dim=1
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            return read_derived
        try:
            slots = [self._sensor_slots[name] for name in names]
        except KeyError as exc:
            raise KeyError(f"Sensor {exc.args[0]!r} not found in newton model") from exc
        contiguous = all(
            current[0] == previous[0] + previous[1] for previous, current in zip(slots, slots[1:])
        )
        if not contiguous:
            return lambda: np.concatenate([self._host_read_sensor(name) for name in names], axis=1)

        start = slots[0][0]
        stop = slots[-1][0] + slots[-1][1]

        def read() -> np.ndarray:
            output = self._sensor_cache[:, start:stop]
            if not self._tensor_contact_host_dirty:
                return output
            offset = 0
            for (address, dim), name in zip(slots, names, strict=True):
                assert address == start + offset
                host_rows = self._host_dirty_rows(name)
                if host_rows is not None:
                    output[host_rows, offset : offset + dim] = 0.0
                offset += dim
            return output

        return read

    def close(self) -> None:
        self._disable_cuda_graphs("newton backend is closed")
        if self._viewer is not None:
            viewer = self._viewer
            self._viewer = None
            try:
                viewer.close()
            except Exception:  # teardown must not mask the primary lifecycle
                logger.debug("newton viewer close failed", exc_info=True)
        self._renderer_kind = None
        self._render_config = None
        self._viser_kwargs = None
        self._closed = True
        self.cleanup_scene_assets()


__all__ = ["NewtonBackend"]
