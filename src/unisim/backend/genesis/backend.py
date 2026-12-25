"""Independent ``genesis`` backend implementation.

The adapter serves the ``SimBackend`` NumPy contract on top of Genesis 1.3.3,
following its measured feasibility mappings (#1372): link-addressed root state
(never entity-level getters, REPORT §5.5), ``control_dofs_position`` inside an
adapter-owned nsteps loop
honoring ``set_pre_step_control`` (§5.4), host caches refreshed once per
step/reset barrier (§5.9), MJCF-named sensor equivalents from link state plus
one IMUSensor per accelerometer site with clean (noise-free) data (§3.4/§5.3),
genesis-native recoded geom contact masks that must not be compared against
MuJoCo tables (§5.10), and a DR capability set restricted to the per-env
round-trip-measured items (§3.5 [8] / §5.7).
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np

from unisim.backend.base import (
    COMPLETION_CONTRACT_VERSION,
    CameraCfg,
    CompletionToken,
    PhysicsStateLayout,
    PlayCapabilities,
    PlayRenderPlan,
    PublicStateWidths,
    RenderClosedError,
    RootStateLayout,
    SelectedResetPublication,
    SensorDescriptor,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TensorRuntimeDiagnostic,
    normalize_play_render_mode,
    unsupported_debug_overlay_error,
)
from unisim.backend.genesis.deformable import add_declared_fem_entity
from unisim.capabilities import CapabilityReport
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    RESET_TERM_BASE_COM,
    RESET_TERM_BASE_MASS,
    RESET_TERM_BODY_IPOS,
    RESET_TERM_BODY_MASS,
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    IntervalRandomizationPlan,
    IntervalTermOp,
    TensorResetRandomizationPayload,
    _validate_reset_term,
    require_op_body_ids,
    validate_tensor_reset_payload,
)
from unisim.scene import SceneCfg, require_scene_composition_support
from unisim.scene.deformables import DeformableMesh
from unisim.scene.entity_state import entity_state_snapshot, prepare_scene_reset
from unisim.scene.layout import CompiledSceneLayout
from unisim.utils import math as np_math

from . import dependencies, materialization, playback

logger = logging.getLogger(__name__)

_WORLD_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_TENSOR_TRACKED_BODY_PREFIXES = (
    "track_pos_w_",
    "track_quat_w_",
    "track_linvel_w_",
    "track_angvel_w_",
)


def _entity_get_links_vel(entity: Any) -> Any:
    return entity.get_links_vel()


def _entity_get_links_ang(entity: Any) -> Any:
    return entity.get_links_ang()


@dataclass(frozen=True)
class _GenesisEntityRuntime:
    """One public entity bound to its independent native Genesis entity."""

    entity: Any
    is_visual_mirror: bool
    qpos_indices: np.ndarray
    qvel_indices: np.ndarray
    native_qpos_indices: np.ndarray
    native_qvel_indices: np.ndarray
    actuator_indices: np.ndarray
    native_actuated_dofs: np.ndarray
    body_ids: np.ndarray
    native_body_indices: np.ndarray
    source_metadata: tuple[materialization.GenesisModelMetadata, ...]
    collision_geom_indices: np.ndarray
    geom_sizes: np.ndarray
    geom_sizes_nonuniform: bool
    contact_masks: tuple[np.ndarray, np.ndarray] | None
    contact_masks_nonuniform: bool
    geom_frictions: np.ndarray | None
    geom_frictions_nonuniform: bool
    geom_solver_params: np.ndarray | None
    geom_solver_params_nonuniform: bool
    dof_damping: np.ndarray
    dof_damping_nonuniform: bool
    dof_frictionloss: np.ndarray
    dof_frictionloss_nonuniform: bool
    dof_armature: np.ndarray
    dof_armature_nonuniform: bool
    tensor_body_ids: Any | None = None
    tensor_native_body_ids: Any | None = None
    tensor_actuator_indices: Any | None = None
    tensor_actuated_dofs: Any | None = None
    tensor_qpos_indices: Any | None = None
    tensor_qvel_indices: Any | None = None
    tensor_native_qpos_indices: Any | None = None
    tensor_native_qvel_indices: Any | None = None


class _GenesisEventCompletionToken(CompletionToken):
    """Genesis-owned completion receipt for its ordered CUDA stream."""

    def __init__(self, token: CompletionToken, event: Any) -> None:
        object.__setattr__(self, "contract_version", token.contract_version)
        object.__setattr__(self, "operation", token.operation)
        object.__setattr__(self, "sequence", token.sequence)
        object.__setattr__(self, "producer_id", token.producer_id)
        self.event = event

    def wait_before_read(self, stream: Any | None = None) -> None:
        if stream is None:
            self.event.synchronize()
            return
        self.event.wait(stream)


@dataclass(frozen=True)
class _GenesisContactSensorBinding:
    """One exact public geom pair bound to native Genesis collision IDs."""

    name: str
    entity1: Any
    entity2: Any
    geom1_ids: np.ndarray
    geom2_ids: np.ndarray
    netforce: bool


@dataclass(frozen=True)
class _GenesisSensorLinkBinding:
    """One audited public link and its per-variant inertial-frame metadata."""

    runtime: _GenesisEntityRuntime
    native_body: int
    body_ipos: np.ndarray | None
    body_iquat: np.ndarray | None


def _make_device_cache(torch: Any, shape: tuple[int, ...]) -> tuple[Any, np.ndarray]:
    """One fixed-shape host cache: (pinned storage, zero-copy NumPy view)."""
    pinned = torch.empty(shape, dtype=torch.float32, pin_memory=torch.cuda.is_available())
    return pinned, pinned.numpy()


class GenesisBackend(SimBackend):
    """Independent Genesis backend exposed through the host NumPy profile.

    Construction performs dependency loading, the MJCF cold-path scan, the
    process-wide ``gs.init`` (once), and scene/entity/sensor creation;
    ``materialize()`` builds the batched solver state and binds all runtime
    caches.  Terrain, geom-name contracts, and site Jacobians fail closed.
    Native interactive/offscreen rendering attaches lazily post-build (see
    the play contract section).  Call ``close()`` to end the process-wide
    Genesis session; re-initialization afterwards fails closed by design.
    """

    _metadata: materialization.GenesisModelMetadata
    _composed_scene: Any | None = None
    _portable_sources: materialization.GenesisPortableSources | None = None
    _scene_cleanup_handle: Any | None = None
    _portable_default_body_ipos: np.ndarray
    _portable_default_roots: np.ndarray

    def _expected_geometry_bounds(
        self, geom_type: int, geom_size: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mujoco = self._deps.mujoco
        size = np.asarray(geom_size, dtype=np.float64)
        if int(geom_type) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            if not np.all(np.isfinite(size)) or size[0] <= 0.0:
                raise RuntimeError("genesis portable sphere geometry has an invalid native radius")
            half_extent = np.full((3,), float(size[0]), dtype=np.float64)
        elif int(geom_type) == int(mujoco.mjtGeom.mjGEOM_BOX):
            if not np.all(np.isfinite(size)) or np.any(size <= 0.0):
                raise RuntimeError("genesis portable box geometry has invalid native half extents")
            half_extent = size.copy()
        else:
            raise NotImplementedError(
                "genesis portable geometry identity is reviewed only for named sphere "
                "and box geoms; unsupported geom types fail closed"
            )
        return -half_extent, half_extent

    @staticmethod
    def _native_vgeom_env_ids(vgeom: Any, num_envs: int) -> np.ndarray:
        if vgeom.active_envs_idx is None:
            return np.arange(num_envs, dtype=np.intp)
        return np.asarray(vgeom.active_envs_idx, dtype=np.intp)

    def _geometry_size_from_native_bounds(
        self, geom_type: int, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        """Derive a primitive size from an audited Genesis visual AABB."""

        mujoco = self._deps.mujoco
        half_extent = (np.asarray(upper, dtype=np.float64) - lower) * 0.5
        if not np.all(np.isfinite(half_extent)) or np.any(half_extent <= 0.0):
            raise RuntimeError("genesis portable native geometry has invalid bounds")
        if not np.allclose(lower, -half_extent, rtol=2e-5, atol=2e-6) or not np.allclose(
            upper, half_extent, rtol=2e-5, atol=2e-6
        ):
            raise RuntimeError("genesis portable native geometry bounds are not symmetric")
        if int(geom_type) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            if not np.allclose(half_extent, half_extent[0], rtol=2e-5, atol=2e-6):
                raise RuntimeError("genesis portable native sphere bounds are not spherical")
            radius = float(np.mean(half_extent))
            return np.asarray((radius, 0.0, 0.0), dtype=np.float64)
        if int(geom_type) == int(mujoco.mjtGeom.mjGEOM_BOX):
            return half_extent.copy()
        raise NotImplementedError(
            "genesis portable geometry sizes are reviewed only for named sphere "
            "and box geoms; unsupported geom types fail closed"
        )

    @staticmethod
    def _bind_portable_collision_properties(
        native_entity: Any,
        owner: Any,
        is_visual_mirror: bool,
        source_metadata: tuple[materialization.GenesisModelMetadata, ...],
        num_envs: int,
        variant_assignment: np.ndarray,
    ) -> tuple[
        tuple[np.ndarray, np.ndarray] | None,
        np.ndarray | None,
        np.ndarray | None,
        bool,
        bool,
        bool,
    ]:
        """Bind actual Genesis collision properties in frozen public geom order.

        Genesis may omit a collision instance for a collision-disabled source
        geom. That is not a native property readback, so getters must fail
        closed rather than synthesizing the authored source values.
        """

        if is_visual_mirror:
            if list(getattr(native_entity, "geoms", ())):
                raise RuntimeError(
                    f"genesis visual mirror {owner.name!r} unexpectedly owns native "
                    "collision geometry"
                )
            return (
                (
                    np.zeros(len(owner.geoms), dtype=np.int32),
                    np.zeros(len(owner.geoms), dtype=np.int32),
                ),
                None,
                None,
                False,
                False,
                False,
            )
        native_geoms = list(native_entity.geoms)
        expected_count = len(owner.geoms) * len(source_metadata)
        if len(native_geoms) != expected_count:
            return None, None, None, False, False, False

        masks = np.empty((len(source_metadata), len(owner.geoms), 2), dtype=np.int32)
        frictions = np.empty((len(source_metadata), len(owner.geoms), 3), dtype=np.float64)
        solver_params = np.empty((len(source_metadata), len(owner.geoms), 7), dtype=np.float64)
        used: set[int] = set()
        for variant, metadata in enumerate(source_metadata):
            expected_rows = (
                np.arange(num_envs, dtype=np.intp)
                if len(source_metadata) == 1
                else np.flatnonzero(variant_assignment == variant)
            )
            for geom_index, geom in enumerate(owner.geoms):
                matches: list[int] = []
                for native_index, native_geom in enumerate(native_geoms):
                    if native_index in used:
                        continue
                    native_metadata = native_geom.metadata
                    if str(native_metadata.get("name", "")) != geom.name:
                        continue
                    if str(native_geom.link.name) != geom.body_name:
                        continue
                    active_rows = (
                        np.arange(num_envs, dtype=np.intp)
                        if native_geom.active_envs_idx is None
                        else np.asarray(native_geom.active_envs_idx, dtype=np.intp)
                    )
                    if not np.array_equal(active_rows, expected_rows):
                        continue
                    matches.append(native_index)
                if len(matches) != 1:
                    return None, None, None, False, False, False
                native_geom = native_geoms[matches[0]]
                used.add(matches[0])
                try:
                    friction = np.asarray(
                        (
                            native_geom.friction,
                            native_geom.friction_torsional,
                            native_geom.friction_rolling,
                        ),
                        dtype=np.float64,
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} geom {geom.name!r} does not "
                        "expose valid native friction properties"
                    ) from exc
                if (
                    friction.shape != (3,)
                    or not np.isfinite(friction).all()
                    or np.any(friction < 0.0)
                ):
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} geom {geom.name!r} has invalid "
                        "native friction properties"
                    )
                try:
                    raw_solver_params = native_geom.sol_params
                    if hasattr(raw_solver_params, "detach"):
                        raw_solver_params = raw_solver_params.detach()
                    if hasattr(raw_solver_params, "cpu"):
                        raw_solver_params = raw_solver_params.cpu()
                    native_solver_params = np.asarray(raw_solver_params, dtype=np.float64)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} geom {geom.name!r} does not "
                        "expose valid native solver parameters"
                    ) from exc
                if (
                    native_solver_params.shape != (7,)
                    or not np.isfinite(native_solver_params).all()
                ):
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} geom {geom.name!r} has invalid "
                        "native solver parameters"
                    )
                masks[variant, geom_index, 0] = int(native_geom.contype)
                masks[variant, geom_index, 1] = int(native_geom.conaffinity)
                frictions[variant, geom_index] = friction
                solver_params[variant, geom_index] = native_solver_params

        masks_nonuniform = len(source_metadata) > 1 and not np.all(masks == masks[0])
        frictions_nonuniform = len(source_metadata) > 1 and not np.all(frictions == frictions[0])
        solver_params_nonuniform = len(source_metadata) > 1 and not np.all(
            solver_params == solver_params[0]
        )
        native_masks = None if masks_nonuniform else (masks[0, :, 0].copy(), masks[0, :, 1].copy())
        native_frictions = None if frictions_nonuniform else frictions[0].copy()
        native_solver_params = None if solver_params_nonuniform else solver_params[0].copy()
        return (
            native_masks,
            native_frictions,
            native_solver_params,
            masks_nonuniform,
            frictions_nonuniform,
            solver_params_nonuniform,
        )

    @staticmethod
    def _bind_portable_dof_properties(
        native_entity: Any,
        owner: Any,
        is_visual_mirror: bool,
        source_metadata: tuple[materialization.GenesisModelMetadata, ...],
        num_envs: int,
        variant_assignment: np.ndarray,
        native_qvel_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool, bool]:
        """Capture native DOF properties in frozen public qvel order."""

        empty = np.empty((len(source_metadata), 0), dtype=np.float64)
        if is_visual_mirror:
            return empty, empty.copy(), empty.copy(), False, False, False
        native_values: dict[str, np.ndarray] = {}
        for getter_name, property_name in (
            ("get_dofs_damping", "damping"),
            ("get_dofs_frictionloss", "frictionloss"),
            ("get_dofs_armature", "armature"),
        ):
            try:
                raw_values = getattr(native_entity, getter_name)()
                if hasattr(raw_values, "detach"):
                    raw_values = raw_values.detach()
                if hasattr(raw_values, "cpu"):
                    raw_values = raw_values.cpu()
                values = np.asarray(raw_values, dtype=np.float64)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"genesis entity {owner.name!r} does not expose valid native "
                    f"DOF {property_name}"
                ) from exc
            expected_native_shape = (num_envs, int(native_entity.n_dofs))
            if (
                values.shape != expected_native_shape
                or not np.isfinite(values).all()
                or np.any(values < 0.0)
            ):
                raise RuntimeError(
                    f"genesis entity {owner.name!r} has invalid native DOF "
                    f"{property_name} shape or values"
                )
            native_values[property_name] = values

        result: dict[str, np.ndarray] = {}
        nonuniform: dict[str, bool] = {}
        for property_name, values in native_values.items():
            variant_values = np.empty(
                (len(source_metadata), len(native_qvel_indices)), dtype=np.float64
            )
            for variant in range(len(source_metadata)):
                rows = (
                    np.arange(num_envs, dtype=np.intp)
                    if len(source_metadata) == 1
                    else np.flatnonzero(variant_assignment == variant)
                )
                selected = values[np.ix_(rows, native_qvel_indices)]
                if not np.all(selected == selected[0]):
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} native DOF {property_name} "
                        f"is non-uniform within variant {variant}"
                    )
                variant_values[variant] = selected[0]
            nonuniform[property_name] = len(source_metadata) > 1 and not np.all(
                variant_values == variant_values[0]
            )
            result[property_name] = variant_values

        return (
            result["damping"],
            result["frictionloss"],
            result["armature"],
            nonuniform["damping"],
            nonuniform["frictionloss"],
            nonuniform["armature"],
        )

    @staticmethod
    def _bind_portable_collision_geom_indices(
        native_entity: Any,
        owner: Any,
        is_visual_mirror: bool,
        source_metadata: tuple[materialization.GenesisModelMetadata, ...],
        num_envs: int,
        variant_assignment: np.ndarray,
    ) -> np.ndarray:
        """Bind exact native collision geom IDs for each variant/public geom."""

        native_ids = np.full((len(source_metadata), len(owner.geoms)), -1, dtype=np.int64)
        if is_visual_mirror:
            return native_ids
        native_geoms = list(native_entity.geoms)
        for variant in range(len(source_metadata)):
            expected_rows = (
                np.arange(num_envs, dtype=np.intp)
                if len(source_metadata) == 1
                else np.flatnonzero(variant_assignment == variant)
            )
            used: set[int] = set()
            for geom_index, geom in enumerate(owner.geoms):
                matches: list[int] = []
                for native_index, native_geom in enumerate(native_geoms):
                    if native_index in used:
                        continue
                    if str(native_geom.metadata.get("name", "")) != geom.name:
                        continue
                    if str(native_geom.link.name) != geom.body_name:
                        continue
                    active_rows = (
                        np.arange(num_envs, dtype=np.intp)
                        if native_geom.active_envs_idx is None
                        else np.asarray(native_geom.active_envs_idx, dtype=np.intp)
                    )
                    if not np.array_equal(active_rows, expected_rows):
                        continue
                    matches.append(native_index)
                if len(matches) == 1:
                    used.add(matches[0])
                    native_ids[variant, geom_index] = int(native_geoms[matches[0]].idx)
        return native_ids

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        base_name: str | None = None,
        push_body_name: str | None = None,
        device_id: int | None = None,
        attribution_diagnostics: bool = False,
        integrator: str | None = None,
        constraint_solver: str | None = None,
        friction_cone: str | None = None,
        solver_iterations: int | None = None,
        **unexpected_kwargs: Any,
    ) -> None:
        try:
            self._initialize(
                scene,
                num_envs,
                sim_dt,
                base_name=base_name,
                push_body_name=push_body_name,
                device_id=device_id,
                attribution_diagnostics=attribution_diagnostics,
                integrator=integrator,
                constraint_solver=constraint_solver,
                friction_cone=friction_cone,
                solver_iterations=solver_iterations,
                **unexpected_kwargs,
            )
        except BaseException:
            self._cleanup_materialization_resources()
            raise

    def _initialize(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        base_name: str | None = None,
        push_body_name: str | None = None,
        device_id: int | None = None,
        attribution_diagnostics: bool = False,
        integrator: str | None = None,
        constraint_solver: str | None = None,
        friction_cone: str | None = None,
        solver_iterations: int | None = None,
        **unexpected_kwargs: Any,
    ) -> None:
        require_scene_composition_support(scene, "genesis")
        if unexpected_kwargs:
            names = ", ".join(sorted(unexpected_kwargs))
            raise TypeError(f"GenesisBackend does not accept backend options: {names}")
        if isinstance(num_envs, bool) or int(num_envs) <= 0:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        if float(sim_dt) <= 0.0:
            raise ValueError(f"sim_dt must be positive, got {sim_dt!r}")
        if solver_iterations is not None and (
            isinstance(solver_iterations, bool)
            or not isinstance(solver_iterations, int)
            or solver_iterations <= 0
        ):
            raise ValueError(
                f"genesis solver_iterations must be a positive integer or None, "
                f"got {solver_iterations!r}"
            )
        if device_id is not None and (
            isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0
        ):
            raise ValueError(
                f"genesis device_id must be a non-negative integer or None, got {device_id!r}"
            )
        if not isinstance(attribution_diagnostics, bool):
            raise TypeError(
                "genesis attribution_diagnostics must be a boolean, "
                f"got {attribution_diagnostics!r}"
            )
        if push_body_name is not None:
            raise NotImplementedError(
                "genesis backend does not support interval push or external wrench "
                "randomization; remove domain_rand.push_body_name and disable push_robots."
            )

        deps = dependencies.load_genesis_dependencies()
        self._deps = deps
        self._torch = deps.torch
        self._gs = deps.genesis
        self._device_id = None if device_id is None else int(device_id)
        self._attribution_diagnostics = attribution_diagnostics
        self._portable_mode = bool(scene.entity_assets)
        self._entity_layout: CompiledSceneLayout | None = None
        self._variant_assignment: np.ndarray | None = None
        self._entity_runtimes: dict[str, _GenesisEntityRuntime] = {}
        self._sensor_link_bindings: tuple[_GenesisSensorLinkBinding, ...] = ()
        self._sensor_contact_bindings: dict[str, _GenesisContactSensorBinding] = {}
        self._contact_sensor_rows_valid = np.zeros((int(num_envs),), dtype=np.bool_)
        self._sensor_link_pos_cache: np.ndarray | None = None
        self._sensor_link_quat_cache: np.ndarray | None = None
        self._host_cache_stale = False
        self._tensor_time: Any | None = None
        self._tensor_time_zero: Any | None = None
        self._tensor_state_mirrors: dict[str, Any] = {}
        self._tensor_state_stale = False
        self._tensor_generalized_state_stale = False
        self._tensor_body_state_stale = False
        self._tensor_body_pos: Any | None = None
        self._tensor_body_quat: Any | None = None
        self._tensor_body_lin_vel: Any | None = None
        self._tensor_body_ang_vel: Any | None = None
        self._tensor_sensor_views: dict[str, Any] = {}
        self._tensor_sensor_constants: dict[str, tuple[Any, Any]] = {}
        self._tensor_reset_mask: Any | None = None
        self._tensor_reset_true: Any | None = None
        self._tensor_actuated_dofs: Any | None = None
        self._tensor_all_rows: Any | None = None
        self._completion_sequence = 0
        self._completion_producer_id = f"genesis-{id(self):016x}"
        self._entity_faulted = False
        self._portable_body_link_ids: np.ndarray | None = None
        self._portable_force_body_ids: np.ndarray | None = None
        self._portable_tensor_body_link_ids: Any | None = None
        self._portable_tensor_force_body_ids: Any | None = None
        self._portable_pending_body_forces: Any | None = None
        self._portable_pending_body_torques: Any | None = None
        if self._portable_mode:
            from unisim.scene.mjcf_compiler import compose_scene

            composed = compose_scene(scene, num_envs, float(sim_dt))
            self._composed_scene = composed
            variant_plan = composed.variant_plan
            variant_count = 1 if variant_plan is None else len(variant_plan.variants)
            assignment = (
                materialization.validate_genesis_variant_assignment(
                    variant_plan.assignment, variant_count
                )
                if variant_plan is not None
                else np.zeros((num_envs,), dtype=np.int32)
            )
            portable_sources = materialization.prepare_genesis_portable_sources(
                deps.mujoco, scene, composed.layout
            )
            self._portable_sources = portable_sources
            self._metadata = materialization.scan_genesis_portable_composed_metadata(
                deps.mujoco, composed
            )
            self._sensor_plans = materialization.validate_genesis_portable_sensor_plans(
                deps.mujoco, portable_sources, composed.layout, self._metadata.sensor_plans
            )
            self._entity_layout = composed.layout
            self._variant_assignment = assignment
            self._scene_model_file = composed.model_file
        else:
            self._metadata = materialization.scan_genesis_model_metadata(deps.mujoco, scene)
            self._sensor_plans = self._metadata.sensor_plans
            self._scene_cleanup_handle = self._metadata.cleanup_handle
            self._scene_model_file = str(scene.model_file)

        # One gs.init per process; re-init after destroy fails closed here.
        materialization.init_genesis_session(deps, device_id=self._device_id)
        self._device = (
            self._torch.device(
                "cuda",
                self._device_id
                if self._device_id is not None
                else self._torch.cuda.current_device(),
            )
            if (self._torch.cuda.is_available())
            else self._torch.device("cpu")
        )

        self._scene = materialization.build_scene(
            deps,
            sim_dt=float(sim_dt),
            gravity=self._metadata.gravity,
            integrator=integrator,
            constraint_solver=constraint_solver,
            friction_cone=friction_cone,
            solver_iterations=solver_iterations,
        )
        self._entity: Any
        self._entity_runtimes = {}
        native_entities: list[Any] = []
        physical_native_entities: list[Any] = []
        if self._portable_mode:
            assert self._portable_sources is not None
            for source in self._portable_sources.entities:
                entity_spec = next(item for item in scene.entity_assets if item.name == source.name)
                morph_kwargs: dict[str, Any] = {}
                # Genesis consumes the declared root pose through its public morph
                # API. Passing it only for fixed roots leaves a floating root's
                # normalized free-joint pose at the origin.
                morph_kwargs.update(
                    pos=entity_spec.initial_state.position,
                    quat=entity_spec.initial_state.quaternion,
                )
                morphs = [
                    self._gs.morphs.MJCF(file=path, **morph_kwargs) for path in source.model_files
                ]
                material = (
                    self._gs.materials.Kinematic() if entity_spec.mirror_of is not None else None
                )
                native_entity = self._scene.add_entity(
                    morphs[0] if len(morphs) == 1 else morphs,
                    material=material,
                    name=source.name,
                )
                native_entities.append(native_entity)
                if entity_spec.mirror_of is None:
                    physical_native_entities.append(native_entity)
            self._entity = physical_native_entities[0]
        else:
            self._entity = self._scene.add_entity(
                self._gs.morphs.MJCF(file=self._metadata.source_model_file)
            )
        # One IMUSensor per accelerometer site (REPORT §3.4 equivalent); the
        # link index resolves pre-build from the cold-path entity structure.
        self._imu_sensors: dict[str, Any] = {}
        portable_entities = (
            {str(entity.name): entity for entity in native_entities} if self._portable_mode else {}
        )
        for plan in self._sensor_plans:
            if plan.kind != "accelerometer" or plan.name in self._imu_sensors:
                continue
            assert plan.site_pos is not None  # guaranteed by the cold-path scan
            entity = self._entity
            body_name = plan.body_name
            if self._portable_mode:
                entity_name, separator, local_body_name = plan.body_name.partition("/")
                if not separator:
                    raise RuntimeError(
                        f"genesis portable accelerometer {plan.name!r} has no entity owner"
                    )
                entity = portable_entities[entity_name]
                body_name = local_body_name
            link = entity.get_link(body_name)
            self._imu_sensors[plan.name] = self._scene.add_sensor(
                self._gs.sensors.IMU(
                    entity_idx=entity.idx,
                    link_idx_local=int(link.idx_local),
                    pos_offset=tuple(plan.site_pos),
                )
            )

        self._pre_step_control_fn = None
        self.backend_type = "genesis"
        self._num_envs = int(num_envs)
        self._sim_dt = float(sim_dt)
        self._base_name = base_name
        # Root dims and name->index maps come from the cold-path MJCF scan
        # (mjwarp-style), so cold metadata like get_default_dof_pos and the
        # joint index getters are correct before materialize(); the
        # materialize-time binding validates the live import against them.
        if self._portable_mode:
            assert self._entity_layout is not None
            self._root_qpos_dim = 7
            self._root_qvel_dim = 6
            self._body_ids = {
                f"{entity.name}/{body_name}": body_id
                for entity in self._entity_layout.entities
                for body_name, body_id in zip(entity.body_names, entity.body_ids, strict=True)
            }
            self._joint_dof_ids = {
                f"{entity.name}/{joint.name}": joint.qvel_indices[0]
                for entity in self._entity_layout.entities
                for joint in entity.joints
            }
            self._joint_qpos_ids = {
                f"{entity.name}/{joint.name}": joint.qpos_indices[0]
                for entity in self._entity_layout.entities
                for joint in entity.joints
            }
        else:
            self._root_qpos_dim = self._metadata.root_qpos_dim
            self._root_qvel_dim = self._metadata.root_qvel_dim
            self._body_ids = {name: idx for idx, name in enumerate(self._metadata.body_names)}
            self._joint_dof_ids = dict(
                zip(self._metadata.joint_names, self._metadata.joint_dof_adrs, strict=True)
            )
            self._joint_qpos_ids = dict(
                zip(self._metadata.joint_names, self._metadata.joint_qpos_adrs, strict=True)
            )
        self._materialized = False
        self._closed = False
        # Native rendering state (post-build lazy viewer/camera; see the play
        # contract section below). ``_render_config`` pins the first
        # bind_renderer(headless, capture) pair like the isaacgym backend.
        self._render_config: tuple[bool, bool] | None = None
        self._viewer: Any | None = None
        self._render_camera: Any | None = None
        self._camera_cfg: CameraCfg = CameraCfg()
        self._camera_tracking_env_idx: int | None = None
        # Portable FEM meshes are registered before the lazy ``materialize()``
        # builds the scene, exactly like the articulated entities above.
        self._deformable_meshes: tuple[DeformableMesh, ...] = tuple(scene.deformable_meshes)
        self._deformable_entities: dict[str, Any] = {}
        self._deformable_pos: dict[str, Any] = {}
        self._deformable_vel: dict[str, Any] = {}
        self._deformable_active: dict[str, Any] = {}
        for mesh in self._deformable_meshes:
            self._deformable_entities[mesh.name] = add_declared_fem_entity(
                self._gs,
                self._scene,
                mesh,
                entity_index=self._scene.sim.n_entities,
                name=mesh.name,
            )

    # ------------------------------------------------------------------ #
    # Materialization-time binding                                        #
    # ------------------------------------------------------------------ #

    def materialize(self) -> None:
        """Build the batched scene, cross-check the import, and bind caches.

        Idempotent, and called lazily by the first state access: env
        constructors that validate state shapes before the explicit
        lifecycle point (ManagerBasedRlEnv builds its EntityScene before
        calling ``materialize()``, #1382) work like they do on the MuJoCo
        backend — the same pattern as the isaacgym backend's lazy
        materialize.  A closed backend cannot be materialized again.
        """
        if self._materialized:
            return
        if self._closed:
            raise RuntimeError("genesis backend is closed and cannot be materialized again")
        self._scene.build(n_envs=self._num_envs)
        self._materialized = True
        self._bind_materialized_metadata()
        self._bind_deformable_caches()

    def _bind_deformable_caches(self) -> None:
        """Allocate one pinned nodal cache per mesh and publish the built rest state."""
        if not self._deformable_meshes:
            return
        torch = self._torch
        for mesh in self._deformable_meshes:
            shape = (self._num_envs, len(mesh.vertices), 3)
            device = self._device if torch.cuda.is_available() else torch.device("cpu")
            self._deformable_pos[mesh.name] = torch.zeros(shape, dtype=torch.float32, device=device)
            self._deformable_vel[mesh.name] = torch.zeros(shape, dtype=torch.float32, device=device)
            self._deformable_active[mesh.name] = torch.zeros(
                (self._num_envs, len(mesh.elements)), dtype=torch.int32, device=device
            )
        self._publish_deformables()

    def _publish_deformables(self) -> None:
        """Copy every FEM entity's nodal frame into its persistent device cache."""
        for name, entity in self._deformable_entities.items():
            entity.get_frame(
                entity._sim.cur_substep_local,
                self._deformable_pos[name],
                self._deformable_vel[name],
                self._deformable_active[name],
            )
        self._mark_derived_deformable_sensors_stale()

    def _bind_materialized_metadata(self) -> None:
        metadata = self._metadata
        if self._portable_mode:
            self._bind_portable_metadata()
            torch = self._torch
            n = self._num_envs
            self._sensor_slots, sensor_constants, total_dim = self._bind_sensor_slots()
            self._sensor_constants = sensor_constants
            self._bind_portable_sensor_link_frames()
            self._bind_portable_contact_sensors()
            self._contact_sensor_rows_valid = np.zeros((n,), dtype=np.bool_)
            self._sensor_link_pos_cache = np.zeros(
                (n, len(self._sensor_plans), 3), dtype=np.float32
            )
            self._sensor_link_quat_cache = np.zeros(
                (n, len(self._sensor_plans), 4), dtype=np.float32
            )
            self._qpos_cache = _make_device_cache(torch, (n, metadata.nq))
            self._qvel_cache = _make_device_cache(torch, (n, metadata.nv))
            self._links_pos_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
            self._links_quat_cache = _make_device_cache(torch, (n, metadata.nbody, 4))
            self._links_vel_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
            self._links_ang_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
            self._contact_force_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
            self._sensor_cache = np.zeros((n, total_dim), dtype=np.float32)
            self._imu_caches = {
                name: _make_device_cache(torch, (n, 3)) for name in self._imu_sensors
            }
            self._time_cache = np.zeros((n,), dtype=np.float32)
            self._refresh_host_cache()
            return
        entity = self._entity
        if int(entity.n_dofs) != metadata.nv or int(entity.n_qs) != metadata.nq:
            raise RuntimeError(
                f"genesis MJCF import mismatch: n_dofs/n_qs {entity.n_dofs}/{entity.n_qs} "
                f"!= MJCF nv/nq {metadata.nv}/{metadata.nq}"
            )
        if int(entity.n_links) != metadata.nbody:
            raise RuntimeError(
                f"genesis MJCF import mismatch: n_links {entity.n_links} != MJCF nbody "
                f"{metadata.nbody}"
            )
        link_names = tuple(str(link.name) for link in entity.links)
        if link_names != metadata.body_names:
            raise RuntimeError(
                f"genesis MJCF import mismatch: link names/order {link_names} != MJCF body "
                f"names {metadata.body_names}"
            )
        one_dof_joints = [joint for joint in entity.joints if int(joint.n_dofs) == 1]
        joint_names = tuple(str(joint.name) for joint in one_dof_joints)
        if joint_names != metadata.joint_names:
            raise RuntimeError(
                f"genesis MJCF import mismatch: joint names/order {joint_names} != MJCF "
                f"single-DoF joints {metadata.joint_names}"
            )
        entity_dof_ids = {
            name: int(joint.dofs_idx_local[0])
            for name, joint in zip(metadata.joint_names, one_dof_joints, strict=True)
        }
        entity_qpos_ids = {
            name: int(joint.qs_idx_local[0])
            for name, joint in zip(metadata.joint_names, one_dof_joints, strict=True)
        }
        if entity_dof_ids != self._joint_dof_ids or entity_qpos_ids != self._joint_qpos_ids:
            raise RuntimeError(
                "genesis MJCF import mismatch: joint dof/qpos indices do not match the "
                "scanned MJCF layout"
            )
        self._validate_non_portable_joint_order()
        # Actuator order: MJCF actuator-target joints map 1:1 onto actuated
        # dofs (REPORT §3.1 [1b]); gains are cross-checked against the import.
        self._actuated_dofs = [
            self._joint_dof_ids[joint_name] for joint_name in metadata.actuator_joint_names
        ]
        self._tensor_actuated_dofs = self._torch.as_tensor(
            self._actuated_dofs,
            dtype=self._torch.int64,
            device=self._device,
        )
        self._tensor_all_rows = self._torch.arange(
            self._num_envs,
            dtype=self._torch.int64,
            device=self._device,
        )
        imported_kp = entity.get_dofs_kp().cpu().numpy()[0, self._actuated_dofs]
        imported_kv = entity.get_dofs_kv().cpu().numpy()[0, self._actuated_dofs]
        if not np.allclose(imported_kp, metadata.actuator_kp, atol=1e-4) or not np.allclose(
            imported_kv, metadata.actuator_kv, atol=1e-4
        ):
            raise RuntimeError(
                "genesis MJCF import mismatch: imported dof kp/kv do not match the MJCF "
                "position-actuator gains (REPORT §3.1 [3a] expects PD-reducible gains)."
            )

        self._base_link_idx: int | None = None
        if self._base_name is not None:
            try:
                self._base_link_idx = self._body_ids[self._base_name]
            except KeyError as exc:
                raise ValueError(
                    f"Base body {self._base_name!r} not found in genesis model"
                ) from exc
            root_layout = self.get_root_state_layout(self._base_name)
            if (
                len(root_layout.qpos_indices) != self._root_qpos_dim
                or len(root_layout.qvel_indices) != self._root_qvel_dim
            ):
                raise RuntimeError(
                    f"genesis MJCF import mismatch: base link {self._base_name!r} root "
                    "layout does not match the scanned free-root block"
                )
        self._link_start = int(entity.link_start)

        self._sensor_slots, sensor_constants, total_dim = self._bind_sensor_slots()
        self._sensor_constants = sensor_constants
        self._bind_tensor_sensor_constants()

        torch = self._torch
        n = self._num_envs
        self._qpos_cache = _make_device_cache(torch, (n, metadata.nq))
        self._qvel_cache = _make_device_cache(torch, (n, metadata.nv))
        self._links_pos_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
        self._links_quat_cache = _make_device_cache(torch, (n, metadata.nbody, 4))
        self._links_vel_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
        self._links_ang_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
        self._contact_force_cache = _make_device_cache(torch, (n, metadata.nbody, 3))
        self._sensor_cache = np.zeros((n, total_dim), dtype=np.float32)
        self._imu_caches = {name: _make_device_cache(torch, (n, 3)) for name in self._imu_sensors}
        self._time_cache = np.zeros((n,), dtype=np.float32)
        self._refresh_host_cache()

    def _validate_non_portable_joint_order(self) -> None:
        """Fail closed when the native generalized-state order differs from the MJCF.

        Whole-MJCF (non-portable) physics-state snapshots serve the host
        qpos/qvel caches, whose columns follow the native Genesis joint order;
        they are only meaningful to a MuJoCo playback shell while that order
        matches the source MJCF's depth-first order.  This mirrors the Motrix
        whole-MJCF hard validation and reuses the shared MJCF inventory: the public
        addresses are the MJCF joints in MuJoCo order, and the native
        addresses come from the imported entity's joints and floating roots.
        """
        from unisim.backend.mjcf_layout import extract_mjcf_joint_layout

        entity = self._entity
        native_joints = {str(joint.name): joint for joint in entity.joints}
        native_links = {str(link.name): link for link in entity.links}
        native_qpos_by_public: dict[int, int] = {}
        native_qvel_by_public: dict[int, int] = {}
        for entry in extract_mjcf_joint_layout(self._metadata.source_model_file):
            if entry.kind == "free":
                if not entry.body_name:
                    raise NotImplementedError(
                        "genesis physics-state playback requires a named body for "
                        "every MJCF freejoint"
                    )
                link = native_links.get(entry.body_name)
                free_joints = (
                    []
                    if link is None
                    else [
                        joint
                        for joint in link.joints
                        if int(joint.n_qs) == 7 and int(joint.n_dofs) == 6
                    ]
                )
                if len(free_joints) != 1:
                    raise RuntimeError(
                        f"genesis is missing the MJCF floating root on body {entry.body_name!r}"
                    )
                native_pos = [int(index) for index in free_joints[0].qs_idx_local]
                native_vel = [int(index) for index in free_joints[0].dofs_idx_local]
            else:
                if not entry.name:
                    raise NotImplementedError(
                        "genesis physics-state playback requires named MJCF joints; "
                        f"a {entry.kind} joint on body {entry.body_name!r} is unnamed"
                    )
                joint = native_joints.get(entry.name)
                if joint is None:
                    raise RuntimeError(f"genesis is missing MJCF joint {entry.name!r}")
                native_pos = [int(index) for index in joint.qs_idx_local]
                native_vel = [int(index) for index in joint.dofs_idx_local]
            if len(native_pos) != entry.num_dof_pos or len(native_vel) != entry.num_dof_vel:
                raise RuntimeError(
                    f"genesis joint {entry.name or entry.body_name!r} generalized-state "
                    "widths differ from the MJCF source"
                )
            for offset, native in enumerate(native_pos):
                native_qpos_by_public[entry.qpos_address + offset] = native
            for offset, native in enumerate(native_vel):
                native_qvel_by_public[entry.qvel_address + offset] = native

        num_dof_pos = int(entity.n_qs)
        num_dof_vel = int(entity.n_dofs)
        if len(native_qpos_by_public) != num_dof_pos or len(native_qvel_by_public) != num_dof_vel:
            raise RuntimeError(
                f"genesis scene generalized-state dimension ({num_dof_pos}, {num_dof_vel}) "
                f"differs from the MJCF joint inventory "
                f"({len(native_qpos_by_public)}, {len(native_qvel_by_public)})"
            )
        public_qpos = np.arange(num_dof_pos, dtype=np.intp)
        public_qvel = np.arange(num_dof_vel, dtype=np.intp)
        native_qpos = np.asarray(
            [native_qpos_by_public[int(index)] for index in public_qpos], dtype=np.intp
        )
        native_qvel = np.asarray(
            [native_qvel_by_public[int(index)] for index in public_qvel], dtype=np.intp
        )
        if not np.array_equal(native_qpos, public_qpos) or not np.array_equal(
            native_qvel, public_qvel
        ):
            raise RuntimeError(
                "genesis native generalized-state order differs from the MJCF joint order"
            )

    def _bind_portable_sensor_link_frames(self) -> None:
        """Bind site and body sensors to Genesis user link frames."""

        bindings: list[_GenesisSensorLinkBinding] = []
        for plan in self._sensor_plans:
            entity_name = plan.body_name.partition("/")[0]
            runtime = self._entity_runtimes[entity_name]
            public_body_id = self._body_ids[plan.body_name]
            local_matches = np.flatnonzero(runtime.body_ids == public_body_id)
            if local_matches.size != 1:
                raise RuntimeError(
                    f"genesis site/body sensor {plan.name!r} does not bind to exactly one "
                    f"native body in entity {entity_name!r}"
                )
            native_body = runtime.native_body_indices[int(local_matches[0])]
            body_ipos: np.ndarray | None = None
            body_iquat: np.ndarray | None = None
            if plan.object_kind == "body":
                _, _, local_body_name = plan.body_name.partition("/")
                source_body_indices = [
                    metadata.body_names.index(local_body_name)
                    for metadata in runtime.source_metadata
                ]
                body_ipos = np.asarray(
                    [
                        metadata.body_ipos[source_body_index]
                        for metadata, source_body_index in zip(
                            runtime.source_metadata, source_body_indices, strict=True
                        )
                    ],
                    dtype=np.float64,
                )
                body_iquat = np.asarray(
                    [
                        metadata.body_iquat[source_body_index]
                        for metadata, source_body_index in zip(
                            runtime.source_metadata, source_body_indices, strict=True
                        )
                    ],
                    dtype=np.float64,
                )
                if body_ipos.shape != (len(runtime.source_metadata), 3) or (
                    body_iquat.shape != (len(runtime.source_metadata), 4)
                ):
                    raise RuntimeError(
                        f"genesis portable body sensor {plan.name!r} has malformed "
                        "variant inertial identity"
                    )
            bindings.append(
                _GenesisSensorLinkBinding(
                    runtime=runtime,
                    native_body=int(native_body),
                    body_ipos=body_ipos,
                    body_iquat=body_iquat,
                )
            )
        self._sensor_link_bindings = tuple(bindings)

    def _bind_portable_contact_sensors(self) -> None:
        """Bind exact cross-entity contact fragments to native collision IDs."""

        assert self._entity_layout is not None
        assert self._variant_assignment is not None
        public_geoms = {
            f"{entity.name}/{geom.name}": (entity.name, index)
            for entity in self._entity_layout.entities
            for index, geom in enumerate(entity.geoms)
        }
        bindings: dict[str, _GenesisContactSensorBinding] = {}
        for plan in self._sensor_plans:
            if plan.kind != "contact":
                continue
            assert plan.contact_geom1_name is not None
            assert plan.contact_geom2_name is not None
            geom1 = public_geoms.get(plan.contact_geom1_name)
            geom2 = public_geoms.get(plan.contact_geom2_name)
            if geom1 is None or geom2 is None or geom1[0] == geom2[0]:
                raise RuntimeError(
                    f"genesis contact sensor {plan.name!r} does not resolve to two "
                    "distinct public entities"
                )
            runtime1 = self._entity_runtimes[geom1[0]]
            runtime2 = self._entity_runtimes[geom2[0]]
            geom1_ids = np.empty((self._num_envs,), dtype=np.int64)
            geom2_ids = np.empty((self._num_envs,), dtype=np.int64)
            for row, variant in enumerate(self._variant_assignment):
                variant1 = variant if len(runtime1.source_metadata) > 1 else 0
                variant2 = variant if len(runtime2.source_metadata) > 1 else 0
                geom1_id = int(runtime1.collision_geom_indices[variant1, geom1[1]])
                geom2_id = int(runtime2.collision_geom_indices[variant2, geom2[1]])
                if geom1_id < 0 or geom2_id < 0 or geom1_id == geom2_id:
                    raise RuntimeError(
                        f"genesis contact sensor {plan.name!r} has absent or ambiguous "
                        "native collision geom identity"
                    )
                geom1_ids[row] = geom1_id
                geom2_ids[row] = geom2_id
            bindings[plan.name] = _GenesisContactSensorBinding(
                name=plan.name,
                entity1=runtime1.entity,
                entity2=runtime2.entity,
                geom1_ids=geom1_ids,
                geom2_ids=geom2_ids,
                netforce=plan.contact_netforce,
            )
        self._sensor_contact_bindings = bindings

    def _bind_portable_metadata(self) -> None:
        """Audit each native entity and bind it to the frozen public layout."""

        assert self._entity_layout is not None
        assert self._portable_sources is not None
        assert self._variant_assignment is not None
        sources = {item.name: item for item in self._portable_sources.entities}
        runtimes: dict[str, _GenesisEntityRuntime] = {}
        for owner in self._entity_layout.entities:
            source = sources[owner.name]
            candidates = [
                native_entity
                for native_entity in self._scene.entities
                if str(native_entity.name) == owner.name
            ]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"genesis entity name binding found {len(candidates)} native entities "
                    f"named {owner.name!r}"
                )
            native_entity = candidates[0]
            is_visual_mirror = owner.root_mode == "kinematic"
            metadata = source.metadata[0]
            source_dof_ids = dict(zip(metadata.joint_names, metadata.joint_dof_adrs, strict=True))
            source_qpos_ids = dict(zip(metadata.joint_names, metadata.joint_qpos_adrs, strict=True))
            expected_qpos = len(owner.qpos_indices)
            expected_qvel = len(owner.qvel_indices)
            if int(native_entity.n_qs) != expected_qpos or int(native_entity.n_dofs) != (
                expected_qvel
            ):
                raise RuntimeError(
                    f"genesis entity {owner.name!r} native state dimensions "
                    f"{native_entity.n_qs}/{native_entity.n_dofs} differ from public "
                    f"{expected_qpos}/{expected_qvel}"
                )

            native_links = {str(link.name): link for link in native_entity.links}
            if len(native_links) != int(native_entity.n_links):
                raise RuntimeError(f"genesis entity {owner.name!r} has duplicate native links")
            missing = [name for name in owner.body_names if name not in native_links]
            if missing:
                raise RuntimeError(
                    f"genesis entity {owner.name!r} is missing native links {missing}"
                )
            native_bodies: list[int] = []
            for body_name in owner.body_names:
                native_bodies.append(int(native_links[body_name].idx_local))

            if not is_visual_mirror:
                for body_name in owner.body_names:
                    source_body = metadata.body_names.index(body_name)
                    source_rotation = np_math.np_matrix_from_quat(
                        metadata.body_iquat[source_body]
                    )
                    expected_inertia = (
                        source_rotation
                        @ np.diag(metadata.body_inertia[source_body].astype(np.float64))
                        @ source_rotation.T
                    )
                    native_inertia = np.asarray(
                        native_links[body_name].inertial_i, dtype=np.float64
                    )
                    if native_inertia.shape != (3, 3) or not np.allclose(
                        native_inertia, expected_inertia, rtol=2e-6, atol=2e-7
                    ):
                        raise RuntimeError(
                            f"genesis entity {owner.name!r} body {body_name!r} native inertia "
                            "differs from its normalized source"
                        )

            expected_geom_names = tuple(geom.name for geom in owner.geoms)
            expected_geom_bodies = tuple(geom.body_name for geom in owner.geoms)
            if metadata.geom_names != expected_geom_names or (
                metadata.geom_body_names != expected_geom_bodies
            ):
                raise RuntimeError(
                    f"genesis entity {owner.name!r} source geom names/ownership differ "
                    "from the frozen public layout"
                )
            native_vgeoms = list(native_entity.vgeoms)
            if len(native_vgeoms) != len(owner.geoms) * len(source.metadata):
                raise RuntimeError(
                    f"genesis entity {owner.name!r} native visual geometry count "
                    f"{len(native_vgeoms)} differs from its source variants"
                )
            matched_native_vgeoms: set[int] = set()
            native_geom_sizes = np.empty(
                (len(source.metadata), len(owner.geoms), 3), dtype=np.float64
            )
            for variant, variant_metadata in enumerate(source.metadata):
                expected_rows = (
                    np.arange(self._num_envs, dtype=np.intp)
                    if len(source.metadata) == 1
                    else np.flatnonzero(self._variant_assignment == variant)
                )
                geom_records = zip(
                    variant_metadata.geom_names,
                    variant_metadata.geom_body_names,
                    variant_metadata.geom_types,
                    variant_metadata.geom_sizes,
                    strict=True,
                )
                for geom_index, (geom_name, geom_body, geom_type, geom_size) in enumerate(
                    geom_records
                ):
                    expected_lower, expected_upper = self._expected_geometry_bounds(
                        geom_type, geom_size
                    )
                    matches: list[int] = []
                    native_bounds: tuple[np.ndarray, np.ndarray] | None = None
                    for native_index, vgeom in enumerate(native_vgeoms):
                        if native_index in matched_native_vgeoms:
                            continue
                        native_metadata = vgeom.metadata
                        if str(native_metadata.get("name", "")) != geom_name or (
                            str(vgeom.link.name) != geom_body
                        ):
                            continue
                        if not np.array_equal(
                            self._native_vgeom_env_ids(vgeom, self._num_envs), expected_rows
                        ):
                            continue
                        vertices = np.asarray(vgeom.init_vverts, dtype=np.float64)
                        if vertices.ndim != 2 or vertices.shape[1] != 3:
                            continue
                        native_lower = np.min(vertices, axis=0)
                        native_upper = np.max(vertices, axis=0)
                        if np.allclose(
                            native_lower, expected_lower, rtol=2e-5, atol=2e-6
                        ) and np.allclose(native_upper, expected_upper, rtol=2e-5, atol=2e-6):
                            matches.append(native_index)
                            native_bounds = (native_lower, native_upper)
                    if len(matches) != 1:
                        raise RuntimeError(
                            f"genesis entity {owner.name!r} geom {geom_name!r} variant "
                            f"{variant} native identity/active-environment binding is "
                            f"ambiguous or mismatched ({len(matches)} matches)"
                        )
                    assert native_bounds is not None
                    native_lower, native_upper = native_bounds
                    matched_native_vgeoms.add(matches[0])
                    native_geom_sizes[variant, geom_index] = self._geometry_size_from_native_bounds(
                        geom_type, native_lower, native_upper
                    )
            geom_sizes_nonuniform = len(source.metadata) > 1 and not np.array_equal(
                native_geom_sizes, native_geom_sizes[0]
            )

            (
                contact_masks,
                geom_frictions,
                geom_solver_params,
                contact_masks_nonuniform,
                geom_frictions_nonuniform,
                geom_solver_params_nonuniform,
            ) = self._bind_portable_collision_properties(
                native_entity,
                owner,
                is_visual_mirror,
                source.metadata,
                self._num_envs,
                self._variant_assignment,
            )
            collision_geom_indices = self._bind_portable_collision_geom_indices(
                native_entity,
                owner,
                is_visual_mirror,
                source.metadata,
                self._num_envs,
                self._variant_assignment,
            )

            one_dof_joints = [joint for joint in native_entity.joints if int(joint.n_dofs) == 1]
            joint_names = tuple(str(joint.name) for joint in one_dof_joints)
            if joint_names != metadata.joint_names:
                raise RuntimeError(
                    f"genesis entity {owner.name!r} native joint order {joint_names} "
                    f"differs from normalized source {metadata.joint_names}"
                )
            native_joint_dofs = {
                name: int(joint.dofs_idx_local[0])
                for name, joint in zip(joint_names, one_dof_joints, strict=True)
            }
            native_joint_qpos = {
                name: int(joint.qs_idx_local[0])
                for name, joint in zip(joint_names, one_dof_joints, strict=True)
            }
            if native_joint_dofs != source_dof_ids or (native_joint_qpos != source_qpos_ids):
                raise RuntimeError(
                    f"genesis entity {owner.name!r} native joint addresses differ from source"
                )

            native_qpos: list[int] = []
            native_qvel: list[int] = []
            if owner.root_mode == "floating":
                free_joints = [
                    joint
                    for joint in native_entity.joints
                    if int(joint.n_dofs) == 6 and int(joint.n_qs) == 7
                ]
                if len(free_joints) != 1:
                    raise RuntimeError(
                        f"genesis floating entity {owner.name!r} must have one native free root"
                    )
                native_qpos.extend(int(value) for value in free_joints[0].qs_idx_local)
                native_qvel.extend(int(value) for value in free_joints[0].dofs_idx_local)
            for joint in owner.joints:
                if joint.kind not in ("hinge", "slide"):
                    raise NotImplementedError(
                        f"genesis portable entity {owner.name!r} supports only hinge/slide joints"
                    )
                native_qpos.append(source_qpos_ids[joint.name])
                native_qvel.append(source_dof_ids[joint.name])

            public_qpos = np.asarray(owner.qpos_indices, dtype=np.intp)
            public_qvel = np.asarray(owner.qvel_indices, dtype=np.intp)
            if public_qpos.size != expected_qpos or public_qvel.size != expected_qvel:
                raise RuntimeError(f"genesis entity {owner.name!r} public state binding is partial")
            native_qvel_indices = np.asarray(native_qvel, dtype=np.intp)
            (
                dof_damping,
                dof_frictionloss,
                dof_armature,
                dof_damping_nonuniform,
                dof_frictionloss_nonuniform,
                dof_armature_nonuniform,
            ) = self._bind_portable_dof_properties(
                native_entity,
                owner,
                is_visual_mirror,
                source.metadata,
                self._num_envs,
                self._variant_assignment,
                native_qvel_indices,
            )
            native_actuated = np.asarray(
                [source_dof_ids[name] for name in owner.actuator_joint_names],
                dtype=np.intp,
            )
            if native_actuated.size:
                imported_kp = native_entity.get_dofs_kp().cpu().numpy()[0, native_actuated]
                imported_kv = native_entity.get_dofs_kv().cpu().numpy()[0, native_actuated]
                if not np.allclose(imported_kp, metadata.actuator_kp, atol=1e-4) or (
                    not np.allclose(imported_kv, metadata.actuator_kv, atol=1e-4)
                ):
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} native PD gains differ from source"
                    )

            if len(source.metadata) > 1 and not is_visual_mirror:
                native_mass = np.asarray(
                    native_entity.get_links_inertial_mass(native_bodies).cpu().numpy()
                )
                native_mass = native_mass.reshape(self._num_envs, len(native_bodies))
                expected_mass = np.empty_like(native_mass)
                for row, variant in enumerate(self._variant_assignment):
                    variant_metadata = source.metadata[int(variant)]
                    for column, body_name in enumerate(owner.body_names):
                        expected_mass[row, column] = variant_metadata.body_mass[
                            variant_metadata.body_names.index(body_name)
                        ]
                if not np.allclose(native_mass, expected_mass, rtol=2e-6, atol=1e-7):
                    raise RuntimeError(
                        f"genesis entity {owner.name!r} native variant masses differ from "
                        "their normalized sources"
                    )

            runtimes[owner.name] = _GenesisEntityRuntime(
                entity=native_entity,
                is_visual_mirror=is_visual_mirror,
                qpos_indices=public_qpos,
                qvel_indices=public_qvel,
                native_qpos_indices=np.asarray(native_qpos, dtype=np.intp),
                native_qvel_indices=native_qvel_indices,
                actuator_indices=np.asarray(owner.actuator_indices, dtype=np.intp),
                native_actuated_dofs=native_actuated,
                body_ids=np.asarray(owner.body_ids, dtype=np.intp),
                native_body_indices=np.asarray(native_bodies, dtype=np.intp),
                source_metadata=source.metadata,
                collision_geom_indices=collision_geom_indices,
                geom_sizes=native_geom_sizes,
                geom_sizes_nonuniform=geom_sizes_nonuniform,
                contact_masks=contact_masks,
                contact_masks_nonuniform=contact_masks_nonuniform,
                geom_frictions=geom_frictions,
                geom_frictions_nonuniform=geom_frictions_nonuniform,
                geom_solver_params=geom_solver_params,
                geom_solver_params_nonuniform=geom_solver_params_nonuniform,
                dof_damping=dof_damping,
                dof_damping_nonuniform=dof_damping_nonuniform,
                dof_frictionloss=dof_frictionloss,
                dof_frictionloss_nonuniform=dof_frictionloss_nonuniform,
                dof_armature=dof_armature,
                dof_armature_nonuniform=dof_armature_nonuniform,
                tensor_body_ids=self._torch.as_tensor(
                    owner.body_ids,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
                tensor_native_body_ids=self._torch.as_tensor(
                    native_bodies,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
                tensor_actuator_indices=(
                    self._torch.as_tensor(
                        owner.actuator_indices,
                        dtype=self._torch.int64,
                        device=self._device,
                    )
                    if owner.actuator_indices
                    else None
                ),
                tensor_actuated_dofs=(
                    self._torch.as_tensor(
                        native_actuated,
                        dtype=self._torch.int64,
                        device=self._device,
                    )
                    if native_actuated.size
                    else None
                ),
                tensor_qpos_indices=self._torch.as_tensor(
                    public_qpos,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
                tensor_qvel_indices=self._torch.as_tensor(
                    public_qvel,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
                tensor_native_qpos_indices=self._torch.as_tensor(
                    native_qpos,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
                tensor_native_qvel_indices=self._torch.as_tensor(
                    native_qvel_indices,
                    dtype=self._torch.int64,
                    device=self._device,
                ),
            )
        self._entity_runtimes = runtimes
        body_link_ids = np.full((self._metadata.nbody,), -1, dtype=np.intp)
        force_body_ids = np.zeros((self._metadata.nbody,), dtype=np.bool_)
        public_bodies = np.concatenate([runtime.body_ids for runtime in runtimes.values()])
        if np.unique(public_bodies).size != public_bodies.size or not np.array_equal(
            np.sort(public_bodies), np.arange(1, self._metadata.nbody, dtype=np.intp)
        ):
            raise RuntimeError("genesis portable public-to-native body mapping is incomplete")
        for runtime in runtimes.values():
            if not runtime.is_visual_mirror:
                global_links = int(runtime.entity.link_start) + runtime.native_body_indices
                occupied = body_link_ids[runtime.body_ids]
                if np.any(occupied >= 0) or np.unique(global_links).size != global_links.size:
                    raise RuntimeError(
                        "genesis portable public-to-native physical body mapping is ambiguous"
                    )
                body_link_ids[runtime.body_ids] = global_links
                force_body_ids[runtime.body_ids] = True
        body_link_ids[0] = 0
        self._portable_body_link_ids = body_link_ids
        self._portable_force_body_ids = force_body_ids
        self._portable_tensor_body_link_ids = self._torch.as_tensor(
            body_link_ids,
            dtype=self._torch.int64,
            device=self._device,
        )
        self._portable_tensor_force_body_ids = self._torch.as_tensor(
            force_body_ids,
            dtype=self._torch.bool,
            device=self._device,
        )
        self._portable_pending_body_forces = self._torch.zeros(
            (self._num_envs, self._metadata.nbody, 3),
            dtype=self._torch.float32,
            device=self._device,
        )
        self._portable_pending_body_torques = self._torch.zeros(
            (self._num_envs, self._metadata.nbody, 3),
            dtype=self._torch.float32,
            device=self._device,
        )
        self._entity = next(
            runtime.entity for runtime in runtimes.values() if not runtime.is_visual_mirror
        )
        self._actuated_dofs = []
        self._tensor_actuated_dofs = None
        self._tensor_all_rows = self._torch.arange(
            self._num_envs,
            dtype=self._torch.int64,
            device=self._device,
        )
        self._capture_portable_default_roots()
        self._apply_portable_default_state()
        body_mass = np.broadcast_to(
            self._metadata.body_mass, (self._num_envs, self._metadata.nbody)
        ).copy()
        body_ipos = np.broadcast_to(
            self._metadata.body_ipos[None],
            (self._num_envs, self._metadata.nbody, 3),
        ).copy()
        for owner, runtime in zip(self._entity_layout.entities, runtimes.values(), strict=True):
            if runtime.is_visual_mirror or len(runtime.source_metadata) == 1:
                continue
            for row, variant in enumerate(self._variant_assignment):
                metadata = runtime.source_metadata[int(variant)]
                for body_name, public_body_id in zip(owner.body_names, owner.body_ids, strict=True):
                    source_id = metadata.body_names.index(body_name)
                    body_mass[row, public_body_id] = metadata.body_mass[source_id]
                    body_ipos[row, public_body_id] = metadata.body_ipos[source_id]
        self._body_mass_cache = body_mass
        self._portable_default_body_ipos = body_ipos.copy()
        self._body_ipos_cache = body_ipos

        self._base_link_idx = None
        if self._base_name is not None:
            try:
                self._base_link_idx = self._body_ids[self._base_name]
            except KeyError as exc:
                raise ValueError(
                    f"Base body {self._base_name!r} not found in genesis portable model"
                ) from exc
            self.get_root_state_layout(self._base_name)

    def _apply_portable_default_state(self) -> None:
        """Apply cold source defaults through public per-entity Genesis APIs."""

        assert self._variant_assignment is not None
        for runtime in self._entity_runtimes.values():
            metadata = runtime.source_metadata
            root_qpos_dim = metadata[0].root_qpos_dim
            root_qvel_dim = metadata[0].root_qvel_dim
            variants = (
                self._variant_assignment
                if len(metadata) > 1
                else np.zeros(self._num_envs, dtype=np.int32)
            )
            scalar_dofs = runtime.native_qvel_indices[root_qvel_dim:]
            if scalar_dofs.size:
                desired_qpos = np.stack(
                    [metadata[int(variant)].default_qpos[root_qpos_dim:] for variant in variants]
                )
                current_qpos = np.asarray(runtime.entity.get_qpos().cpu().numpy())[
                    :, runtime.native_qpos_indices[root_qpos_dim:]
                ]
                qpos_deltas = desired_qpos - current_qpos
                runtime.entity.set_dofs_position(
                    self._to_device(qpos_deltas),
                    dofs_idx_local=scalar_dofs.tolist(),
                    zero_velocity=False,
                )
                qvel = np.stack(
                    [metadata[int(variant)].default_qvel[root_qvel_dim:] for variant in variants]
                )
                runtime.entity.set_dofs_velocity(
                    self._to_device(qvel),
                    dofs_idx_local=scalar_dofs.tolist(),
                )
            if runtime.native_actuated_dofs.size:
                ctrl = np.stack([metadata[int(variant)].default_ctrl for variant in variants])
                runtime.entity.control_dofs_position(
                    self._to_device(ctrl),
                    dofs_idx_local=runtime.native_actuated_dofs.tolist(),
                )

    def _capture_portable_default_roots(self) -> None:
        """Freeze native construction root poses before any runtime mutation."""

        assert self._entity_layout is not None
        roots = np.zeros((self._num_envs, len(self._entity_layout.entities), 13), dtype=np.float32)
        for entity_index, runtime in enumerate(self._entity_runtimes.values()):
            roots[:, entity_index, :3] = np.asarray(
                runtime.entity.get_links_pos(relative=False).cpu().numpy()
            )[:, int(runtime.native_body_indices[0])]
            roots[:, entity_index, 3:7] = np.asarray(
                runtime.entity.get_links_quat(relative=False).cpu().numpy()
            )[:, int(runtime.native_body_indices[0])]
        self._portable_default_roots = roots

    def _bind_sensor_slots(self) -> tuple[dict[str, tuple[int, int]], dict[str, tuple], int]:
        slots: dict[str, tuple[int, int]] = {}
        constants: dict[str, tuple] = {}
        address = 0
        for plan in self._sensor_plans:
            if plan.body_name not in self._body_ids:
                raise RuntimeError(
                    f"genesis sensor {plan.name!r} references missing body {plan.body_name!r}"
                )
            link_idx = self._body_ids[plan.body_name]
            slots[plan.name] = (address, plan.dim)
            if plan.kind == "contact":
                constants[plan.name] = (link_idx,)
            elif plan.object_kind == "body":
                constants[plan.name] = (link_idx,)
            else:
                assert plan.site_pos is not None and plan.site_quat is not None
                constants[plan.name] = (
                    link_idx,
                    np.asarray(plan.site_pos, dtype=np.float64),
                    np.asarray(plan.site_quat, dtype=np.float64),
                )
            address += plan.dim
        return slots, constants, address

    def _bind_tensor_sensor_constants(self) -> None:
        """Pre-upload the audited G1 sensor frames during cold materialization."""

        expected = {
            "pelvis_local_linvel": "velocimeter",
            "torso_gyro": "gyro",
            "torso_upvector": "framezaxis",
        }
        plans = {plan.name: plan for plan in self._sensor_plans if plan.name in expected}
        for name, kind in expected.items():
            plan = plans.get(name)
            if plan is None or plan.kind != kind or plan.dim != 3:
                continue
            if plan.site_pos is None or plan.site_quat is None:
                continue
            self._tensor_sensor_constants[name] = (
                self._torch.from_numpy(np.ascontiguousarray(plan.site_pos, dtype=np.float32)).to(
                    self._device
                ),
                self._torch.from_numpy(np.ascontiguousarray(plan.site_quat, dtype=np.float32)).to(
                    self._device
                ),
            )

    # ------------------------------------------------------------------ #
    # Host-cache barriers                                                 #
    # ------------------------------------------------------------------ #

    def _require_state(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"genesis backend is closed; cannot run {operation}")
        if self._entity_faulted:
            raise RuntimeError(
                f"genesis backend state is faulted; cannot run {operation} after a partial "
                "native submission"
            )
        # Lazy, idempotent materialize: the first state read builds the scene.
        self.materialize()
        if self._host_cache_stale and not operation.startswith("tensor "):
            self._sync_host_cache_from_tensor()

    def _sync_host_cache_from_tensor(self) -> None:
        """Refresh host views only at an explicit mixed-lifecycle boundary."""

        tensor_time = self._tensor_time
        self._refresh_host_cache()
        if tensor_time is not None:
            # This is the sole D2H path used when a caller mixes the partial
            # device lifecycle with host NumPy getters. It is never executed
            # by step_tensor/get_state_views themselves.
            self._time_cache[...] = tensor_time.detach().cpu().numpy()
            self._tensor_time = tensor_time
        self._host_cache_stale = False

    def _refresh_host_cache(self) -> None:
        """Refresh every host-visible cache at one explicit lifecycle barrier."""
        if self._portable_mode:
            self._qpos_cache[1].fill(0.0)
            self._qvel_cache[1].fill(0.0)
            self._links_pos_cache[1].fill(0.0)
            self._links_quat_cache[1].fill(0.0)
            self._links_vel_cache[1].fill(0.0)
            self._links_ang_cache[1].fill(0.0)
            self._contact_force_cache[1].fill(0.0)
            for runtime in self._entity_runtimes.values():
                native = runtime.entity
                if runtime.qpos_indices.size:
                    self._qpos_cache[1][:, runtime.qpos_indices] = (
                        native.get_qpos().cpu().numpy()[:, runtime.native_qpos_indices]
                    )
                if runtime.qvel_indices.size:
                    self._qvel_cache[1][:, runtime.qvel_indices] = (
                        native.get_dofs_velocity().cpu().numpy()[:, runtime.native_qvel_indices]
                    )
                links_pos = (
                    native.get_links_pos(relative=False)
                    .cpu()
                    .numpy()[:, runtime.native_body_indices]
                )
                links_quat = (
                    native.get_links_quat(relative=False)
                    .cpu()
                    .numpy()[:, runtime.native_body_indices]
                )
                links_vel = native.get_links_vel().cpu().numpy()[:, runtime.native_body_indices]
                links_ang = native.get_links_ang().cpu().numpy()[:, runtime.native_body_indices]
                contact = (
                    np.zeros((self._num_envs, runtime.native_body_indices.size, 3), np.float32)
                    if runtime.is_visual_mirror
                    else native.get_links_net_contact_force()
                    .cpu()
                    .numpy()[:, runtime.native_body_indices]
                )
                self._links_pos_cache[1][:, runtime.body_ids] = links_pos
                self._links_quat_cache[1][:, runtime.body_ids] = links_quat
                self._links_vel_cache[1][:, runtime.body_ids] = links_vel
                self._links_ang_cache[1][:, runtime.body_ids] = links_ang
                self._contact_force_cache[1][:, runtime.body_ids] = contact
            if self._sensor_link_pos_cache is None or self._sensor_link_quat_cache is None:
                raise RuntimeError("genesis portable site sensor frame caches are unbound")
            for sensor_index, binding in enumerate(self._sensor_link_bindings):
                native = binding.runtime.entity
                self._sensor_link_pos_cache[:, sensor_index] = (
                    native.get_links_pos(binding.native_body, relative=True)
                    .cpu()
                    .numpy()
                    .reshape(self._num_envs, -1, 3)[:, 0]
                )
                self._sensor_link_quat_cache[:, sensor_index] = (
                    native.get_links_quat(binding.native_body, relative=True)
                    .cpu()
                    .numpy()
                    .reshape(self._num_envs, -1, 4)[:, 0]
                )
            for name, sensor in self._imu_sensors.items():
                self._imu_caches[name][0].copy_(sensor.read().lin_acc)
            self._refresh_sensor_cache()
            return
        entity = self._entity
        self._qpos_cache[0].copy_(entity.get_qpos())
        self._qvel_cache[0].copy_(entity.get_dofs_velocity())
        self._links_pos_cache[0].copy_(entity.get_links_pos())
        self._links_quat_cache[0].copy_(entity.get_links_quat())
        self._links_vel_cache[0].copy_(entity.get_links_vel())
        self._links_ang_cache[0].copy_(entity.get_links_ang())
        self._contact_force_cache[0].copy_(entity.get_links_net_contact_force())
        for name, sensor in self._imu_sensors.items():
            self._imu_caches[name][0].copy_(sensor.read().lin_acc)
        self._refresh_sensor_cache()
        if self._deformable_meshes:
            self._publish_deformables()
        self._tensor_time = None
        self._tensor_state_stale = True
        self._tensor_generalized_state_stale = True
        self._tensor_body_state_stale = True

    def _refresh_sensor_cache(self) -> None:
        """Compute MJCF-named sensors from link caches (REPORT §3.4 mappings)."""
        for sensor_index, plan in enumerate(self._sensor_plans):
            address, dim = self._sensor_slots[plan.name]
            out = self._sensor_cache[:, address : address + dim]
            if plan.kind == "contact":
                if not self._portable_mode:
                    (link_idx,) = self._sensor_constants[plan.name]
                    force = self._contact_force_cache[1][:, link_idx, :]
                    magnitude = np.linalg.norm(force, axis=-1, keepdims=True)
                    threshold = materialization.CONTACT_FOUND_FORCE_THRESHOLD_N
                    out[...] = (magnitude > threshold).astype(np.float32)
                else:
                    if plan.contact_netforce:
                        out[...] = self._read_portable_contact(plan.name, netforce=True)
                    else:
                        out[:, 0] = self._read_portable_contact(plan.name, netforce=False)
                continue
            if plan.kind == "accelerometer":
                out[...] = self._imu_caches[plan.name][1]
                continue
            if self._portable_mode and plan.object_kind == "body":
                assert plan.kind in (
                    "framepos",
                    "framequat",
                    "framelinvel",
                    "frameangvel",
                )
                if self._sensor_link_pos_cache is None or self._sensor_link_quat_cache is None:
                    raise RuntimeError("genesis portable body sensor frames are unbound")
                binding = self._sensor_link_bindings[sensor_index]
                assert self._variant_assignment is not None
                if binding.body_ipos is None or binding.body_iquat is None:
                    raise RuntimeError(
                        f"genesis portable body sensor {plan.name!r} lacks inertial identity"
                    )
                (link_idx,) = self._sensor_constants[plan.name]
                variants = self._variant_assignment
                inertial_pos = binding.body_ipos[variants]
                inertial_quat = binding.body_iquat[variants]
                if plan.kind == "framepos":
                    link_pos = self._sensor_link_pos_cache[:, sensor_index]
                    link_quat = self._sensor_link_quat_cache[:, sensor_index]
                    offset_w = np_math.np_quat_apply(link_quat, inertial_pos)
                    out[...] = link_pos + offset_w
                elif plan.kind == "framequat":
                    link_quat = self._sensor_link_quat_cache[:, sensor_index]
                    out[...] = np_math.np_quat_mul(link_quat, inertial_quat)
                elif plan.kind == "frameangvel":
                    out[...] = self._links_ang_cache[1][:, link_idx, :]
                else:
                    link_quat = self._sensor_link_quat_cache[:, sensor_index]
                    offset_w = np_math.np_quat_apply(link_quat, inertial_pos)
                    out[...] = self._links_vel_cache[1][:, link_idx, :] + np.cross(
                        self._links_ang_cache[1][:, link_idx, :], offset_w
                    )
                continue
            link_idx, site_pos, site_quat = self._sensor_constants[plan.name]
            if self._portable_mode and plan.kind in (
                "framepos",
                "framequat",
                "framelinvel",
                "frameangvel",
                "gyro",
                "velocimeter",
            ):
                if self._sensor_link_pos_cache is None or self._sensor_link_quat_cache is None:
                    raise RuntimeError("genesis portable site sensor frame caches are unbound")
                link_pos = self._sensor_link_pos_cache[:, sensor_index]
                link_quat = self._sensor_link_quat_cache[:, sensor_index]
            else:
                link_pos = self._links_pos_cache[1][:, link_idx, :]
                link_quat = self._links_quat_cache[1][:, link_idx, :]
            batch3 = link_quat.shape[:-1] + (3,)
            site_quat_w = np_math.np_quat_mul(
                link_quat, np.broadcast_to(site_quat, link_quat.shape)
            )
            if plan.kind == "gyro":
                out[...] = np_math.np_quat_apply_inverse(
                    site_quat_w, self._links_ang_cache[1][:, link_idx, :]
                )
            elif plan.kind == "framequat":
                out[...] = site_quat_w
            elif plan.kind == "framezaxis":
                out[...] = np_math.np_quat_apply(
                    site_quat_w, np.broadcast_to(_WORLD_Z_AXIS, batch3)
                )
            else:
                offset_w = np_math.np_quat_apply(link_quat, np.broadcast_to(site_pos, batch3))
                if plan.kind == "velocimeter":
                    lin_vel_w = self._links_vel_cache[1][:, link_idx, :] + np.cross(
                        self._links_ang_cache[1][:, link_idx, :], offset_w
                    )
                    out[...] = np_math.np_quat_apply_inverse(site_quat_w, lin_vel_w)
                elif plan.kind == "framepos":
                    out[...] = link_pos + offset_w
                elif plan.kind == "framelinvel":
                    out[...] = self._links_vel_cache[1][:, link_idx, :] + np.cross(
                        self._links_ang_cache[1][:, link_idx, :], offset_w
                    )
                elif plan.kind == "frameangvel":
                    out[...] = self._links_ang_cache[1][:, link_idx, :]

    @staticmethod
    def _public_contact_array(value: Any, field: str, sensor_name: str, *, ndim: int) -> np.ndarray:
        """Convert one public Genesis contact tensor without device-side mutation."""

        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        array = np.asarray(value)
        if array.ndim != ndim:
            raise RuntimeError(
                f"genesis contact sensor {sensor_name!r} native {field} is not batched"
            )
        return array

    def _read_portable_contact(self, name: str, *, netforce: bool) -> np.ndarray:
        """Read one exact geom-pair contact value from Genesis' public contacts.

        ``netforce=False`` returns a ``(num_envs,)`` found flag.  ``netforce=True``
        returns the ``(num_envs, 3)`` force applied to authored geom1 by geom2,
        summed over all exact valid native contact slots.
        """

        if name not in self._sensor_contact_bindings:
            return np.zeros(
                (self._num_envs, 3) if netforce else (self._num_envs,), dtype=np.float32
            )
        binding = self._sensor_contact_bindings[name]
        if binding.netforce != netforce:
            raise RuntimeError(
                f"genesis contact sensor {name!r} reader disagrees with its bound contact form"
            )
        force_a: np.ndarray = np.empty((0, 0, 3), dtype=np.float32)
        force_b: np.ndarray = np.empty((0, 0, 3), dtype=np.float32)
        try:
            contacts = binding.entity1.get_contacts(binding.entity2)
            geom_a = self._public_contact_array(contacts["geom_a"], "geom_a", name, ndim=2)
            geom_b = self._public_contact_array(contacts["geom_b"], "geom_b", name, ndim=2)
            valid_mask = self._public_contact_array(
                contacts["valid_mask"], "valid_mask", name, ndim=2
            )
            if netforce:
                force_a = self._public_contact_array(contacts["force_a"], "force_a", name, ndim=3)
                force_b = self._public_contact_array(contacts["force_b"], "force_b", name, ndim=3)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"genesis contact sensor {name!r} native public contact read failed"
            ) from exc
        expected = (self._num_envs, None)
        if (
            geom_a.shape[0] != expected[0]
            or geom_b.shape != geom_a.shape
            or valid_mask.shape != geom_a.shape
        ):
            raise RuntimeError(
                f"genesis contact sensor {name!r} native contact shapes are malformed"
            )
        if netforce and (force_a.shape != geom_a.shape + (3,) or force_b.shape != force_a.shape):
            raise RuntimeError(
                f"genesis contact sensor {name!r} native contact force shapes are malformed"
            )
        geom_a = np.asarray(geom_a, dtype=np.int64)
        geom_b = np.asarray(geom_b, dtype=np.int64)
        valid = np.asarray(valid_mask, dtype=bool)
        if np.any(valid & ((geom_a < 0) | (geom_b < 0))):
            raise RuntimeError(
                f"genesis contact sensor {name!r} native contact identity is malformed"
            )
        matched = (
            (geom_a == binding.geom1_ids[:, None]) & (geom_b == binding.geom2_ids[:, None])
        ) | ((geom_a == binding.geom2_ids[:, None]) & (geom_b == binding.geom1_ids[:, None]))
        selected = matched & valid
        if netforce:
            force_a_values = np.asarray(force_a, dtype=np.float64)
            force_b_values = np.asarray(force_b, dtype=np.float64)
            if not (np.all(np.isfinite(force_a_values)) and np.all(np.isfinite(force_b_values))):
                raise RuntimeError(
                    f"genesis contact sensor {name!r} native contact forces are nonfinite"
                )
            force_on_geom1 = np.where(
                (
                    (geom_a == binding.geom1_ids[:, None])
                    & (geom_b == binding.geom2_ids[:, None])
                    & selected
                )[:, :, None],
                force_a_values,
                0.0,
            ) + np.where(
                (
                    (geom_a == binding.geom2_ids[:, None])
                    & (geom_b == binding.geom1_ids[:, None])
                    & selected
                )[:, :, None],
                force_b_values,
                0.0,
            )
            force = force_on_geom1.sum(axis=1)
            force[~self._contact_sensor_rows_valid] = 0.0
            return force.astype(np.float32)
        found = np.any(selected, axis=1)
        found &= self._contact_sensor_rows_valid
        return found.astype(np.float32)

    def _to_device(self, array: np.ndarray) -> Any:
        host = np.ascontiguousarray(array, dtype=np.float32)
        return self._torch.from_numpy(host).to(self._device)

    def _validate_rows(self, env_indices: np.ndarray) -> np.ndarray:
        rows = np.asarray(env_indices, dtype=np.intp)
        if rows.ndim != 1:
            raise ValueError(f"env_indices must be one-dimensional, got shape {rows.shape}")
        if np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError(f"env_indices must be in [0, {self._num_envs}), got {rows}")
        if np.unique(rows).size != rows.size:
            raise ValueError("env_indices must not contain duplicate rows")
        return rows

    # ------------------------------------------------------------------ #
    # Partial device-resident tensor lifecycle                            #
    # ------------------------------------------------------------------ #

    def _tensor_lifecycle_supported(self) -> bool:
        """Whether Genesis' public Torch lane is a supported in-process GPU lane.

        The materializer may differ between whole-MJCF and portable entity
        scenes, but the runtime tensor lane is one lifecycle: CUDA/AMDGPU with
        Genesis zero-copy. CPU Genesis remains the NumPy/playback lifecycle and
        never masquerades as runtime DR.
        """

        return (
            self._device.type == "cuda"
            and (self._genesis_backend_is_exact_cuda() or self._genesis_backend_is_exact_amdgpu())
            and bool(getattr(self._gs, "use_zerocopy", False))
        )

    def _device_dr_supported(self) -> bool:
        return self._device.type == "cuda" and self._tensor_lifecycle_supported()

    def _torch_runtime_is_rocm(self) -> bool:
        version = getattr(self._torch, "version", None)
        return getattr(version, "hip", None) not in (None, "None", "")

    def _genesis_backend_is_exact_cuda(self) -> bool:
        backend = getattr(self._gs, "backend", None)
        cuda_backend = getattr(self._gs, "cuda", None)
        return (
            not self._torch_runtime_is_rocm()
            and backend is not None
            and cuda_backend is not None
            and backend == cuda_backend
        )

    def _genesis_backend_is_exact_amdgpu(self) -> bool:
        backend = getattr(self._gs, "backend", None)
        amdgpu_backend = getattr(self._gs, "amdgpu", None)
        return (
            self._torch_runtime_is_rocm()
            and backend is not None
            and amdgpu_backend is not None
            and backend == amdgpu_backend
        )

    def get_tensor_execution(self) -> TensorExecution:
        return (
            TensorExecution.DEVICE_RESIDENT
            if self._tensor_lifecycle_supported()
            else TensorExecution.UNSUPPORTED
        )

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        if not self._tensor_lifecycle_supported():
            return TensorLifecycleCapabilities(execution=TensorExecution.UNSUPPORTED)
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=frozenset({"qpos", "qvel"}),
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            reset_randomization=True,
            device_reset_randomization=True,
            packed_reset=True,
            packed_reset_fields=frozenset(
                {
                    RESET_TERM_BASE_COM,
                    RESET_TERM_BASE_MASS,
                    RESET_TERM_BODY_IPOS,
                    RESET_TERM_BODY_MASS,
                    RESET_TERM_KP,
                    RESET_TERM_KD,
                }
            ),
            mask_selected_reset=True,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership=(
                "backend-completes-control-step-and-state-publication; caller owns Torch stream"
            ),
            torch_devices=("cuda",),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
        )

    def get_tensor_runtime_diagnostics(self) -> dict[str, TensorRuntimeDiagnostic]:
        exact_cuda = self._genesis_backend_is_exact_cuda()
        exact_amdgpu = self._genesis_backend_is_exact_amdgpu()
        supported = self._tensor_lifecycle_supported()
        attribution = supported and self._attribution_diagnostics
        return {
            "exact_cuda_profile": TensorRuntimeDiagnostic(
                requested=True,
                enabled=exact_cuda and supported,
                disable_reason=None
                if exact_cuda and supported
                else (
                    "exact gs.cuda requires non-HIP Torch CUDA, a backend-bound "
                    "CUDA device, and Genesis zero-copy; HIP/ROCm Torch requires "
                    "gs.amdgpu"
                ),
            ),
            "exact_amdgpu_profile": TensorRuntimeDiagnostic(
                requested=True,
                enabled=exact_amdgpu and supported,
                disable_reason=None
                if exact_amdgpu and supported
                else (
                    "exact gs.amdgpu requires HIP/ROCm Torch, a backend-bound "
                    "CUDA device, and Genesis zero-copy; non-HIP Torch CUDA requires "
                    "gs.cuda"
                ),
            ),
            "attribution_diagnostics": TensorRuntimeDiagnostic(
                requested=self._attribution_diagnostics,
                enabled=attribution,
                disable_reason=None
                if attribution
                else (
                    "not requested"
                    if not self._attribution_diagnostics
                    else (
                        "attribution requires the exact-CUDA or exact-AMDGPU "
                        "zero-copy tensor profile"
                    )
                ),
            ),
        }

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self._metadata.nq, nv=self._metadata.nv)

    def _validate_tensor_reset_payload(
        self,
        randomization: TensorResetRandomizationPayload | None,
        *,
        row_count: int,
    ) -> TensorResetRandomizationPayload | None:
        """Validate a selected-row or full-width device reset payload."""

        if randomization is None:
            return None
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError(
                "genesis tensor reset randomization requires a TensorResetRandomizationPayload"
            )
        if randomization.is_empty():
            return None
        validate_tensor_reset_payload(randomization, device=self._device)
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(
                "genesis tensor reset randomization does not support device terms: "
                + ", ".join(sorted(unsupported))
            )
        widths = {
            RESET_TERM_BASE_COM: 3,
            RESET_TERM_BASE_MASS: (),
            RESET_TERM_BODY_IPOS: (self._metadata.nbody, 3),
            RESET_TERM_BODY_MASS: self._metadata.nbody,
            RESET_TERM_KP: self.num_actuators,
            RESET_TERM_KD: self.num_actuators,
        }
        for term, tail in widths.items():
            value = getattr(randomization, term)
            if value is None:
                continue
            if isinstance(value, self._torch.Tensor) and value.device.type != "cuda":
                raise ValueError(
                    f"genesis tensor reset {term} must live on the backend-bound "
                    f"CUDA device plane, got {value.device}; torch.cpu payloads "
                    "form the host plane"
                )
            expected = (row_count, *tail) if isinstance(tail, tuple) else (row_count, tail)
            operand = self._validate_torch_operand(term, value, shape=expected)
            if not bool(self._torch.isfinite(operand).all().item()):
                raise ValueError(f"genesis tensor reset {term} values must be finite")
            if term in (RESET_TERM_BODY_MASS, RESET_TERM_KP, RESET_TERM_KD) and bool(
                (operand < 0.0).any().item()
            ):
                raise ValueError(f"genesis tensor reset {term} values must be nonnegative")
        return randomization

    def _apply_tensor_reset_randomization(
        self,
        env_indices: Any,
        randomization: TensorResetRandomizationPayload,
    ) -> None:
        """Apply the declared final-value model fields on the CUDA device."""

        body_mass, body_ipos = self._compose_tensor_mass_com(
            env_indices,
            randomization,
        )
        if body_mass is not None:
            for runtime in self._reset_runtimes():
                body_ids = runtime.tensor_body_ids
                native_body_ids = runtime.tensor_native_body_ids
                if self._portable_mode:
                    assert body_ids is not None and native_body_ids is not None
                else:
                    body_ids = self._torch.arange(
                        self._metadata.nbody,
                        dtype=self._torch.int64,
                        device=self._device,
                    )
                    native_body_ids = body_ids
                runtime.entity.set_links_inertial_mass(
                    body_mass.index_select(1, body_ids),
                    links_idx_local=native_body_ids,
                    envs_idx=env_indices,
                )
        if body_ipos is not None:
            base_ipos = self._tensor_body_ipos_baseline().index_select(0, env_indices)
            for runtime in self._reset_runtimes():
                body_ids = runtime.tensor_body_ids
                native_body_ids = runtime.tensor_native_body_ids
                if self._portable_mode:
                    assert body_ids is not None and native_body_ids is not None
                else:
                    body_ids = self._torch.arange(
                        self._metadata.nbody,
                        dtype=self._torch.int64,
                        device=self._device,
                    )
                    native_body_ids = body_ids
                runtime.entity.set_COM_shift(
                    body_ipos.index_select(1, body_ids) - base_ipos.index_select(1, body_ids),
                    links_idx_local=native_body_ids,
                    envs_idx=env_indices,
                )
        if randomization.kp is not None:
            for runtime in self._reset_runtimes():
                if runtime.tensor_actuated_dofs is None:
                    continue
                actuator_indices, native_actuated_dofs = self._tensor_runtime_indices(runtime)
                runtime.entity.set_dofs_kp(
                    randomization.kp.index_select(1, actuator_indices),
                    dofs_idx_local=native_actuated_dofs,
                    envs_idx=env_indices,
                )
        if randomization.kd is not None:
            for runtime in self._reset_runtimes():
                if runtime.tensor_actuated_dofs is None:
                    continue
                actuator_indices, native_actuated_dofs = self._tensor_runtime_indices(runtime)
                runtime.entity.set_dofs_kv(
                    randomization.kd.index_select(1, actuator_indices),
                    dofs_idx_local=native_actuated_dofs,
                    envs_idx=env_indices,
                )

    def _compose_tensor_mass_com(
        self,
        env_indices: Any,
        randomization: TensorResetRandomizationPayload,
    ) -> tuple[Any | None, Any | None]:
        """Compose absolute body mass/COM tables with optional base deltas."""

        body_mass = randomization.body_mass
        body_ipos = randomization.body_ipos
        if randomization.base_mass_delta is not None:
            if body_mass is not None:
                raise ValueError(
                    "genesis tensor reset cannot combine body_mass and base_mass_delta; "
                    "stage one final body_mass table"
                )
            body_mass = self._tensor_body_mass_baseline().index_select(0, env_indices)
        if randomization.base_com_offset is not None:
            if body_ipos is not None:
                raise ValueError(
                    "genesis tensor reset cannot combine body_ipos and base_com_offset; "
                    "stage one final body_ipos table"
                )
            body_ipos = self._tensor_body_ipos_baseline().index_select(0, env_indices)
        if randomization.base_mass_delta is not None:
            base_body = self._tensor_base_body_id()
            base_id = int(base_body.detach().cpu().item())
            assert body_mass is not None
            body_mass = body_mass.index_copy(
                1,
                base_body.reshape(1),
                body_mass.select(1, base_id) + randomization.base_mass_delta,
            )
        if randomization.base_com_offset is not None:
            base_body = self._tensor_base_body_id()
            assert body_ipos is not None
            base_values = body_ipos.index_select(1, base_body.reshape(1))
            body_ipos = body_ipos.index_copy(
                1,
                base_body.reshape(1),
                base_values + randomization.base_com_offset.unsqueeze(1),
            )
        return body_mass, body_ipos

    def _tensor_base_body_id(self) -> Any:
        if self._base_link_idx is None:
            raise NotImplementedError(
                "genesis tensor reset base-body deltas require base_name to identify "
                "a free-root body"
            )
        return self._torch.as_tensor(
            int(self._base_link_idx),
            dtype=self._torch.int64,
            device=self._device,
        )

    def _tensor_body_mass_baseline(self) -> Any:
        values = np.asarray(
            self.get_reset_term_default(RESET_TERM_BODY_MASS), dtype=np.float32
        ).reshape(1, -1)
        return self._torch.as_tensor(values.repeat(self._num_envs, axis=0), device=self._device)

    def _tensor_body_ipos_baseline(self) -> Any:
        values = np.asarray(
            self.get_reset_term_default(RESET_TERM_BODY_IPOS), dtype=np.float32
        ).reshape(1, -1, 3)
        return self._torch.as_tensor(values.repeat(self._num_envs, axis=0), device=self._device)

    def _tensor_runtime_indices(self, runtime: _GenesisEntityRuntime) -> tuple[Any, Any]:
        if self._portable_mode:
            assert runtime.tensor_actuator_indices is not None
            assert runtime.tensor_actuated_dofs is not None
            return runtime.tensor_actuator_indices, runtime.tensor_actuated_dofs
        actuator_indices = self._torch.arange(
            self.num_actuators,
            dtype=self._torch.int64,
            device=self._device,
        )
        return actuator_indices, self._tensor_actuated_dofs

    def _reset_runtimes(self) -> tuple[_GenesisEntityRuntime, ...]:
        if not self._portable_mode:
            assert self._entity is not None
            return (
                _GenesisEntityRuntime(
                    entity=self._entity,
                    is_visual_mirror=False,
                    qpos_indices=np.empty(0, dtype=np.intp),
                    qvel_indices=np.empty(0, dtype=np.intp),
                    native_qpos_indices=np.empty(0, dtype=np.intp),
                    native_qvel_indices=np.empty(0, dtype=np.intp),
                    actuator_indices=np.asarray(self._actuated_dofs, dtype=np.intp),
                    native_actuated_dofs=np.asarray(self._actuated_dofs, dtype=np.intp),
                    body_ids=np.arange(self._metadata.nbody, dtype=np.intp),
                    native_body_indices=np.arange(self._metadata.nbody, dtype=np.intp),
                    source_metadata=(),
                    collision_geom_indices=np.empty(0, dtype=np.intp),
                    geom_sizes=np.empty(0, dtype=np.float64),
                    geom_sizes_nonuniform=False,
                    contact_masks=None,
                    contact_masks_nonuniform=False,
                    geom_frictions=None,
                    geom_frictions_nonuniform=False,
                    geom_solver_params=None,
                    geom_solver_params_nonuniform=False,
                    dof_damping=np.empty(0, dtype=np.float64),
                    dof_damping_nonuniform=False,
                    dof_frictionloss=np.empty(0, dtype=np.float64),
                    dof_frictionloss_nonuniform=False,
                    dof_armature=np.empty(0, dtype=np.float64),
                    dof_armature_nonuniform=False,
                    tensor_body_ids=self._torch.arange(
                        self._metadata.nbody,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                    tensor_native_body_ids=self._torch.arange(
                        self._metadata.nbody,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                    tensor_actuator_indices=self._tensor_actuated_dofs,
                    tensor_actuated_dofs=self._tensor_actuated_dofs,
                    tensor_qpos_indices=self._torch.arange(
                        self._metadata.nq,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                    tensor_qvel_indices=self._torch.arange(
                        self._metadata.nv,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                    tensor_native_qpos_indices=self._torch.arange(
                        self._metadata.nq,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                    tensor_native_qvel_indices=self._torch.arange(
                        self._metadata.nv,
                        dtype=self._torch.int64,
                        device=self._device,
                    ),
                ),
            )
        return tuple(
            runtime for runtime in self._entity_runtimes.values() if not runtime.is_visual_mirror
        )

    def get_sensor_names(self) -> tuple[str, ...]:
        return (*sorted(self._sensor_slots), *self._derived_deformable_sensor_names())

    def get_sensor_inventory(self) -> tuple[SensorDescriptor, ...]:
        descriptors = tuple(
            SensorDescriptor(name=name, width=width)
            for name, (_, width) in sorted(self._sensor_slots.items())
        )
        return (
            *descriptors,
            *(
                SensorDescriptor(name=name, width=3 if name.startswith("vertex:") else 12)
                for name in self._derived_deformable_sensor_names()
            ),
        )

    # ------------------------------------------------------------------ #
    # Portable FEM meshes                                                 #
    # ------------------------------------------------------------------ #

    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(mesh.name for mesh in self._deformable_meshes)

    def get_deformable_capabilities(self, *, profile: str = "default") -> CapabilityReport:
        """Report the Genesis coupled FEM profile when meshes are present."""
        if profile == "default" and self._deformable_meshes:
            return get_deformable_capabilities("genesis", profile="coupled")
        return super().get_deformable_capabilities()

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        self._require_state("deformable state views")
        self._tensor_device(device)
        if name not in self._deformable_pos:
            raise KeyError(f"unknown genesis deformable {name!r}")
        return {"positions": self._deformable_pos[name], "velocities": self._deformable_vel[name]}

    def _deformable_rows(self, env_indices: Any) -> Any:
        torch = self._torch
        if env_indices is None:
            return torch.arange(self._num_envs, device=self._device)
        if isinstance(env_indices, torch.Tensor) and env_indices.dtype == torch.bool:
            return torch.flatnonzero(env_indices)
        return torch.as_tensor(env_indices, dtype=torch.int64, device=self._device)

    def _validate_deformable_write(
        self, name: str, tensor: Any, label: str, count: int
    ) -> None:
        torch = self._torch
        shape = (count, *self._deformable_pos[name].shape[1:])
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"genesis deformable {name!r} {label} must be a contiguous float32 "
                f"tensor of shape {shape}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"genesis deformable {name!r} {label} must be finite")

    def set_deformable_state_tensor(
        self, name: str, env_indices: Any, positions: Any, velocities: Any
    ) -> None:
        """Commit selected nodal rows through the Genesis per-vertex state kernels.

        Genesis writes whole-environment frames, so a selected commit stages the
        current frame, scatters the selected rows and writes the full frame back.
        """
        self._require_state("deformable tensor state commit")
        if name not in self._deformable_entities:
            raise KeyError(f"unknown genesis deformable {name!r}")
        rows = self._deformable_rows(env_indices)
        count = int(rows.shape[0])
        self._validate_deformable_write(name, positions, "positions", count)
        self._validate_deformable_write(name, velocities, "velocities", count)
        if count == 0:
            return
        self._publish_deformables()
        staged_pos = self._deformable_pos[name].clone()
        staged_vel = self._deformable_vel[name].clone()
        staged_pos[rows] = positions.to(self._device)
        staged_vel[rows] = velocities.to(self._device)
        entity = self._deformable_entities[name]
        frame = entity._sim.cur_substep_local
        entity.set_pos(frame, staged_pos.contiguous())
        entity.set_vel(frame, staged_vel.contiguous())
        self._publish_deformables()

    def reset_deformables_tensor(self, env_indices: Any | None = None) -> None:
        """Restore declared rest positions and zero nodal velocities for selected rows."""
        for mesh in self._deformable_meshes:
            rows = self._deformable_rows(env_indices)
            count = int(rows.shape[0])
            rest = self._torch.tensor(
                np.asarray(mesh.vertices), dtype=self._torch.float32, device=self._device
            )
            positions = rest.unsqueeze(0).expand(count, *rest.shape).contiguous()
            self.set_deformable_state_tensor(
                mesh.name, rows, positions, self._torch.zeros_like(positions)
            )

    def _tensor_device(self, requested: Any | None = None) -> Any:
        torch = self._torch
        if not self._tensor_lifecycle_supported():
            raise NotImplementedError(
                "genesis tensor lifecycle requires the exact CUDA or AMDGPU profile "
                "with Genesis zero-copy enabled"
            )
        target = self._device if requested is None else torch.device(requested)
        if target.type != "cuda":
            raise ValueError(
                "genesis tensor operands must live on the backend-bound CUDA "
                f"device plane, requested {target}"
            )
        target_index = (
            target.index if target.index is not None else int(torch.cuda.current_device())
        )
        backend_index = (
            self._device.index
            if self._device.index is not None
            else int(torch.cuda.current_device())
        )
        if target_index != backend_index:
            raise ValueError(
                "genesis tensor operands must live on the backend-bound CUDA "
                f"device cuda:{backend_index}, requested {target}"
            )
        return target

    def _validate_torch_operand(
        self,
        name: str,
        value: Any,
        *,
        shape: tuple[int, ...],
        dtype_name: str = "torch.float32",
    ) -> Any:
        torch = self._torch
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"genesis tensor {name} must be a torch.Tensor")
        if tuple(value.shape) != shape:
            raise ValueError(
                f"genesis tensor {name} must have shape {shape}, got {tuple(value.shape)}"
            )
        if str(value.dtype) != dtype_name:
            raise TypeError(f"genesis tensor {name} must have dtype {dtype_name}")
        if not bool(value.is_contiguous()):
            raise ValueError(f"genesis tensor {name} must be contiguous")
        self._tensor_device(value.device)
        return value

    def _tensor_reset_scratch(self) -> tuple[Any, Any]:
        """Return persistent device operands used by selected-row validation."""

        torch = self._torch
        if self._tensor_reset_mask is None:
            self._tensor_reset_mask = torch.zeros(
                (self._num_envs,), dtype=torch.bool, device=self._device
            )
        if self._tensor_reset_true is None:
            self._tensor_reset_true = torch.ones((), dtype=torch.bool, device=self._device)
        return self._tensor_reset_mask, self._tensor_reset_true

    def _validate_torch_rows(self, rows: Any) -> Any:
        torch = self._torch
        if rows.numel() == 0:
            return None
        # Keep row validation's boolean membership reduction on the device. A
        # scalar boolean index_put uploads a tiny pageable value per reset.
        selected, true = self._tensor_reset_scratch()
        selected.zero_()
        in_range = (rows >= 0) & (rows < self._num_envs)
        selected.scatter_(
            0,
            rows.clamp(0, self._num_envs - 1),
            true.expand(rows.shape[0]),
        )
        unique = selected.sum() == rows.shape[0]
        if not bool((in_range.all() & unique).item()):
            checks = torch.stack(
                (
                    rows.min(),
                    rows.max(),
                    selected.sum().to(dtype=torch.int64),
                )
            ).tolist()
            if checks[0] < 0 or checks[1] >= self._num_envs:
                raise ValueError(
                    f"genesis tensor env_indices must be in [0, {self._num_envs}), "
                    f"got range [{checks[0]}, {checks[1]}]"
                )
            if checks[2] != rows.shape[0]:
                raise ValueError("genesis tensor env_indices must be unique")

        return selected

    def _tensor_ensure_time(self) -> Any:
        if self._tensor_time is None:
            if self._host_cache_stale:
                self._sync_host_cache_from_tensor()
        if self._tensor_time is None:
            self._tensor_time = self._torch.from_numpy(self._time_cache.copy()).to(self._device)
        if self._tensor_time_zero is None:
            self._tensor_time_zero = self._torch.zeros(
                (), dtype=self._torch.float32, device=self._device
            )
        return self._tensor_time

    def _step_completion(self) -> CompletionToken:
        """Publish one receipt after all ordered Genesis step publications."""

        event = self._torch.cuda.Event()
        event.record(self._torch.cuda.current_stream(self._device))
        self._completion_sequence += 1
        token = CompletionToken(
            contract_version=COMPLETION_CONTRACT_VERSION,
            operation="step",
            sequence=self._completion_sequence,
            producer_id=self._completion_producer_id,
        )
        return _GenesisEventCompletionToken(token, event)

    def _native_state_tensor(self, name: str, value: Any, width: int) -> Any:
        """Validate a Genesis public getter without imposing caller contiguity."""

        if not isinstance(value, self._torch.Tensor):
            raise TypeError(f"genesis native {name} must be a torch.Tensor")
        expected = (self._num_envs, width)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"genesis native {name} must have shape {expected}, got {tuple(value.shape)}"
            )
        if value.dtype != self._torch.float32:
            raise TypeError(f"genesis native {name} must have dtype torch.float32")
        self._tensor_device(value.device)
        return value

    def _native_entity_state_tensor(self, name: str, value: Any, width: int) -> Any:
        """Validate one entity-local public getter in the tensor lifecycle."""

        if not isinstance(value, self._torch.Tensor):
            raise TypeError(f"genesis native {name} must be a torch.Tensor")
        expected = (self._num_envs, width)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"genesis native {name} must have shape {expected}, got {tuple(value.shape)}"
            )
        if value.dtype != self._torch.float32:
            raise TypeError(f"genesis native {name} must have dtype torch.float32")
        self._tensor_device(value.device)
        return value

    def _native_body_tensor(self, name: str, value: Any, width: int) -> Any:
        """Validate one public Genesis all-links getter."""

        if not isinstance(value, self._torch.Tensor):
            raise TypeError(f"genesis native {name} must be a torch.Tensor")
        expected = (self._num_envs, int(self._metadata.nbody), width)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"genesis native {name} must have shape {expected}, got {tuple(value.shape)}"
            )
        if value.dtype != self._torch.float32:
            raise TypeError(f"genesis native {name} must have dtype torch.float32")
        self._tensor_device(value.device)
        return value

    def _tensor_refresh_state(self, *, force: bool = False) -> dict[str, float]:
        """Publish all Genesis public tensors into stable device mirrors.

        The return value is diagnostic only. It reports this publication
        boundary, not the whole Genesis step or reset operation.
        """

        general_timing = self._tensor_refresh_generalized_state(force=force)
        body_timing = self._tensor_refresh_body_state(force=force)
        if not self._attribution_diagnostics:
            return {}
        return {
            "tensor_state_publication_ms": general_timing.get(
                "tensor_generalized_state_publication_ms", 0.0
            )
            + body_timing.get("tensor_body_state_publication_ms", 0.0),
            "tensor_state_getter_copy_count": general_timing.get(
                "tensor_generalized_state_getter_copy_count", 0.0
            )
            + body_timing.get("tensor_body_state_getter_copy_count", 0.0),
            "tensor_state_mirror_copy_count": general_timing.get(
                "tensor_generalized_state_mirror_copy_count", 0.0
            )
            + body_timing.get("tensor_body_state_mirror_copy_count", 0.0),
            "tensor_state_sync_count": 0.0,
        }

    def _tensor_refresh_generalized_state(self, *, force: bool = False) -> dict[str, float]:
        """Publish only qpos/qvel through the public Genesis getters."""

        mirrors_ready = set(self._tensor_state_mirrors) >= {"qpos", "qvel"}
        started = time.perf_counter() if self._attribution_diagnostics else None
        if not force and not self._tensor_generalized_state_stale and mirrors_ready:
            self._tensor_state_stale = self._tensor_body_state_stale
            if self._attribution_diagnostics:
                assert started is not None
                return {
                    "tensor_generalized_state_publication_ms": (time.perf_counter() - started)
                    * 1000.0,
                    "tensor_generalized_state_getter_copy_count": 0.0,
                    "tensor_generalized_state_mirror_copy_count": 0.0,
                }
            return {}
        native_qpos, native_qvel = self._tensor_public_generalized_state()
        torch = self._torch
        for name, native in (("qpos", native_qpos), ("qvel", native_qvel)):
            mirror = self._tensor_state_mirrors.get(name)
            if mirror is None or tuple(mirror.shape) != tuple(native.shape):
                mirror = torch.empty_like(native)
                self._tensor_state_mirrors[name] = mirror
            mirror.copy_(native, non_blocking=True)
        self._tensor_generalized_state_stale = False
        self._tensor_state_stale = self._tensor_body_state_stale
        if not self._attribution_diagnostics:
            return {}
        assert started is not None
        return {
            "tensor_generalized_state_publication_ms": (time.perf_counter() - started) * 1000.0,
            "tensor_generalized_state_getter_copy_count": 2.0,
            "tensor_generalized_state_mirror_copy_count": 2.0,
        }

    def _tensor_refresh_body_state(self, *, force: bool = False) -> dict[str, float]:
        """Publish all link state used by tracked and derived sensors."""

        mirrors_ready = (
            self._tensor_body_pos is not None
            and self._tensor_body_quat is not None
            and self._tensor_body_lin_vel is not None
            and self._tensor_body_ang_vel is not None
        )
        started = time.perf_counter() if self._attribution_diagnostics else None
        if not force and not self._tensor_body_state_stale and mirrors_ready:
            self._tensor_state_stale = self._tensor_generalized_state_stale
            if self._attribution_diagnostics:
                assert started is not None
                return {
                    "tensor_body_state_publication_ms": (time.perf_counter() - started) * 1000.0,
                    "tensor_body_state_getter_copy_count": 0.0,
                    "tensor_body_state_mirror_copy_count": 0.0,
                }
            return {}
        native_body_values = (*self._tensor_public_body_state(),)
        torch = self._torch
        body_mirrors: list[Any] = [
            self._tensor_body_pos,
            self._tensor_body_quat,
            self._tensor_body_lin_vel,
            self._tensor_body_ang_vel,
        ]
        for index, (mirror, native) in enumerate(
            zip(body_mirrors, native_body_values, strict=True)
        ):
            if mirror is None or tuple(mirror.shape) != tuple(native.shape):
                mirror = torch.empty_like(native)
                body_mirrors[index] = mirror
            mirror.copy_(native, non_blocking=True)

        (
            self._tensor_body_pos,
            self._tensor_body_quat,
            self._tensor_body_lin_vel,
            self._tensor_body_ang_vel,
        ) = body_mirrors
        self._tensor_body_state_stale = False
        self._tensor_state_stale = self._tensor_generalized_state_stale
        if not self._attribution_diagnostics:
            return {}
        assert started is not None
        return {
            "tensor_body_state_publication_ms": (time.perf_counter() - started) * 1000.0,
            "tensor_body_state_getter_copy_count": float(len(body_mirrors)),
            "tensor_body_state_mirror_copy_count": float(len(body_mirrors)),
        }

    def _tensor_public_generalized_state(self) -> tuple[Any, Any]:
        if not self._portable_mode:
            return (
                self._native_state_tensor("qpos", self._entity.get_qpos(), self._metadata.nq),
                self._native_state_tensor(
                    "qvel", self._entity.get_dofs_velocity(), self._metadata.nv
                ),
            )
        torch = self._torch
        qpos = torch.empty(
            (self._num_envs, self._metadata.nq),
            dtype=torch.float32,
            device=self._device,
        )
        qvel = torch.empty(
            (self._num_envs, self._metadata.nv),
            dtype=torch.float32,
            device=self._device,
        )
        for runtime in self._entity_runtimes.values():
            if runtime.is_visual_mirror or not runtime.qpos_indices.size:
                continue
            local_qpos = self._native_entity_state_tensor(
                f"{runtime.entity.name} qpos",
                runtime.entity.get_qpos(),
                runtime.native_qpos_indices.size,
            )
            local_qvel = self._native_entity_state_tensor(
                f"{runtime.entity.name} qvel",
                runtime.entity.get_dofs_velocity(),
                runtime.native_qvel_indices.size,
            )
            qpos.index_copy_(
                1,
                runtime.tensor_qpos_indices,
                local_qpos.index_select(1, runtime.tensor_native_qpos_indices),
            )
            qvel.index_copy_(
                1,
                runtime.tensor_qvel_indices,
                local_qvel.index_select(1, runtime.tensor_native_qvel_indices),
            )
        return qpos, qvel

    def _commit_public_generalized_state(
        self,
        qpos: Any,
        qvel: Any,
        envs_idx: Any,
    ) -> None:
        """Commit composed public qpos/qvel rows to owning native entities."""

        if not self._portable_mode:
            self._entity.set_qpos(qpos, envs_idx=envs_idx, zero_velocity=False)
            self._entity.set_dofs_velocity(qvel, envs_idx=envs_idx)
            return
        for runtime in self._entity_runtimes.values():
            if runtime.is_visual_mirror or not runtime.qpos_indices.size:
                continue
            local_qpos = qpos.index_select(1, runtime.tensor_qpos_indices)
            local_qvel = qvel.index_select(1, runtime.tensor_qvel_indices)
            runtime.entity.set_qpos(
                local_qpos.index_select(1, runtime.tensor_native_qpos_indices),
                envs_idx=envs_idx,
                zero_velocity=False,
            )
            runtime.entity.set_dofs_velocity(
                local_qvel.index_select(1, runtime.tensor_native_qvel_indices),
                envs_idx=envs_idx,
            )

    def _tensor_public_body_state(self) -> tuple[Any, ...]:
        if not self._portable_mode:
            return (
                self._native_body_tensor(
                    "body position", self._entity.get_links_pos(relative=False), 3
                ),
                self._native_body_tensor(
                    "body quaternion", self._entity.get_links_quat(relative=False), 4
                ),
                self._native_body_tensor("body linear velocity", self._entity.get_links_vel(), 3),
                self._native_body_tensor("body angular velocity", self._entity.get_links_ang(), 3),
            )
        torch = self._torch
        body_values = tuple(
            torch.empty(
                (self._num_envs, self._metadata.nbody, width),
                dtype=torch.float32,
                device=self._device,
            )
            for width in (3, 4, 3, 3)
        )
        getters = (
            lambda entity: entity.get_links_pos(relative=False),
            lambda entity: entity.get_links_quat(relative=False),
            _entity_get_links_vel,
            _entity_get_links_ang,
        )
        for runtime in self._entity_runtimes.values():
            if runtime.is_visual_mirror or not runtime.body_ids.size:
                continue
            for output, getter in zip(body_values, getters, strict=True):
                local = getter(runtime.entity)
                width = output.shape[-1]
                expected = (self._num_envs, runtime.native_body_indices.size, width)
                if tuple(local.shape) != expected or local.device != self._device:
                    raise RuntimeError(
                        "genesis portable native body state has an invalid shape or device"
                    )
                output.index_copy_(
                    1,
                    runtime.tensor_body_ids,
                    local.index_select(1, runtime.tensor_native_body_ids),
                )
        return body_values

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        """Return stable qpos/qvel mirrors on Genesis' exact CUDA device."""

        self._tensor_device(device)
        self._require_state("tensor state views")
        requested = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        unknown = set(requested) - {"qpos", "qvel"}
        if unknown:
            raise KeyError(f"unknown genesis tensor state field(s): {sorted(unknown)}")
        self._tensor_refresh_generalized_state()
        return {name: self._tensor_state_mirrors[name] for name in requested}

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return one stable supported device-resident sensor view."""

        self._tensor_device(device)
        derived = self._derived_deformable_sensor(name)
        if derived is not None:
            return derived
        self._require_state("tensor sensor views")
        self._tensor_refresh_body_state()
        resolved_device = self._tensor_device(device)
        assert self._tensor_body_pos is not None
        assert (
            self._tensor_body_quat is not None
            and self._tensor_body_lin_vel is not None
            and self._tensor_body_ang_vel is not None
        )
        if self._tensor_body_pos.device != resolved_device:
            raise ValueError(
                f"genesis tensor sensors live on {self._tensor_body_pos.device}, "
                f"not {resolved_device}"
            )

        prefix, body_name = self._tensor_tracked_body_request(name)
        if prefix is not None:
            try:
                body_id = self._body_ids[body_name]
            except KeyError as exc:
                raise KeyError(f"unknown genesis tensor tracked body {body_name!r}") from exc
            if prefix == "track_pos_w_":
                return self._tensor_body_pos[:, body_id]
            if prefix == "track_quat_w_":
                return self._tensor_body_quat[:, body_id]
            if prefix == "track_linvel_w_":
                return self._tensor_body_lin_vel[:, body_id]
            return self._tensor_body_ang_vel[:, body_id]

        plan = self._tensor_named_sensor_plan(name)
        if plan.kind == "contact":
            if self._portable_mode:
                raise NotImplementedError(
                    "genesis tensor contact views support the single-articulation profile only"
                )
            self._tensor_refresh_contact_sensor(plan)
        elif plan.kind in ("framepos", "framequat"):
            self._tensor_refresh_body_sensor(plan)
        else:
            self._tensor_refresh_named_sensor(plan)
        return self._tensor_sensor_views[name]

    def _tensor_tracked_body_request(self, name: str) -> tuple[str | None, str]:
        for prefix in _TENSOR_TRACKED_BODY_PREFIXES:
            if name.startswith(prefix):
                return prefix, name[len(prefix) :]
        return None, name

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
        }
        for plan in self._metadata.sensor_plans:
            if plan.name == name:
                expected_kind = expected.get(name) or tensor_kinds.get(plan.kind)
                expected_dim = 4 if plan.kind == "framequat" else 3
                if plan.kind == "contact":
                    expected_dim = 3 if plan.contact_netforce else 1
                if expected_kind != plan.kind or plan.dim != expected_dim:
                    raise NotImplementedError(
                        f"genesis tensor sensor {name!r} has unsupported kind {plan.kind!r}"
                    )
                return plan
        supported = sorted(set(expected) | set(tensor_kinds))
        raise NotImplementedError(
            f"genesis tensor sensor view is unsupported: {name!r}; supported kinds: "
            f"{', '.join(supported)}"
        )

    def _tensor_refresh_named_sensor(self, plan: Any) -> None:
        from unisim.utils import math as tensor_math
        """Compute one audited site-local sensor from device body state."""

        torch = self._torch
        name = str(plan.name)
        try:
            body_id = self._body_ids[str(plan.body_name)]
        except KeyError as exc:
            raise RuntimeError(
                f"genesis tensor sensor {name!r} references missing body {plan.body_name!r}"
            ) from exc
        constants = self._tensor_sensor_constants.get(name)
        if constants is None:
            assert plan.site_pos is not None and plan.site_quat is not None
            constants = (
                torch.from_numpy(np.ascontiguousarray(plan.site_pos, dtype=np.float32)).to(
                    self._device
                ),
                torch.from_numpy(np.ascontiguousarray(plan.site_quat, dtype=np.float32)).to(
                    self._device
                ),
            )
            self._tensor_sensor_constants[name] = constants
        site_pos, site_quat = constants
        assert (
            self._tensor_body_quat is not None
            and self._tensor_body_lin_vel is not None
            and self._tensor_body_ang_vel is not None
        )
        body_quat = self._tensor_body_quat[:, body_id]
        world_from_site = tensor_math.quat_mul(body_quat, site_quat)
        if plan.kind == "framezaxis":
            world_z = self._torch.zeros_like(body_quat[..., :3])
            world_z[..., 2] = 1.0
            values = tensor_math.quat_apply(world_from_site, world_z)
            output = self._tensor_sensor_views.get(name)
            if output is None:
                output = self._torch.empty_like(values)
                self._tensor_sensor_views[name] = output
            output.copy_(values)
            return

        body_lin_vel = self._tensor_body_lin_vel[:, body_id]
        body_ang_vel = self._tensor_body_ang_vel[:, body_id]
        if plan.kind == "gyro":
            values = tensor_math.quat_apply_inverse(world_from_site, body_ang_vel)
        elif plan.kind == "framelinvel":
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            site_velocity = body_lin_vel + torch.linalg.cross(body_ang_vel, offset_w, dim=-1)
            values = tensor_math.quat_apply_inverse(world_from_site, site_velocity)
        elif plan.kind == "frameangvel":
            values = tensor_math.quat_apply_inverse(world_from_site, body_ang_vel)
        else:
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            site_velocity = body_lin_vel + torch.linalg.cross(body_ang_vel, offset_w, dim=-1)
            values = tensor_math.quat_apply_inverse(world_from_site, site_velocity)

        output = self._tensor_sensor_views.get(name)
        if output is None:
            output = self._torch.empty_like(values)
            self._tensor_sensor_views[name] = output
        output.copy_(values)

    def _tensor_refresh_body_sensor(self, plan: Any) -> None:
        from unisim.utils import math as tensor_math
        """Publish one body-frame tensor sensor from stable body-state mirrors."""

        torch = self._torch
        name = str(plan.name)
        try:
            body_id = self._body_ids[str(plan.body_name)]
        except KeyError as exc:
            raise RuntimeError(
                f"genesis tensor sensor {name!r} references missing body {plan.body_name!r}"
            ) from exc
        constants = self._tensor_sensor_constants.get(name)
        if constants is None:
            if plan.site_pos is None or plan.site_quat is None:
                raise NotImplementedError(
                    f"genesis tensor body sensor {name!r} lacks site-local identity"
                )
            constants = (
                torch.from_numpy(np.ascontiguousarray(plan.site_pos, dtype=np.float32)).to(
                    self._device
                ),
                torch.from_numpy(np.ascontiguousarray(plan.site_quat, dtype=np.float32)).to(
                    self._device
                ),
            )
            self._tensor_sensor_constants[name] = constants
        site_pos, site_quat = constants
        assert (
            self._tensor_body_pos is not None
            and self._tensor_body_quat is not None
            and self._tensor_body_lin_vel is not None
            and self._tensor_body_ang_vel is not None
        )
        body_pos = self._tensor_body_pos[:, body_id]
        body_quat = self._tensor_body_quat[:, body_id]
        body_lin_vel = self._tensor_body_lin_vel[:, body_id]
        body_ang_vel = self._tensor_body_ang_vel[:, body_id]
        world_from_site = tensor_math.quat_mul(body_quat, site_quat)
        if plan.kind == "framepos":
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            values = body_pos + offset_w
        elif plan.kind == "framequat":
            values = world_from_site
        elif plan.kind == "framelinvel":
            offset_w = tensor_math.quat_apply(body_quat, site_pos)
            values = body_lin_vel + torch.linalg.cross(body_ang_vel, offset_w, dim=-1)
        elif plan.kind == "frameangvel":
            values = body_ang_vel
        else:  # pragma: no cover - guarded by _tensor_named_sensor_plan
            raise NotImplementedError(
                f"genesis tensor sensor {name!r} has unsupported kind {plan.kind!r}"
            )

        output = self._tensor_sensor_views.get(name)
        if output is None:
            output = self._torch.empty_like(values)
            self._tensor_sensor_views[name] = output
        output.copy_(values)

    def _tensor_refresh_contact_sensor(self, plan: Any) -> None:
        """Publish one nonportable found contact sensor from native net force."""

        torch = self._torch
        name = str(plan.name)
        try:
            body_id = self._body_ids[str(plan.body_name)]
        except KeyError as exc:
            raise RuntimeError(
                f"genesis tensor sensor {name!r} references missing body {plan.body_name!r}"
            ) from exc
        native_force = self._native_body_tensor(
            "net contact force", self._entity.get_links_net_contact_force(), 3
        )
        force = native_force[:, body_id]
        found = torch.linalg.vector_norm(force, dim=-1) > (
            materialization.CONTACT_FOUND_FORCE_THRESHOLD_N
        )
        if self._contact_sensor_rows_valid.ndim != 1 or tuple(
            self._contact_sensor_rows_valid.shape
        ) != (self._num_envs,):
            raise RuntimeError("genesis contact sensor row validity has malformed shape")
        found &= torch.as_tensor(
            self._contact_sensor_rows_valid,
            device=found.device,
        )
        found = found.reshape(-1, 1).to(dtype=torch.float32)
        output = self._tensor_sensor_views.get(name)
        if output is None or tuple(output.shape) != tuple(found.shape):
            output = torch.empty_like(found)
            self._tensor_sensor_views[name] = output
        output.copy_(found)

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict[str, Any]:
        """Step the Genesis CUDA profile without a host tensor detour."""

        self._tensor_device()
        self._require_state("tensor step")
        if self._pre_step_control_fn is not None:
            raise NotImplementedError(
                "genesis tensor stepping does not support host pre-step control callbacks"
            )
        if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
            raise ValueError(f"nsteps must be a positive integer, got {nsteps!r}")
        ctrl_tensor = self._validate_torch_operand(
            "ctrl", ctrl, shape=(self._num_envs, self.num_actuators)
        )
        tensor_time = self._tensor_ensure_time()

        # Stream ordering makes the control write visible to physics. State
        # publication is lazy and follows the completion event on the same
        # stream at the first public qpos/qvel or sensor read.
        started = time.perf_counter()
        if self._portable_mode:
            for runtime in self._entity_runtimes.values():
                if runtime.tensor_actuated_dofs is None:
                    continue
                runtime.entity.control_dofs_position(
                    ctrl_tensor.index_select(1, runtime.tensor_actuator_indices),
                    dofs_idx_local=runtime.tensor_actuated_dofs,
                )
        else:
            self._entity.control_dofs_position(
                ctrl_tensor, dofs_idx_local=self._tensor_actuated_dofs
            )
        control_ms = (time.perf_counter() - started) * 1000.0

        physics_started = time.perf_counter()
        try:
            for _ in range(int(nsteps)):
                self._physics_substep()
                self._contact_sensor_rows_valid.fill(True)
            tensor_time += float(int(nsteps) * self._sim_dt)
            physics_ms = (time.perf_counter() - physics_started) * 1000.0
            self._tensor_state_stale = True
            self._tensor_generalized_state_stale = True
            self._tensor_body_state_stale = True
            publication_timing: dict[str, float] = {}
        except BaseException:
            self._entity_faulted = True
            raise
        self._host_cache_stale = True
        completion = self._step_completion()
        timing = {
            "tensor_control_upload_ms": control_ms,
            "tensor_physics_ms": physics_ms,
            "tensor_host_cache_refresh_ms": 0.0,
        }
        if self._attribution_diagnostics:
            # The immutable actuated-DOF index is cached on the exact CUDA
            # device, so normal control submission performs no metadata H2D.
            timing["tensor_control_metadata_h2d_count"] = 0.0
            timing["tensor_control_metadata_h2d_bytes"] = 0.0
            timing.update(
                {
                    "tensor_state_publication_ms": 0.0,
                    "tensor_state_getter_copy_count": 0.0,
                    "tensor_state_mirror_copy_count": 0.0,
                    "tensor_state_sync_count": 0.0,
                }
            )
        timing.update(publication_timing)
        return {"completion": completion, "timing": timing}

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, dict[str, float]]:
        """Commit selected CUDA state while preserving untouched rows."""

        reset_started = time.perf_counter()
        self._tensor_device()
        self._require_state("tensor reset")

        if not isinstance(env_indices, self._torch.Tensor):
            raise TypeError("genesis tensor env_indices must be a torch.Tensor")

        rows = self._validate_torch_operand(
            "env_indices",
            env_indices,
            shape=(int(env_indices.shape[0]),),
            dtype_name="torch.int64",
        )
        reset_mask = self._validate_torch_rows(rows)
        qpos_tensor = self._validate_torch_operand(
            "qpos", qpos, shape=(int(rows.shape[0]), self._metadata.nq)
        )
        qvel_tensor = self._validate_torch_operand(
            "qvel", qvel, shape=(int(rows.shape[0]), self._metadata.nv)
        )
        tensor_randomization = self._validate_tensor_reset_payload(
            randomization, row_count=int(rows.shape[0])
        )
        validation_ms = (time.perf_counter() - reset_started) * 1000.0
        if int(rows.shape[0]) == 0:
            timing = {"tensor_reset_ms": 0.0}
            if self._attribution_diagnostics:
                timing["tensor_reset_validation_ms"] = validation_ms
            return {"timing": timing}

        tensor_time = self._tensor_ensure_time()
        apply_started = time.perf_counter()
        current_qpos, current_qvel = self._tensor_public_generalized_state()
        current_qpos[rows] = qpos_tensor
        current_qvel[rows] = qvel_tensor

        try:
            # Genesis' native selected-row state setter clears unconsumed
            # solver wrenches. Cancel our staged mirror before that commit so
            # the public pending state and native state remain identical.
            self._cancel_body_wrenches(rows)
            self._commit_public_generalized_state(current_qpos, current_qvel, reset_mask)
            assert self._tensor_time_zero is not None
            tensor_time.index_copy_(
                0,
                rows,
                self._tensor_time_zero.expand(rows.shape[0]),
            )
            if tensor_randomization is not None:
                self._apply_tensor_reset_randomization(rows, tensor_randomization)
            apply_ms = (
                (time.perf_counter() - apply_started) * 1000.0
                if self._attribution_diagnostics
                else 0.0
            )
            publication_timing = self._tensor_refresh_state(force=True)
        except BaseException:
            self._entity_faulted = True
            raise
        self._host_cache_stale = True
        timing = {"tensor_reset_ms": (time.perf_counter() - reset_started) * 1000.0}
        if self._attribution_diagnostics:
            timing.update(
                {
                    "tensor_reset_validation_ms": validation_ms,
                    "tensor_reset_apply_ms": apply_ms,
                }
            )
        timing.update(publication_timing)
        return {"timing": timing}

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict[str, dict[str, float]]:
        """Commit full-width CUDA state selected by a persistent bool mask.

        Genesis' public state setters consume a boolean environment mask
        directly, so the fixed-width reset boundary does not compact selected
        rows on the host or device.
        """
        if full_refresh:
            raise NotImplementedError("genesis tensor mask reset is a selected-row boundary")
        reset_started = time.perf_counter()
        self._tensor_device()
        self._require_state("tensor reset")
        mask_tensor = self._validate_torch_operand(
            "reset_mask", reset_mask, shape=(self._num_envs,), dtype_name="torch.bool"
        )
        qpos_tensor = self._validate_torch_operand(
            "qpos", qpos, shape=(self._num_envs, self._metadata.nq)
        )
        qvel_tensor = self._validate_torch_operand(
            "qvel", qvel, shape=(self._num_envs, self._metadata.nv)
        )
        full_randomization = self._validate_tensor_reset_payload(
            randomization, row_count=self._num_envs
        )
        validation_ms = (time.perf_counter() - reset_started) * 1000.0
        if not bool(mask_tensor.any().item()):
            timing = {"tensor_reset_ms": 0.0}
            if self._attribution_diagnostics:
                timing["tensor_reset_validation_ms"] = validation_ms
            return {"timing": timing}

        tensor_time = self._tensor_ensure_time()
        apply_started = time.perf_counter()
        current_qpos, current_qvel = self._tensor_public_generalized_state()
        torch_module = self._torch
        merged_qpos = torch_module.where(mask_tensor[:, None], qpos_tensor, current_qpos)
        merged_qvel = torch_module.where(mask_tensor[:, None], qvel_tensor, current_qvel)
        selected_rows = mask_tensor.nonzero(as_tuple=False).flatten()
        selected_randomization: TensorResetRandomizationPayload | None = None
        if full_randomization is not None:
            selected_values = {
                term: getattr(full_randomization, term).index_select(0, selected_rows)
                for term in self.get_tensor_capabilities().packed_reset_fields
                if getattr(full_randomization, term) is not None
            }
            selected_randomization = TensorResetRandomizationPayload(**selected_values)

        try:
            self._cancel_body_wrenches(selected_rows)
            self._commit_public_generalized_state(merged_qpos, merged_qvel, mask_tensor)
            assert self._tensor_time_zero is not None
            tensor_time.masked_fill_(mask_tensor, self._tensor_time_zero)
            if selected_randomization is not None:
                self._apply_tensor_reset_randomization(selected_rows, selected_randomization)
            apply_ms = (
                (time.perf_counter() - apply_started) * 1000.0
                if self._attribution_diagnostics
                else 0.0
            )
            publication_timing = self._tensor_refresh_state(force=True)
        except BaseException:
            self._entity_faulted = True
            raise
        self._host_cache_stale = True
        timing = {"tensor_reset_ms": (time.perf_counter() - reset_started) * 1000.0}
        if self._attribution_diagnostics:
            timing.update(
                {
                    "tensor_reset_validation_ms": validation_ms,
                    "tensor_reset_apply_ms": apply_ms,
                }
            )
        timing.update(publication_timing)
        return {"timing": timing}

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a device-resident packed reset transaction."""

        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    # ------------------------------------------------------------------ #
    # SimBackend properties and cold metadata                             #
    # ------------------------------------------------------------------ #

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> Any:
        """Return the backend-owned Genesis rigid entity."""
        return self._entity

    @property
    def num_actuators(self) -> int:
        return len(self._metadata.actuator_names)

    @property
    def num_dof_vel(self) -> int:
        if self._portable_mode:
            assert self._entity_layout is not None
            return self._entity_layout.nv - sum(
                6 for entity in self._entity_layout.entities if entity.root_mode == "floating"
            )
        return self._metadata.nv - self._root_qvel_dim

    def get_actuator_ctrl_range(self) -> np.ndarray:
        """MJCF ``ctrlrange`` metadata; Genesis does not enforce it in-engine."""
        return self._metadata.actuator_ctrl_range.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._metadata.actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        return self._metadata.actuator_joint_names

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        return self._metadata.actuator_kp.copy(), self._metadata.actuator_kv.copy()

    def get_scene_model_file(self) -> str | None:
        return self._scene_model_file

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        keyframes = dict(self._metadata.keyframe_qpos)
        try:
            return keyframes[name].copy()
        except KeyError as exc:
            available = ", ".join(sorted(keyframes))
            raise ValueError(f"Keyframe {name!r} not found; available: {available}") from exc

    def get_default_qpos(self) -> np.ndarray:
        return self._metadata.default_qpos.copy()

    def get_default_dof_pos(self) -> np.ndarray:
        return self._metadata.default_qpos[self._root_qpos_dim :].copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros((self._metadata.nv,), dtype=np.float32)

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if self._portable_mode:
            assert self._entity_layout is not None
            entity_name, separator, local_name = str(root_body_name).partition("/")
            if not separator:
                raise ValueError("portable genesis root names use entity/local_name")
            entity = self._entity_layout.get_entity(entity_name)
            if local_name != entity.root_body:
                raise ValueError(
                    f"root {root_body_name!r} is not entity {entity.name!r}'s root body"
                )
            if entity.root_mode != "floating":
                raise NotImplementedError(
                    f"portable genesis entity {entity.name!r} has no floating root state"
                )
            return RootStateLayout(tuple(entity.root_qpos_indices), tuple(entity.root_qvel_indices))
        if root_body_name not in self._body_ids:
            raise ValueError(f"Body {root_body_name!r} not found in genesis model")
        link = self._entity.get_link(root_body_name)
        free_joints = [
            joint for joint in link.joints if int(joint.n_dofs) == 6 and int(joint.n_qs) == 7
        ]
        if len(free_joints) != 1:
            raise NotImplementedError(
                "backend 'genesis' capability 'root-state layout' requires body "
                f"{root_body_name!r} to own exactly one free joint"
            )
        joint = free_joints[0]
        return RootStateLayout(
            qpos_indices=tuple(int(v) for v in joint.qs_idx_local),
            qvel_indices=tuple(int(v) for v in joint.dofs_idx_local),
        )

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            assert self._entity_layout is not None
            return np.asarray(self._entity_layout.get_body_ids(names), dtype=np.int32)
        resolved: list[int] = []
        for name in names:
            try:
                resolved.append(self._body_ids[str(name)])
            except KeyError as exc:
                raise ValueError(f"Body {name!r} not found in genesis model") from exc
        return np.asarray(resolved, dtype=np.int32)

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return self.get_body_ids(names)
        # ``_body_ids`` follows the MJCF body scan, where worldbody is id 0.
        return self.get_body_ids(names)

    def _portable_geometry_sizes(self) -> np.ndarray:
        assert self._entity_layout is not None
        values: list[np.ndarray] = []
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            if runtime.geom_sizes_nonuniform:
                raise NotImplementedError(
                    "portable genesis fixed variants do not expose non-uniform "
                    "public geometry sizes"
                )
            values.append(runtime.geom_sizes[0])
        return np.concatenate(values)

    def get_geom_size(self, name: str) -> np.ndarray:
        self._require_state("get_geom_size")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose geom sizes")
        geom_id = self.get_geom_id(name)
        assert self._entity_layout is not None
        entity_name = str(name).partition("/")[0]
        entity = self._entity_layout.get_entity(entity_name)
        entity_offset = 0
        for owner in self._entity_layout.entities:
            if owner.name == entity.name:
                break
            entity_offset += len(owner.geoms)
        local_geom_index = geom_id - entity_offset
        runtime = self._entity_runtimes[entity.name]
        if runtime.geom_sizes_nonuniform:
            raise NotImplementedError(
                "portable genesis fixed variants do not expose non-uniform public geometry sizes"
            )
        return runtime.geom_sizes[0, local_geom_index].copy()

    def get_default_geom_sizes(self) -> np.ndarray:
        self._require_state("get_default_geom_sizes")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose geom size defaults")
        return self._portable_geometry_sizes().copy()

    def get_geom_contact_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Genesis-native recoded contype/conaffinity of collision geoms.

        Genesis re-synthesizes contype/conaffinity at import: the collision
        matrix semantics are preserved, but the integer values must NOT be
        compared against MuJoCo tables (REPORT #1372 §5.10).
        """
        self._require_state("get_geom_contact_masks")
        if self._portable_mode:
            assert self._entity_layout is not None
            contypes: list[np.ndarray] = []
            conaffinities: list[np.ndarray] = []
            for entity in self._entity_layout.entities:
                runtime = self._entity_runtimes[entity.name]
                if runtime.contact_masks_nonuniform:
                    raise NotImplementedError(
                        "portable genesis fixed variants do not expose non-uniform "
                        "public geometry contact masks"
                    )
                if runtime.contact_masks is None:
                    raise NotImplementedError(
                        "portable genesis native collision identity is unavailable or "
                        "ambiguous for geometry contact masks"
                    )
                contypes.append(runtime.contact_masks[0])
                conaffinities.append(runtime.contact_masks[1])
            return np.concatenate(contypes), np.concatenate(conaffinities)
        return (
            np.asarray([geom.contype for geom in self._entity.geoms], dtype=np.int32),
            np.asarray([geom.conaffinity for geom in self._entity.geoms], dtype=np.int32),
        )

    def get_geom_friction(self) -> np.ndarray:
        """Return audited native Genesis geom-friction coefficients.

        Columns follow Genesis' public coefficient properties as
        ``[sliding, torsional, rolling]``. The values are captured from exact
        collision instances during construction; reset mutation and solver
        feature enablement are separate unsupported semantics.
        """
        self._require_state("get_geom_friction")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom friction")
        assert self._entity_layout is not None
        values: list[np.ndarray] = []
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            if runtime.geom_frictions_nonuniform:
                raise NotImplementedError(
                    "portable genesis fixed variants do not expose non-uniform "
                    "public geometry friction"
                )
            if runtime.geom_frictions is None:
                raise NotImplementedError(
                    "portable genesis native collision identity is unavailable or "
                    "ambiguous for geometry friction"
                )
            values.append(runtime.geom_frictions)
        return np.concatenate(values, axis=0).copy()

    def get_geom_solref(self) -> np.ndarray:
        """Return audited native Genesis contact reference parameters."""
        self._require_state("get_geom_solref")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom solref")
        assert self._entity_layout is not None
        values: list[np.ndarray] = []
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            if runtime.geom_solver_params_nonuniform:
                raise NotImplementedError(
                    "portable genesis fixed variants do not expose non-uniform "
                    "public geometry solver parameters"
                )
            if runtime.geom_solver_params is None:
                raise NotImplementedError(
                    "portable genesis native collision identity is unavailable or "
                    "ambiguous for geometry solref"
                )
            values.append(runtime.geom_solver_params[:, :2])
        return np.concatenate(values, axis=0).copy()

    def get_geom_solimp(self) -> np.ndarray:
        """Return audited native Genesis contact impedance parameters."""
        self._require_state("get_geom_solimp")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom solimp")
        assert self._entity_layout is not None
        values: list[np.ndarray] = []
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            if runtime.geom_solver_params_nonuniform:
                raise NotImplementedError(
                    "portable genesis fixed variants do not expose non-uniform "
                    "public geometry solver parameters"
                )
            if runtime.geom_solver_params is None:
                raise NotImplementedError(
                    "portable genesis native collision identity is unavailable or "
                    "ambiguous for geometry solimp"
                )
            values.append(runtime.geom_solver_params[:, 2:])
        return np.concatenate(values, axis=0).copy()

    def get_geom_id(self, name: str) -> int:
        self._require_state("get_geom_id")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom ids")
        assert self._entity_layout is not None
        return int(self._entity_layout.get_geom_ids((name,))[0])

    def get_geom_names(self) -> tuple[str, ...]:
        self._require_state("get_geom_names")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom names")
        layout = self.get_scene_layout()
        return tuple(
            entity.name + "/" + geom.name for entity in layout.entities for geom in entity.geoms
        )

    def get_geom_body_ids(self) -> np.ndarray:
        self._require_state("get_geom_body_ids")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable geom body ids")
        layout = self.get_scene_layout()
        body_ids = np.empty(layout.ngeom, dtype=np.int32)
        offset = 0
        for entity in layout.entities:
            owners = dict(zip(entity.body_names, entity.body_ids, strict=True))
            for geom in entity.geoms:
                body_ids[offset] = owners[geom.body_name]
                offset += 1
        return body_ids

    def get_gravity(self) -> np.ndarray:
        return self._metadata.gravity.copy()

    def get_body_mass(self) -> np.ndarray:
        if self._portable_mode:
            physical_runtimes = [
                runtime
                for runtime in self._entity_runtimes.values()
                if not runtime.is_visual_mirror
            ]
            if self._tensor_lifecycle_supported() and any(
                runtime.tensor_body_ids is not None for runtime in physical_runtimes
            ):
                composed = self._torch.empty(
                    (self._num_envs, self._metadata.nbody),
                    dtype=self._torch.float32,
                    device=self._device,
                )
                for runtime in physical_runtimes:
                    assert runtime.tensor_body_ids is not None
                    composed[:, runtime.tensor_body_ids] = runtime.entity.get_links_inertial_mass(
                        runtime.tensor_native_body_ids
                    )
                return composed.detach().cpu().numpy()
            return self._body_mass_cache.copy()
        return self._metadata.body_mass.copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if self._portable_mode:
            if env_ids is None:
                return self._metadata.body_ipos.copy()
            rows = np.asarray(env_ids, dtype=np.intp)
            if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
                raise ValueError("env_ids must be a one-dimensional in-range selection")
            return self._body_ipos_cache[rows].copy()
        if env_ids is not None:
            raise NotImplementedError("GenesisBackend does not expose per-environment body ipos")
        return self._metadata.body_ipos.copy()

    def _portable_dof_values(self, field: str) -> np.ndarray:
        assert self._entity_layout is not None
        values = np.full((self._metadata.nv,), np.nan, dtype=np.float64)
        for entity in self._entity_layout.entities:
            runtime = self._entity_runtimes[entity.name]
            if getattr(runtime, f"{field}_nonuniform"):
                raise NotImplementedError(
                    f"portable genesis fixed variants do not expose non-uniform public DOF {field}"
                )
            values[runtime.qvel_indices] = getattr(runtime, field)[0]
        if not np.isfinite(values).all():
            raise RuntimeError("portable genesis public DOF property binding is incomplete")
        return values

    def get_dof_damping(self) -> np.ndarray:
        """Return cold-captured native Genesis DOF damping in public order."""
        self._require_state("get_dof_damping")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable dof damping")
        return self._portable_dof_values("dof_damping")

    def get_dof_frictionloss(self) -> np.ndarray:
        """Return cold-captured native Genesis friction loss in public order."""
        self._require_state("get_dof_frictionloss")
        if not self._portable_mode:
            raise NotImplementedError("GenesisBackend does not expose portable dof frictionloss")
        return self._portable_dof_values("dof_frictionloss")

    def get_dof_armature(self) -> np.ndarray:
        if self._portable_mode:
            self._require_state("get_dof_armature")
            return self._portable_dof_values("dof_armature")
        return self._metadata.dof_armature.copy()

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        self._reject_named_joint_ranges(names, "joint ranges")
        joint_range = self._metadata.joint_range
        return None if joint_range is None else joint_range.copy()

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return np.asarray(self._resolve_joint_ids(names, self._joint_dof_ids), dtype=np.int32)
        return np.asarray(self._resolve_joint_ids(names, self._joint_dof_ids), dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return np.asarray(self._resolve_joint_ids(names, self._joint_qpos_ids), dtype=np.int32)
        qpos_ids = np.asarray(self._resolve_joint_ids(names, self._joint_qpos_ids))
        return (qpos_ids - self._root_qpos_dim).astype(np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return self.get_joint_dof_indices(names)
        return self.get_joint_dof_indices(names) - self._root_qvel_dim

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return self.get_joint_dof_pos_indices(names)
        return self.get_joint_dof_pos_indices(names) + self._root_qpos_dim

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_vel_indices(names) + self._root_qvel_dim

    def _resolve_joint_ids(self, names: Sequence[str], table: dict[str, int]) -> list[int]:
        resolved: list[int] = []
        for name in names:
            try:
                resolved.append(table[str(name)])
            except KeyError as exc:
                raise ValueError(f"Joint {name!r} not found in genesis model") from exc
        return resolved

    def get_scene_layout(self) -> CompiledSceneLayout:
        if self._entity_faulted:
            raise RuntimeError("genesis backend state is faulted")
        if self._entity_layout is None:
            raise NotImplementedError("genesis model-file scenes do not expose a scene layout")
        return self._entity_layout

    def get_entity_names(self) -> tuple[str, ...]:
        return tuple(entity.name for entity in self.get_scene_layout().entities)

    def _entity_roots(self) -> np.ndarray:
        layout = self.get_scene_layout()
        roots = np.zeros((self._num_envs, len(layout.entities), 13), dtype=np.float32)
        for index, entity in enumerate(layout.entities):
            roots[:, index, :3] = self._links_pos_cache[1][:, entity.body_ids[0]]
            roots[:, index, 3:7] = self._links_quat_cache[1][:, entity.body_ids[0]]
            if entity.root_mode == "floating":
                state = entity_state_snapshot(entity, self._qpos_cache[1], self._qvel_cache[1])
                roots[:, index, 7:] = state["root_velocity"]
        return roots

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        owner = self.get_scene_layout().get_entity(entity)
        if owner.root_mode == "floating":
            return entity_state_snapshot(owner, self._qpos_cache[1], self._qvel_cache[1])
        root = np.zeros((self._num_envs, 13), dtype=np.float32)
        root[:, :7] = self._entity_roots()[:, self.get_scene_layout().entities.index(owner), :7]
        return entity_state_snapshot(owner, self._qpos_cache[1], self._qvel_cache[1], root)

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        from unisim.scene.entity_state import selected_state_rows

        self._require_state("get_entity_default_state")
        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        rows = selected_state_rows(env_ids, self._num_envs)
        assert self._variant_assignment is not None
        qpos = np.zeros((rows.size, layout.nq), dtype=np.float32)
        qvel = np.zeros((rows.size, layout.nv), dtype=np.float32)
        roots = np.zeros((rows.size, 1, 13), dtype=np.float32)
        runtime = self._entity_runtimes[entity]
        variants = (
            self._variant_assignment[rows]
            if len(runtime.source_metadata) > 1
            else np.zeros(rows.size, dtype=np.int32)
        )
        local_qpos = np.stack(
            [runtime.source_metadata[int(variant)].default_qpos for variant in variants]
        )
        local_qvel = np.stack(
            [runtime.source_metadata[int(variant)].default_qvel for variant in variants]
        )
        qpos[:, runtime.qpos_indices] = local_qpos[:, runtime.native_qpos_indices]
        qvel[:, runtime.qvel_indices] = local_qvel[:, runtime.native_qvel_indices]
        entity_index = layout.entities.index(owner)
        roots[:, 0, :7] = self._portable_default_roots[rows, entity_index, :7]
        if owner.root_mode == "floating":
            qpos[:, owner.root_qpos_indices] = roots[:, 0, :7]
        return entity_state_snapshot(owner, qpos, qvel, roots[:, 0])

    def _commit_portable_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        rows: np.ndarray,
        entity_names: set[str] | None = None,
        roots: np.ndarray | None = None,
    ) -> None:
        self._contact_sensor_rows_valid[rows] = False
        selected_names = set(self._entity_runtimes) if entity_names is None else entity_names
        envs_idx = rows.tolist()
        for entity_name in selected_names:
            runtime = self._entity_runtimes[entity_name]
            if runtime.is_visual_mirror:
                if roots is None:
                    continue
                layout = self.get_scene_layout()
                entity_index = layout.entities.index(layout.get_entity(entity_name))
                pose = roots[:, entity_index, :7]
                runtime.entity.set_pos(
                    self._to_device(np.ascontiguousarray(pose[:, :3])),
                    envs_idx=envs_idx,
                    zero_velocity=False,
                    relative=False,
                )
                runtime.entity.set_quat(
                    self._to_device(np.ascontiguousarray(pose[:, 3:7])),
                    envs_idx=envs_idx,
                    zero_velocity=False,
                    relative=False,
                )
                continue
            if runtime.qpos_indices.size:
                local_qpos = qpos[:, runtime.qpos_indices][rows]
                runtime.entity.set_qpos(
                    self._to_device(local_qpos),
                    envs_idx=envs_idx,
                    zero_velocity=False,
                )
            if runtime.qvel_indices.size:
                local_qvel = qvel[:, runtime.qvel_indices][rows]
                runtime.entity.set_dofs_velocity(self._to_device(local_qvel), envs_idx=envs_idx)

    def reset_entities(self, request: Any) -> None:
        if not self._portable_mode:
            super().reset_entities(request)
            return
        self._require_state("reset_entities")
        layout = self.get_scene_layout()
        prepared = prepare_scene_reset(
            layout,
            request,
            self._qpos_cache[1],
            self._qvel_cache[1],
            self._entity_roots(),
        )
        qpos = self._qpos_cache[1].copy()
        qvel = self._qvel_cache[1].copy()
        qpos_columns = np.flatnonzero(prepared.qpos_mask)
        qvel_columns = np.flatnonzero(prepared.qvel_mask)
        qpos[np.ix_(prepared.env_ids, qpos_columns)] = prepared.qpos[:, qpos_columns]
        qvel[np.ix_(prepared.env_ids, qvel_columns)] = prepared.qvel[:, qvel_columns]
        impacted_bodies: list[int] = []
        for entity_name in prepared.entity_names:
            impacted_bodies.extend(layout.get_entity(entity_name).body_ids)
        try:
            if self._device_dr_supported():
                self._cancel_body_wrenches(prepared.env_ids, body_ids=impacted_bodies)
            default_controls = (
                self._portable_default_controls(prepared.env_ids)
                if request.restore_default_controls
                else None
            )
            for entity_name in prepared.entity_names:
                runtime = self._entity_runtimes[entity_name]
                if runtime.native_actuated_dofs.size:
                    controls = (
                        default_controls[:, runtime.actuator_indices]
                        if default_controls is not None
                        else np.zeros(
                            (prepared.env_ids.size, runtime.native_actuated_dofs.size),
                            dtype=np.float32,
                        )
                    )
                    runtime.entity.control_dofs_position(
                        self._to_device(controls),
                        dofs_idx_local=runtime.native_actuated_dofs.tolist(),
                        envs_idx=prepared.env_ids.tolist(),
                    )
            self._commit_portable_state(
                qpos,
                qvel,
                prepared.env_ids,
                set(prepared.entity_names),
                prepared.roots,
            )
            self._refresh_host_cache()
            self._time_cache[prepared.env_ids] = 0.0
        except BaseException:
            self._entity_faulted = True
            raise

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        """Reset public state, including state-only visual mirror roots."""

        rows = (
            np.arange(self._num_envs, dtype=np.intp)
            if env_ids is None
            else np.asarray(env_ids, dtype=np.intp)
        )
        if rows.size == 0:
            return
        qpos = np.broadcast_to(
            np.asarray(self.get_default_qpos(), dtype=np.float32),
            (rows.size, self._metadata.nq),
        )
        qvel = np.broadcast_to(
            np.asarray(self.get_init_qvel(), dtype=np.float32),
            (rows.size, self._metadata.nv),
        )
        self._host_set_state(rows, qpos.copy(), qvel.copy())
        from unisim.scene.entities import EntityStatePatch, SceneResetRequest

        patches = tuple(
            EntityStatePatch(
                name,
                root_pose=np.asarray(
                    self.get_entity_default_state(name, rows)["root_pose"], dtype=np.float32
                ),
            )
            for name, runtime in self._entity_runtimes.items()
            if runtime.is_visual_mirror
        )
        if patches:
            self.reset_entities(SceneResetRequest(tuple(rows.tolist()), patches))

    def _portable_default_controls(self, rows: np.ndarray) -> np.ndarray:
        """Build variant-assigned public default controls for selected rows."""

        assert self._variant_assignment is not None
        controls = np.zeros((rows.size, self.num_actuators), dtype=np.float32)
        for runtime in self._entity_runtimes.values():
            if not runtime.actuator_indices.size:
                continue
            variants = (
                self._variant_assignment[rows]
                if len(runtime.source_metadata) > 1
                else np.zeros(rows.size, dtype=np.int32)
            )
            controls[:, runtime.actuator_indices] = np.stack(
                [runtime.source_metadata[int(variant)].default_ctrl for variant in variants]
            )
        return controls

    # ------------------------------------------------------------------ #
    # Simulation control                                                  #
    # ------------------------------------------------------------------ #

    def _push_control(self, ctrl: np.ndarray) -> None:
        if self._portable_mode:
            for runtime in self._entity_runtimes.values():
                if not runtime.native_actuated_dofs.size:
                    continue
                runtime.entity.control_dofs_position(
                    self._to_device(ctrl[:, runtime.actuator_indices]),
                    dofs_idx_local=runtime.native_actuated_dofs.tolist(),
                )
            return
        self._entity.control_dofs_position(
            self._to_device(ctrl), dofs_idx_local=self._actuated_dofs
        )

    def _raise_if_viewer_closed(self, exc: BaseException | None = None) -> None:
        """Translate a closed genesis viewer into the contract's RenderClosedError.

        Genesis 1.3.3 raises its private exception from ``visualizer.update``,
        which fires both from our ``render()`` and from ``scene.step()`` itself
        while a viewer is attached; the contract surface is the same either
        way. Any other exception while the viewer is still alive is re-raised.
        The dead viewer is also detached from the visualizer so later physics
        steps are not poisoned by it (the renderer is gone for good).
        """
        if self._viewer is not None and not self._viewer.is_alive():
            visualizer = self._scene.visualizer
            if getattr(visualizer, "_viewer", None) is self._viewer:
                # Only drop the viewer reference; ``viewer_lock`` stays: the
                # rasterizer uses it as a context manager during destroy.
                visualizer._viewer = None
            self._viewer = None
            raise RenderClosedError("genesis viewer window was closed") from exc

    def _physics_substep(self) -> None:
        try:
            self._scene.step()
            if self._portable_pending_body_forces is not None:
                self._portable_pending_body_forces.zero_()
            if self._portable_pending_body_torques is not None:
                self._portable_pending_body_torques.zero_()
        except Exception as exc:
            self._raise_if_viewer_closed(exc)
            raise

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict[str, dict[str, float]]:
        self._require_state("step")
        if isinstance(nsteps, bool) or int(nsteps) <= 0:
            raise ValueError(f"nsteps must be a positive integer, got {nsteps!r}")
        ctrl_array = np.asarray(ctrl, dtype=np.float32)
        expected = (self._num_envs, self.num_actuators)
        if ctrl_array.shape != expected:
            raise ValueError(f"ctrl must have shape {expected}, got {ctrl_array.shape}")

        t0 = time.perf_counter()
        if self._pre_step_control_fn is None:
            # control_dofs_position holds the target across scene.step() calls,
            # matching MuJoCo ctrl-broadcast semantics (REPORT §3.3 [3b]).
            self._push_control(ctrl_array)
            for _ in range(int(nsteps)):
                self._physics_substep()
                self._contact_sensor_rows_valid.fill(True)
        else:
            # Adapter-side per-substep hook: the conversion reads the freshly
            # refreshed sensor contract before every physics substep (REPORT
            # §5.4); no new SimBackend surface is introduced.
            for _ in range(int(nsteps)):
                self._pre_step_control_active = True
                try:
                    converted = self._apply_pre_step_control(ctrl_array)
                finally:
                    self._pre_step_control_active = False
                self._push_control(converted)
                self._physics_substep()
                self._contact_sensor_rows_valid.fill(True)
                self._refresh_host_cache()
        physics_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._refresh_host_cache()
        self._time_cache += np.float32(int(nsteps) * self._sim_dt)
        host_cache_ms = (time.perf_counter() - t0) * 1000.0
        return {"timing": {"physics_ms": physics_ms, "host_cache_refresh_ms": host_cache_ms}}

    # All backends report the same set_state key set for column stability;
    # sub-keys that don't apply to the genesis host profile report 0.0.
    _SET_STATE_TIMING_ZERO_KEYS = (
        "set_state_mask_ms",
        "set_state_data_slice_ms",
        "set_state_data_reset_ms",
        "set_state_clear_forces_ms",
        "set_state_geom_overrides_ms",
        "set_state_reset_rand_ms",
        "set_state_set_dof_vel_ms",
        "set_state_set_dof_pos_ms",
        "set_state_actuator_ctrl_ms",
        "set_state_forward_kinematic_ms",
        "set_state_refresh_pose_cache_ms",
        "set_state_invalidate_velocity_ms",
        "set_state_qpos_convert_ms",
        "set_state_pool_reset_ms",
        "set_state_state_scatter_ms",
    )
    _SET_STATE_TIMING_OWN_KEYS = (
        "set_state_reset_upload_ms",
        "set_state_reset_forward_ms",
        "set_state_host_cache_refresh_ms",
        "set_state_internal_gap_ms",
    )

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, dict[str, float]]:
        if randomization is not None:
            requested = (
                randomization.requested_fields()
                if isinstance(randomization, TensorResetRandomizationPayload)
                else None
            )
            if requested is None:
                raise TypeError(
                    "genesis reset randomization must be a TensorResetRandomizationPayload or None"
                )
            if requested:
                raise NotImplementedError(
                    "genesis runtime reset randomization is device-only; got host-plane "
                    f"terms: {', '.join(sorted(requested))}"
                )
        self._require_state("set_state")
        rows = self._validate_rows(env_indices)
        qpos_array = np.asarray(qpos, dtype=np.float32)
        qvel_array = np.asarray(qvel, dtype=np.float32)
        expected_qpos = (rows.size, self._metadata.nq)
        expected_qvel = (rows.size, self._metadata.nv)
        if qpos_array.shape != expected_qpos:
            raise ValueError(f"qpos must have shape {expected_qpos}, got {qpos_array.shape}")
        if qvel_array.shape != expected_qvel:
            raise ValueError(f"qvel must have shape {expected_qvel}, got {qvel_array.shape}")
        timing: dict[str, float] = {
            key: 0.0 for key in self._SET_STATE_TIMING_ZERO_KEYS + self._SET_STATE_TIMING_OWN_KEYS
        }
        if rows.size == 0:
            return {"timing": timing}

        outer_t0 = time.perf_counter()
        t0 = time.perf_counter()
        if self._portable_mode:
            full_qpos = self._qpos_cache[1].copy()
            full_qvel = self._qvel_cache[1].copy()
            full_qpos[rows] = qpos_array
            full_qvel[rows] = qvel_array
            try:
                if self._device_dr_supported():
                    self._cancel_body_wrenches(rows)
                self._commit_portable_state(full_qpos, full_qvel, rows)
            except BaseException:
                self._entity_faulted = True
                raise
            timing["set_state_reset_upload_ms"] = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            self._refresh_host_cache()
            self._time_cache[rows] = 0.0
            timing["set_state_host_cache_refresh_ms"] = (time.perf_counter() - t0) * 1000.0
            measured_ms = (
                timing["set_state_reset_upload_ms"]
                + timing["set_state_reset_forward_ms"]
                + timing["set_state_host_cache_refresh_ms"]
            )
            total_ms = (time.perf_counter() - outer_t0) * 1000.0
            timing["set_state_internal_gap_ms"] = total_ms - measured_ms
            return {"timing": timing}
        # set_qpos runs forward kinematics for the touched envs, so positions
        # are immediately readable afterwards (REPORT §5.6).
        self._entity.set_qpos(self._to_device(qpos_array), envs_idx=rows, zero_velocity=False)
        self._entity.set_dofs_velocity(self._to_device(qvel_array), envs_idx=rows)
        timing["set_state_reset_upload_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._refresh_host_cache()
        self._time_cache[rows] = 0.0
        timing["set_state_host_cache_refresh_ms"] = (time.perf_counter() - t0) * 1000.0

        measured_ms = (
            timing["set_state_reset_upload_ms"]
            + timing["set_state_reset_forward_ms"]
            + timing["set_state_host_cache_refresh_ms"]
        )
        total_ms = (time.perf_counter() - outer_t0) * 1000.0
        timing["set_state_internal_gap_ms"] = total_ms - measured_ms
        return {"timing": timing}

    # ------------------------------------------------------------------ #
    # Domain randomization (REPORT §3.5 [8] measured items only)          #
    # ------------------------------------------------------------------ #

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        """Declare terms implemented by the device-resident runtime DR lifecycle.

        CPU payloads and portable setters without this lifecycle remain private
        fail-closed paths; their absence does not narrow the public term sets.
        """
        if not self._device_dr_supported():
            return DomainRandomizationCapabilities()
        return DomainRandomizationCapabilities(
            supported_reset_terms=frozenset(
                {
                    RESET_TERM_BASE_COM,
                    RESET_TERM_BASE_MASS,
                    RESET_TERM_BODY_IPOS,
                    RESET_TERM_BODY_MASS,
                    RESET_TERM_KP,
                    RESET_TERM_KD,
                }
            ),
            supported_interval_terms=frozenset(
                {
                    INTERVAL_TERM_BODY_FORCE,
                    INTERVAL_TERM_BODY_TORQUE,
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                }
            ),
        )

    def get_reset_term_default(self, term: str) -> np.ndarray:
        """Return canonical or variant-assigned device-reset defaults."""

        _validate_reset_term(term)
        if not self.get_dr_capabilities().supports_reset_term(term):
            raise NotImplementedError(f"GenesisBackend does not support reset term {term!r}")
        if term == RESET_TERM_BASE_MASS:
            value = np.zeros((self._num_envs,), dtype=np.float32)
        elif term == RESET_TERM_BASE_COM:
            value = np.zeros((self._num_envs, 3), dtype=np.float32)
        elif term == RESET_TERM_BODY_MASS:
            value = (
                self._portable_default_body_mass(np.arange(self._num_envs, dtype=np.intp))
                if self._portable_mode
                else self._metadata.body_mass
            )
        elif term == RESET_TERM_BODY_IPOS:
            value = (
                self._portable_default_body_ipos
                if self._portable_mode
                else self._metadata.body_ipos
            )
        else:
            canonical = (
                self._metadata.actuator_kp if term == RESET_TERM_KP else self._metadata.actuator_kv
            )
            if not self._portable_mode:
                value = canonical
            else:
                value = np.broadcast_to(
                    canonical,
                    (self._num_envs, self.num_actuators),
                ).copy()
                assert self._variant_assignment is not None
                for row, variant in enumerate(self._variant_assignment):
                    for runtime in self._entity_runtimes.values():
                        if not runtime.actuator_indices.size:
                            continue
                        metadata = runtime.source_metadata[
                            int(variant if len(runtime.source_metadata) > 1 else 0)
                        ]
                        value[row, runtime.actuator_indices] = (
                            metadata.actuator_kp if term == RESET_TERM_KP else metadata.actuator_kv
                        )
        result = np.array(value, copy=True)
        result.setflags(write=False)
        return result

    def _portable_default_body_mass(self, rows: np.ndarray) -> np.ndarray:
        """Build variant-assigned public body-mass defaults for selected rows."""

        layout = self.get_scene_layout()
        assert self._variant_assignment is not None
        mass = np.broadcast_to(
            self._metadata.body_mass,
            (rows.size, layout.nbody),
        ).copy()
        for owner, runtime in zip(
            layout.entities,
            self._entity_runtimes.values(),
            strict=True,
        ):
            if runtime.is_visual_mirror:
                continue
            variants = (
                self._variant_assignment[rows]
                if len(runtime.source_metadata) > 1
                else np.zeros(rows.size, dtype=np.int32)
            )
            for row_index, variant in enumerate(variants):
                metadata = runtime.source_metadata[int(variant)]
                for body_name, public_body_id in zip(
                    owner.body_names,
                    runtime.body_ids,
                    strict=True,
                ):
                    source_id = metadata.body_names.index(body_name)
                    mass[row_index, int(public_body_id)] = metadata.body_mass[source_id]
        return mass

    _interval_term_handler_cache: dict[str, Callable[[IntervalTermOp], None]] | None = None

    def apply_interval_randomization(self, plan: IntervalRandomizationPlan) -> None:
        self._require_state("apply_interval_randomization")
        if not plan.is_empty() and not self._device_dr_supported():
            for op in plan.iter_ops():
                self._reject_interval_host_plane(op)
            raise NotImplementedError(
                "genesis runtime interval randomization requires the exact CUDA or "
                "AMDGPU device lifecycle; CPU/host payloads fail closed"
            )
        if not plan.is_empty():
            capabilities = self.get_dr_capabilities()
            wrench_terms = {
                INTERVAL_TERM_BODY_FORCE,
                INTERVAL_TERM_BODY_TORQUE,
            }
            for op in plan.iter_ops():
                requested_plane = self._interval_operand_plane(op)
                if requested_plane == "host" or not capabilities.supports_interval_term(op.term):
                    raise NotImplementedError(
                        "genesis runtime interval randomization does not support "
                        f"{requested_plane}-plane term: {op.term}"
                    )
            if any(op.term in wrench_terms for op in plan.iter_ops()):
                self._cancel_body_wrenches(np.arange(self._num_envs, dtype=np.intp))
        super().apply_interval_randomization(plan)

    def _interval_term_handlers(self) -> dict[str, Callable[[IntervalTermOp], None]]:
        # Built lazily once. Push remains intentionally unsupported: it is a
        # force-table-only term without Genesis' selected-root kick semantics.
        if self._interval_term_handler_cache is None:
            self._interval_term_handler_cache = {
                INTERVAL_TERM_BODY_FORCE: lambda op: self.apply_body_force(
                    require_op_body_ids(op),
                    op.payload,
                ),
                INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA: (
                    lambda op: self._apply_root_velocity_delta(
                        require_op_body_ids(op), op.payload, angular=False
                    )
                ),
                INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA: (
                    lambda op: self._apply_root_velocity_delta(
                        require_op_body_ids(op), op.payload, angular=True
                    )
                ),
            }

            def apply_body_torque(op: IntervalTermOp) -> None:
                ids = require_op_body_ids(op)
                self.apply_body_force(
                    ids,
                    self._torch.zeros(
                        (self._num_envs, int(ids.shape[0]), 3),
                        dtype=self._torch.float32,
                        device=self._device,
                    ),
                    torque=op.payload,
                )

            self._interval_term_handler_cache[INTERVAL_TERM_BODY_TORQUE] = apply_body_torque
        return self._interval_term_handler_cache

    def _resolve_interval_root_runtime(self, body_ids: Any) -> _GenesisEntityRuntime:
        """Bind the configured free root to its owning public entity runtime."""

        if self._base_name is None or self._base_link_idx is None:
            raise NotImplementedError(
                "genesis interval root velocity perturbation requires base_name to "
                "identify a body with exactly one free joint"
            )
        expected_ids = self._torch.asarray(
            [int(self._base_link_idx)],
            dtype=self._torch.int64,
            device=self._device,
        )
        ids = self._validate_torch_operand(
            "root velocity body_ids",
            body_ids,
            shape=(1,),
            dtype_name="torch.int64",
        )
        if not bool(self._torch.equal(ids, expected_ids)):
            values = ids.detach().cpu().tolist()
            raise NotImplementedError(
                "genesis interval root velocity perturbation only supports the "
                f"configured free root {self._base_name!r} (id={int(self._base_link_idx)}); "
                f"received body_ids={values}"
            )
        if self._portable_mode:
            for runtime in self._entity_runtimes.values():
                if runtime.is_visual_mirror:
                    continue
                if self._base_link_idx in set(int(v) for v in runtime.body_ids):
                    return runtime
            raise RuntimeError("genesis portable base body has no owning physical runtime")
        return self._reset_runtimes()[0]

    def _apply_root_velocity_delta(
        self,
        body_ids: Any,
        velocity_delta: Any,
        *,
        angular: bool,
    ) -> None:
        from unisim.utils import math as tensor_math
        """Apply a selected-row six-axis root velocity kick on the device."""

        runtime = self._resolve_interval_root_runtime(body_ids)
        layout = self.get_root_state_layout(self._base_name or "")
        qpos_indices = runtime.tensor_qpos_indices
        qvel_indices = runtime.tensor_qvel_indices
        native_qpos_indices = runtime.tensor_native_qpos_indices
        native_qvel_indices = runtime.tensor_native_qvel_indices
        if (
            qpos_indices is None
            or qvel_indices is None
            or native_qpos_indices is None
            or native_qvel_indices is None
        ):
            raise RuntimeError("genesis free-root tensor state binding is incomplete")
        root_qpos = self._torch.as_tensor(
            layout.qpos_indices,
            dtype=self._torch.int64,
            device=self._device,
        )
        root_qvel = self._torch.as_tensor(
            layout.qvel_indices,
            dtype=self._torch.int64,
            device=self._device,
        )
        public_qpos = qpos_indices.index_select(0, root_qpos)
        public_qvel = qvel_indices.index_select(0, root_qvel)
        native_qvel = native_qvel_indices.index_select(0, root_qvel)

        full_delta = self._validate_torch_operand(
            "root velocity delta" if not angular else "root angular velocity delta",
            velocity_delta,
            shape=(self._num_envs, 1, 3),
        )
        if not bool(self._torch.isfinite(full_delta).all().item()):
            raise ValueError("genesis root velocity delta contains NaN or Inf")
        active = full_delta[:, 0, :].any(dim=1)
        selected_rows = active.nonzero(as_tuple=False).flatten()
        if int(selected_rows.shape[0]) == 0:
            return

        current_qpos, current_qvel = self._tensor_public_generalized_state()
        current_local_qpos = current_qpos.index_select(1, public_qpos)
        current_local_qvel = current_qvel.index_select(1, public_qvel)
        delta = full_delta.index_select(0, selected_rows)[:, 0, :]
        if angular:
            quaternion = current_local_qpos.index_select(0, selected_rows)[:, 3:7]
            delta = tensor_math.quat_apply_inverse(quaternion, delta)
        columns = native_qvel[3:6] if angular else native_qvel[0:3]
        selected_velocity = current_local_qvel.index_select(0, selected_rows)
        staged_columns = selected_velocity.index_select(1, columns) + delta
        selected_velocity = selected_velocity.index_copy(1, columns, staged_columns)
        current_local_qvel.index_copy_(0, selected_rows, selected_velocity)
        # set_dofs_velocity takes absolute values; preserve every unrelated
        # row/column while submitting only selected rows through public state.
        selected_mask = self._torch.zeros(
            (self._num_envs,), dtype=self._torch.bool, device=self._device
        )
        selected_mask.index_fill_(0, selected_rows, True)
        runtime.entity.set_dofs_velocity(
            staged_columns.contiguous(),
            dofs_idx_local=columns,
            envs_idx=selected_mask,
        )
        self._tensor_state_stale = True
        self._tensor_generalized_state_stale = True
        self._tensor_body_state_stale = True
        self._host_cache_stale = True

    def apply_body_force(
        self,
        body_ids: Any,
        force: Any,
        torque: Any | None = None,
    ) -> None:
        """Apply a world-frame wrench at each body COM for the upcoming step."""
        self._reject_wrench_write_inside_pre_step_control("apply_body_force")
        self._require_state("apply_body_force")
        if not self._device_dr_supported():
            raise NotImplementedError(
                "genesis runtime interval randomization requires the exact CUDA or "
                "AMDGPU device lifecycle; CPU/host payloads fail closed"
            )
        self._tensor_device()
        ids = self._validate_torch_operand(
            "body_ids", body_ids, shape=(int(body_ids.shape[0]),), dtype_name="torch.int64"
        )
        force_tensor = self._validate_torch_operand(
            "body force", force, shape=(self._num_envs, int(ids.shape[0]), 3)
        )
        torque_tensor = (
            None
            if torque is None
            else self._validate_torch_operand(
                "body torque", torque, shape=(self._num_envs, int(ids.shape[0]), 3)
            )
        )
        self._validate_interval_tensors(
            force_tensor,
            torque_tensor,
            error=lambda name: ValueError(f"genesis body {name} contains NaN or Inf"),
        )
        expected = (self._num_envs, int(ids.shape[0]), 3)
        if tuple(force_tensor.shape) != expected:
            raise AssertionError("validated interval wrench shape mismatch")
        if self._portable_mode:
            assert self._portable_body_link_ids is not None
            assert self._portable_tensor_body_link_ids is not None
            assert self._portable_pending_body_forces is not None
            assert self._portable_pending_body_torques is not None
            assert self._portable_force_body_ids is not None
            self._validate_interval_body_ids(ids)
            native_links = self._portable_tensor_body_link_ids.index_select(0, ids)
            solver = self._scene.sim.rigid_solver
            try:
                solver.apply_links_external_force(
                    force_tensor,
                    links_idx=native_links,
                    envs_idx=self._tensor_all_rows,
                    ref="link_com",
                    local=False,
                )
                if torque_tensor is not None:
                    solver.apply_links_external_torque(
                        torque_tensor,
                        links_idx=native_links,
                        envs_idx=self._tensor_all_rows,
                        ref="link_com",
                        local=False,
                    )
                selected_bodies = ids.reshape(1, -1, 1)
                self._portable_pending_body_forces.scatter_add_(
                    1,
                    selected_bodies,
                    force_tensor,
                )
                if torque_tensor is not None:
                    self._portable_pending_body_torques.scatter_add_(
                        1,
                        selected_bodies,
                        torque_tensor,
                    )
            except BaseException:
                self._entity_faulted = True
                raise
            return
        self._validate_interval_body_ids(ids)
        solver = self._scene.sim.rigid_solver
        native_links = self._link_start + ids
        for offset in range(int(ids.shape[0])):
            # Solver-level API uses global link indices (REPORT §3.5 [8]);
            # single-entity scenes keep global == link_start + local.
            solver.apply_links_external_force(
                force_tensor[:, offset, :],
                links_idx=native_links[offset : offset + 1],
                envs_idx=self._tensor_all_rows,
            )

    def _validate_interval_body_ids(self, ids: Any) -> None:
        invalid = (ids < 0) | (ids >= self._metadata.nbody)
        if bool(invalid.any().item()):
            values = ids.detach().cpu().tolist()
            raise ValueError(f"body_ids must be in [0, {self._metadata.nbody}), got {values}")
        if self._portable_mode:
            assert self._portable_force_body_ids is not None
            assert self._portable_tensor_force_body_ids is not None
            if not bool(self._portable_tensor_force_body_ids[ids].all().item()):
                raise ValueError("genesis body ids must reference owned physical bodies")

    def _interval_operand_plane(self, op: IntervalTermOp) -> str:
        """Return the tensor plane shared by an interval op's operands."""

        operands = (op.payload, op.body_ids)
        planes = {
            "host" if operand.device.type == "cpu" else "device"
            for operand in operands
            if operand is not None and isinstance(operand, self._torch.Tensor)
        }
        if len(planes) > 1:
            raise ValueError(
                "genesis runtime interval randomization operands must share one "
                f"data plane; term {op.term!r} mixes host and device tensors"
            )
        if planes:
            return "host" if "host" in planes else "device"
        raise TypeError(
            f"genesis runtime interval randomization term {op.term!r} requires "
            "Torch tensor operands"
        )

    def _reject_interval_host_plane(self, op: IntervalTermOp) -> None:
        if self._interval_operand_plane(op) == "host":
            raise NotImplementedError(
                "genesis runtime interval randomization does not support "
                f"host-plane term: {op.term}"
            )

    def _validate_interval_tensors(
        self,
        *values: Any,
        error: Callable[[str], BaseException],
    ) -> None:
        for name, value in zip(("force", "torque"), values, strict=True):
            if value is None:
                continue
            if not bool(self._torch.isfinite(value).all().item()):
                raise error(name)

    def _cancel_body_wrenches(
        self,
        rows: np.ndarray | Any,
        *,
        body_ids: Sequence[int] | None = None,
    ) -> None:
        """Cancel unconsumed wrenches in the selected entity/body scope."""

        pending_forces = self._portable_pending_body_forces
        pending_torques = self._portable_pending_body_torques
        if pending_forces is None or pending_torques is None or rows.size == 0:
            return
        if not self._device_dr_supported():
            raise NotImplementedError(
                "genesis runtime interval wrench cancellation requires the exact "
                "CUDA or AMDGPU device lifecycle"
            )
        torch = self._torch
        self._tensor_device()
        rows_tensor = (
            torch.as_tensor(np.asarray(rows), dtype=torch.int64, device=self._device)
            if isinstance(rows, np.ndarray)
            else rows.to(device=self._device, dtype=torch.int64)
        )
        candidate_bodies = (
            torch.arange(pending_forces.shape[1], dtype=torch.int64, device=self._device)
            if body_ids is None
            else torch.as_tensor(
                np.asarray(body_ids, dtype=np.intp),
                dtype=torch.int64,
                device=self._device,
            )
        )
        candidates_tensor = candidate_bodies
        selected_forces = pending_forces.index_select(0, rows_tensor).index_select(
            1, candidates_tensor
        )
        selected_torques = pending_torques.index_select(0, rows_tensor).index_select(
            1, candidates_tensor
        )
        active = selected_forces.any(dim=2).any(dim=0) | selected_torques.any(dim=2).any(dim=0)
        if int(active.shape[0]) == 0 or not bool(active.any().item()):
            return
        selected_bodies = candidates_tensor[active]
        if self._portable_mode:
            assert self._portable_tensor_body_link_ids is not None
            native_links = self._portable_tensor_body_link_ids.index_select(0, selected_bodies)
        else:
            if not hasattr(self, "_link_start"):
                self._bind_materialized_metadata()
            native_links = self._link_start + selected_bodies
        active_bodies = active.nonzero(as_tuple=False).flatten()
        force_cancellation = -selected_forces.index_select(1, active_bodies).contiguous()
        torque_cancellation = -selected_torques.index_select(1, active_bodies).contiguous()
        solver = self._scene.sim.rigid_solver
        try:
            solver.apply_links_external_force(
                force_cancellation,
                links_idx=native_links,
                envs_idx=rows_tensor,
                ref="link_com",
                local=False,
            )
            solver.apply_links_external_torque(
                torque_cancellation,
                links_idx=native_links,
                envs_idx=rows_tensor,
                ref="link_com",
                local=False,
            )
            pending_forces[rows_tensor.unsqueeze(1), selected_bodies] = 0.0
            pending_torques[rows_tensor.unsqueeze(1), selected_bodies] = 0.0
        except BaseException:
            self._entity_faulted = True
            raise

    # ------------------------------------------------------------------ #
    # Native rendering / playback (post-build lazy viewer and camera)      #
    # ------------------------------------------------------------------ #

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
    ) -> PlayRenderPlan:
        mode = normalize_play_render_mode(play_render_mode)
        if mode == "auto":
            # The interactive viewer needs a reachable display; headless hosts
            # fall back to offscreen camera recording (isaacgym semantics).
            mode = "interactive" if playback.display_available() else "record"
        if mode == "none":
            return PlayRenderPlan(
                mode=mode,
                headless=True,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        if mode == "interactive":
            return PlayRenderPlan(
                mode=mode,
                headless=False,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        assert mode == "record"
        if play_steps is None:
            raise ValueError("genesis record playback requires a finite training.play_steps value.")
        if output_video is None:
            raise ValueError("genesis record playback requires an output video path.")
        return PlayRenderPlan(
            mode=mode,
            headless=True,
            record_video=True,
            num_steps=int(play_steps),
            output_video=output_video,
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
    ) -> None:
        """Lazily attach the Genesis viewer and/or an offscreen camera.

        Both are post-build attachments (verified on 1.3.3): the interactive
        viewer is a ``genesis.vis.viewer.Viewer`` built on the visualizer's
        shared context; capture uses a visualizer camera built on demand.
        ``spacing``/``offset_mode`` are accepted for contract parity and
        ignored: envs are laid out on the Genesis scene's own grid.  The first
        (headless, capture) pair is pinned, like the isaacgym backend.
        """
        del spacing, offset_mode
        config = (bool(headless), bool(capture))
        if self._render_config is not None:
            if self._render_config != config:
                raise RuntimeError(
                    "genesis renderer is already initialized with "
                    f"headless={self._render_config[0]}, capture={self._render_config[1]}; "
                    f"cannot reinitialize it with headless={config[0]}, capture={config[1]}"
                )
            return
        self._require_state("bind_renderer")
        self._render_config = config
        self._camera_cfg = CameraCfg.from_kwargs(camera_kwargs)
        self._camera_tracking_env_idx = (
            self._camera_cfg.cam_tracking_env_idx if self._camera_cfg.cam_tracking else None
        )
        visualizer = self._scene.visualizer
        if not headless:
            if not playback.display_available():
                raise RuntimeError(
                    "genesis interactive viewer requires a reachable display "
                    "(DISPLAY or WAYLAND_DISPLAY); select play_render_mode=record on "
                    "headless hosts."
                )
            viewer_module = importlib.import_module("genesis.vis.viewer")
            options = self._gs.options.ViewerOptions(
                res=(int(width), int(height)), run_in_thread=False
            )
            try:
                viewer = viewer_module.Viewer(options, visualizer.context)
                viewer.build(self._scene)
            except Exception as exc:
                raise RuntimeError(
                    f"genesis failed to create the interactive viewer: {type(exc).__name__}: {exc}"
                ) from exc
            # The visualizer owns no public post-build viewer setter on 1.3.3;
            # attach through its documented internals (cold render path only).
            visualizer._viewer = viewer
            visualizer.viewer_lock = viewer.lock
            pos, lookat = playback.camera_pose_from_kwargs(self._camera_cfg, self._camera_lookat())
            # #1396: the viewer's pos/lookat branch reuses its polluted
            # default _camera_up; pass the full Z-up pose matrix instead.
            viewer.set_camera_pose(pose=playback.camera_pose_matrix_z_up(pos, lookat))
            if self._camera_tracking_env_idx is not None:
                viewer.follow_entity(self._entity)
            self._viewer = viewer
        if capture:
            pos, lookat = playback.camera_pose_from_kwargs(self._camera_cfg, self._camera_lookat())
            camera = visualizer.add_camera(
                res=(int(width), int(height)),
                pos=tuple(pos),
                lookat=tuple(lookat),
                up=(0.0, 0.0, 1.0),
                model="pinhole",
                fov=self._camera_cfg.cam_fov if self._camera_cfg.cam_fov is not None else 30.0,
                aperture=2.0,
                focus_dist=None,
                spp=256,
                denoise=None,
                near=0.1,
                far=20.0,
                env_idx=None,
                debug=False,
                GUI=False,
            )
            camera.build()
            self._render_camera = camera

    def _camera_lookat(self) -> np.ndarray:
        """Static camera lookat: the env-0 root position from the host cache."""
        if self._base_link_idx is not None:
            return np.asarray(self._links_pos_cache[1][0, self._base_link_idx], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)

    def render(self) -> None:
        """Draw one interactive viewer frame (self-initializes interactive)."""
        if self._viewer is None:
            self.bind_renderer(headless=False, camera_kwargs=self._camera_cfg)
        assert self._viewer is not None
        try:
            self._scene.visualizer.update(force=False)
        except Exception as exc:
            # Genesis 1.3.3 raises its private error when the window is gone;
            # translate it at the interface boundary per the contract.
            self._raise_if_viewer_closed(exc)
            raise
        self._raise_if_viewer_closed()

    def capture_video_frame(self) -> np.ndarray:
        """Capture one offscreen RGB frame (self-initializes headless+capture)."""
        if self._render_camera is None:
            self.bind_renderer(headless=True, capture=True, camera_kwargs=self._camera_cfg)
        assert self._render_camera is not None
        if self._camera_tracking_env_idx is not None and self._base_link_idx is not None:
            lookat = np.asarray(
                self._links_pos_cache[1][self._camera_tracking_env_idx, self._base_link_idx],
                dtype=np.float64,
            )
            pos, lookat = playback.camera_pose_from_kwargs(self._camera_cfg, lookat)
            self._render_camera.set_pose(pos=tuple(pos), lookat=tuple(lookat))
        frame = self._render_camera.render()[0]
        if frame.ndim == 4:
            # Batched renderer: take env 0's frame (unbatched path returns
            # (H, W, 3) directly, verified on 1.3.3).
            frame = frame[0]
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError(
                f"genesis camera returned an unexpected frame shape {frame.shape}; "
                "expected (H, W, 3) RGB"
            )
        return np.asarray(frame, dtype=np.uint8)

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
        debug_overlay_getter: Any = None,
        on_frame: Any = None,
    ) -> str | None:
        # Native live-scene playback: no state snapshots are needed.
        del render_spacing, render_offset_mode, frame_state_getter
        if debug_overlay_getter is not None:
            raise unsupported_debug_overlay_error(self.__class__.__name__)
        if on_frame is not None:
            raise NotImplementedError(
                f"{self.__class__.__name__} renders through a native renderer and "
                "does not support on_frame callbacks"
            )
        camera_cfg = CameraCfg.from_kwargs(camera_kwargs)
        should_record_video = (
            bool(record_video) if record_video is not None else output_video is not None
        )
        should_run_headless = bool(headless) if headless is not None else should_record_video
        try:
            return playback.run_genesis_playback(
                backend=self,
                env=env,
                initialize=initialize,
                step=step,
                num_steps=num_steps,
                output_video=output_video,
                headless=should_run_headless,
                record_video=should_record_video,
                camera_kwargs=camera_cfg,
            )
        except RenderClosedError:
            if not should_run_headless and not should_record_video:
                logger.info("Render window closed.")
                return None
            raise

    # ------------------------------------------------------------------ #
    # Physics-state playback contract (detached MuJoCo replay)            #
    # ------------------------------------------------------------------ #

    def get_play_capabilities(self) -> PlayCapabilities:
        # The native interactive renderer and video capture path is unchanged;
        # physics-state playback adds the detached MuJoCo replay contract.
        return PlayCapabilities(
            supports_native_interactive_renderer=True,
            supports_physics_state_playback=True,
            supports_native_video_capture=True,
        )

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        """Return the ``[time, qpos, qvel]`` snapshot layout (no mocap tail yet)."""
        return PhysicsStateLayout(nq=int(self._metadata.nq), nv=int(self._metadata.nv))

    def get_physics_state(self) -> np.ndarray:
        """Assemble contract ``[time, qpos, qvel]`` rows in MJCF order.

        The host caches already hold the public layout: whole-MJCF scenes are
        validated against the source MJCF joint order at materialize time
        (:meth:`_validate_non_portable_joint_order`) and portable caches are
        scattered into the composed-scene column order; Genesis free-base and
        ball-joint quaternions are natively wxyz, matching MuJoCo.  The time
        column is the backend accumulator advanced by ``nsteps * sim_dt`` on
        every public step path and zeroed on state resets.
        """
        self._require_state("get_physics_state")
        layout = self.get_physics_state_layout()
        out = np.empty((self._num_envs, layout.state_width), dtype=np.float32)
        out[:, 0] = self._time_cache
        out[:, 1 : 1 + layout.nq] = self._qpos_cache[1]
        out[:, 1 + layout.nq :] = self._qvel_cache[1]
        return out

    def set_physics_state(self, state: np.ndarray) -> None:
        """Restore a ``get_physics_state`` snapshot through the set_state path."""
        layout = self.get_physics_state_layout()
        state_array = np.asarray(state, dtype=np.float32)
        expected = (self._num_envs, layout.state_width)
        if state_array.shape != expected:
            raise ValueError(
                "genesis physics snapshot must use [time, qpos, qvel] layout with shape "
                f"{expected}, got {state_array.shape}"
            )
        parts = layout.split_state(state_array)
        # The split columns are strided views; the native set_state path hands
        # its inputs to torch batch writers that expect contiguous rows.
        self._host_set_state(
            np.arange(self._num_envs, dtype=np.intp),
            np.ascontiguousarray(parts.qpos),
            np.ascontiguousarray(parts.qvel),
        )
        # set_state restarts the playback clock for its rows; the snapshot's
        # time column is authoritative for the restore.
        self._time_cache[...] = parts.time

    def get_playback_model(self, env_index: int | None = None) -> str:
        """Return the MJCF file path used by detached MuJoCo playback.

        Whole-MJCF scenes replay through their (fragment-expanded)
        construction source and portable scenes through the composed MJCF.
        Portable fixed-variant scenes with more than one materialized source
        follow the Drake/Motrix contract: an explicit ``env_index`` is
        required and the row's assigned variant scene file is returned.
        """
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= self._num_envs:
                raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
        if not self._portable_mode:
            return self._metadata.source_model_file
        self._require_state("get_playback_model")
        composed = self._composed_scene
        variant_plan = None if composed is None else composed.variant_plan
        if variant_plan is not None and len(variant_plan.variants) > 1:
            if env_index is None:
                raise ValueError("genesis fixed-variant playback requires an explicit env_index")
            assert self._variant_assignment is not None
            variant = int(self._variant_assignment[int(env_index)])
            return str(variant_plan.variants[variant].model_file)
        model_file = self.get_scene_model_file()
        if model_file is None:
            raise RuntimeError("genesis portable playback requires a composed scene")
        return str(model_file)

    # ------------------------------------------------------------------ #
    # Host getters: cache views only, never direct device transfers       #
    # ------------------------------------------------------------------ #

    def _require_free_root(self, operation: str) -> None:
        self._require_state(operation)
        if self._root_qpos_dim != 7 or self._root_qvel_dim != 6:
            raise NotImplementedError(
                f"{operation} requires a free root joint; genesis host profile is "
                "currently validated only for floating-base layouts."
            )

    def _host_get_base_pos(self) -> np.ndarray:
        self._require_free_root("get_base_pos")
        return self._links_pos_cache[1][:, self._base_link_idx, :]

    def _host_get_base_quat(self) -> np.ndarray:
        self._require_free_root("get_base_quat")
        return self._links_quat_cache[1][:, self._base_link_idx, :]

    def _host_get_base_lin_vel(self) -> np.ndarray:
        self._require_free_root("get_base_lin_vel")
        if self._portable_mode:
            layout = self.get_root_state_layout(self._base_name or "")
            return self._qvel_cache[1][:, list(layout.qvel_indices[:3])]
        # qvel[0:3] is the root linear velocity in world coordinates and stays
        # valid immediately after set_state (REPORT §5.6).
        return self._qvel_cache[1][:, 0:3]

    def _host_get_base_ang_vel(self) -> np.ndarray:
        self._require_free_root("get_base_ang_vel")
        if self._portable_mode:
            layout = self.get_root_state_layout(self._base_name or "")
            return np_math.np_quat_apply(
                self._host_get_base_quat(),
                self._qvel_cache[1][:, list(layout.qvel_indices[3:6])],
            )
        # qvel[3:6] is body-frame angular velocity; the contract wants world
        # frame.  Deriving it from qvel keeps the value fresh after reset
        # (genesis link velocity getters only refresh across a step barrier,
        # REPORT §5.6); it equals get_links_ang(root) after a step.
        return np_math.np_quat_apply(self._host_get_base_quat(), self._qvel_cache[1][:, 3:6])

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_pos_w")
        return self._links_pos_cache[1][:, np.asarray(body_ids, dtype=np.intp), :]

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_quat_w")
        return self._links_quat_cache[1][:, np.asarray(body_ids, dtype=np.intp), :]

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_lin_vel_w")
        return self._links_vel_cache[1][:, np.asarray(body_ids, dtype=np.intp), :]

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_state("get_body_ang_vel_w")
        return self._links_ang_cache[1][:, np.asarray(body_ids, dtype=np.intp), :]

    def _host_read_sensor(self, name: str) -> np.ndarray:
        self._require_state(f"get_sensor_data({name!r})")
        try:
            address, dimension = self._sensor_slots[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._sensor_slots))
            raise ValueError(f"Sensor {name!r} not found; available: {available}") from exc
        return self._sensor_cache[:, address : address + dimension]

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Callable[[], np.ndarray]:
        """Capture numeric host-cache slots for a zero-metadata hot-path view."""
        slots = tuple(self._sensor_slots[name] for name in names)

        def read() -> np.ndarray:
            values = [
                self._sensor_cache[:, address : address + dimension] for address, dimension in slots
            ]
            return np.concatenate(values, axis=1)

        return read

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def _cleanup_materialization_resources(self) -> None:
        """Release all cold-path materialization resources owned by this backend."""

        composed = self._composed_scene
        self._composed_scene = None
        if composed is not None:
            try:
                composed.close()
            except Exception:
                logger.warning(
                    "failed to clean up composed Genesis scene resources",
                    exc_info=True,
                )

        portable_sources = self._portable_sources
        self._portable_sources = None
        if portable_sources is not None:
            try:
                portable_sources.cleanup_handle.cleanup()
            except Exception:
                logger.warning(
                    "failed to clean up portable Genesis entity sources",
                    exc_info=True,
                )

        scene_cleanup = self._scene_cleanup_handle
        self._scene_cleanup_handle = None
        if scene_cleanup is not None:
            try:
                scene_cleanup.cleanup()
            except Exception:
                logger.warning(
                    "failed to clean up host Genesis scene resources",
                    exc_info=True,
                )

    def close(self) -> None:
        """End the process-wide Genesis session; re-init afterwards fails closed."""
        if self._closed:
            return
        self._closed = True
        if self._viewer is not None:
            try:
                self._viewer.stop()
            except Exception:  # viewer teardown must not mask session cleanup
                logger.debug("genesis viewer stop failed during close", exc_info=True)
            self._viewer = None
        try:
            materialization.destroy_genesis_session(self._deps)
        finally:
            self._cleanup_materialization_resources()
