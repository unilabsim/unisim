import logging
import os
import time
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

if TYPE_CHECKING:
    # Type-only: motrixsim ships pyi stubs since 0.10.1, so pyright checks the
    # fused-read signature when the SDK is present while mypy resolves the
    # optional dependency as Any; runtime never executes this import.
    from motrixsim import SceneData, SceneModel

    from unisim.capabilities.inspection import ImportReport
    from unisim.perception.descriptors import SiteFrameDescription
    from unisim.perception.ray_query import RayCollisionDescription, RaySceneDescription

from unisim.dr._host import interval_payload_to_host, reset_payload_to_host_dict
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
    RESET_TERM_BASE_COM,
    RESET_TERM_BASE_MASS,
    RESET_TERM_BODY_INERTIA,
    RESET_TERM_BODY_IPOS,
    RESET_TERM_BODY_IQUAT,
    RESET_TERM_BODY_MASS,
    RESET_TERM_DOF_ARMATURE,
    RESET_TERM_DOF_FRICTIONLOSS,
    RESET_TERM_GEOM_FRICTION,
    RESET_TERM_GEOM_SIZE,
    RESET_TERM_GRAVITY,
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    FixedVariantLayout,
    IntervalTermOp,
    TensorIntervalPayload,
    TensorResetRandomizationPayload,
    require_op_body_ids,
    validate_tensor_reset_payload,
)
from unisim.perception.descriptors import select_body_names
from unisim.scene import SceneCfg, require_scene_composition_support
from unisim.scene.entity_state import (
    entity_state_snapshot,
    prepare_scene_reset,
    selected_state_rows,
)
from unisim.scene.layout import BoundSceneReset, CompiledSceneLayout
from unisim.utils.math import np_quat_apply_inverse

try:
    import motrixsim as mtx
    from motrixsim.render import RenderApp, RenderSettings
    from motrixsim.render import RenderClosedError as _MotrixRenderClosedError

    MOTRIX_AVAILABLE = True
except ImportError:
    MOTRIX_AVAILABLE = False
    # No motrixsim in this process: the placeholders stay None and every
    # consumer is gated behind MOTRIX_AVAILABLE (the factory raises before
    # construction), while the ``except _MotrixRenderClosedError`` clauses
    # below never match, which is correct because the renderer cannot exist
    # without the package.  The Any cast keeps the names bound for type
    # checkers without changing runtime behavior.
    mtx = cast(Any, None)
    RenderApp = cast(Any, None)
    RenderSettings = cast(Any, None)
    _MotrixRenderClosedError = ()

from ..base import (
    BodyPairContactBatch,
    BodyPoseSource,
    CameraCfg,
    HeightScanner,
    HostBridgeTransferPlan,
    PhysicsStateLayout,
    PlayCapabilities,
    PlayRenderPlan,
    PublicStateWidths,
    RenderClosedError,
    RootStateLayout,
    SensorCategory,
    SimBackend,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TerrainSpawnData,
    _aggregate_body_pair_contact_records,
    normalize_play_render_mode,
    unsupported_debug_overlay_error,
)
from ..body_pose import BodyPoseRows, identity_pose
from ..ray_scene import ray_site_frames_from_mujoco_model
from ..reset_impact import ResetImpactIndex, bind_reset_impacts
from .camera import (
    TrackingCamera,
    render_offsets,
    resolve_system_camera_view,
    tracking_camera_lookat,
)
from .playback import run_motrix_playback
from .ray_scene import (
    motrix_geometry_limits,
    ray_collision_from_motrix_scene,
    ray_scene_from_motrix_scene,
)
from .reset_writes import (
    MotrixResetWriteProgram,
    ScalarJointAndContactWrites,
    build_reset_write_program,
    stage_reset_randomization,
)
from .scene import _read_joint_actuator_force_sensor

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _interval_push_force_host(payload: Any) -> np.ndarray:
    """Convert a producer-sampled push payload to a host NumPy force table.

    The producer owns random generation; the op carries a full-width
    ``(num_envs, 3)`` Torch tensor or a :class:`TensorIntervalPayload` whose
    ``push_force`` holds that table. A missing payload fails closed.
    """
    if isinstance(payload, TensorIntervalPayload):
        payload = payload.push_force
    if payload is None:
        raise ValueError("interval term 'push' requires a producer-sampled payload")
    return interval_payload_to_host(payload)


def _require_not_none(value: T | None, error_message: str) -> T:
    if value is None:
        raise ValueError(error_message)
    return value


def _index_model_geoms(model: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """Index a built model's geoms by name and by (link name, definition ordinal)."""

    native_by_name: dict[str, Any] = {}
    native_by_link_ordinal: dict[str, list[Any]] = {}
    for geom in model.geoms:
        link = getattr(geom, "link", None)
        link_name = "" if link is None else str(link.name)
        handles = native_by_link_ordinal.setdefault(link_name, [])
        if getattr(geom, "name", None):
            native_by_name.setdefault(str(geom.name), geom)
        handles.append(geom)
    return native_by_name, native_by_link_ordinal


def resolve_public_model_geom(model: Any, local_name: str, entity_name: str) -> Any:
    """Resolve a public-layout geom name against a built Motrix model.

    Named geoms resolve by exact native name; layout-synthesized
    ``body::geomN`` names resolve by (link, definition-order ordinal), which
    also covers native geoms that have no name at all (upstream
    ``motrixsim#22``).
    """

    from .scene import resolve_native_geom_handle

    native_by_name, native_by_link_ordinal = _index_model_geoms(model)
    return resolve_native_geom_handle(
        local_name,
        entity_name,
        native_by_name=native_by_name,
        native_by_link_ordinal=native_by_link_ordinal,
        native_geom_name=lambda native: getattr(native, "name", None),
    )


def _first_scalar(value: Any) -> float:
    arr = np.asarray(value, dtype=np.float32)
    return float(arr.reshape(-1)[0])


def _inertia_tensor_rows(components: np.ndarray) -> np.ndarray:
    """Expand MotrixSim ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` rows to (..., 3, 3)."""
    rows = np.asarray(components, dtype=np.float64)
    ixx, iyy, izz = rows[..., 0], rows[..., 1], rows[..., 2]
    ixy, ixz, iyz = rows[..., 3], rows[..., 4], rows[..., 5]
    return np.stack(
        [
            np.stack([ixx, ixy, ixz], axis=-1),
            np.stack([ixy, iyy, iyz], axis=-1),
            np.stack([ixz, iyz, izz], axis=-1),
        ],
        axis=-2,
    )


def _quat_wxyz_from_matrix(matrices: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to public ``wxyz`` quaternions.

    Shepperd's four-branch selection vectorized over the leading dimensions:
    each branch scales its full numerator row (with the branch scale in the
    pivot slot) by ``1 / (2 sqrt(scale))``, so the pivot component becomes
    ``sqrt(scale) / 2`` and the result is unit norm.
    """
    m = np.asarray(matrices, dtype=np.float64)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    scales = np.stack(
        [
            1.0 + trace,
            1.0 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
            1.0 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
            1.0 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
        ],
        axis=-1,
    )  # (..., 4)
    numerators = np.stack(
        [
            np.stack(
                [
                    1.0 + trace,
                    m[..., 2, 1] - m[..., 1, 2],
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] - m[..., 0, 1],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    m[..., 2, 1] - m[..., 1, 2],
                    1.0 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                    m[..., 0, 1] + m[..., 1, 0],
                    m[..., 0, 2] + m[..., 2, 0],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 0, 1] + m[..., 1, 0],
                    1.0 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                    m[..., 1, 2] + m[..., 2, 1],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    m[..., 1, 0] - m[..., 0, 1],
                    m[..., 0, 2] + m[..., 2, 0],
                    m[..., 1, 2] + m[..., 2, 1],
                    1.0 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2],
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )  # (..., 4, 4)
    branch = np.argmax(scales, axis=-1)  # (...,)
    chosen = np.take_along_axis(numerators, branch[..., None, None], axis=-2)[..., 0, :]
    chosen_scale = np.take_along_axis(scales, branch[..., None], axis=-1)[..., 0:1]
    quat = chosen / (2.0 * np.sqrt(np.maximum(chosen_scale, np.finfo(np.float64).tiny)))
    return quat.astype(np.float32)


def _principal_inertia_rows(components: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` rows into principal form.

    Returns ``(moments, axes_wxyz)``: ascending principal moments and the
    ``wxyz`` quaternion rotating principal-frame vectors into the link frame
    (MotrixSim's ``I = R diag(m) R.T`` with ``R`` built from eigenvector
    columns).  The eigenbasis is canonicalized into a proper rotation
    (positive determinant, largest-magnitude entry of each column positive) so
    the decomposition is deterministic for a given tensor.
    """
    moments, vectors = np.linalg.eigh(_inertia_tensor_rows(components))
    lead = np.argmax(np.abs(vectors), axis=-2)  # (..., 3) row of each column's max-abs entry
    lead_values = np.take_along_axis(vectors, lead[..., None, :], axis=-2)[..., 0, :]
    signs = np.where(lead_values < 0.0, -1.0, 1.0)
    vectors = vectors * signs[..., None, :]
    # ``eigh`` yields an orthonormal basis; repair reflections by flipping the
    # last column *after* sign canonicalization, which leaves
    # ``V diag(m) V.T`` unchanged while restoring a proper rotation.
    reflections = np.linalg.det(vectors) < 0.0
    if np.any(reflections):
        column_signs = np.where(reflections[..., None], np.array([1.0, 1.0, -1.0]), np.ones((3,)))
        vectors = vectors * column_signs[..., None, :]
    return (moments.astype(np.float32), _quat_wxyz_from_matrix(vectors))


def _validate_motrix_cpu_ids(cpu_ids: Any) -> tuple[int, ...]:
    """Validate an explicit Motrix worker CPU block on the cold path.

    Mirrors the MuJoCo ``BatchEnvPool`` affinity contract: ``cpu_ids[i]``
    pins MotrixSim worker thread ``i`` (modulo the worker count), so entries
    must be non-empty, unique, non-negative integers, and available to this
    process.
    """
    if cpu_ids is None:
        return ()
    if isinstance(cpu_ids, (str, bytes)):
        raise TypeError("cpu_ids must be a sequence of integer CPU ids")
    entries = list(cpu_ids)
    if not entries:
        raise ValueError("cpu_ids must be non-empty")
    ids: list[int] = []
    for cpu_id in entries:
        if isinstance(cpu_id, bool) or not isinstance(cpu_id, (int, np.integer)):
            raise ValueError(f"cpu_ids entries must be non-negative integers, got {cpu_id!r}")
        cpu_id = int(cpu_id)
        if cpu_id < 0:
            raise ValueError(f"cpu_ids entries must be non-negative integers, got {cpu_id!r}")
        ids.append(cpu_id)
    if len(set(ids)) != len(ids):
        raise ValueError(f"cpu_ids entries must be unique, got {ids!r}")
    available = getattr(os, "sched_getaffinity", None)
    if available is not None:
        missing = sorted(set(ids) - available(0))
        if missing:
            raise ValueError(
                f"cpu_ids entries {missing} are not available to this process "
                f"(sched_getaffinity={sorted(available(0))})"
            )
    return tuple(ids)


def _configure_motrix_worker_affinity(cpu_ids: Sequence[int] | None) -> tuple[int, ...] | None:
    """Initialize MotrixSim's shared worker pool with explicit core pinning.

    Cold path only: must run before the first MotrixSim model load, because
    the shared pool is created once per process (the first step otherwise
    lazy-creates it with the default one-worker-per-CPU policy). ``None``
    leaves the default policy untouched. A pool that another backend in this
    process already initialized keeps its mapping; the conflict degrades to a
    warning instead of failing env construction.
    """
    ids = _validate_motrix_cpu_ids(cpu_ids)
    if not ids:
        return None
    try:
        mtx.init_thread_pool(core_ids=list(ids))
    except RuntimeError as exc:
        warnings.warn(
            f"MotrixSim shared worker pool was already initialized in this process; "
            f"cpu_ids={list(ids)} was not applied: {exc}",
            stacklevel=2,
        )
    return ids


def _contiguous_slice(indices: np.ndarray) -> slice | None:
    if indices.size == 0:
        return None
    start = int(indices[0])
    stop = start + int(indices.size)
    if np.array_equal(indices, np.arange(start, stop, dtype=indices.dtype)):
        return slice(start, stop)
    return None


def _resolve_portable_native_name(model: Any, local_name: str) -> str:
    """Resolve a model-file local name against one uniquely namespaced Motrix link."""
    if "/" in local_name:
        return local_name
    matches = [str(link.name) for link in model.links if str(link.name).endswith("/" + local_name)]
    if len(matches) != 1:
        raise ValueError(f"portable Motrix body {local_name!r} matched {len(matches)} native links")
    return matches[0]


def _resolve_portable_layout_name(layout: CompiledSceneLayout, local_name: str) -> str:
    """Resolve a configured local body against one public entity body."""
    if "/" in local_name:
        for entity in layout.entities:
            if local_name in {f"{entity.name}/{body_name}" for body_name in entity.body_names}:
                return local_name
        raise ValueError(f"portable Motrix body {local_name!r} is not in the public layout")
    matches = [
        f"{entity.name}/{body_name}"
        for entity in layout.entities
        for body_name in entity.body_names
        if body_name == local_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"portable Motrix body {local_name!r} matched {len(matches)} public bodies"
        )
    return matches[0]


@dataclass
class _MotrixSceneContext:
    model: Any
    sensor_names: tuple[str, ...]
    model_file: str = ""
    frame_quat_sensor_names: tuple[str, ...] = ()
    terrain_origins: np.ndarray | None = None
    terrain_surface_sampler: object | None = None
    cleanup_handle: object | None = None
    world: Any = None
    sensor_categories: Mapping[str, str] | None = None
    joint_actuator_force_sensors: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    solver_type: str | None = None


@dataclass
class _MotrixPortableBinding:
    """Audited native mappings and construction defaults for one source."""

    links_by_id: dict[int, Any]
    geoms_by_id: dict[int, Any]
    joints_by_public_dof: dict[int, Any]
    kinematic_mocaps: dict[int, Any]
    public_to_native_body: np.ndarray
    public_to_native_geom: np.ndarray
    default_body_mass: np.ndarray
    default_body_ipos: np.ndarray
    default_dof_armature: np.ndarray
    default_dof_frictionloss: np.ndarray
    default_geom_sizes: np.ndarray
    default_actuator_kp: np.ndarray
    default_actuator_kd: np.ndarray
    default_geom_friction: np.ndarray


@dataclass(frozen=True)
class _MotrixFreeRootForceBinding:
    """One free root's public qvel columns and native body identity."""

    qvel_indices: tuple[int, ...]
    body_id: int


@dataclass
class _MotrixPortableRuntime:
    """One immutable variant context and its assigned public rows."""

    variant: int
    rows: np.ndarray
    model: Any
    data: Any
    sensor_names: tuple[str, ...]
    binding: _MotrixPortableBinding
    default_controls: np.ndarray
    found_contact_geom_pairs: dict[str, tuple[int, int]] = field(default_factory=dict)
    mesh_variant_geoms: tuple[Any, ...] = ()
    world: Any = None
    joint_actuator_force_sensors: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)

    def local_rows(self, public_rows: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.rows, public_rows)


@dataclass(frozen=True)
class _MotrixPortableResetRandomization:
    """Prevalidated public reset values ready for per-variant submission."""

    body_mass: np.ndarray | None
    body_ipos: np.ndarray | None
    dof_armature: np.ndarray | None
    dof_frictionloss: np.ndarray | None
    geom_friction: np.ndarray | None
    gravity: np.ndarray | None
    kp: np.ndarray | None
    kd: np.ndarray | None


@dataclass(frozen=True)
class _MotrixUniformMeshVariantPlan:
    """Native mesh-set candidates and public geom bindings."""

    mesh_variant_sets: dict[str, tuple[str, ...]]
    geom_variant_sets: dict[str, str]


@dataclass
class _MotrixTerrainScanner(HeightScanner):
    scanner: Any
    data: Any
    out: np.ndarray

    def scan(self) -> np.ndarray:
        heights = np.asarray(self.scanner.scan(self.data, out=self.out))
        if heights.shape != self.out.shape:
            raise ValueError(
                f"Motrix TerrainScanner.scan returned shape {heights.shape}, "
                f"expected {self.out.shape}"
            )
        return heights


@dataclass(frozen=True)
class _MotrixSourceSensorContract:
    """One common-compiled source sensor and its expected Motrix identity."""

    identity: tuple[Any, ...]
    dimension: int
    sensor_kind: str
    site_name: str | None = None
    site_identity: (
        tuple[str, tuple[float, float, float], tuple[float, float, float, float]] | None
    ) = None


def _build_motrix_scene_context(
    scene: SceneCfg,
    *,
    add_body_sensors: bool,
    base_name: str,
) -> _MotrixSceneContext:
    from unisim.backend.motrix.scene import (
        materialize_hfield_attached_scene_with_sensor_inventory,
        materialize_scene_with_sensor_inventory,
    )

    if scene is None:
        raise ValueError("SceneCfg must be provided")
    if not scene.model_file:
        raise ValueError("SceneCfg.model_file must be provided")

    if scene.terrain is None:
        materialized = materialize_scene_with_sensor_inventory(
            model_file=scene.model_file,
            fragment_files=scene.fragment_files,
            add_body_sensors=add_body_sensors,
            base_name=base_name,
        )
        model, inventory, world = materialized
        return _MotrixSceneContext(
            model=model,
            sensor_names=inventory.names,
            model_file=str(scene.model_file),
            frame_quat_sensor_names=tuple(
                identity.name
                for identity in inventory.frame_identities
                if str(identity.sensor_type) == "FrameSensorType.FrameQuat"
            ),
            world=world,
            sensor_categories=dict(inventory.categories or {}),
            joint_actuator_force_sensors=inventory.joint_actuator_force_sensors,
            solver_type=str(world.simulate_option.solver_type).removeprefix("SolverType."),
        )

    if scene.terrain.generator is None:
        raise ValueError("SceneCfg.terrain.generator must be configured for terrain scenes")

    (
        model,
        terrain_origins,
        terrain_surface_sampler,
        inventory,
        world,
    ) = materialize_hfield_attached_scene_with_sensor_inventory(
        model_file=scene.model_file,
        terrain_cfg=scene.terrain.generator,
        fragment_files=scene.fragment_files,
        hfield_name=scene.terrain.hfield_name,
        geom_name=scene.terrain.geom_name or "floor",
        add_body_sensors=add_body_sensors,
        base_name=base_name,
        return_surface_sampler=True,
    )
    return _MotrixSceneContext(
        model=model,
        sensor_names=inventory.names,
        model_file=str(scene.model_file),
        frame_quat_sensor_names=tuple(
            identity.name
            for identity in inventory.frame_identities
            if str(identity.sensor_type) == "FrameSensorType.FrameQuat"
        ),
        terrain_origins=terrain_origins,
        terrain_surface_sampler=terrain_surface_sampler,
        world=world,
        sensor_categories=dict(inventory.categories or {}),
        joint_actuator_force_sensors=inventory.joint_actuator_force_sensors,
        solver_type=str(world.simulate_option.solver_type).removeprefix("SolverType."),
    )


class MotrixBackend(SimBackend):
    """MotrixSim backend implementation."""

    _composed_scene: Any
    _data: Any
    _entity_layout: CompiledSceneLayout | None
    _frame_quat_sensor_names: frozenset[str]
    _model: Any
    _portable_default_body_ipos: np.ndarray
    _portable_default_body_mass: np.ndarray
    _portable_default_dof_armature: np.ndarray
    _portable_default_dof_frictionloss: np.ndarray
    _portable_default_qpos: np.ndarray
    _portable_default_qvel: np.ndarray
    _portable_default_roots: np.ndarray
    _portable_faulted: bool
    _portable_mode: bool
    _portable_public_to_native_body: np.ndarray
    _portable_public_to_native_geom: np.ndarray
    _portable_pending_body_forces: dict[int, np.ndarray]
    _portable_pending_body_torques: dict[int, np.ndarray]
    _portable_reset_impacts: ResetImpactIndex
    _portable_runtimes: tuple[_MotrixPortableRuntime, ...]
    _portable_variant_assignment: np.ndarray | None
    _portable_variant_geom_sizes: np.ndarray | None
    _portable_variant_model_files: tuple[str, ...]
    _portable_uniform_mesh_variants: bool
    _scene_model_file: str
    _sensor_widths: dict[str, int]
    _sim_dt: float
    _supports_link_mass_override: bool
    _supports_link_com_override: bool
    _supports_link_inertia_override: bool
    _supports_joint_armature_override: bool
    _supports_joint_frictionloss_override: bool
    _supports_geom_size_override: bool
    _geom_size_override_ids: tuple[int, ...]
    _geom_size_widths: dict[int, int]
    _geom_size_required: np.ndarray
    _default_geom_size: np.ndarray
    _default_dof_armature: np.ndarray
    _default_dof_frictionloss: np.ndarray
    _default_body_inertia: np.ndarray
    _default_body_iquat: np.ndarray
    _whole_model_default_body_inertia: np.ndarray
    _whole_model_default_body_iquat: np.ndarray
    _joints_by_native_dof: dict[int, Any]
    _portable_default_actuator_kp: np.ndarray
    _portable_default_actuator_kd: np.ndarray
    _portable_default_gravity: np.ndarray
    _time_view: np.ndarray
    _closed: bool
    _cpu_ids: tuple[int, ...] | None
    _host_bridge_plans: weakref.WeakSet[Any]
    _direct_host_bridge_plan: Any | None

    @staticmethod
    def _geom_native_size_width(geom: Any) -> int | None:
        """Return the native per-geom override width, or ``None`` when unsupported."""
        if isinstance(geom, mtx.GeomSphere):
            return 1
        if isinstance(geom, (mtx.GeomCapsule, mtx.GeomCylinder)):
            return 2
        if isinstance(geom, (mtx.GeomCuboid, mtx.GeomEllipsoid)):
            return 3
        return None

    @staticmethod
    def _prepare_uniform_mesh_variant_plan(
        composed: Any,
        scene: SceneCfg,
    ) -> _MotrixUniformMeshVariantPlan:
        """Audit and bind complete uniform-public mesh slots.

        Motrix's native variant sets intentionally cover only mesh identity in
        this profile. Other native physical or material fields must stay equal
        because one compiled SceneModel serves every assigned row.
        """

        import mujoco

        binding = scene.entity_variant
        if binding is None or composed.variant_plan is None:
            raise RuntimeError("uniform Motrix mesh variants require a compiled variant plan")
        physical = {entity.mirror_of or entity.name: entity for entity in scene.entity_assets}
        affected_entities = tuple(
            entity
            for entity in scene.entity_assets
            if physical[entity.mirror_of or entity.name].name == binding.target_entity
        )
        affected_names = frozenset(entity.name for entity in affected_entities)
        layout = composed.layout
        affected_geoms = {
            f"{entity.name}/{geom.name}": entity.geoms.index(geom)
            for entity in layout.entities
            if entity.name in affected_names
            for geom in entity.geoms
        }

        def geom_id(model: Any, name: str) -> int:
            value = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            if value < 0:
                raise NotImplementedError(
                    "Motrix uniform-public mesh variants require every optional mesh slot "
                    f"to be present; {name!r} is absent"
                )
            return value

        canonical_file = Path(composed.model_file).resolve()
        variant_files = tuple(
            Path(item.model_file).resolve() for item in composed.variant_plan.variants
        )
        canonical_indices = [
            index for index, path in enumerate(variant_files) if path == canonical_file
        ]
        if len(canonical_indices) != 1:
            raise RuntimeError("compiled uniform variant canonical source is ambiguous")
        models = tuple(mujoco.MjModel.from_xml_path(str(path)) for path in variant_files)
        canonical_model = models[canonical_indices[0]]
        affected_geoms = {
            geom_name: native_geom_id
            for geom_name, native_geom_id in (
                (geom_name, geom_id(canonical_model, geom_name)) for geom_name in affected_geoms
            )
            if int(canonical_model.geom_type[native_geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH)
        }
        mesh_names = {
            str(canonical_model.mesh(index).name) for index in range(canonical_model.nmesh)
        }
        mesh_variant_sets: dict[str, tuple[str, ...]] = {}
        geom_variant_sets: dict[str, str] = {}
        variant_mesh_ids: list[dict[str, str]] = []

        for variant, model in enumerate(models):
            slot_meshes: dict[str, str] = {}
            for geom_name in affected_geoms:
                gid = geom_id(model, geom_name)
                if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                    raise RuntimeError(
                        f"Motrix uniform-public geom {geom_name!r} is not a native mesh"
                    )
                mesh_id = int(model.geom_dataid[gid])
                mesh_name = str(model.mesh(mesh_id).name)
                if mesh_name not in mesh_names:
                    raise RuntimeError(
                        f"Motrix uniform-public mesh {mesh_name!r} is absent from the catalog"
                    )
                slot_meshes[geom_name] = mesh_name
            variant_mesh_ids.append(slot_meshes)

        for public_geom_id, geom_name in enumerate(affected_geoms):
            candidates = tuple(slot[geom_name] for slot in variant_mesh_ids)
            if not candidates or len(set(candidates)) != len(candidates):
                raise RuntimeError(
                    f"Motrix uniform-public geom {geom_name!r} requires stable distinct meshes"
                )
            set_name = f"__unisim_mesh_variant_{public_geom_id}"
            mesh_variant_sets[set_name] = candidates
            geom_variant_sets[geom_name] = set_name

        canonical_mesh_geoms = {geom_id(canonical_model, name) for name in affected_geoms}
        invariant_fields = (
            "dof_damping",
            "dof_armature",
            "dof_frictionloss",
            "jnt_range",
            "jnt_stiffness",
            "jnt_margin",
            "jnt_solref",
            "jnt_solimp",
            "actuator_ctrlrange",
            "actuator_gainprm",
            "actuator_biasprm",
            "geom_type",
            "geom_bodyid",
            "geom_group",
            "geom_contype",
            "geom_conaffinity",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
            "geom_margin",
            "geom_gap",
            "geom_matid",
            "geom_rgba",
        )
        for variant, model in enumerate(models):
            if variant == canonical_indices[0]:
                continue
            for property_name in invariant_fields:
                actual = np.asarray(getattr(model, property_name))
                expected = np.asarray(getattr(canonical_model, property_name))
                if actual.shape != expected.shape or not np.array_equal(actual, expected):
                    raise NotImplementedError(
                        "Motrix uniform-public mesh variants require identical "
                        f"non-mesh identity, but {property_name} differs in variant {variant}"
                    )
            for property_name in ("body_mass", "body_ipos", "body_iquat", "body_inertia"):
                actual = np.asarray(getattr(model, property_name))
                expected = np.asarray(getattr(canonical_model, property_name))
                if actual.shape != expected.shape or not np.array_equal(actual, expected):
                    raise NotImplementedError(
                        "Motrix uniform-public mesh variants require identical "
                        f"body {property_name}, but variant {variant} differs"
                    )
            for gid in range(int(model.ngeom)):
                if gid in canonical_mesh_geoms:
                    continue
                if int(model.geom_dataid[gid]) != int(canonical_model.geom_dataid[gid]):
                    raise NotImplementedError(
                        "Motrix uniform-public mesh variants may change only affected mesh slots"
                    )
                if not np.array_equal(
                    np.asarray(model.geom_size[gid]), np.asarray(canonical_model.geom_size[gid])
                ):
                    raise NotImplementedError(
                        "Motrix uniform-public mesh variants require unchanged geometry sizes"
                    )

        return _MotrixUniformMeshVariantPlan(
            mesh_variant_sets=mesh_variant_sets,
            geom_variant_sets=geom_variant_sets,
        )

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        base_name: str = "base",
        np_dtype=np.float32,
        add_body_sensors: bool = False,
        max_iterations: int | None = None,
        push_body_name: str | None = None,
        cpu_ids: Sequence[int] | None = None,
    ):
        portable_mode = bool(scene.entity_assets)
        whole_model_variant_mode = scene.fixed_variant_plan is not None
        if portable_mode:
            if scene.entity_variant is not None and (
                scene.entity_variant.plan.layout
                not in {
                    FixedVariantLayout.SAME_LAYOUT,
                    FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
                }
            ):
                raise NotImplementedError(
                    "Motrix portable entity scenes support only same_layout and "
                    "uniform_public_layout fixed variants"
                )
            if any(
                entity.root_mode == "kinematic" and entity.mirror_of is None
                for entity in scene.entity_assets
            ):
                raise NotImplementedError(
                    "Motrix portable entity scenes do not support physical kinematic entities"
                )
            if scene.terrain is not None:
                raise NotImplementedError(
                    "Motrix portable entity scenes do not support generated terrain"
                )
        require_scene_composition_support(scene, "motrix")
        if not MOTRIX_AVAILABLE:
            raise ImportError("motrixsim not available")

        # Must precede every model load: MotrixSim's shared worker pool is
        # created once per process and the first load/step lazy-creates it.
        self._cpu_ids = _configure_motrix_worker_affinity(cpu_ids)

        self._portable_mode = portable_mode
        self._whole_model_variant_mode = whole_model_variant_mode
        self._whole_model_runtimes: tuple[Any, ...] = ()
        self._frame_quat_sensor_names = frozenset()
        self._sensor_widths = {}
        self._body_pair_contact_plans: dict[str, int] = {}
        self._body_pair_contact_batches: dict[tuple[str, ...], BodyPairContactBatch] = {}
        self._refreshed_sensor_values: dict[str, np.ndarray] = {}
        self._refreshed_sensor_rows = np.zeros((num_envs,), dtype=bool)
        self._joint_actuator_force_sensors: Mapping[str, tuple[Any, ...]] = {}
        self._solver_type: str | None = None
        self._composed_scene: Any = None
        self._entity_layout: CompiledSceneLayout | None = None
        self._portable_runtimes: tuple[_MotrixPortableRuntime, ...] = ()
        self._portable_variant_assignment: np.ndarray | None = None
        self._portable_variant_geom_sizes: np.ndarray | None = None
        self._portable_variant_model_files: tuple[str, ...] = ()
        self._portable_uniform_mesh_variants = False
        self._supports_link_mass_override = False
        self._supports_link_com_override = False
        self._supports_joint_armature_override = False
        self._supports_joint_frictionloss_override = False
        self._joint_contact_writes: ScalarJointAndContactWrites | None = None
        self._reset_write_program: MotrixResetWriteProgram | None = None
        self._portable_pending_body_forces: dict[int, np.ndarray] = {}
        self._portable_pending_body_torques: dict[int, np.ndarray] = {}
        self._portable_faulted = False
        self._closed = False
        self._host_bridge_plans: weakref.WeakSet[Any] = weakref.WeakSet()
        self._direct_host_bridge_plan: Any | None = None
        frame_quat_sensor_names: frozenset[str] = frozenset()
        self._num_envs = int(num_envs)
        self._np_dtype = np_dtype
        self._sim_dt = float(sim_dt)
        # SceneData carries no simulation clock, so the physics-state playback
        # snapshot takes its time column from this host-side accumulator.  It
        # advances by nsteps * sim_dt on every public step path and zeroes on
        # full state resets, mirroring the mujoco backend's time binding.
        self._time_view = np.zeros((self._num_envs,), dtype=np_dtype)
        self._pre_step_control_fn = None
        runtimes: list[_MotrixPortableRuntime] = []
        if portable_mode:
            from unisim.scene.compiler import compile_portable_scene

            from .scene import materialize_expanded_scene_with_sensor_inventory

            composed = compile_portable_scene(scene, int(num_envs), float(sim_dt))
            self._composed_scene = composed
            try:
                if int(composed.model.na) != 0:
                    raise NotImplementedError(
                        "Motrix portable entity scenes do not support actuator activation "
                        "state because Motrix does not expose native activation state"
                    )
                source_sensor_contracts = self._audit_portable_source_sensor_contract(
                    composed.model, composed.layout
                )
                sources: tuple[str, ...]
                if composed.variant_plan is None:
                    assignment = np.zeros((self._num_envs,), dtype=np.int32)
                    sources = (composed.model_file,)
                else:
                    assignment = np.asarray(composed.variant_plan.assignment, dtype=np.int32)
                    sources = tuple(
                        variant.model_file for variant in composed.variant_plan.variants
                    )
                if assignment.shape != (self._num_envs,):
                    raise ValueError(
                        "Motrix fixed-variant assignment shape "
                        f"{assignment.shape} differs from ({self._num_envs},)"
                    )
                if np.any(assignment < 0) or np.any(assignment >= len(sources)):
                    raise ValueError("Motrix fixed-variant assignment refers to an absent source")
                self._portable_variant_model_files = tuple(str(source) for source in sources)
                uniform_mesh_variants = (
                    composed.variant_plan is not None
                    and composed.variant_plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
                )
                uniform_mesh_plan = (
                    self._prepare_uniform_mesh_variant_plan(composed, scene)
                    if uniform_mesh_variants
                    else None
                )
                self._portable_uniform_mesh_variants = uniform_mesh_variants
                portable_base_name = (
                    _resolve_portable_layout_name(composed.layout, base_name)
                    if add_body_sensors
                    else base_name
                )
                for variant in [0] if uniform_mesh_variants else np.unique(assignment).tolist():
                    (
                        model,
                        sensor_inventory,
                        world,
                    ) = materialize_expanded_scene_with_sensor_inventory(
                        model_file=(
                            composed.model_file if uniform_mesh_variants else sources[int(variant)]
                        ),
                        add_body_sensors=add_body_sensors,
                        base_name=portable_base_name,
                        mesh_variant_sets=(
                            None
                            if uniform_mesh_plan is None
                            else uniform_mesh_plan.mesh_variant_sets
                        ),
                        geom_variant_sets=(
                            None
                            if uniform_mesh_plan is None
                            else uniform_mesh_plan.geom_variant_sets
                        ),
                    )
                    sensor_names = sensor_inventory.names
                    import motrixsim.msd as msd

                    frame_quat_sensor_names = frozenset(
                        identity.name
                        for identity in sensor_inventory.frame_identities
                        if identity.sensor_type == msd.FrameSensorType.FrameQuat
                    )
                    if add_body_sensors:
                        generated_sensors = {
                            f"{prefix}_{entity.name}/{body_name}"
                            for prefix in ("track_pos_b", "track_quat_b")
                            for entity in composed.layout.entities
                            for body_name in entity.body_names
                        }
                    else:
                        generated_sensors = set()
                    expected_sensors = set(source_sensor_contracts) | generated_sensors
                    if len(sensor_names) != len(set(sensor_names)) or set(sensor_names) != (
                        expected_sensors
                    ):
                        raise RuntimeError(
                            "Motrix portable sensors differ from the compiled public sensor layout"
                        )
                    native_frame_identities = {
                        identity.name: (
                            identity.sensor_type,
                            identity.object_type,
                            identity.reference_frame,
                        )
                        for identity in sensor_inventory.frame_identities
                    }
                    native_contact_identities = {
                        identity.name: (
                            (
                                "body_pair_full",
                                identity.reduce_mode,
                                identity.max_num,
                                identity.value[0],
                                identity.value[1],
                            )
                            if (
                                identity.match_variant == "link_pair"
                                and identity.reports_found
                                and identity.reports_force
                                and not identity.reports_torque
                                and identity.reports_dist
                                and identity.reports_pos
                                and identity.reports_normal
                                and identity.reports_tangent
                            )
                            else (
                                identity.reduce_mode,
                                identity.reports_force,
                                identity.reports_found,
                                identity.value[0],
                                identity.value[1],
                            )
                        )
                        for identity in sensor_inventory.contact_identities
                    }
                    expected_frame_contracts = {
                        name: contract
                        for name, contract in source_sensor_contracts.items()
                        if contract.sensor_kind == "frame"
                    }
                    expected_contact_contracts = {
                        name: contract
                        for name, contract in source_sensor_contracts.items()
                        if contract.sensor_kind == "contact"
                    }
                    allowed_frame_identities = set(expected_frame_contracts) | generated_sensors
                    if (
                        set(expected_frame_contracts) - set(native_frame_identities)
                        or set(native_frame_identities) - allowed_frame_identities
                        or set(native_contact_identities) != set(expected_contact_contracts)
                    ):
                        raise RuntimeError(
                            "Motrix source sensor identities differ from the compiled "
                            "public sensor layout"
                        )
                    native_source_identities = native_frame_identities | native_contact_identities
                    for name, contract in source_sensor_contracts.items():
                        if native_source_identities[name] != contract.identity:
                            raise RuntimeError(
                                f"Motrix source sensor {name!r} native identity differs "
                                "from the compiled public sensor layout"
                            )
                        self._audit_portable_site_identity(model, contract)
                    model.options.timestep = float(sim_dt)
                    if max_iterations is not None:
                        model.options.max_iterations = int(max_iterations)
                    rows = (
                        np.arange(self._num_envs, dtype=np.intp)
                        if uniform_mesh_variants
                        else np.flatnonzero(assignment == variant).astype(np.intp, copy=False)
                    )
                    data = mtx.SceneData(model, batch=[int(rows.size)])  # pyright: ignore[reportPossiblyUnbound]
                    bound_variant_geoms: list[Any] = []
                    if uniform_mesh_plan is not None:
                        mesh_shape = int(getattr(mtx.Shape, "Mesh"))
                        mesh_selection = np.full((self._num_envs,), mesh_shape, dtype=np.int64)
                        for geom_name, set_name in uniform_mesh_plan.geom_variant_sets.items():
                            entity_name, _, local_name = str(geom_name).partition("/")
                            try:
                                geom = resolve_public_model_geom(model, local_name, entity_name)
                            except ValueError as exc:
                                raise RuntimeError(
                                    f"Motrix failed to bind mesh variant set for {geom_name!r}: "
                                    f"{exc}"
                                ) from exc
                            if str(getattr(geom, "mesh_variant_set", "")) != set_name:
                                raise RuntimeError(
                                    f"Motrix failed to bind mesh variant set for {geom_name!r}"
                                )
                            geom.set_shape_override(
                                data,
                                np.ascontiguousarray(mesh_selection),
                                variant=np.ascontiguousarray(assignment, dtype=np.int64),
                            )
                            readback = np.asarray(geom.get_mesh_variant_override(data))
                            if readback.shape != (self._num_envs,) or not np.array_equal(
                                readback, assignment
                            ):
                                raise RuntimeError(
                                    f"Motrix mesh variant readback differs for {geom_name!r}"
                                )
                            bound_variant_geoms.append(geom)
                        native_sets = {
                            name: tuple(meshes) for name, meshes in model.mesh_variant_sets.items()
                        }
                        if native_sets != uniform_mesh_plan.mesh_variant_sets:
                            raise RuntimeError("Motrix native mesh variant sets differ after build")
                    expected_dimensions = {
                        name: contract.dimension
                        for name, contract in source_sensor_contracts.items()
                    }
                    for sensor_name in sensor_names:
                        if sensor_name in generated_sensors:
                            expected_dimension = 3 if sensor_name.startswith("track_pos_b_") else 4
                        else:
                            expected_dimension = expected_dimensions[sensor_name]
                        joint_sources = sensor_inventory.joint_actuator_force_sensors.get(
                            sensor_name
                        )
                        native_values = np.asarray(
                            model.get_sensor_value(sensor_name, data)
                            if joint_sources is None
                            else _read_joint_actuator_force_sensor(model, data, joint_sources)
                        )
                        if native_values.shape != (rows.size, expected_dimension):
                            raise RuntimeError(
                                f"Motrix sensor {sensor_name!r} has shape "
                                f"{native_values.shape}, expected "
                                f"{(rows.size, expected_dimension)}"
                            )
                    binding = self._bind_portable_layout(
                        model, data, composed.layout, np_dtype=self._np_dtype
                    )
                    found_contact_geom_pairs: dict[str, tuple[int, int]] = {}
                    for identity in sensor_inventory.contact_identities:
                        if (
                            not identity.reports_found
                            or identity.reports_force
                            or identity.reports_torque
                            or identity.reports_dist
                            or identity.reports_pos
                            or identity.reports_normal
                            or identity.reports_tangent
                        ):
                            continue
                        if identity.match_variant != "geom_pair":
                            raise NotImplementedError(
                                "Motrix portable scenes support only geom-pair contact "
                                f"filters; sensor {identity.name!r} uses "
                                f"{identity.match_variant!r}"
                            )
                        geom1 = model.get_geom_index(identity.value[0])
                        geom2 = model.get_geom_index(identity.value[1])
                        if geom1 is None or geom2 is None:
                            raise RuntimeError(
                                f"Motrix contact sensor {identity.name!r} refers to an "
                                "absent native geom"
                            )
                        found_contact_geom_pairs[identity.name] = (int(geom1), int(geom2))
                    keyframe = (
                        None
                        if scene.default_keyframe_name is None
                        else self._portable_native_default_keyframe(
                            model, scene.default_keyframe_name
                        )
                    )
                    default_controls = self._portable_native_default_controls(
                        model,
                        data,
                        keyframe=keyframe,
                        np_dtype=self._np_dtype,
                    )
                    if keyframe is not None:
                        self._portable_apply_native_default_keyframe(
                            keyframe,
                            data,
                            default_controls=default_controls,
                            np_dtype=self._np_dtype,
                        )
                    runtimes.append(
                        _MotrixPortableRuntime(
                            variant=int(variant),
                            rows=rows,
                            model=model,
                            data=data,
                            sensor_names=sensor_names,
                            binding=binding,
                            default_controls=default_controls,
                            found_contact_geom_pairs=found_contact_geom_pairs,
                            mesh_variant_geoms=tuple(bound_variant_geoms),
                            world=world,
                            joint_actuator_force_sensors=(
                                sensor_inventory.joint_actuator_force_sensors
                            ),
                        )
                    )
                    if len(runtimes) > 1 and sensor_names != runtimes[0].sensor_names:
                        raise RuntimeError("Motrix portable sensors differ across fixed variants")
                    if (
                        len(runtimes) > 1
                        and found_contact_geom_pairs != runtimes[0].found_contact_geom_pairs
                    ):
                        raise RuntimeError(
                            "Motrix portable contact sensors differ across fixed variants"
                        )
                    if len(runtimes) > 1:
                        self._audit_portable_variant_identity(runtimes[0], runtimes[-1])
                self._portable_runtimes = tuple(runtimes)
                self._frame_quat_sensor_names = frozenset(frame_quat_sensor_names)
                self._portable_variant_assignment = (
                    None if composed.variant_plan is None else assignment.copy()
                )
                primary_runtime = runtimes[0]
                from unisim.backend.motrix.scene import _motrix_sensor_categories

                scene_context = _MotrixSceneContext(
                    model=primary_runtime.model,
                    sensor_names=primary_runtime.sensor_names,
                    model_file=str(composed.model_file),
                    world=primary_runtime.world,
                    sensor_categories=dict(
                        _motrix_sensor_categories(
                            primary_runtime.world,
                            primary_runtime.joint_actuator_force_sensors,
                        )
                    ),
                    joint_actuator_force_sensors=(primary_runtime.joint_actuator_force_sensors),
                    solver_type=str(primary_runtime.world.simulate_option.solver_type).removeprefix(
                        "SolverType."
                    ),
                )
            except BaseException:
                self._portable_runtimes = ()
                self._composed_scene = None
                composed.close()
                raise
        elif whole_model_variant_mode:
            from .variants import materialize_whole_model_variants

            plan = scene.fixed_variant_plan
            assert plan is not None
            self._whole_model_runtimes = materialize_whole_model_variants(
                scene,
                num_envs=self._num_envs,
                sim_dt=self._sim_dt,
                base_name=base_name,
                add_body_sensors=add_body_sensors,
                max_iterations=max_iterations,
            )
            primary_whole_runtime = self._whole_model_runtimes[0]
            scene_context = _MotrixSceneContext(
                model=primary_whole_runtime.model,
                sensor_names=primary_whole_runtime.sensor_names,
                model_file=plan.variants[primary_whole_runtime.variant].model_file,
                frame_quat_sensor_names=tuple(primary_whole_runtime.frame_quat_sensor_names),
                sensor_categories=dict(primary_whole_runtime.sensor_categories or {}),
                joint_actuator_force_sensors=(primary_whole_runtime.joint_actuator_force_sensors),
                solver_type=str(
                    primary_whole_runtime.world.simulate_option.solver_type
                ).removeprefix("SolverType."),
            )
            self._portable_variant_assignment = np.asarray(plan.assignment, dtype=np.int32).copy()
            self._portable_variant_model_files = tuple(
                variant.model_file for variant in plan.variants
            )
        else:
            scene_context = _build_motrix_scene_context(
                scene,
                add_body_sensors=add_body_sensors,
                base_name=base_name,
            )
        self._scene = scene
        self.scene_artifacts_dir = None
        self.terrain_origins = scene_context.terrain_origins
        self.terrain_surface_sampler = scene_context.terrain_surface_sampler
        self._terrain_spawn_data = (
            None
            if self.terrain_origins is None
            else TerrainSpawnData(
                terrain_origins=self.terrain_origins,
                sample_height=(
                    None
                    if self.terrain_surface_sampler is None
                    else cast(Any, self.terrain_surface_sampler).sample_height
                ),
            )
        )
        self._scene_cleanup_handle = scene_context.cleanup_handle
        self._base_name = base_name

        self._model = scene_context.model
        self._scene_world = scene_context.world
        self._scene_model_file = scene_context.model_file
        self._joint_actuator_force_sensors = scene_context.joint_actuator_force_sensors
        # Native sensors behind the joint-actuator-force aggregates. They are readable
        # through the batched entry points but stay out of the public sensor namespace.
        self._internal_sensor_names: frozenset[str] = frozenset(
            source.sensor_name
            for sources in self._joint_actuator_force_sensors.values()
            for source in sources
        )
        self._solver_type = scene_context.solver_type
        self._sensor_names = frozenset(scene_context.sensor_names)
        self._sensor_categories: dict[str, str] = dict(scene_context.sensor_categories or {})
        if not portable_mode:
            self._frame_quat_sensor_names = frozenset(scene_context.frame_quat_sensor_names)
        # Public names of the native links: a named link keeps its name and an
        # unnamed one takes the alias the MuJoCo-family projections give it,
        # so the pose plane and the ray scene share one body axis for every
        # scene. A real name wins over the alias of another link.
        self._link_public_names: tuple[str, ...] = tuple(
            str(link.name) if link.name else f"body_{int(link.index) + 1}"
            for link in self._model.links
        )
        self._link_index_by_public_name: dict[str, int] = {
            str(link.name): int(link.index) for link in self._model.links if link.name
        }
        for name, link in zip(self._link_public_names, self._model.links, strict=True):
            self._link_index_by_public_name.setdefault(name, int(link.index))

        self._model.options.timestep = sim_dt
        if max_iterations is not None:
            self._model.options.max_iterations = int(max_iterations)
        if not portable_mode:
            self._num_envs = int(num_envs)
            self._np_dtype = np_dtype
            if whole_model_variant_mode:
                self._data = self._whole_model_runtimes[0].data
            else:
                self._data = mtx.SceneData(self._model, batch=[num_envs])  # pyright: ignore[reportPossiblyUnbound]
            # The playback snapshot serves raw native dof rows, so the native
            # generalized-state order must match the MJCF source order. Variant
            # construction additionally proves this layout identical in every source.
            self._validate_non_portable_joint_order(self._scene_model_file)
        if portable_mode:
            primary_runtime = runtimes[0]
            self._data = primary_runtime.data
            self._portable_public_to_native_body = primary_runtime.binding.public_to_native_body
            self._portable_public_to_native_geom = primary_runtime.binding.public_to_native_geom
            self._portable_variant_geom_sizes = np.stack(
                [runtime.binding.default_geom_sizes for runtime in runtimes]
            )
            self._links_by_id = primary_runtime.binding.links_by_id
            self._geoms_by_id = primary_runtime.binding.geoms_by_id
            base_name = _resolve_portable_native_name(self._model, base_name)
        self._sensor_widths = self._read_native_sensor_widths()
        self._body: Any = _require_not_none(
            self._model.get_body(base_name), f"Body '{base_name}' not found in Motrix model"
        )
        self._body_link: Any = _require_not_none(
            self._model.get_link(base_name), f"Link '{base_name}' not found in Motrix model"
        )
        push_body = push_body_name if push_body_name is not None else base_name
        self._push_body_link: Any = _require_not_none(
            self._model.get_link(push_body), f"Push link '{push_body}' not found in Motrix model"
        )
        self._body_floatingbase = self._body.floatingbase
        self._joint_dof_pos_indices = np.asarray(self._model.joint_dof_pos_indices, dtype=np.intp)
        self._joint_dof_vel_indices = np.asarray(self._model.joint_dof_vel_indices, dtype=np.intp)
        self._joint_dof_pos_slice = _contiguous_slice(self._joint_dof_pos_indices)
        position_actuators: list[Any] = []
        for actuator in self._model.actuators:
            if actuator.typ == "position":
                position_actuators.append(actuator)
        self._position_actuators = position_actuators
        self._supports_position_actuator_gains = len(self._position_actuators) == int(
            self._model.num_actuators
        )
        # qpos index of each position actuator's own target joint, in actuator
        # order. Used to reset position actuators to "hold current pose" without
        # assuming a fully-actuated model: parallel / under-actuated mechanisms
        # (e.g. a Stewart platform) have passive joints, so the model-wide
        # ``joint_dof_pos_indices`` is wider than ``num_actuators``.
        self._actuator_joint_pos_indices: np.ndarray | None = None
        self._actuator_joint_vel_indices: np.ndarray | None = None
        if self._supports_position_actuator_gains:
            joint_pos_idx: list[int] = []
            joint_vel_idx: list[int] = []
            for actuator in sorted(self._position_actuators, key=lambda a: int(a.index)):
                if actuator.target_type != "joint":
                    joint_pos_idx = []
                    joint_vel_idx = []
                    break
                joint = self._model.get_joint(actuator.target_name)
                if joint is None or int(joint.num_dof_pos) != 1:
                    joint_pos_idx = []
                    joint_vel_idx = []
                    break
                joint_pos_idx.append(int(joint.dof_pos_index))
                joint_vel_idx.append(int(joint.dof_vel_index))
            if len(joint_pos_idx) == int(self._model.num_actuators):
                self._actuator_joint_pos_indices = np.asarray(joint_pos_idx, dtype=np.intp)
                self._actuator_joint_vel_indices = np.asarray(joint_vel_idx, dtype=np.intp)
        self._actuator_joint_pos_slice = (
            _contiguous_slice(self._actuator_joint_pos_indices)
            if self._actuator_joint_pos_indices is not None
            else None
        )
        self._default_actuator_kp = np.zeros((self.num_actuators,), dtype=np.float32)
        self._default_actuator_kd = np.zeros((self.num_actuators,), dtype=np.float32)
        for actuator in self._position_actuators:
            idx = int(actuator.index)
            # TODO: switch to motrixsim model-level actuator gain API once available.
            self._default_actuator_kp[idx] = _first_scalar(actuator.get_kp_override(self._data))
            self._default_actuator_kd[idx] = _first_scalar(actuator.get_kd_override(self._data))
        self._floating_base_quat_indices: tuple[np.ndarray, ...] = tuple(
            np.asarray(floating_base.dof_pos_indices[3:7], dtype=np.intp)
            for floating_base in getattr(self._model, "floating_bases", [])
            if len(floating_base.dof_pos_indices) >= 7
        )
        if not portable_mode:
            self._links_by_id = {int(link.index): link for link in self._model.links}
        self._supports_link_mass_override = all(
            callable(getattr(link, "set_mass_override", None))
            for link in (
                (
                    link
                    for runtime in self._portable_runtimes
                    for link in runtime.binding.links_by_id.values()
                )
                if portable_mode
                else self._links_by_id.values()
            )
        )
        self._supports_link_com_override = all(
            callable(getattr(link, "set_center_of_mass_override", None))
            for link in (
                (
                    link
                    for runtime in self._portable_runtimes
                    for link in runtime.binding.links_by_id.values()
                )
                if portable_mode
                else self._links_by_id.values()
            )
        )
        if portable_mode:
            # The portable profile does not expose inertia randomization yet;
            # keep the term fail-closed until per-entity acceptance exists.
            self._supports_link_inertia_override = False
            self._supports_joint_armature_override = bool(self._portable_runtimes) and all(
                bool(runtime.binding.joints_by_public_dof)
                and all(
                    callable(getattr(joint, "set_armature_override", None))
                    for joint in runtime.binding.joints_by_public_dof.values()
                )
                for runtime in self._portable_runtimes
            )
            self._supports_joint_frictionloss_override = bool(self._portable_runtimes) and all(
                bool(runtime.binding.joints_by_public_dof)
                and all(
                    callable(getattr(joint, "set_frictionloss_override", None))
                    for joint in runtime.binding.joints_by_public_dof.values()
                )
                for runtime in self._portable_runtimes
            )
            self._joints_by_native_dof = {}
        else:
            self._joints_by_native_dof = {
                int(joint.dof_vel_index): joint
                for joint in self._model.joints
                if int(getattr(joint, "num_dof_vel", 1)) == 1
            }
            self._supports_link_inertia_override = bool(self._links_by_id) and all(
                callable(getattr(link, name, None))
                for link in self._links_by_id.values()
                for name in (
                    "get_inertia_override",
                    "set_inertia_override",
                    "set_principal_inertia_override",
                )
            )
            self._supports_joint_armature_override = bool(self._joints_by_native_dof) and all(
                int(getattr(joint, "num_dof_vel", 1)) == 1
                and callable(getattr(joint, "get_armature_override", None))
                and callable(getattr(joint, "set_armature_override", None))
                for joint in self._model.joints
            )
            self._supports_joint_frictionloss_override = bool(self._joints_by_native_dof) and all(
                int(getattr(joint, "num_dof_vel", 1)) == 1
                and callable(getattr(joint, "get_frictionloss_override", None))
                and callable(getattr(joint, "set_frictionloss_override", None))
                for joint in self._model.joints
            )
        self._supports_external_force = all(
            callable(getattr(link, "add_external_force", None))
            for link in self._links_by_id.values()
        )
        self._supports_external_torque = all(
            callable(getattr(link, "add_external_torque", None))
            for link in self._links_by_id.values()
        )
        if portable_mode:
            self._supports_external_force = all(
                callable(getattr(link, "add_external_force", None))
                for runtime in runtimes
                for link in runtime.binding.links_by_id.values()
            )
            self._supports_external_torque = all(
                callable(getattr(link, "add_external_torque", None))
                for runtime in runtimes
                for link in runtime.binding.links_by_id.values()
            )
        free_root_bindings: list[_MotrixFreeRootForceBinding] = []
        if whole_model_variant_mode:
            if self._body_floatingbase is not None:
                free_root_bindings.append(_MotrixFreeRootForceBinding(tuple(range(6)), -1))
            vel_indices = (
                self._actuator_joint_vel_indices
                if self._actuator_joint_vel_indices is not None
                else self._joint_dof_vel_indices
            )
            public_nv = 6 + len(vel_indices)
        elif portable_mode:
            layout = self._composed_scene.layout
            public_nv = int(layout.nv)
            for entity in layout.entities:
                if entity.root_mode != "floating":
                    continue
                root_offset = entity.body_names.index(entity.root_body)
                free_root_bindings.append(
                    _MotrixFreeRootForceBinding(
                        tuple(int(index) for index in entity.root_qvel_indices),
                        int(entity.body_ids[root_offset]),
                    )
                )
        else:
            public_nv = int(self._model.num_dof_vel)
            for body in self._model.bodies:
                floating_base = body.floatingbase
                if floating_base is None:
                    continue
                free_root_bindings.append(
                    _MotrixFreeRootForceBinding(
                        tuple(int(index) for index in floating_base.dof_vel_indices),
                        int(self._model.get_link(body.name).index),
                    )
                )
        self._free_root_force_bindings = tuple(free_root_bindings)
        self._persistent_joint_f = np.zeros((self._num_envs, public_nv), dtype=self._np_dtype)
        self._free_root_joint_f_mask = np.zeros(public_nv, dtype=bool)
        for force_binding in free_root_bindings:
            self._free_root_joint_f_mask[np.asarray(force_binding.qvel_indices, dtype=np.intp)] = (
                True
            )
        self._supports_generalized_force_injection = (
            bool(free_root_bindings)
            and self._supports_external_force
            and self._supports_external_torque
        )
        self._applied_body_forces: dict[int, np.ndarray] = {}
        self._applied_body_torques: dict[int, np.ndarray] = {}
        if not portable_mode:
            self._geoms_by_id = {int(geom.index): geom for geom in self._model.geoms}
        # TODO(motrixsim): once pure visual geoms either stop exposing friction
        # override methods or safely no-op them, drop this collision-mask filter.
        self._geom_friction_override_ids = tuple(
            geom_id
            for geom_id, geom in self._geoms_by_id.items()
            if (
                int(getattr(geom, "collision_group", 0)) != 0
                or int(getattr(geom, "collision_affinity", 0)) != 0
            )
        )
        self._supports_geom_friction_override = bool(self._geom_friction_override_ids) and all(
            callable(getattr(geom, "get_friction_override", None))
            and (
                geom_id not in self._geom_friction_override_ids
                or callable(getattr(geom, "set_friction_override", None))
            )
            for geom_id, geom in self._geoms_by_id.items()
        )
        # Geom size overrides follow the public MuJoCo (3,) size form on both
        # the ``Geom.size`` property and the ``GeomSizeOverride`` write source;
        # mesh/hfield/plane geoms have no per-geom size override API and stay
        # fail-closed rows that must keep their construction defaults.
        self._geom_size_widths = {
            geom_id: width
            for geom_id, geom in self._geoms_by_id.items()
            if (width := self._geom_native_size_width(geom)) is not None
        }
        self._geom_size_override_ids = tuple(
            geom_id
            for geom_id in sorted(self._geom_size_widths)
            if callable(getattr(self._geoms_by_id[geom_id], "get_size_override", None))
            and callable(getattr(self._geoms_by_id[geom_id], "set_size_override", None))
        )
        self._supports_geom_size_override = bool(self._geom_size_override_ids)
        self._geom_size_required = np.zeros((int(self._model.num_geoms), 3), dtype=bool)
        for geom_id in self._geom_size_override_ids:
            width = self._geom_size_widths[geom_id]
            self._geom_size_required[geom_id, :width] = True
        self._default_geom_size = np.zeros((int(self._model.num_geoms), 3), dtype=np.float32)
        for geom_id, geom in self._geoms_by_id.items():
            self._default_geom_size[geom_id] = np.asarray(geom.size, dtype=np.float32).reshape(3)
        self._supports_gravity_override = callable(
            getattr(self._model, "get_gravity_override", None)
        ) and callable(getattr(self._model, "set_gravity_override", None))
        if portable_mode:
            self._supports_gravity_override = self._supports_gravity_override and all(
                callable(getattr(runtime.model, "get_gravity_override", None))
                and callable(getattr(runtime.model, "set_gravity_override", None))
                for runtime in self._portable_runtimes
            )
            self._supports_position_actuator_gains = self._supports_position_actuator_gains and all(
                int(runtime.model.num_actuators) == int(self.num_actuators)
                and all(
                    actuator.typ == "position"
                    and callable(getattr(actuator, "set_kp_override", None))
                    and callable(getattr(actuator, "set_damping_override", None))
                    for actuator in runtime.model.actuators
                )
                for runtime in self._portable_runtimes
            )
        if portable_mode:
            primary_runtime = runtimes[0]
            self._default_geom_friction = primary_runtime.binding.default_geom_friction.copy()
            assert self._composed_scene is not None
            entity_layout = self._composed_scene.layout
            self._entity_layout = entity_layout
            activation_zeros = tuple(0 for _ in range(entity_layout.nu))
            self._portable_reset_impacts = bind_reset_impacts(
                entity_layout,
                activation_zeros,
                activation_zeros,
            )
        else:
            native_rows = (
                self._whole_model_runtimes[0].rows.size
                if whole_model_variant_mode
                else self._num_envs
            )
            self._default_body_mass = np.zeros((int(self._model.num_links),), dtype=np.float32)
            self._default_body_ipos = np.zeros((int(self._model.num_links), 3), dtype=np.float32)
            for link_id, link in self._links_by_id.items():
                self._default_body_mass[link_id] = _first_scalar(link.get_mass_override(self._data))
                self._default_body_ipos[link_id] = np.asarray(
                    link.get_center_of_mass_override(self._data),
                    dtype=np.float32,
                ).reshape(native_rows, 3)[0]
            self._default_body_inertia = np.zeros((int(self._model.num_links), 3), dtype=np.float32)
            self._default_body_iquat = np.zeros((int(self._model.num_links), 4), dtype=np.float32)
            if self._supports_link_inertia_override:
                # Principal defaults come from the construction inertia
                # readback: canonical ascending moments plus the deterministic
                # principal-axes quaternion (see ``_principal_inertia_rows``).
                for link_id, link in self._links_by_id.items():
                    moments, axes = _principal_inertia_rows(
                        np.asarray(link.get_inertia_override(self._data), dtype=np.float32).reshape(
                            native_rows, 6
                        )
                    )
                    self._default_body_inertia[link_id] = moments[0]
                    self._default_body_iquat[link_id] = axes[0]
            self._default_geom_friction = np.zeros(
                (int(self._model.num_geoms), 3), dtype=np.float32
            )
            if self._supports_geom_friction_override:
                # Visual-only geoms cannot be randomized by Motrix, but their
                # initial values still participate in complete public tables.
                # Retain them so unchanged visual rows compare equal during reset.
                for geom_id, geom in self._geoms_by_id.items():
                    self._default_geom_friction[geom_id] = np.asarray(
                        geom.get_friction_override(self._data),
                        dtype=np.float32,
                    ).reshape(native_rows, 3)[0]
            nv_native = int(np.asarray(self._data.dof_vel).shape[1])
            self._default_dof_armature = np.zeros((nv_native,), dtype=np.float32)
            self._default_dof_frictionloss = np.zeros((nv_native,), dtype=np.float32)
            if self._supports_joint_armature_override:
                for dof, joint in self._joints_by_native_dof.items():
                    self._default_dof_armature[dof] = np.asarray(
                        joint.get_armature_override(self._data), dtype=np.float32
                    ).reshape(-1)[0]
            if self._supports_joint_frictionloss_override:
                for dof, joint in self._joints_by_native_dof.items():
                    self._default_dof_frictionloss[dof] = np.asarray(
                        joint.get_frictionloss_override(self._data), dtype=np.float32
                    ).reshape(-1)[0]
            if not whole_model_variant_mode:
                self._joint_contact_writes = ScalarJointAndContactWrites(
                    self._model, self._joints_by_native_dof
                )
                self._reset_write_program = build_reset_write_program(
                    model=self._model,
                    data=self._data,
                    links_by_id=self._links_by_id,
                    geom_friction_override_ids=self._geom_friction_override_ids,
                    geom_size_override_ids=self._geom_size_override_ids,
                    geom_size_required=self._geom_size_required,
                    position_actuators=self._position_actuators,
                    supports_position_actuator_gains=self._supports_position_actuator_gains,
                    default_body_mass=self._default_body_mass,
                    default_body_ipos=self._default_body_ipos,
                    default_geom_friction=self._default_geom_friction,
                    default_geom_size=self._default_geom_size,
                    default_actuator_kp=self._default_actuator_kp,
                    default_actuator_kd=self._default_actuator_kd,
                )
        self._render_app: Any | None = None
        self._render_headless: bool | None = None
        self._render_capture_enabled = False
        self._render_offsets_np: np.ndarray | None = None
        self._render_tracking_camera: TrackingCamera | None = None
        self.backend_type = "motrix"

        # Pre-cache link objects to avoid repeated get_link() lookups.
        self._link_cache: dict[int, Any] = {}
        for link in self._model.links:
            if link.name:
                self._link_cache[link.index] = link

        # Run forward kinematics once so initial link poses and sensor data are valid.
        self._link_velocities: np.ndarray | None = None
        self._link_velocity_cache_valid = False
        self._link_poses_dirty = True
        if portable_mode:
            for runtime in self._portable_runtimes:
                runtime.model.forward_kinematic(runtime.data)
        elif whole_model_variant_mode:
            for runtime in cast(Any, self._whole_model_runtimes):
                runtime.model.forward_kinematic(runtime.data)
        else:
            self._model.forward_kinematic(self._data)
        self._refresh_link_pose_cache()
        if portable_mode:
            self._portable_default_qpos = self._portable_state_qpos()
            self._portable_default_qvel = self._portable_state_qvel()
            self._portable_default_roots = self._portable_entity_roots().copy()
            assert self._entity_layout is not None
            layout = self._entity_layout
            assignment = self._portable_variant_assignment
            if assignment is None:
                self._portable_default_body_mass = runtimes[0].binding.default_body_mass[0].copy()
            elif self._portable_uniform_mesh_variants:
                self._portable_default_body_mass = np.broadcast_to(
                    runtimes[0].binding.default_body_mass[0],
                    (self._num_envs, layout.nbody),
                ).copy()
            else:
                self._portable_default_body_mass = np.stack(
                    [
                        next(
                            runtime
                            for runtime in self._portable_runtimes
                            if runtime.variant == int(variant)
                        ).binding.default_body_mass[0]
                        for variant in assignment
                    ]
                )
            self._portable_default_body_ipos = np.zeros(
                (self._num_envs, layout.nbody, 3), dtype=self._np_dtype
            )
            for runtime in self._portable_runtimes:
                self._portable_default_body_ipos[runtime.rows] = runtime.binding.default_body_ipos
            self._portable_default_dof_armature = np.zeros(
                (self._num_envs, layout.nv), dtype=self._np_dtype
            )
            self._portable_default_dof_frictionloss = np.zeros(
                (self._num_envs, layout.nv), dtype=self._np_dtype
            )
            for runtime in self._portable_runtimes:
                runtime_armature = np.zeros((layout.nv,), dtype=self._np_dtype)
                runtime_frictionloss = np.zeros((layout.nv,), dtype=self._np_dtype)
                for public_dof, joint in runtime.binding.joints_by_public_dof.items():
                    runtime_armature[public_dof] = runtime.binding.default_dof_armature[public_dof]
                    runtime_frictionloss[public_dof] = runtime.binding.default_dof_frictionloss[
                        public_dof
                    ]
                self._portable_default_dof_armature[runtime.rows] = runtime_armature
                self._portable_default_dof_frictionloss[runtime.rows] = runtime_frictionloss
            self._portable_default_actuator_kp = np.zeros(
                (self._num_envs, layout.nu), dtype=self._np_dtype
            )
            self._portable_default_actuator_kd = np.zeros(
                (self._num_envs, layout.nu), dtype=self._np_dtype
            )
            for runtime in self._portable_runtimes:
                self._portable_default_actuator_kp[runtime.rows] = (
                    runtime.binding.default_actuator_kp
                )
                self._portable_default_actuator_kd[runtime.rows] = (
                    runtime.binding.default_actuator_kd
                )
            self._portable_default_gravity = np.zeros((self._num_envs, 3), dtype=self._np_dtype)
            if self._supports_gravity_override:
                for runtime in self._portable_runtimes:
                    self._portable_default_gravity[runtime.rows] = np.asarray(
                        runtime.model.get_gravity_override(runtime.data), dtype=self._np_dtype
                    ).reshape(runtime.rows.size, 3)

        if whole_model_variant_mode:
            link_count = int(self._model.num_links)
            geom_count = int(self._model.num_geoms)
            self._whole_model_default_body_mass = np.empty(
                (self._num_envs, link_count), dtype=np.float32
            )
            self._whole_model_default_body_ipos = np.empty(
                (self._num_envs, link_count, 3), dtype=np.float32
            )
            self._whole_model_default_geom_friction = np.empty(
                (self._num_envs, geom_count, 3), dtype=np.float32
            )
            self._whole_model_default_actuator_kp = np.empty(
                (self._num_envs, self.num_actuators), dtype=np.float32
            )
            self._whole_model_default_actuator_kd = np.empty(
                (self._num_envs, self.num_actuators), dtype=np.float32
            )
            self._whole_model_default_gravity = np.empty((self._num_envs, 3), dtype=np.float32)
            self._whole_model_geom_sizes = np.empty(
                (self._num_envs, geom_count, 3), dtype=self._np_dtype
            )
            whole_model_nv = int(np.asarray(self._data.dof_vel).shape[1])
            self._whole_model_default_dof_armature = np.empty(
                (self._num_envs, whole_model_nv), dtype=np.float32
            )
            self._whole_model_default_dof_frictionloss = np.empty(
                (self._num_envs, whole_model_nv), dtype=np.float32
            )
            self._whole_model_default_body_inertia = np.empty(
                (self._num_envs, int(self._model.num_links), 3), dtype=np.float32
            )
            self._whole_model_default_body_iquat = np.empty(
                (self._num_envs, int(self._model.num_links), 4), dtype=np.float32
            )
            for runtime in cast(Any, self._whole_model_runtimes):
                runtime.default_native_qpos = self._motrix_qpos_to_mujoco(
                    np.asarray(runtime.data.dof_pos, dtype=self._np_dtype)
                )[0].copy()
                runtime.default_body_mass = np.asarray(
                    [
                        _first_scalar(link.get_mass_override(runtime.data))
                        for link in runtime.model.links
                    ],
                    dtype=np.float32,
                )
                runtime.default_body_ipos = np.stack(
                    [
                        np.asarray(
                            link.get_center_of_mass_override(runtime.data), dtype=np.float32
                        ).reshape(runtime.rows.size, 3)[0]
                        for link in runtime.model.links
                    ]
                )
                runtime.default_geom_friction = np.stack(
                    [
                        np.asarray(
                            geom.get_friction_override(runtime.data), dtype=np.float32
                        ).reshape(runtime.rows.size, 3)[0]
                        for geom in runtime.model.geoms
                    ]
                )
                runtime.default_actuator_kp = np.zeros((self.num_actuators,), dtype=np.float32)
                runtime.default_actuator_kd = np.zeros((self.num_actuators,), dtype=np.float32)
                for actuator in runtime.position_actuators:
                    index = int(actuator.index)
                    runtime.default_actuator_kp[index] = _first_scalar(
                        actuator.get_kp_override(runtime.data)
                    )
                    runtime.default_actuator_kd[index] = _first_scalar(
                        actuator.get_kd_override(runtime.data)
                    )
                runtime.default_gravity = np.asarray(
                    runtime.model.get_gravity_override(runtime.data), dtype=np.float32
                ).reshape(runtime.rows.size, 3)[0]
                runtime.default_geom_sizes = np.stack(
                    [
                        np.asarray(geom.size, dtype=self._np_dtype).reshape(3)
                        for geom in runtime.model.geoms
                    ]
                )
                runtime.default_dof_armature = np.zeros((whole_model_nv,), dtype=np.float32)
                runtime.default_dof_frictionloss = np.zeros((whole_model_nv,), dtype=np.float32)
                for dof, joint in runtime.joints_by_native_dof.items():
                    armature_getter = getattr(joint, "get_armature_override", None)
                    if callable(armature_getter):
                        runtime.default_dof_armature[dof] = np.asarray(
                            armature_getter(runtime.data), dtype=np.float32
                        ).reshape(-1)[0]
                    frictionloss_getter = getattr(joint, "get_frictionloss_override", None)
                    if callable(frictionloss_getter):
                        runtime.default_dof_frictionloss[dof] = np.asarray(
                            frictionloss_getter(runtime.data), dtype=np.float32
                        ).reshape(-1)[0]
                runtime.default_body_inertia = np.zeros(
                    (int(runtime.model.num_links), 3), dtype=np.float32
                )
                runtime.default_body_iquat = np.zeros(
                    (int(runtime.model.num_links), 4), dtype=np.float32
                )
                if self._supports_link_inertia_override:
                    for link_id, link in runtime.links_by_id.items():
                        moments, axes = _principal_inertia_rows(
                            np.asarray(
                                link.get_inertia_override(runtime.data), dtype=np.float32
                            ).reshape(runtime.rows.size, 6)
                        )
                        runtime.default_body_inertia[link_id] = moments[0]
                        runtime.default_body_iquat[link_id] = axes[0]
                runtime.reset_write_program = build_reset_write_program(
                    model=runtime.model,
                    data=runtime.data,
                    links_by_id=runtime.links_by_id,
                    geom_friction_override_ids=self._geom_friction_override_ids,
                    geom_size_override_ids=self._geom_size_override_ids,
                    geom_size_required=self._geom_size_required,
                    position_actuators=runtime.position_actuators,
                    supports_position_actuator_gains=self._supports_position_actuator_gains,
                    default_body_mass=runtime.default_body_mass,
                    default_body_ipos=runtime.default_body_ipos,
                    default_geom_friction=runtime.default_geom_friction,
                    default_geom_size=runtime.default_geom_sizes,
                    default_actuator_kp=runtime.default_actuator_kp,
                    default_actuator_kd=runtime.default_actuator_kd,
                )
                rows = runtime.rows
                self._whole_model_default_body_mass[rows] = runtime.default_body_mass
                self._whole_model_default_body_ipos[rows] = runtime.default_body_ipos
                self._whole_model_default_geom_friction[rows] = runtime.default_geom_friction
                self._whole_model_default_actuator_kp[rows] = runtime.default_actuator_kp
                self._whole_model_default_actuator_kd[rows] = runtime.default_actuator_kd
                self._whole_model_default_gravity[rows] = runtime.default_gravity
                self._whole_model_geom_sizes[rows] = runtime.default_geom_sizes
                self._whole_model_default_dof_armature[rows] = runtime.default_dof_armature
                self._whole_model_default_dof_frictionloss[rows] = runtime.default_dof_frictionloss
                assert runtime.default_body_inertia is not None
                assert runtime.default_body_iquat is not None
                self._whole_model_default_body_inertia[rows] = runtime.default_body_inertia
                self._whole_model_default_body_iquat[rows] = runtime.default_body_iquat
                self._supports_link_mass_override = self._supports_link_mass_override and all(
                    callable(getattr(link, "set_mass_override", None))
                    for link in runtime.links_by_id.values()
                )
                self._supports_link_com_override = self._supports_link_com_override and all(
                    callable(getattr(link, "set_center_of_mass_override", None))
                    for link in runtime.links_by_id.values()
                )
                self._supports_gravity_override = self._supports_gravity_override and all(
                    callable(getattr(runtime.model, name, None))
                    for name in ("get_gravity_override", "set_gravity_override")
                )
                self._supports_joint_armature_override = (
                    self._supports_joint_armature_override
                    and bool(runtime.joints_by_native_dof)
                    and all(
                        callable(getattr(joint, "get_armature_override", None))
                        and callable(getattr(joint, "set_armature_override", None))
                        for joint in runtime.joints_by_native_dof.values()
                    )
                )
                self._supports_link_inertia_override = (
                    self._supports_link_inertia_override
                    and bool(runtime.links_by_id)
                    and all(
                        callable(getattr(link, name, None))
                        for link in runtime.links_by_id.values()
                        for name in (
                            "get_inertia_override",
                            "set_inertia_override",
                            "set_principal_inertia_override",
                        )
                    )
                )
                self._supports_joint_frictionloss_override = (
                    self._supports_joint_frictionloss_override
                    and bool(runtime.joints_by_native_dof)
                    and all(
                        callable(getattr(joint, "get_frictionloss_override", None))
                        and callable(getattr(joint, "set_frictionloss_override", None))
                        for joint in runtime.joints_by_native_dof.values()
                    )
                )
            self._whole_model_default_qpos = self._whole_model_state(("qpos",))["qpos"]
            self._whole_model_default_qvel = self._whole_model_state(("qvel",))["qvel"]

        # Scratch buffers reused by set_state() to avoid per-reset allocations.
        # Sized to the full env count and rewritten in place each call.
        self._set_state_mask_scratch: np.ndarray = np.zeros(self._num_envs, dtype=bool)
        self._set_state_qpos_motrix_scratch: np.ndarray | None = None
        self._import_report = self._build_import_report(
            profile=(
                "portable"
                if portable_mode
                else ("whole_model_variant" if whole_model_variant_mode else "single_mjcf")
            ),
            sim_dt=float(sim_dt),
        )

    def _build_import_report(self, *, profile: str, sim_dt: float) -> "ImportReport":
        """Snapshot the imported effective configuration on the cold path."""

        from unisim.capabilities.inspection import (
            ConfigurationField,
            ConfigurationProvenance,
            ImportReport,
        )

        engine = ConfigurationProvenance("engine_readback", "MotrixSim SceneModel import readback")
        adapter = ConfigurationProvenance("adapter_setting", "UniSim Motrix adapter construction")
        actuator_types: dict[str, int] = {}
        for actuator in self._model.actuators:
            key = str(actuator.typ)
            actuator_types[key] = actuator_types.get(key, 0) + 1
        sensor_categories: dict[str, int] = {}
        for category in self._sensor_categories.values():
            sensor_categories[category] = sensor_categories.get(category, 0) + 1
        gravity = np.asarray(self.get_gravity(), dtype=np.float64).reshape(-1)
        total_mass = float(np.sum(np.asarray(self.get_body_mass(), dtype=np.float64)))
        effective_dt = float(self._model.options.timestep)
        fields = (
            ConfigurationField(
                "solver",
                effective=self._solver_type,
                difference="unknown",
                provenance=(engine,),
                reason=(
                    "Effective MSD solver type. Authored PGS/Newton selection is restored "
                    "before build because the MotrixSim 1.0.0 MJCF importer ignores it."
                ),
            ),
            ConfigurationField(
                "solver_iterations",
                effective=int(self._model.options.max_iterations),
                difference="unknown",
                provenance=(engine,),
                reason=(
                    "Effective runtime iteration count. The authored import is preserved "
                    "unless motrix_max_iterations explicitly overrides it."
                ),
            ),
            ConfigurationField(
                "solver_tolerance",
                effective=float(self._model.options.solver_tolerance),
                difference="unknown",
                provenance=(engine,),
                reason=(
                    "Effective runtime constraint-solver tolerance; the authored value is "
                    "restored on MSD before build."
                ),
            ),
            ConfigurationField(
                "integrator",
                difference="not_applicable",
                reason=(
                    "MotrixSim 1.0.0 exposes no integrator selection through its MJCF "
                    "reference; authored MJCF integrator attributes are ignored."
                ),
            ),
            *(
                ConfigurationField(
                    name,
                    difference="not_applicable",
                    reason=f"MotrixSim 1.0.0's MJCF importer ignores authored {name}.",
                )
                for name in ("cone", "impratio", "ls_iterations", "maxhullvert")
            ),
            ConfigurationField(
                "dt",
                requested=float(sim_dt),
                effective=effective_dt,
                difference="exact" if effective_dt == float(sim_dt) else "approximate",
                provenance=(adapter,),
                unit="s",
                reason=(
                    ""
                    if effective_dt == float(sim_dt)
                    else "The MotrixSim option stores the timestep at reduced precision."
                ),
            ),
            ConfigurationField(
                "gravity",
                effective=tuple(float(value) for value in gravity),
                difference="unknown",
                provenance=(engine,),
                unit="m/s^2",
                frame="world",
                reason=(
                    "Effective imported gravity; authored MJCF option attributes are not re-parsed."
                ),
            ),
            ConfigurationField(
                "actuator_mapping",
                effective=dict(sorted(actuator_types.items())),
                difference="unknown",
                provenance=(engine,),
                reason=(
                    "Imported actuator types. Exact general-form position semantics are "
                    "restored on MSD actuator objects before build, preserving kp/kd "
                    "override surfaces without rewriting XML."
                ),
            ),
            ConfigurationField(
                "collision_filter",
                difference="unknown",
                reason=(
                    "MotrixSim imports collision masks per geom, but mesh cooking can "
                    "discard collision meshes (including VolumeTooSmall failures) with "
                    "only a warning; Core 1.0.0 exposes no dropped-mesh inventory query."
                ),
            ),
            ConfigurationField(
                "body_mass",
                effective=total_mass,
                difference="unknown",
                provenance=(engine,),
                unit="kg",
                reason=f"Total imported mass across {int(self._model.num_links)} links.",
            ),
            ConfigurationField(
                "body_inertia",
                difference="unknown",
                provenance=(engine,),
                reason=(
                    "Per-link principal inertia is import-verified; live values are "
                    "available through body-inertia queries."
                ),
            ),
            ConfigurationField(
                "sensors",
                effective=dict(sorted(sensor_categories.items())),
                difference="unknown",
                provenance=(engine,),
                reason=(
                    f"{len(self._sensor_names)} named public sensors by category. "
                    "Every authored named sensor is audited at materialization; missing "
                    "native or aggregate readers fail closed by name."
                ),
            ),
        )
        return ImportReport("motrix", fields, profile=profile)

    @staticmethod
    def _audit_portable_source_sensor_contract(
        model: Any, layout: CompiledSceneLayout
    ) -> dict[str, _MotrixSourceSensorContract]:
        """Freeze the reviewed common-compiled source-sensor subset."""

        import mujoco

        msd = mtx.msd
        generated_names = {
            f"{prefix}_{entity.name}/{body_name}"
            for prefix in ("track_pos_b", "track_quat_b")
            for entity in layout.entities
            for body_name in entity.body_names
        }
        supported_types = {
            int(mujoco.mjtSensor.mjSENS_FRAMEPOS): (
                msd.FrameSensorType.FramePos,
                3,
                msd.FrameSensorRef.world(),
            ),
            int(mujoco.mjtSensor.mjSENS_FRAMEQUAT): (
                msd.FrameSensorType.FrameQuat,
                4,
                msd.FrameSensorRef.world(),
            ),
            int(mujoco.mjtSensor.mjSENS_FRAMELINVEL): (
                msd.FrameSensorType.FrameLinVel,
                3,
                msd.FrameSensorRef.world(),
            ),
            int(mujoco.mjtSensor.mjSENS_FRAMEANGVEL): (
                msd.FrameSensorType.FrameAngVel,
                3,
                msd.FrameSensorRef.world(),
            ),
            int(mujoco.mjtSensor.mjSENS_VELOCIMETER): (
                msd.FrameSensorType.FrameLinVel,
                3,
                msd.FrameSensorRef.local(),
            ),
            int(mujoco.mjtSensor.mjSENS_GYRO): (
                msd.FrameSensorType.FrameAngVel,
                3,
                msd.FrameSensorRef.local(),
            ),
        }
        contact_forms = {
            (2, 3, 1): (
                msd.ContactSensorReduce.NetForce,
                True,
                False,
                3,
            ),
            (1, 0, 1): (
                msd.ContactSensorReduce.None_,
                False,
                True,
                1,
            ),
        }
        public_geoms = {
            f"{entity.name}/{geom.name}" for entity in layout.entities for geom in entity.geoms
        }
        public_bodies = {
            f"{entity.name}/{body_name}"
            for entity in layout.entities
            for body_name in entity.body_names
        }
        site_names = tuple(str(model.site(site_id).name) for site_id in range(int(model.nsite)))
        if any(not site_name for site_name in site_names) or len(set(site_names)) != len(
            site_names
        ):
            raise RuntimeError("portable Motrix site sensors require unique non-empty site names")
        public_site_names = set(site_names)
        contracts: dict[str, _MotrixSourceSensorContract] = {}
        for sensor_id in range(int(model.nsensor)):
            name = str(model.sensor(sensor_id).name)
            owners = [entity for entity in layout.entities if name.startswith(entity.name + "/")]
            if len(owners) > 1:
                raise NotImplementedError(
                    "Motrix portable entity source sensors must retain their owning entity prefix"
                )
            owner = owners[0] if owners else None
            sensor_type = int(model.sensor_type[sensor_id])
            object_type = int(model.sensor_objtype[sensor_id])
            reference_type = int(model.sensor_reftype[sensor_id])
            reference_id = int(model.sensor_refid[sensor_id])
            dimension = int(model.sensor_dim[sensor_id])
            if name in generated_names:
                raise ValueError(
                    "Motrix source sensor names collide with generated tracking sensor names"
                )
            if sensor_type == int(mujoco.mjtSensor.mjSENS_CONTACT):
                intprm = (
                    int(model.sensor_intprm[sensor_id, 0]),
                    int(model.sensor_intprm[sensor_id, 1]),
                    int(model.sensor_intprm[sensor_id, 2]),
                )
                contact_capacity = int(intprm[2])
                body_obj = int(mujoco.mjtObj.mjOBJ_BODY)
                if (
                    object_type == body_obj
                    and reference_type == body_obj
                    and intprm[0] == 123
                    and intprm[1] == 0
                    and contact_capacity > 0
                ):
                    if dimension != contact_capacity * 14:
                        raise RuntimeError(
                            "common body-pair contact sensor dimension disagrees with its fields"
                        )
                    body1 = str(model.body(int(model.sensor_objid[sensor_id])).name)
                    body2 = str(model.body(reference_id).name)
                    if body1 not in public_bodies or body2 not in public_bodies:
                        raise RuntimeError(
                            "Motrix body-pair contact sensor target is not a public body"
                        )
                    contracts[name] = _MotrixSourceSensorContract(
                        identity=(
                            "body_pair_full",
                            msd.ContactSensorReduce.None_,
                            contact_capacity,
                            body1,
                            body2,
                        ),
                        dimension=1 + contact_capacity * 13,
                        sensor_kind="contact",
                    )
                    continue
                if (
                    object_type != int(mujoco.mjtObj.mjOBJ_GEOM)
                    or reference_type != int(mujoco.mjtObj.mjOBJ_GEOM)
                    or intprm not in contact_forms
                ):
                    raise NotImplementedError(
                        "Motrix portable contact sensors support only geom-pair "
                        "netforce and found forms"
                    )
                reduce_mode, reports_force, reports_found, expected_dimension = contact_forms[
                    intprm
                ]
                if dimension != expected_dimension:
                    raise RuntimeError(
                        "common portable contact sensor dimension disagrees with its form"
                    )
                geom1 = str(model.geom(int(model.sensor_objid[sensor_id])).name)
                geom2 = str(model.geom(reference_id).name)
                if geom1 not in public_geoms or geom2 not in public_geoms:
                    raise RuntimeError("common portable contact sensor target is not a public geom")
                contracts[name] = _MotrixSourceSensorContract(
                    identity=(reduce_mode, reports_force, reports_found, geom1, geom2),
                    dimension=dimension,
                    sensor_kind="contact",
                )
                continue
            if (
                sensor_type not in supported_types
                or reference_type != int(mujoco.mjtObj.mjOBJ_UNKNOWN)
                or reference_id != -1
            ):
                raise NotImplementedError(
                    "Motrix portable sensors support only world-referenced "
                    "body/site FramePos/FrameQuat sensors, scene-level qualified-body/site "
                    "FrameLinVel/FrameAngVel fragments and entity-owned site "
                    "Velocimeter/Gyro sensors"
                )
            native_type, expected_dimension, reference_frame = supported_types[sensor_type]
            if dimension != expected_dimension:
                raise RuntimeError("common portable sensor dimension disagrees with its type")
            if sensor_type in {
                int(mujoco.mjtSensor.mjSENS_VELOCIMETER),
                int(mujoco.mjtSensor.mjSENS_GYRO),
            } and object_type != int(mujoco.mjtObj.mjOBJ_SITE):
                raise NotImplementedError(
                    "Motrix portable site motion sensors support only site targets"
                )
            if sensor_type in {
                int(mujoco.mjtSensor.mjSENS_FRAMELINVEL),
                int(mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
            }:
                if object_type not in {
                    int(mujoco.mjtObj.mjOBJ_BODY),
                    int(mujoco.mjtObj.mjOBJ_SITE),
                }:
                    raise NotImplementedError(
                        "Motrix portable frame-motion fragments support only body/site targets"
                    )
                if owner is not None:
                    raise NotImplementedError(
                        "Motrix portable frame-motion sensors support scene-level fragments only"
                    )
            if object_type == int(mujoco.mjtObj.mjOBJ_SITE):
                site_name = str(model.site(int(model.sensor_objid[sensor_id])).name)
                site_owners = [
                    entity for entity in layout.entities if site_name.startswith(entity.name + "/")
                ]
                if len(site_owners) != 1 or (
                    owner is not None and site_owners[0].name != owner.name
                ):
                    raise NotImplementedError(
                        "Motrix portable site sensors must resolve to exactly one "
                        "public entity site; entity-owned sensors must retain owner "
                        "identity"
                    )
                if site_name not in public_site_names:
                    raise RuntimeError("common portable site sensor target is not a public site")
                site_id = int(model.sensor_objid[sensor_id])
                site_parent = str(model.body(int(model.site_bodyid[site_id])).name)
                site_pos = np.asarray(model.site_pos[site_id], dtype=np.float64).reshape(3)
                site_quat_xyzw = np.roll(
                    np.asarray(model.site_quat[site_id], dtype=np.float64).reshape(4), -1
                )
                site_pos_identity = (
                    float(site_pos[0]),
                    float(site_pos[1]),
                    float(site_pos[2]),
                )
                site_quat_identity = (
                    float(site_quat_xyzw[0]),
                    float(site_quat_xyzw[1]),
                    float(site_quat_xyzw[2]),
                    float(site_quat_xyzw[3]),
                )
                contracts[name] = _MotrixSourceSensorContract(
                    identity=(
                        native_type,
                        msd.ObjectType.site(site_name),
                        str(reference_frame),
                    ),
                    dimension=dimension,
                    sensor_kind="frame",
                    site_name=site_name,
                    site_identity=(
                        site_parent,
                        site_pos_identity,
                        site_quat_identity,
                    ),
                )
                continue

            if object_type != int(mujoco.mjtObj.mjOBJ_BODY):
                raise NotImplementedError(
                    "Motrix portable body sensors support only world-referenced "
                    "FramePos/FrameQuat forms and scene-level body "
                    "FrameLinVel/FrameAngVel fragments"
                )
            body_name = str(model.body(int(model.sensor_objid[sensor_id])).name)
            target_owner = next(
                (
                    entity
                    for entity in layout.entities
                    if body_name in {f"{entity.name}/{item}" for item in entity.body_names}
                ),
                None,
            )
            if owner is not None and target_owner is not None and target_owner.name != owner.name:
                raise NotImplementedError(
                    "Motrix portable entity source sensors must reference their owning "
                    "entity's bodies"
                )
            if target_owner is None:
                raise RuntimeError("common portable source sensor target is not a public body")
            if name in generated_names:
                raise ValueError(
                    "Motrix source sensor names collide with generated tracking sensor names"
                )
            contracts[name] = _MotrixSourceSensorContract(
                identity=(
                    native_type,
                    msd.ObjectType.link_inertia(body_name),
                    str(msd.FrameSensorRef.world()),
                ),
                dimension=dimension,
                sensor_kind="frame",
            )
        return contracts

    @staticmethod
    def _audit_portable_site_identity(model: Any, contract: _MotrixSourceSensorContract) -> None:
        """Require a referenced native site to retain its complete public identity."""
        if contract.site_name is None or contract.site_identity is None:
            return
        site = model.get_site(contract.site_name)
        parent = site.parent_link if site is not None else None
        parent_name = None if parent is None else str(parent.name)
        if site is None or parent_name is None:
            raise RuntimeError(
                f"Motrix source sensor target site {contract.site_name!r} is missing "
                "or world-attached"
            )
        actual_identity = (
            parent_name,
            tuple(
                float(value) for value in np.asarray(site.local_pos, dtype=np.float64).reshape(3)
            ),
            tuple(
                float(value) for value in np.asarray(site.local_quat, dtype=np.float64).reshape(4)
            ),
        )
        expected_identity = contract.site_identity
        if (
            actual_identity[0] != expected_identity[0]
            or not np.allclose(
                np.asarray(actual_identity[1], dtype=np.float64),
                np.asarray(expected_identity[1], dtype=np.float64),
                rtol=0.0,
                atol=1e-6,
            )
            or not np.allclose(
                np.asarray(actual_identity[2], dtype=np.float64),
                np.asarray(expected_identity[2], dtype=np.float64),
                rtol=0.0,
                atol=1e-6,
            )
        ):
            raise RuntimeError(
                f"Motrix source sensor target site {contract.site_name!r} identity "
                "differs from the compiled public site layout"
            )

    @staticmethod
    def _bind_portable_layout(
        model: Any,
        data: Any,
        layout: CompiledSceneLayout,
        *,
        np_dtype=np.float32,
    ) -> _MotrixPortableBinding:
        """Audit actual Motrix metadata and bind it to frozen public addresses."""
        if int(model.num_dof_pos) != layout.nq:
            raise RuntimeError(
                f"Motrix scene qpos dimension {model.num_dof_pos} differs from "
                f"portable layout {layout.nq}"
            )
        if int(model.num_dof_vel) != layout.nv:
            raise RuntimeError(
                f"Motrix scene qvel dimension {model.num_dof_vel} differs from "
                f"portable layout {layout.nv}"
            )
        if int(model.num_actuators) != layout.nu:
            raise RuntimeError(
                f"Motrix scene actuator dimension {model.num_actuators} differs from "
                f"portable layout {layout.nu}"
            )

        links_by_id = {int(link.index): link for link in model.links}
        native_links = {str(link.name): int(link.index) for link in model.links}
        public_bodies = {
            f"{entity.name}/{body_name}": body_id
            for entity in layout.entities
            for body_name, body_id in zip(entity.body_names, entity.body_ids, strict=True)
        }
        if set(native_links) != set(public_bodies) or len(native_links) != len(public_bodies):
            missing = sorted(set(public_bodies) - set(native_links))
            extra = sorted(set(native_links) - set(public_bodies))
            raise RuntimeError(
                "Motrix native link names differ from the portable layout; "
                f"missing={missing}, extra={extra}"
            )
        public_to_native_body = np.full((layout.nbody,), -1, dtype=np.intp)
        for name, public_id in public_bodies.items():
            public_to_native_body[public_id] = native_links[name]

        native_qpos_by_public: dict[int, int] = {}
        native_qvel_by_public: dict[int, int] = {}
        joints_by_public_dof: dict[int, Any] = {}
        kinematic_mocaps: dict[int, Any] = {}
        native_geom_by_name, native_geom_by_link_ordinal = _index_model_geoms(model)

        def resolve_public_geom(owner_name: str, local_name: str) -> Any:
            from .scene import resolve_native_geom_handle

            return resolve_native_geom_handle(
                local_name,
                owner_name,
                native_by_name=native_geom_by_name,
                native_by_link_ordinal=native_geom_by_link_ordinal,
                native_geom_name=lambda native: getattr(native, "name", None),
            )

        for owner in layout.entities:
            body = model.get_body(f"{owner.name}/{owner.root_body}")
            if body is None:
                raise RuntimeError(
                    f"Motrix is missing portable root body {owner.name}/{owner.root_body}"
                )
            if owner.root_mode == "floating":
                floating_base = body.floatingbase
                if floating_base is None:
                    raise RuntimeError(
                        f"Motrix portable entity {owner.name!r} has no native floating root"
                    )
                for public, native in zip(
                    owner.root_qpos_indices,
                    floating_base.dof_pos_indices,
                    strict=True,
                ):
                    native_qpos_by_public[public] = int(native)
                for public, native in zip(
                    owner.root_qvel_indices,
                    floating_base.dof_vel_indices,
                    strict=True,
                ):
                    native_qvel_by_public[public] = int(native)
            elif body.floatingbase is not None:
                raise RuntimeError(
                    f"Motrix fixed entity {owner.name!r} unexpectedly owns a floating root"
                )
            elif owner.root_mode == "kinematic":
                if not bool(body.is_mocap) or body.mocap is None:
                    raise RuntimeError(
                        f"Motrix kinematic entity {owner.name!r} has no native mocap root"
                    )
                kinematic_mocaps[layout.entities.index(owner)] = body.mocap
                for geom in owner.geoms:
                    try:
                        native_geom = resolve_public_geom(str(owner.name), str(geom.name))
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Motrix is missing portable mirror geom {owner.name}/{geom.name}: "
                            f"{exc}"
                        ) from exc
                    if (
                        int(getattr(native_geom, "collision_group", -1)) != 0
                        or int(getattr(native_geom, "collision_affinity", -1)) != 0
                    ):
                        raise RuntimeError(
                            f"Motrix portable mirror {owner.name!r} retained collision masks"
                        )

            for joint in owner.joints:
                if joint.kind not in ("hinge", "slide"):
                    raise NotImplementedError(
                        f"Motrix portable entity {owner.name!r} supports only hinge/slide joints"
                    )
                native_joint = model.get_joint(f"{owner.name}/{joint.name}")
                if native_joint is None:
                    raise RuntimeError(
                        f"Motrix is missing portable joint {owner.name}/{joint.name}"
                    )
                if int(native_joint.num_dof_pos) != 1 or int(native_joint.num_dof_vel) != 1:
                    raise RuntimeError(
                        f"Motrix portable joint {owner.name}/{joint.name} is not scalar"
                    )
                native_qpos_by_public[joint.qpos_indices[0]] = int(native_joint.dof_pos_index)
                native_qvel_by_public[joint.qvel_indices[0]] = int(native_joint.dof_vel_index)
                joints_by_public_dof[int(joint.qvel_indices[0])] = native_joint

        public_qpos = np.arange(layout.nq, dtype=np.intp)
        public_qvel = np.arange(layout.nv, dtype=np.intp)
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
                "Motrix native generalized-state order differs from the portable layout"
            )

        expected_actuators = tuple(
            (
                f"{entity.name}/{actuator_name}",
                f"{entity.name}/{actuator_name}",
                f"{entity.name}/{joint_name}",
            )
            for entity in layout.entities
            for actuator_name, joint_name in zip(
                entity.actuator_names, entity.actuator_joint_names, strict=True
            )
        )
        actual_actuators = tuple(
            (
                str(actuator.name),
                str(actuator.name),
                str(actuator.target_name),
            )
            for actuator in sorted(model.actuators, key=lambda item: int(item.index))
        )
        if actual_actuators != expected_actuators:
            raise RuntimeError("Motrix native actuator order or targets differ from source")

        geoms_by_id = {int(geom.index): geom for geom in model.geoms}
        public_to_native_geom = np.full((layout.ngeom,), -1, dtype=np.intp)
        claimed_native_geom_ids: set[int] = set()
        public_geom_id = 0
        missing_geoms: list[str] = []
        for entity in layout.entities:
            for geom in entity.geoms:
                public_name = f"{entity.name}/{geom.name}"
                try:
                    native_geom = resolve_public_geom(str(entity.name), str(geom.name))
                except ValueError as exc:
                    missing_geoms.append(f"{public_name} ({exc})")
                    continue
                native_geom_id = int(native_geom.index)
                if native_geom_id in claimed_native_geom_ids:
                    raise RuntimeError(
                        f"Motrix public geom {public_name!r} aliases native geom "
                        f"{native_geom_id} already claimed by the portable layout"
                    )
                claimed_native_geom_ids.add(native_geom_id)
                public_to_native_geom[public_geom_id] = native_geom_id
                public_geom_id += 1
        if missing_geoms:
            raise RuntimeError(
                f"Motrix native geom names differ from portable layout; missing={missing_geoms}"
            )
        extra_geom_ids = sorted(set(geoms_by_id) - claimed_native_geom_ids)
        if extra_geom_ids:
            extra = [
                str(getattr(geoms_by_id[geom_id], "name", None) or f"<unnamed:{geom_id}>")
                for geom_id in extra_geom_ids
            ]
            raise RuntimeError(
                f"Motrix native geom names differ from portable layout; extra={extra}"
            )

        row_count = int(np.asarray(data.dof_pos).shape[0])
        default_body_mass = np.zeros((row_count, layout.nbody), dtype=np.float32)
        default_body_ipos = np.zeros((row_count, layout.nbody, 3), dtype=np.float32)
        default_dof_armature = np.zeros((layout.nv,), dtype=np_dtype)
        default_dof_frictionloss = np.zeros((layout.nv,), dtype=np_dtype)
        for public_dof, joint in joints_by_public_dof.items():
            default_dof_armature[public_dof] = float(joint.armature)
            default_dof_frictionloss[public_dof] = float(joint.frictionloss)
        for public_id, native_id in enumerate(public_to_native_body):
            if native_id < 0:
                continue
            link = links_by_id[int(native_id)]
            default_body_mass[:, public_id] = np.asarray(
                link.get_mass_override(data), dtype=np_dtype
            ).reshape(-1)
            default_body_ipos[:, public_id] = np.asarray(
                link.get_center_of_mass_override(data), dtype=np_dtype
            ).reshape(row_count, 3)

        default_geom_sizes = np.zeros((layout.ngeom, 3), dtype=np_dtype)
        for public_id, native_id in enumerate(public_to_native_geom):
            default_geom_sizes[public_id] = np.asarray(
                geoms_by_id[int(native_id)].size, dtype=np_dtype
            ).reshape(3)

        default_actuator_kp = np.zeros((layout.nu,), dtype=np.float32)
        default_actuator_kd = np.zeros((layout.nu,), dtype=np.float32)
        for actuator in model.actuators:
            if actuator.typ != "position":
                continue
            index = int(actuator.index)
            default_actuator_kp[index] = _first_scalar(actuator.get_kp_override(data))
            default_actuator_kd[index] = _first_scalar(actuator.get_kd_override(data))

        default_geom_friction = np.zeros((int(model.num_geoms), 3), dtype=np.float32)
        for geom_id, geom in geoms_by_id.items():
            if not callable(getattr(geom, "get_friction_override", None)):
                continue
            default_geom_friction[geom_id] = np.asarray(
                geom.get_friction_override(data), dtype=np_dtype
            ).reshape(row_count, 3)[0]

        return _MotrixPortableBinding(
            links_by_id=links_by_id,
            geoms_by_id=geoms_by_id,
            joints_by_public_dof=joints_by_public_dof,
            kinematic_mocaps=kinematic_mocaps,
            public_to_native_body=public_to_native_body,
            public_to_native_geom=public_to_native_geom,
            default_body_mass=default_body_mass,
            default_body_ipos=default_body_ipos,
            default_dof_armature=default_dof_armature,
            default_dof_frictionloss=default_dof_frictionloss,
            default_geom_sizes=default_geom_sizes,
            default_actuator_kp=default_actuator_kp,
            default_actuator_kd=default_actuator_kd,
            default_geom_friction=default_geom_friction,
        )

    def _validate_non_portable_joint_order(self, model_file: str) -> None:
        """Fail closed when the native generalized-state order differs from the MJCF.

        Whole-MJCF (non-portable) physics-state snapshots serve raw native
        ``dof_pos``/``dof_vel`` rows whose columns are only meaningful to a
        MuJoCo playback shell while Motrix preserves the source's MJCF joint
        order.  This mirrors the portable hard validation in
        :meth:`_bind_portable_layout`: the public addresses are the MJCF
        joints in MuJoCo order, and the native addresses come from the
        materialized model's joints and floating bases.
        """
        from .scene import extract_mjcf_joint_layout

        model = self._model
        native_qpos_by_public: dict[int, int] = {}
        native_qvel_by_public: dict[int, int] = {}
        for entry in extract_mjcf_joint_layout(model_file):
            if entry.kind == "free":
                if not entry.body_name:
                    raise NotImplementedError(
                        "Motrix physics-state playback requires a named body for "
                        "every MJCF freejoint"
                    )
                body = model.get_body(entry.body_name)
                floating_base = None if body is None else body.floatingbase
                if floating_base is None:
                    raise RuntimeError(
                        f"Motrix is missing the MJCF floating root on body {entry.body_name!r}"
                    )
                native_pos = [int(index) for index in floating_base.dof_pos_indices]
                native_vel = [int(index) for index in floating_base.dof_vel_indices]
            else:
                if not entry.name:
                    raise NotImplementedError(
                        "Motrix physics-state playback requires named MJCF joints; "
                        f"a {entry.kind} joint on body {entry.body_name!r} is unnamed"
                    )
                joint = model.get_joint(entry.name)
                if joint is None:
                    raise RuntimeError(f"Motrix is missing MJCF joint {entry.name!r}")
                # MuJoCo assigns one joint's addresses contiguously, so the
                # joint base address plus the per-dof offset is exact.
                native_pos = [
                    int(joint.dof_pos_index) + offset for offset in range(int(joint.num_dof_pos))
                ]
                native_vel = [
                    int(joint.dof_vel_index) + offset for offset in range(int(joint.num_dof_vel))
                ]
            if len(native_pos) != entry.num_dof_pos or len(native_vel) != entry.num_dof_vel:
                raise RuntimeError(
                    f"Motrix joint {entry.name or entry.body_name!r} generalized-state "
                    "widths differ from the MJCF source"
                )
            for offset, native in enumerate(native_pos):
                native_qpos_by_public[entry.qpos_address + offset] = native
            for offset, native in enumerate(native_vel):
                native_qvel_by_public[entry.qvel_address + offset] = native

        num_dof_pos = int(model.num_dof_pos)
        num_dof_vel = int(model.num_dof_vel)
        if len(native_qpos_by_public) != num_dof_pos or len(native_qvel_by_public) != num_dof_vel:
            raise RuntimeError(
                f"Motrix scene generalized-state dimension ({num_dof_pos}, {num_dof_vel}) "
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
                "Motrix native generalized-state order differs from the MJCF joint order"
            )

    def _advance_playback_time(self, nsteps: int) -> None:
        """Advance the host-side playback clock after a completed public step."""
        self._time_view += nsteps * self._sim_dt

    @staticmethod
    def _audit_portable_variant_identity(
        primary: _MotrixPortableRuntime, runtime: _MotrixPortableRuntime
    ) -> None:
        """Require variants to differ only where per-env identity is exposed."""
        model = runtime.model
        if (
            int(model.num_dof_pos) != int(primary.model.num_dof_pos)
            or int(model.num_dof_vel) != int(primary.model.num_dof_vel)
            or int(model.num_actuators) != int(primary.model.num_actuators)
            or int(model.num_links) != int(primary.model.num_links)
            or int(model.num_geoms) != int(primary.model.num_geoms)
        ):
            raise RuntimeError("Motrix variant dimensions differ from the public layout")
        if not np.array_equal(
            runtime.binding.public_to_native_body,
            primary.binding.public_to_native_body,
        ) or not np.array_equal(
            runtime.binding.public_to_native_geom,
            primary.binding.public_to_native_geom,
        ):
            raise RuntimeError(
                "Motrix variant native body/geom order differs from the public layout"
            )
        if set(runtime.binding.joints_by_public_dof) != set(primary.binding.joints_by_public_dof):
            raise RuntimeError("Motrix variant native scalar-joint mapping differs")
        if set(runtime.binding.kinematic_mocaps) != set(primary.binding.kinematic_mocaps):
            raise RuntimeError("Motrix variant native mirror identity differs")
        for index, mocap in runtime.binding.kinematic_mocaps.items():
            primary_mocap = primary.binding.kinematic_mocaps[index]
            if (str(mocap.body.name), int(mocap.body.index)) != (
                str(primary_mocap.body.name),
                int(primary_mocap.body.index),
            ):
                raise RuntimeError("Motrix variant native mirror identity differs")
        if not np.allclose(
            np.asarray(model.actuator_ctrl_limits, dtype=np.float64),
            np.asarray(primary.model.actuator_ctrl_limits, dtype=np.float64),
            rtol=0.0,
            atol=0.0,
        ) or not np.allclose(
            np.asarray(model.joint_limits, dtype=np.float64),
            np.asarray(primary.model.joint_limits, dtype=np.float64),
            rtol=0.0,
            atol=0.0,
        ):
            raise NotImplementedError(
                "Motrix fixed variants do not support differing public control/joint limits"
            )
        if not np.allclose(
            runtime.binding.default_actuator_kp,
            primary.binding.default_actuator_kp,
            rtol=0.0,
            atol=0.0,
        ) or not np.allclose(
            runtime.binding.default_actuator_kd,
            primary.binding.default_actuator_kd,
            rtol=0.0,
            atol=0.0,
        ):
            raise NotImplementedError(
                "Motrix fixed variants do not support differing actuator gains"
            )
        if not np.allclose(
            runtime.binding.default_geom_friction,
            primary.binding.default_geom_friction,
            rtol=0.0,
            atol=0.0,
        ):
            raise NotImplementedError(
                "Motrix fixed variants do not support differing geom friction"
            )

    @staticmethod
    def _portable_native_default_keyframe(model: Any, keyframe_name: str) -> Any:
        """Return the uniquely named native construction keyframe."""
        keys = [key for key in model.keyframes if str(key.name) == keyframe_name]
        if len(keys) != 1:
            raise RuntimeError(
                f"Motrix native keyframe {keyframe_name!r} matched {len(keys)} records"
            )
        return keys[0]

    @staticmethod
    def _portable_native_default_controls(
        model: Any, data: Any, *, keyframe: Any | None, np_dtype: Any
    ) -> np.ndarray:
        """Capture native construction/default-key controls before runtime mutation."""
        row_count = int(np.asarray(data.dof_pos).shape[0])
        control_count = int(model.num_actuators)
        values = np.asarray(data.actuator_ctrls, dtype=np_dtype)
        if values.shape != (row_count, control_count):
            raise RuntimeError(
                "Motrix native controls have shape "
                f"{values.shape}, expected {(row_count, control_count)}"
            )
        if keyframe is not None:
            key_controls = np.asarray(keyframe.ctrl, dtype=np_dtype)
            if key_controls.shape != (control_count,):
                raise RuntimeError(
                    "Motrix native keyframe controls have shape "
                    f"{key_controls.shape}, expected {(control_count,)}"
                )
            values = np.broadcast_to(key_controls, (row_count, control_count)).copy()
        limits = np.asarray(model.actuator_ctrl_limits, dtype=np.float64)
        if limits.shape != (2, control_count):
            raise RuntimeError(
                f"Motrix native control limits have shape {limits.shape}, "
                f"expected {(2, control_count)}"
            )
        lower, upper = limits
        valid_lower = (lower == -np.inf) | np.isfinite(lower)
        valid_upper = (upper == np.inf) | np.isfinite(upper)
        if (
            not np.isfinite(values).all()
            or np.any(np.isnan(limits))
            or np.any(lower > upper)
            or not valid_lower.all()
            or not valid_upper.all()
        ):
            raise RuntimeError("Motrix native default controls or control limits are invalid")
        return np.clip(values, lower, upper).astype(np_dtype, copy=True)

    @staticmethod
    def _portable_apply_native_default_keyframe(
        keyframe: Any, data: Any, *, default_controls: np.ndarray, np_dtype: Any
    ) -> None:
        """Apply the selected native key state before construction defaults are captured."""
        row_count = int(np.asarray(data.dof_pos).shape[0])
        qpos_count = int(np.asarray(data.dof_pos).shape[1])
        qvel_count = int(np.asarray(data.dof_vel).shape[1])
        control_count = int(default_controls.shape[1])
        qpos = np.asarray(keyframe.dof_pos, dtype=np_dtype)
        qvel = np.asarray(keyframe.dof_vel, dtype=np_dtype)
        controls = np.asarray(keyframe.ctrl, dtype=np_dtype)
        if qpos.shape != (qpos_count,) or qvel.shape != (qvel_count,):
            raise RuntimeError(
                "Motrix native keyframe generalized state has shape "
                f"({qpos.shape}, {qvel.shape}), expected "
                f"({(qpos_count,)}, {(qvel_count,)})"
            )
        if controls.shape != (control_count,):
            raise RuntimeError(
                f"Motrix native keyframe controls have shape {controls.shape}, "
                f"expected {(control_count,)}"
            )
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise RuntimeError("Motrix native keyframe generalized state is invalid")
        keyframe.apply(data)
        data.actuator_ctrls = np.ascontiguousarray(default_controls, dtype=np_dtype)
        if not np.allclose(
            np.asarray(data.dof_pos, dtype=np_dtype),
            np.broadcast_to(qpos, (row_count, qpos_count)),
            rtol=0.0,
            atol=0.0,
        ) or not np.allclose(
            np.asarray(data.dof_vel, dtype=np_dtype),
            np.broadcast_to(qvel, (row_count, qvel_count)),
            rtol=0.0,
            atol=0.0,
        ):
            raise RuntimeError("Motrix failed to apply the selected native default keyframe")

    def _require_portable_healthy(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"Motrix backend is closed; cannot run {operation}")
        if self._portable_faulted:
            raise RuntimeError(
                f"Motrix backend state is faulted; cannot run {operation} after a partial "
                "native submission"
            )

    def _whole_model_runtime_state(
        self,
        runtime: Any,
        fields: tuple[str, ...],
        local_rows: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        data = runtime.data if local_rows is None else runtime.data[mtx.DisjointIndices(local_rows)]
        qpos_indices = (
            self._actuator_joint_pos_indices
            if self._actuator_joint_pos_indices is not None
            else self._joint_dof_pos_indices
        )
        qvel_indices = (
            self._actuator_joint_vel_indices
            if self._actuator_joint_vel_indices is not None
            else self._joint_dof_vel_indices
        )
        floating_base = runtime.body.floatingbase
        result: dict[str, np.ndarray] = {}
        if "qpos" in fields:
            if floating_base is not None:
                base_pos = floating_base.get_translation(data)
                base_quat = self._xyzw_to_wxyz(floating_base.get_rotation(data))
            else:
                base_pos = runtime.body_link.get_pose(data)[:, :3]
                base_quat = self._xyzw_to_wxyz(runtime.body_link.get_rotation(data))
            result["qpos"] = np.concatenate(
                (
                    np.asarray(base_pos, dtype=self._np_dtype),
                    np.asarray(base_quat, dtype=self._np_dtype),
                    np.asarray(data.dof_pos, dtype=self._np_dtype)[:, qpos_indices],
                ),
                axis=1,
            )
        if "qvel" in fields:
            if floating_base is not None:
                base_lin_vel = floating_base.get_global_linear_velocity(data)
                root_indices = np.asarray(floating_base.dof_vel_indices[3:6], dtype=np.intp)
                base_ang_vel = np.asarray(data.dof_vel, dtype=self._np_dtype)[:, root_indices]
            else:
                base_lin_vel = runtime.body_link.get_linear_velocity(data)
                base_ang_vel = np.zeros((int(np.asarray(data.dof_vel).shape[0]), 3))
            result["qvel"] = np.concatenate(
                (
                    np.asarray(base_lin_vel, dtype=self._np_dtype),
                    np.asarray(base_ang_vel, dtype=self._np_dtype),
                    np.asarray(data.dof_vel, dtype=self._np_dtype)[:, qvel_indices],
                ),
                axis=1,
            )
        return result

    def _whole_model_state(
        self,
        fields: tuple[str, ...],
        rows: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        selected_rows = (
            np.arange(self._num_envs, dtype=np.intp)
            if rows is None
            else np.asarray(rows, dtype=np.intp)
        )
        qpos_width = 7 + len(
            self._actuator_joint_pos_indices
            if self._actuator_joint_pos_indices is not None
            else self._joint_dof_pos_indices
        )
        qvel_width = 6 + len(
            self._actuator_joint_vel_indices
            if self._actuator_joint_vel_indices is not None
            else self._joint_dof_vel_indices
        )
        widths = {"qpos": qpos_width, "qvel": qvel_width}
        result = {
            name: np.empty((selected_rows.size, widths[name]), dtype=self._np_dtype)
            for name in fields
        }
        assignment = self._portable_variant_assignment
        assert assignment is not None
        row_variants = assignment[selected_rows]
        for runtime in self._whole_model_runtimes:
            selected = np.flatnonzero(row_variants == runtime.variant)
            if selected.size == 0:
                continue
            public_rows = selected_rows[selected]
            local_rows = None if rows is None else runtime.local_rows(public_rows)
            values = self._whole_model_runtime_state(runtime, fields, local_rows)
            destination = runtime.rows if rows is None else selected
            for name in fields:
                result[name][destination] = values[name]
        return result

    def _whole_model_sensor_value(self, name: str) -> np.ndarray:
        values: np.ndarray | None = None
        for runtime in self._whole_model_runtimes:
            geom_pair = runtime.found_contact_geom_pairs.get(name)
            joint_sources = runtime.joint_actuator_force_sensors.get(name)
            if joint_sources is not None:
                native_values = np.asarray(
                    _read_joint_actuator_force_sensor(runtime.model, runtime.data, joint_sources),
                    dtype=self._np_dtype,
                )
            elif geom_pair is None:
                native_values = np.asarray(
                    runtime.model.get_sensor_value(name, runtime.data), dtype=self._np_dtype
                )
            else:
                native_values = np.asarray(
                    runtime.model.get_contact_query(runtime.data).is_colliding(
                        np.asarray((geom_pair,), dtype=np.uint32)
                    ),
                    dtype=self._np_dtype,
                )
            if native_values.ndim < 1 or native_values.shape[0] != runtime.rows.size:
                raise RuntimeError(
                    f"Motrix sensor {name!r} returned invalid variant shape "
                    f"{native_values.shape} for {runtime.rows.size} rows"
                )
            if values is None:
                values = np.empty((self._num_envs, *native_values.shape[1:]), dtype=self._np_dtype)
            elif values.shape[1:] != native_values.shape[1:]:
                raise RuntimeError(f"Motrix sensor {name!r} dimensions differ across variants")
            values[runtime.rows] = native_values
        if values is None:
            raise RuntimeError(f"Motrix sensor {name!r} has no native runtime")
        return values

    def _whole_model_sensor_values(self, names: tuple[str, ...]) -> np.ndarray:
        if not names:
            return np.empty((self._num_envs, 0), dtype=self._np_dtype)
        values = [
            self._whole_model_sensor_value(name).reshape(self._num_envs, -1) for name in names
        ]
        return self._sensor_values_public_quat_order(np.concatenate(values, axis=1), names)

    def _portable_state_qpos(self) -> np.ndarray:
        layout = self.get_scene_layout()
        values = np.empty((self._num_envs, layout.nq), dtype=self._np_dtype)
        for runtime in self._portable_runtimes:
            values[runtime.rows] = self._motrix_qpos_to_mujoco(
                np.asarray(runtime.data.dof_pos, dtype=self._np_dtype)
            )
        return values

    def _portable_state_qvel(self) -> np.ndarray:
        layout = self.get_scene_layout()
        values = np.empty((self._num_envs, layout.nv), dtype=self._np_dtype)
        for runtime in self._portable_runtimes:
            values[runtime.rows] = np.asarray(runtime.data.dof_vel, dtype=self._np_dtype)
        return values

    def _portable_sensor_value(self, name: str) -> np.ndarray:
        values: np.ndarray | None = None
        for runtime in self._portable_runtimes:
            geom_pair = runtime.found_contact_geom_pairs.get(name)
            joint_sources = runtime.joint_actuator_force_sensors.get(name)
            if joint_sources is not None:
                native_values = np.asarray(
                    _read_joint_actuator_force_sensor(runtime.model, runtime.data, joint_sources),
                    dtype=self._np_dtype,
                )
            elif geom_pair is None:
                native_values = np.asarray(
                    runtime.model.get_sensor_value(name, runtime.data), dtype=self._np_dtype
                )
            else:
                # MotrixSim 0.8.2 broadcasts a found sensor's batch-wide any-contact
                # bit to every row; its public ContactQuery remains row-local.
                native_values = np.asarray(
                    runtime.model.get_contact_query(runtime.data).is_colliding(
                        np.asarray((geom_pair,), dtype=np.uint32)
                    ),
                    dtype=self._np_dtype,
                )
            if native_values.ndim < 1:
                raise RuntimeError(
                    f"Motrix sensor {name!r} returned scalar values with shape "
                    f"{native_values.shape}"
                )
            if native_values.shape[0] != runtime.rows.size:
                raise RuntimeError(
                    f"Motrix sensor {name!r} returned {native_values.shape[0]} rows for "
                    f"{runtime.rows.size} native environments"
                )
            if values is None:
                values = np.empty((self._num_envs, *native_values.shape[1:]), dtype=self._np_dtype)
            elif values.shape[1:] != native_values.shape[1:]:
                raise RuntimeError(
                    f"Motrix sensor {name!r} dimensions differ across fixed variants: "
                    f"{values.shape[1:]} and {native_values.shape[1:]}"
                )
            values[runtime.rows] = native_values
        if values is None:
            raise RuntimeError(f"Motrix sensor {name!r} has no native runtime")
        return values

    def _read_single_sensor_value(self, name: str, data: Any) -> np.ndarray:
        sources = self._joint_actuator_force_sensors.get(name)
        if sources is None:
            return np.asarray(self._model.get_sensor_value(name, data), dtype=self._np_dtype)
        return np.asarray(
            _read_joint_actuator_force_sensor(self._model, data, sources),
            dtype=self._np_dtype,
        )

    def _read_single_sensor_values(self, names: Sequence[str], data: Any) -> np.ndarray:
        """Read the named sensors one by one, resolving aggregate sensors by name.

        This is the per-name path for callers that request a
        ``<jointactuatorfrc>`` aggregate directly. Packed reads request the
        aggregate's native source sensors instead and take one batched native
        call (see ``tensor._read_sensor_sources``).
        """
        values = [
            self._read_single_sensor_value(name, data).reshape(data.dof_pos.shape[0], -1)
            for name in names
        ]
        return np.concatenate(values, axis=1)

    def _read_native_sensor_widths(self) -> dict[str, int]:
        """Cache public sensor widths once for packed quaternion reordering."""

        widths: dict[str, int] = {}
        for name in sorted(self._sensor_names):
            native = self._read_single_sensor_value(name, self._data)
            if native.ndim < 2:
                raise RuntimeError(
                    f"Motrix sensor {name!r} returned scalar values with shape {native.shape}"
                )
            widths[name] = int(native.shape[-1])
        return widths

    def _sensor_values_public_quat_order(
        self, values: np.ndarray, names: Sequence[str]
    ) -> np.ndarray:
        """Convert native Motrix FrameQuat rows from ``xyzw`` to public ``wxyz``.

        MotrixSim's general link APIs expose ``quat_order='xyzw'`` and FrameQuat
        sensor values follow that native convention. MuJoCo framequat sensors and
        UniSim public pose views use ``wxyz``, so only the declared FrameQuat
        columns are reordered at this owner boundary.
        """

        quat_names = self._frame_quat_sensor_names.intersection(names)
        if not quat_names:
            return values
        expected_width = sum(self._sensor_widths[name] for name in names)
        array = np.asarray(values)
        if array.ndim < 2 or int(array.shape[-1]) != expected_width:
            raise RuntimeError(
                f"Motrix sensor batch has width {array.shape[-1]}; expected {expected_width} "
                f"for {tuple(names)}"
            )
        result = array.copy()
        cursor = 0
        for name in names:
            width = self._sensor_widths[name]
            if name in quat_names:
                if width != 4:
                    raise RuntimeError(
                        f"Motrix FrameQuat sensor {name!r} has width {width}, expected 4"
                    )
                native = array[..., cursor : cursor + 4]
                result[..., cursor : cursor + 4] = np.concatenate(
                    (native[..., 3:4], native[..., 0:3]), axis=-1
                )
            cursor += width
        return result

    def _portable_sensor_values(self, names: tuple[str, ...]) -> np.ndarray:
        if not names:
            return np.empty((self._num_envs, 0), dtype=self._np_dtype)
        values = [self._portable_sensor_value(name).reshape(self._num_envs, -1) for name in names]
        return self._sensor_values_public_quat_order(np.concatenate(values, axis=1), names)

    def _portable_entity_roots(self) -> np.ndarray:
        layout = self.get_scene_layout()
        roots = np.zeros((self._num_envs, len(layout.entities), 13), dtype=np.float32)
        velocities = self._ensure_link_velocity_cache()
        poses = self._ensure_link_pose_cache()
        for entity_index, entity in enumerate(layout.entities):
            root_public_id = entity.body_ids[0]
            native_id = int(self._portable_public_to_native_body[root_public_id])
            roots[:, entity_index, :3] = poses[:, native_id, :3]
            roots[:, entity_index, 3:7] = self._xyzw_to_wxyz(poses[:, native_id, 3:])
            roots[:, entity_index, 7:10] = velocities[:, native_id, :3]
            roots[:, entity_index, 10:] = velocities[:, native_id, 3:]
        return roots

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            return self.get_body_ids(names)
        ids: list[int] = []
        for name in names:
            link_id = self._model.get_link_index(name)
            if link_id is None or link_id < 0:
                raise ValueError(f"Motion body '{name}' not found in Motrix model")
            # Motion datasets use MuJoCo-style body ids, where worldbody is id 0.
            ids.append(int(link_id) + 1)
        return np.array(ids, dtype=np.int32)

    # ------------------------------------------------------------------ #
    # Properties                                                         #
    # ------------------------------------------------------------------ #

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data

    @property
    def cpu_ids(self) -> tuple[int, ...] | None:
        """CPU block requested for MotrixSim workers, or ``None`` for the default policy.

        Worker ``i`` is pinned to ``cpu_ids[i % len(cpu_ids)]``. The value is
        the validated construction request; a pool already initialized by an
        earlier MotrixSim user in this process keeps its own mapping (a
        construction-time warning reports that conflict).
        """
        return self._cpu_ids

    # ------------------------------------------------------------------ #
    # Model properties                                                   #
    # ------------------------------------------------------------------ #

    @property
    def num_actuators(self) -> int:
        return int(self._model.num_actuators)

    @property
    def num_dof_vel(self) -> int:
        return int(len(self._joint_dof_vel_indices))

    def get_actuator_ctrl_range(self) -> np.ndarray:
        arr: np.ndarray = np.array(self._model.actuator_ctrl_limits, dtype=self._np_dtype)
        result: np.ndarray = arr.T.copy()
        return result

    def get_actuator_names(self) -> tuple[str, ...]:
        actuators = sorted(self._model.actuators, key=lambda actuator: int(actuator.index))
        names = tuple(str(actuator.name) for actuator in actuators)
        if len(names) != self.num_actuators or any(not name for name in names):
            raise NotImplementedError(
                "backend 'motrix' capability 'actuator names' requires one non-empty name "
                f"per control column; received {names}"
            )
        if len(set(names)) != len(names):
            raise NotImplementedError(
                "backend 'motrix' capability 'actuator names' requires unique names; "
                f"received {names}"
            )
        return names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        actuators = sorted(self._model.actuators, key=lambda actuator: int(actuator.index))
        names: list[str] = []
        for actuator in actuators:
            if actuator.target_type != "joint":
                raise NotImplementedError(
                    "backend 'motrix' capability 'actuator target joint' requires a joint "
                    f"transmission; actuator '{actuator.name}' targets '{actuator.target_type}'"
                )
            joint = self._model.get_joint(actuator.target_name)
            if joint is None or int(joint.num_dof_pos) != 1 or int(joint.num_dof_vel) != 1:
                raise NotImplementedError(
                    "backend 'motrix' capability 'actuator target joint' requires a "
                    f"single-DoF joint; actuator '{actuator.name}' targets "
                    f"'{actuator.target_name}'"
                )
            names.append(str(actuator.target_name))
        if len(names) != self.num_actuators:
            raise NotImplementedError(
                "backend 'motrix' capability 'actuator target joint' returned "
                f"{len(names)} targets for {self.num_actuators} actuators"
            )
        return tuple(names)

    def get_terrain_spawn_data(self) -> TerrainSpawnData | None:
        return self._terrain_spawn_data

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        if self._portable_mode:
            if name != "home":
                raise NotImplementedError(
                    "portable Motrix scenes expose only the construction default keyframe"
                )
            return self._portable_default_qpos.copy()
        runtime = None
        if self._whole_model_variant_mode:
            assignment = self._portable_variant_assignment
            assert assignment is not None
            runtime = next(
                runtime
                for runtime in self._whole_model_runtimes
                if runtime.variant == int(assignment[0])
            )
        model = self._model if runtime is None else runtime.model
        if hasattr(model, "keyframes") and model.num_keyframes > 0:
            qpos = np.array(model.keyframes[0].dof_pos, dtype=self._np_dtype)
        else:
            qpos = np.array(model.compute_init_dof_pos(), dtype=self._np_dtype)
        if runtime is None:
            return self._motrix_qpos_to_mujoco(qpos)
        return self._whole_model_native_qpos_to_public(qpos, runtime=runtime)

    def get_default_qpos(self) -> np.ndarray:
        """Return the default public qpos row in the active profile's layout.

        The width matches ``get_public_state_widths().nq`` so the row is
        directly compatible with ``set_state_tensor``; portable scenes report
        the env-0 canonical row of the composed layout.
        """
        if self._portable_mode:
            return self._portable_default_qpos[0].copy()
        if self._whole_model_variant_mode:
            return self._whole_model_default_qpos[0].copy()
        native = np.array(self._model.compute_init_dof_pos(), dtype=self._np_dtype)
        return self._motrix_qpos_to_mujoco(native)

    def _whole_model_native_qpos_to_public(
        self, qpos: np.ndarray, *, runtime: Any | None = None
    ) -> np.ndarray:
        """Project native whole-MJCF qpos rows onto the canonical public layout."""
        native = np.asarray(qpos, dtype=self._np_dtype)
        indices = (
            self._actuator_joint_pos_indices
            if self._actuator_joint_pos_indices is not None
            else self._joint_dof_pos_indices
        )
        tail = native[np.asarray(indices, dtype=np.intp)]
        floating_base = self._body_floatingbase if runtime is None else runtime.body.floatingbase
        if floating_base is not None:
            root = native[..., np.asarray(floating_base.dof_pos_indices, dtype=np.intp)].copy()
            root[..., 3:7] = self._xyzw_to_wxyz(root[..., 3:7])
            return np.concatenate((root, tail), axis=-1)
        # Fixed-base models prepend the static base link pose to the public
        # block even though it has no native DoF counterpart.
        body_link = self._body_link if runtime is None else runtime.body_link
        data = self._data if runtime is None else runtime.data
        base_pos = np.asarray(body_link.get_pose(data), dtype=self._np_dtype)[0, :3]
        base_quat = self._xyzw_to_wxyz(np.asarray(body_link.get_rotation(data)))[0]
        return np.concatenate((base_pos, base_quat, tail))

    def get_default_dof_pos(self) -> np.ndarray:
        if self._portable_mode:
            indices = (
                self._actuator_joint_pos_indices
                if self._actuator_joint_pos_indices is not None
                else self._joint_dof_pos_indices
            )
            return np.asarray(self._portable_default_qpos[0, indices], dtype=self._np_dtype).copy()
        if self._whole_model_variant_mode:
            return self._whole_model_default_qpos[0, 7:].copy()
        qpos = np.asarray(self._model.compute_init_dof_pos(), dtype=self._np_dtype)
        return np.asarray(qpos[self._joint_dof_pos_indices], dtype=self._np_dtype).copy()

    def get_init_qvel(self) -> np.ndarray:
        """Return a zero public qvel row matching ``get_public_state_widths().nv``."""
        if self._portable_mode:
            return self._portable_default_qvel[0].copy()
        if self._whole_model_variant_mode:
            return self._whole_model_default_qvel[0].copy()
        return np.zeros((int(self._model.num_dof_vel),), dtype=self._np_dtype)

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if self._portable_mode:
            layout = self.get_scene_layout()
            entity_name, separator, local_name = str(root_body_name).partition("/")
            if not separator:
                matches = [
                    entity for entity in layout.entities if entity.root_body == root_body_name
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"portable Motrix root {root_body_name!r} matched {len(matches)} entities"
                    )
                entity = matches[0]
            else:
                entity = layout.get_entity(entity_name)
            if entity.root_mode != "floating" or local_name != entity.root_body:
                raise ValueError(
                    f"portable Motrix root {root_body_name!r} does not own a floating base"
                )
            return RootStateLayout(
                qpos_indices=entity.root_qpos_indices,
                qvel_indices=entity.root_qvel_indices,
            )
        if self._whole_model_variant_mode and root_body_name != self._base_name:
            raise NotImplementedError(
                "whole-MJCF fixed-variant Motrix public state publishes only the configured "
                f"base '{self._base_name}' root; body '{root_body_name}' has no public "
                "root columns"
            )
        body = self._model.get_body(root_body_name)
        if body is None:
            raise ValueError(f"Body '{root_body_name}' not found in Motrix model")
        floating_base = body.floatingbase
        if floating_base is None:
            raise NotImplementedError(
                "backend 'motrix' capability 'root-state layout' requires body "
                f"'{root_body_name}' to own a floating base"
            )
        if self._whole_model_variant_mode:
            return RootStateLayout(qpos_indices=tuple(range(7)), qvel_indices=tuple(range(6)))
        return RootStateLayout(
            qpos_indices=tuple(int(index) for index in floating_base.dof_pos_indices),
            qvel_indices=tuple(int(index) for index in floating_base.dof_vel_indices),
        )

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        if self._portable_mode:
            layout = self.get_scene_layout()
            return np.asarray(
                layout.get_body_ids(tuple(str(name) for name in names)), dtype=np.int32
            )
        ids: list[int] = []
        for name in names:
            bid = self._link_index_by_public_name.get(str(name))
            if bid is None:
                bid = self._model.get_link_index(name)
            if bid is None or bid < 0:
                raise ValueError(f"Body '{name}' not found in Motrix model")
            ids.append(int(bid))
        return np.array(ids, dtype=np.int32)

    def get_body_root_ids(self) -> np.ndarray:
        """Return kinematic tree root body ID per body."""
        if self._portable_mode:
            layout = self.get_scene_layout()
            max_id = max(
                (int(body_id) for entity in layout.entities for body_id in entity.body_ids),
                default=-1,
            )
            roots = np.zeros((max_id + 1,), dtype=np.int32)
            for entity in layout.entities:
                root_id = int(entity.body_ids[entity.body_names.index(entity.root_body)])
                for body_id in entity.body_ids:
                    roots[int(body_id)] = root_id
            return roots
        return np.zeros((int(self._model.num_links),), dtype=np.int32)

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        ids: list[int] = []
        for name in names:
            sid = self._model.get_site_index(name)
            if sid is None or sid < 0:
                raise ValueError(f"Site '{name}' not found in Motrix model")
            ids.append(int(sid))
        return np.array(ids, dtype=np.int32)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        indices: list[int] = []
        for name in names:
            joint = self._resolve_single_dof_joint(name)
            indices.append(int(joint.dof_vel_index))
        return np.array(indices, dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        indices: list[int] = []
        for name in names:
            joint = self._resolve_single_dof_joint(name)
            indices.append(self._joint_dof_local_index(name, int(joint.dof_pos_index), pos=True))
        return np.array(indices, dtype=np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        indices: list[int] = []
        for name in names:
            joint = self._resolve_single_dof_joint(name)
            indices.append(self._joint_dof_local_index(name, int(joint.dof_vel_index), pos=False))
        return np.array(indices, dtype=np.int32)

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        indices = [self._joint_state_index(name, pos=True) for name in names]
        return np.asarray(indices, dtype=np.int32)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        indices = [self._joint_state_index(name, pos=False) for name in names]
        return np.asarray(indices, dtype=np.int32)

    def _joint_state_index(self, name: str, *, pos: bool) -> int:
        joint = self._resolve_single_dof_joint(name)
        model_index = int(joint.dof_pos_index if pos else joint.dof_vel_index)
        if self._portable_mode:
            # Portable materialization already validates that native columns equal
            # the composed public columns, including any entity root blocks.
            return model_index
        if self._whole_model_variant_mode:
            local_index = self._joint_dof_local_index(name, model_index, pos=pos)
            return local_index + (7 if pos else 6)
        return model_index

    @staticmethod
    def _portable_site_names(model: Any) -> tuple[str, ...]:
        names = tuple(str(site.name) if site.name is not None else "" for site in model.sites)
        if any(not name for name in names) or len(set(names)) != len(names):
            raise RuntimeError(
                "portable Motrix site Jacobians require unique non-empty native site names"
            )
        return names

    @staticmethod
    def _select_site_jacobian(
        site: Any,
        jacobian: np.ndarray,
        dof_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        site_dof_indices = np.asarray(site.dof_vel_indices, dtype=np.int64).reshape(-1)
        if len(np.unique(site_dof_indices)) != len(site_dof_indices):
            raise ValueError("Motrix site Jacobian contains duplicate DoF indices")
        columns_by_dof = {
            int(dof_index): column for column, dof_index in enumerate(site_dof_indices)
        }
        columns: list[int] = []
        for dof_index in dof_indices:
            key = int(dof_index)
            if key not in columns_by_dof:
                raise ValueError(f"DoF index {key} is not present in site Jacobian")
            columns.append(columns_by_dof[key])

        selected = jacobian[:, :, np.asarray(columns, dtype=np.intp)]
        # Motrix returns angular rows first and linear rows second.
        return selected[:, 3:6, :], selected[:, 0:3, :]

    def get_site_jacobian_w(
        self,
        site_id: int,
        dof_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._whole_model_variant_mode:
            raise NotImplementedError(
                "whole-MJCF fixed-variant Motrix scenes do not expose site Jacobians"
            )
        sid = int(site_id)
        if sid < 0 or sid >= int(self._model.num_sites):
            raise ValueError(f"site_id out of range: {sid}")

        requested = np.asarray(dof_indices, dtype=np.int64)
        dof_count = (
            int(self._entity_layout.nv)
            if self._portable_mode and self._entity_layout is not None
            else int(self._model.num_dof_vel)
        )
        if requested.ndim != 1 or np.any(requested < 0) or np.any(requested >= dof_count):
            raise ValueError("site Jacobian DoF indices must be a one-dimensional in-range array")

        if not self._portable_mode:
            site = self._model.sites[sid]
            jac = np.asarray(site.get_jacobian(self._data), dtype=self._np_dtype)
            if jac.ndim != 3 or jac.shape[0] != self._num_envs or jac.shape[1] != 6:
                raise ValueError(
                    f"Motrix site Jacobian for site {sid} must have shape "
                    f"({self._num_envs}, 6, n), got {jac.shape}"
                )
            jacp, jacr = self._select_site_jacobian(site, jac, requested)
            if jacp.shape != (self._num_envs, 3, requested.size):
                raise ValueError("Motrix site Jacobian has an invalid selected shape")
            if not np.isfinite(jacp).all() or not np.isfinite(jacr).all():
                raise ValueError("Motrix site Jacobian contains NaN or Inf")
            return jacp, jacr

        primary_site = self._model.sites[sid]
        primary_names = self._portable_site_names(self._model)
        site_name = primary_names[sid]
        primary_parent = primary_site.parent_link
        primary_parent_name = None if primary_parent is None else str(primary_parent.name)
        primary_dofs = np.asarray(primary_site.dof_vel_indices, dtype=np.int64).reshape(-1)
        jacp = np.empty((self._num_envs, 3, requested.size), dtype=self._np_dtype)
        jacr = np.empty((self._num_envs, 3, requested.size), dtype=self._np_dtype)

        for runtime in self._portable_runtimes:
            native_names = self._portable_site_names(runtime.model)
            if set(native_names) != set(primary_names):
                raise RuntimeError("Motrix fixed-variant site names differ from the public layout")
            native_sid = runtime.model.get_site_index(site_name)
            if native_sid is None or int(native_sid) < 0:
                raise RuntimeError(
                    f"Motrix fixed variant {runtime.variant} is missing site {site_name!r}"
                )
            site = runtime.model.sites[int(native_sid)]
            native_parent = site.parent_link
            native_parent_name = None if native_parent is None else str(native_parent.name)
            native_dofs = np.asarray(site.dof_vel_indices, dtype=np.int64).reshape(-1)
            if native_parent_name != primary_parent_name or not np.array_equal(
                native_dofs, primary_dofs
            ):
                raise RuntimeError(
                    f"Motrix fixed variant {runtime.variant} site {site_name!r} identity differs"
                )

            jac = np.asarray(site.get_jacobian(runtime.data), dtype=self._np_dtype)
            if (
                jac.ndim != 3
                or jac.shape[0] != runtime.rows.size
                or jac.shape[1] != 6
                or jac.shape[2] != native_dofs.size
            ):
                raise ValueError(
                    f"Motrix site Jacobian for site {site_name!r} must have shape "
                    f"({runtime.rows.size}, 6, {native_dofs.size}), got {jac.shape}"
                )
            runtime_jacp, runtime_jacr = self._select_site_jacobian(site, jac, requested)
            if (
                runtime_jacp.shape != (runtime.rows.size, 3, requested.size)
                or not np.isfinite(runtime_jacp).all()
                or not np.isfinite(runtime_jacr).all()
            ):
                raise ValueError("Motrix portable site Jacobian has invalid shape or values")
            jacp[runtime.rows] = runtime_jacp
            jacr[runtime.rows] = runtime_jacr

        return jacp, jacr

    def _resolve_single_dof_joint(self, name: str):
        jid = self._model.get_joint_index(name)
        if jid is None or jid < 0:
            raise ValueError(f"Joint '{name}' not found in Motrix model")
        joint = self._model.joints[int(jid)]
        if int(getattr(joint, "num_dof_vel", 1)) != 1:
            raise ValueError(f"Joint '{name}' is not a single-DoF joint")
        return joint

    def _joint_dof_local_index(self, name: str, model_index: int, *, pos: bool) -> int:
        all_indices = self._joint_dof_pos_indices if pos else self._joint_dof_vel_indices
        matches = np.flatnonzero(all_indices == int(model_index))
        if matches.size != 1:
            space = "qpos" if pos else "qvel"
            raise ValueError(f"Joint '{name}' {space} index {model_index} is not in joint DoFs")
        return int(matches[0])

    def get_geom_id(self, name: str) -> int:
        if self._portable_mode:
            layout = self.get_scene_layout()
            return int(layout.get_geom_ids((str(name),))[0])
        geom_id = self._model.get_geom_index(name)
        if geom_id is None or geom_id < 0:
            raise ValueError(f"Geom '{name}' not found in Motrix model")
        return int(geom_id)

    def get_geom_size(self, name: str) -> np.ndarray:
        if (
            self._portable_mode
            and self._portable_variant_assignment is not None
            and not self._portable_uniform_mesh_variants
        ):
            geom_id = self.get_geom_id(name)
            variant_sizes = self._portable_variant_geom_sizes
            assert variant_sizes is not None
            sizes = variant_sizes[:, geom_id]
            if not np.all(sizes == sizes[0]):
                raise NotImplementedError(
                    "Motrix fixed variants do not expose non-uniform public geometry sizes"
                )
        if self._whole_model_variant_mode:
            geom_id = self.get_geom_id(name)
            sizes = self._whole_model_geom_sizes[:, geom_id]
            if not np.all(sizes == sizes[0]):
                raise NotImplementedError(
                    "Motrix fixed variants do not expose non-uniform public geometry sizes"
                )
        if self._portable_mode:
            # Public geom names may be layout-synthesized for unnamed native
            # geoms; resolve through the audited public->native binding.
            geom_id = self.get_geom_id(name)
            native_geom_id = int(self._portable_public_to_native_geom[geom_id])
            geom = self._geoms_by_id[native_geom_id]
            return np.asarray(geom.size, dtype=np.float64).copy()
        geom = _require_not_none(
            self._model.get_geom(name),
            f"Geom '{name}' not found in Motrix model",
        )
        return np.asarray(geom.size, dtype=np.float64).copy()

    def get_body_mass(self) -> np.ndarray:
        if self._portable_mode:
            return self._portable_default_body_mass.copy()
        if self._whole_model_variant_mode:
            return self._whole_model_default_body_mass.copy()
        return self._default_body_mass.copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if self._portable_mode:
            if env_ids is None:
                return self._portable_default_body_ipos[0].copy()
            rows = selected_state_rows(env_ids, self._num_envs)
            return self._portable_default_body_ipos[rows].copy()
        if self._whole_model_variant_mode:
            rows = selected_state_rows(env_ids, self._num_envs)
            return self._whole_model_default_body_ipos[rows].copy()
        if env_ids is not None:
            raise NotImplementedError("MotrixBackend does not expose per-environment body ipos")
        return self._default_body_ipos.copy()

    def get_body_subtree_ids(self, root_body_id: int) -> np.ndarray:
        if self._portable_mode:
            root_id = int(root_body_id)
            for entity in self.get_scene_layout().entities:
                body_id_by_name = dict(zip(entity.body_names, entity.body_ids, strict=True))
                if root_id not in body_id_by_name.values():
                    continue
                root_name = next(
                    name for name, body_id in body_id_by_name.items() if body_id == root_id
                )
                descendants = {root_name}
                pending = [root_name]
                while pending:
                    parent = pending.pop()
                    for body, body_parent in zip(
                        entity.body_names, entity.body_parent_names, strict=True
                    ):
                        if body_parent == parent and body not in descendants:
                            descendants.add(body)
                            pending.append(body)
                return np.asarray(
                    sorted(body_id_by_name[name] for name in descendants), dtype=np.int32
                )
            raise ValueError(f"portable Motrix body id {root_id} is not owned by an entity")
        root_id = int(root_body_id)
        if root_id < 0 or root_id >= int(self._model.num_links):
            raise ValueError(f"root_body_id out of range: {root_id}")
        if root_id != int(self._body_link.index):
            raise NotImplementedError(
                "MotrixBackend only exposes the configured base articulation subtree"
            )

        subtree_ids = {root_id}
        for link in self._model.links:
            link_id = int(link.index)
            joint_indices = getattr(link, "joint_indices", ())
            if link_id != root_id and len(joint_indices) > 0:
                subtree_ids.add(link_id)
        return np.asarray(sorted(subtree_ids), dtype=np.int32)

    def get_geom_names(self) -> tuple[str, ...]:
        if self._portable_mode:
            return tuple(
                f"{entity.name}/{geom.name}"
                for entity in self.get_scene_layout().entities
                for geom in entity.geoms
            )
        return tuple(
            str(getattr(self._geoms_by_id[geom_id], "name", "") or "")
            for geom_id in range(int(self._model.num_geoms))
        )

    def get_geom_body_ids(self) -> np.ndarray:
        if self._portable_mode:
            layout = self.get_scene_layout()
            values = np.zeros((layout.ngeom,), dtype=np.int32)
            offset = 0
            for entity in layout.entities:
                for geom in entity.geoms:
                    values[offset] = entity.body_ids[entity.body_names.index(geom.body_name)]
                    offset += 1
            return values
        body_ids = np.zeros((int(self._model.num_geoms),), dtype=np.int32)
        for geom_id in range(int(self._model.num_geoms)):
            link = getattr(self._geoms_by_id[geom_id], "link", None)
            if link is None:
                body_ids[geom_id] = -1
            else:
                body_ids[geom_id] = int(link.index)
        return body_ids

    def get_geom_contact_masks(self) -> tuple[np.ndarray, np.ndarray]:
        if self._portable_mode:
            mapping = self._portable_public_to_native_geom
            contype, conaffinity = self._native_geom_contact_masks()
            return contype[mapping], conaffinity[mapping]
        contype = np.zeros((int(self._model.num_geoms),), dtype=np.int32)
        conaffinity = np.zeros((int(self._model.num_geoms),), dtype=np.int32)
        for geom_id in range(int(self._model.num_geoms)):
            geom = self._geoms_by_id[geom_id]
            if not hasattr(geom, "collision_group") or not hasattr(geom, "collision_affinity"):
                raise NotImplementedError("Motrix geom objects do not expose contact masks")
            contype[geom_id] = int(geom.collision_group)
            conaffinity[geom_id] = int(geom.collision_affinity)
        return contype, conaffinity

    def _native_geom_contact_masks(self) -> tuple[np.ndarray, np.ndarray]:
        contype = np.zeros((int(self._model.num_geoms),), dtype=np.int32)
        conaffinity = np.zeros((int(self._model.num_geoms),), dtype=np.int32)
        for geom_id, geom in self._geoms_by_id.items():
            if not hasattr(geom, "collision_group") or not hasattr(geom, "collision_affinity"):
                raise NotImplementedError("Motrix geom objects do not expose contact masks")
            contype[geom_id] = int(geom.collision_group)
            conaffinity[geom_id] = int(geom.collision_affinity)
        return contype, conaffinity

    def get_geom_friction(self) -> np.ndarray:
        if self._portable_mode:
            if not self._supports_geom_friction_override:
                raise NotImplementedError("Motrix geom friction override is not available")
            return self._default_geom_friction[self._portable_public_to_native_geom].copy()
        if not self._supports_geom_friction_override:
            raise NotImplementedError("Motrix geom friction override is not available")
        if self._whole_model_variant_mode:
            values = self._whole_model_default_geom_friction
            if not np.all(values == values[0]):
                raise NotImplementedError(
                    "Motrix fixed variants do not expose non-uniform public geom friction"
                )
        return self._default_geom_friction.copy()

    def get_gravity(self) -> np.ndarray:
        if self._whole_model_variant_mode:
            values = self._whole_model_default_gravity
            if not np.all(values == values[0]):
                raise NotImplementedError(
                    "Motrix fixed variants do not expose non-uniform public gravity"
                )
        return np.asarray(self._model.options.gravity, dtype=np.float64).copy()

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        """Return single-DoF joint limits in backend DOF order.

        Motrix stores the model-wide limits as a ``(2, num_dof)`` table,
        whereas the UniLab backend contract exposes the MuJoCo-shaped
        ``(num_dof, 2)`` table.  This is materialized once by ``Entity`` and
        never queried from a task hot path.
        """
        self._reject_named_joint_ranges(names, "joint ranges")
        raw_limits = np.asarray(self._model.joint_limits, dtype=self._np_dtype)
        if raw_limits.ndim != 2 or raw_limits.shape != (2, self.num_dof_vel):
            raise ValueError(
                "Motrix joint limits must have shape (2, num_dof); "
                f"received {raw_limits.shape} for {self.num_dof_vel} DOFs"
            )
        return np.array(raw_limits.T, copy=True)

    def get_scene_layout(self) -> CompiledSceneLayout:
        if self._entity_layout is None:
            return super().get_scene_layout()
        self._require_portable_healthy("get_scene_layout")
        return self._entity_layout

    def get_ray_scene_description(
        self, body_names: Sequence[str] | None = None
    ) -> "RaySceneDescription":
        """Return detached ray geometry read from the compiled native scene."""
        self._require_portable_healthy("get_ray_scene_description")
        self._require_ray_projection("get_ray_scene_description")
        return ray_scene_from_motrix_scene(
            self._model, link_names=self._pose_body_names(), body_names=body_names
        )

    def get_ray_collision_description(
        self, body_names: Sequence[str] | None = None
    ) -> "RayCollisionDescription":
        """Return detached collision geometry read from the compiled native scene."""
        self._require_portable_healthy("get_ray_collision_description")
        self._require_ray_projection("get_ray_collision_description")
        return ray_collision_from_motrix_scene(
            self._model, link_names=self._pose_body_names(), body_names=body_names
        )

    def get_ray_site_frames(
        self, site_names: Sequence[str]
    ) -> tuple["SiteFrameDescription", ...]:
        """Return detached body-local frames from the audited source MJCF."""
        import mujoco

        self._require_portable_healthy("get_ray_site_frames")
        model_file = self._ray_scene_model_file()
        if not model_file:  # pragma: no cover - Motrix construction records a source path
            raise RuntimeError("Motrix backend did not retain a ray-visible source model")
        model = mujoco.MjModel.from_xml_path(model_file)
        return ray_site_frames_from_mujoco_model(model, site_names)

    def _ray_scene_model_file(self) -> str:
        """Select a source whose sites match the native runtime."""
        if self._portable_uniform_mesh_variants:
            raise NotImplementedError(
                "Motrix per-row mesh-variant site frames are not yet projected"
            )
        if self._scene.terrain is not None:
            raise NotImplementedError(
                "Motrix site frames do not project generated hfield terrain"
            )
        if self._scene.fragment_files:
            raise NotImplementedError(
                "Motrix site frames require attached fragments to be projected into the source"
            )
        if (
            self._portable_variant_assignment is not None
            and not self._portable_uniform_mesh_variants
        ):
            raise NotImplementedError(
                "Motrix fixed-variant site frames require one native geometry layout"
            )
        return self._scene_model_file

    def _ray_projection_limits(self) -> dict[str, str]:
        """Return the ray features this instance cannot project, each with its reason.

        Motrix compiles the source, its fragments, and its terrain into one
        native scene, which is what the projection reads. Only geometry that
        differs per environment row, or that the compiled model does not
        expose, fails closed.
        """
        if self._portable_uniform_mesh_variants:
            reason = (
                "Motrix per-row mesh-variant ray scenes are not projected: mesh identity "
                "varies per environment row and one detached scene cannot describe it"
            )
            return {"ray_scene": reason, "ray_collision": reason}
        if self._portable_variant_assignment is not None:
            reason = (
                "Motrix fixed-variant ray scenes are not projected: fixed variants can "
                "change geometry per environment row and one detached scene cannot describe it"
            )
            return {"ray_scene": reason, "ray_collision": reason}
        return motrix_geometry_limits(self._model)

    def _require_ray_projection(self, operation: str) -> None:
        reason = self._ray_projection_limits().get(
            "ray_collision" if operation == "get_ray_collision_description" else "ray_scene"
        )
        if reason:
            raise NotImplementedError(f"{operation}: {reason}")

    def _pose_body_names(self) -> tuple[str, ...]:
        """Return every public body the pose plane publishes at runtime, in public order.

        Protected protocol of the pose plane and of the host-bridge plans: the
        Motrix links, spelled as public body names, one per link in
        link-index order.
        """
        if not self._portable_mode:
            return self._link_public_names
        layout = self.get_scene_layout()
        namespaces: list[str] = []
        for entity in layout.entities:
            namespaces.extend(f"{entity.name}/{body_name}" for body_name in entity.body_names)
        return tuple(namespaces)

    def _body_pose_rows(self, body_names: Sequence[str] | None) -> BodyPoseRows:
        """Resolve the pose axis into Motrix links and the constant world row.

        Motrix has no world link: the world body of a public scene axis is the
        identity frame every link pose is already expressed in, so it is a
        constant row and every other body is read from the native link state.
        """
        self._require_portable_healthy("resolve body pose rows")
        names = select_body_names(
            ("world", *self._pose_body_names()), body_names, subject="body pose"
        )
        static = (identity_pose("world"),) if "world" in names else ()
        return BodyPoseRows(body_names=names, static_poses=static)

    def bind_body_pose(
        self,
        body_names: Sequence[str] | None = None,
        *,
        device: Any | None = None,
        packet: HostBridgeTransferPlan | None = None,
    ) -> BodyPoseSource:
        """Bind the pose plane as one packed host-bridge packet block."""
        self._require_portable_healthy("bind_body_pose")
        return self._bind_packet_body_pose(
            self._body_pose_rows(body_names), device=device, packet=packet
        )

    def _perception_limits(self) -> Mapping[str, str]:
        """Return the perception features this instance cannot serve, with reasons."""
        limits: dict[str, str] = {
            "render_scene": (
                "motrix has no visual-scene projection; its native camera and visual "
                "introspection is an open follow-up of the perception co-design (#632)"
            ),
            "render_cameras": (
                "motrix has no camera projection; its native camera and visual introspection "
                "is an open follow-up of the perception co-design (#632)"
            ),
            "ray_collision.mesh": (
                "motrixsim exposes no mesh vertex or face introspection, so a collision mesh "
                "fails closed; planes, primitives, and heightfields are projected"
            ),
        }
        limits.update(self._ray_projection_limits())
        return limits

    def get_entity_names(self) -> tuple[str, ...]:
        return tuple(entity.name for entity in self.get_scene_layout().entities)

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        self._require_portable_healthy("get_entity_default_state")
        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        rows = selected_state_rows(env_ids, self._num_envs)
        index = layout.entities.index(owner)
        return entity_state_snapshot(
            owner,
            self._portable_default_qpos[rows],
            self._portable_default_qvel[rows],
            self._portable_default_roots[rows, index],
        )

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        self._require_portable_healthy("get_entity_state")
        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        index = layout.entities.index(owner)
        return entity_state_snapshot(
            owner,
            self._portable_state_qpos(),
            self._portable_state_qvel(),
            self._portable_entity_roots()[:, index],
        )

    def get_play_capabilities(self) -> PlayCapabilities:
        native_rendering = not getattr(self, "_whole_model_variant_mode", False)
        return PlayCapabilities(
            supports_native_interactive_renderer=native_rendering,
            supports_physics_state_playback=True,
            supports_native_video_capture=native_rendering,
        )

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        """Return the ``[time, qpos, qvel]`` snapshot layout (no mocap tail yet)."""
        if self._portable_mode:
            layout = self.get_scene_layout()
            return PhysicsStateLayout(nq=int(layout.nq), nv=int(layout.nv))
        return PhysicsStateLayout(nq=int(self._model.num_dof_pos), nv=int(self._model.num_dof_vel))

    def get_physics_state(self) -> np.ndarray:
        """Assemble contract ``[time, qpos, qvel]`` rows in MuJoCo order.

        SceneData has no time field, so the leading column comes from the
        backend-side clock advanced on every public step path.  Free-base
        quaternions are converted to wxyz through the same
        :meth:`_motrix_qpos_to_mujoco` path as the public state getters.
        """
        layout = self.get_physics_state_layout()
        out = np.empty((self._num_envs, layout.state_width), dtype=self._np_dtype)
        out[:, 0] = self._time_view
        if self._whole_model_variant_mode:
            for runtime in self._whole_model_runtimes:
                out[runtime.rows, 1 : 1 + layout.nq] = self._motrix_qpos_to_mujoco(
                    np.asarray(runtime.data.dof_pos, dtype=self._np_dtype)
                )
                out[runtime.rows, 1 + layout.nq :] = np.asarray(
                    runtime.data.dof_vel, dtype=self._np_dtype
                )
            return out
        if self._portable_mode:
            out[:, 1 : 1 + layout.nq] = self._portable_state_qpos()
            out[:, 1 + layout.nq :] = self._portable_state_qvel()
            return out
        out[:, 1 : 1 + layout.nq] = self._motrix_qpos_to_mujoco(
            np.asarray(self._data.dof_pos, dtype=self._np_dtype)
        )
        out[:, 1 + layout.nq :] = np.asarray(self._data.dof_vel, dtype=self._np_dtype)
        return out

    def set_physics_state(self, state: np.ndarray) -> None:
        """Restore a ``get_physics_state`` snapshot through the set_state path."""
        layout = self.get_physics_state_layout()
        state_array = np.asarray(state, dtype=self._np_dtype)
        expected = (self._num_envs, layout.state_width)
        if state_array.shape != expected:
            raise ValueError(
                "motrix physics snapshot must use [time, qpos, qvel] layout with shape "
                f"{expected}, got {state_array.shape}"
            )
        parts = layout.split_state(state_array)
        # The split columns are strided views; the native set_state path hands
        # its inputs to motrixsim batch writers that expect contiguous rows.
        self._host_set_state(
            np.arange(self._num_envs, dtype=np.intp),
            np.ascontiguousarray(parts.qpos),
            np.ascontiguousarray(parts.qvel),
            _native_state_rows=True,
        )
        # set_state restarts the playback clock for its rows; the snapshot's
        # time column is authoritative for the restore.
        self._time_view[...] = parts.time

    def get_playback_model(self, env_index: int | None = None) -> str:
        """Return the MJCF file path used by detached MuJoCo playback.

        Motrix has no MJCF export API and none is needed: whole-MJCF scenes
        replay through their construction source and portable scenes through
        the composed MJCF.  Portable fixed-variant scenes with more than one
        materialized source follow the Drake contract: an explicit
        ``env_index`` is required and the row's assigned variant source is
        returned.
        """
        if self._whole_model_variant_mode:
            self._require_portable_healthy("get_playback_model")
            assignment = self._portable_variant_assignment
            assert assignment is not None
            if len(self._portable_variant_model_files) > 1 and env_index is None:
                raise ValueError("Motrix fixed-variant playback requires an explicit env_index")
            if env_index is None:
                return self._portable_variant_model_files[int(assignment[0])]
            idx = int(env_index)
            if idx < 0 or idx >= self._num_envs:
                raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
            return self._portable_variant_model_files[int(assignment[idx])]
        if self._portable_mode:
            self._require_portable_healthy("get_playback_model")
            assignment = self._portable_variant_assignment
            if assignment is not None and len(self._portable_variant_model_files) > 1:
                if env_index is None:
                    raise ValueError("Motrix fixed-variant playback requires an explicit env_index")
                idx = int(env_index)
                if idx < 0 or idx >= self._num_envs:
                    raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
                return self._portable_variant_model_files[int(assignment[idx])]
            if env_index is not None:
                idx = int(env_index)
                if idx < 0 or idx >= self._num_envs:
                    raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
            model_file = self.get_scene_model_file()
            if model_file is None:
                raise RuntimeError("Motrix portable playback requires a composed scene")
            return model_file
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= self._num_envs:
                raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
        return self._scene_model_file

    def get_scene_model_file(self) -> str | None:
        if self._composed_scene is None:
            return None
        return str(self._composed_scene.model_file)

    def close(self) -> None:
        if self._closed:
            return
        plans = list(self._host_bridge_plans)
        self._host_bridge_plans.clear()
        for plan in plans:
            plan.close()
        self._direct_host_bridge_plan = None
        self._closed = True
        render_app = getattr(self, "_render_app", None)
        if render_app is not None and callable(getattr(render_app, "close", None)):
            render_app.close()
        self._render_app = None
        self._portable_runtimes = ()
        self._whole_model_runtimes = ()
        self._data = None
        self._model = None
        self._scene_world = None
        composed = self._composed_scene
        self._composed_scene = None
        if composed is not None:
            composed.close()

    # ------------------------------------------------------------------ #
    # Simulation control                                                 #
    # ------------------------------------------------------------------ #

    def _portable_submit_controls(self, ctrl: np.ndarray) -> None:
        if self.num_actuators:
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                runtime.data.actuator_ctrls = np.ascontiguousarray(
                    ctrl[runtime.rows], dtype=self._np_dtype
                )

    def _stage_free_root_joint_f(self, link: Any, data: Any, values: np.ndarray) -> None:
        quaternion = self._xyzw_to_wxyz(np.asarray(link.get_rotation(data), dtype=np.float32))
        force = np_quat_apply_inverse(quaternion, values[:, :3]).astype(np.float32)
        torque = np.ascontiguousarray(values[:, 3:6], dtype=np.float32)
        if np.any(force):
            point = np.zeros_like(force)
            link.add_external_force(data, force, point=point, local=True)
        if np.any(torque):
            link.add_external_torque(data, torque, local=True)

    def _stage_persistent_joint_f(self) -> None:
        if not self._persistent_joint_f.any():
            return
        if self._whole_model_variant_mode:
            for runtime in self._whole_model_runtimes:
                values = self._persistent_joint_f[runtime.rows, :6]
                self._stage_free_root_joint_f(runtime.body_link, runtime.data, values)
            return
        if self._portable_mode:
            for force_binding in self._free_root_force_bindings:
                columns = np.asarray(force_binding.qvel_indices, dtype=np.intp)
                for runtime in self._portable_runtimes:
                    native_id = int(runtime.binding.public_to_native_body[force_binding.body_id])
                    link = runtime.binding.links_by_id[native_id]
                    values = self._persistent_joint_f[runtime.rows][:, columns]
                    self._stage_free_root_joint_f(link, runtime.data, values)
            return
        for force_binding in self._free_root_force_bindings:
            columns = np.asarray(force_binding.qvel_indices, dtype=np.intp)
            self._stage_free_root_joint_f(
                self._links_by_id[force_binding.body_id],
                self._data,
                self._persistent_joint_f[:, columns],
            )

    def _portable_step_runtimes(self, nsteps: int) -> None:
        try:
            if self._persistent_joint_f.any():
                for _ in range(nsteps):
                    self._stage_persistent_joint_f()
                    for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                        runtime.model.step(runtime.data, post_kinematics=True)
            else:
                for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                    if nsteps == 1:
                        runtime.model.step(runtime.data, post_kinematics=True)
                    else:
                        runtime.model.step_n(runtime.data, nsteps, post_kinematics=True)
            self._advance_playback_time(nsteps)
            # Motrix external-force submissions are additive in SceneData and
            # consumed by the first native step. A public step therefore ends
            # the staged-wrench interval; persistent joint_f is restaged from
            # its independent host buffer before every substep.
            for pending in self._portable_pending_body_forces.values():
                pending.fill(0.0)
            for pending in self._portable_pending_body_torques.values():
                pending.fill(0.0)
        except BaseException:
            self._portable_faulted = True
            raise

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict | None:
        self._invalidate_refreshed_sensors()
        if self._portable_mode or self._whole_model_variant_mode:
            self._require_portable_healthy("step")
            ctrl_array = np.asarray(ctrl)
            if ctrl_array.shape != (self._num_envs, self.num_actuators):
                raise ValueError(
                    f"ctrl must have shape ({self._num_envs}, {self.num_actuators}), "
                    f"got {ctrl_array.shape}"
                )
            if type(nsteps) is not int or nsteps < 1:
                raise ValueError("nsteps must be a positive integer")
            if self._pre_step_control_fn is not None:
                return self._step_with_pre_step_control(ctrl_array, nsteps)
            t0 = time.perf_counter()
            self._portable_submit_controls(ctrl_array)
            set_ctrl_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            self._portable_step_runtimes(nsteps)
            physics_ms = (time.perf_counter() - t0) * 1000.0
            if self._body_pair_contact_batches:
                self.refresh_body_pair_contact_views()
            t0 = time.perf_counter()
            self._invalidate_link_pose_cache()
            self._invalidate_link_velocity_cache()
            refresh_cache_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "timing": {
                    "set_ctrl_ms": set_ctrl_ms,
                    "physics_ms": physics_ms,
                    "refresh_cache_ms": refresh_cache_ms,
                }
            }
        if self._pre_step_control_fn is not None:
            return self._step_with_pre_step_control(ctrl, nsteps)

        t0 = time.perf_counter()
        controls = np.ascontiguousarray(ctrl)
        if controls.shape[1]:
            self._data.actuator_ctrls = controls
        set_ctrl_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if self._persistent_joint_f.any():
            for _ in range(nsteps):
                self._stage_persistent_joint_f()
                self._model.step(self._data, post_kinematics=True)
        elif nsteps == 1:
            self._model.step(self._data, post_kinematics=True)
        else:
            self._model.step_n(self._data, nsteps, post_kinematics=True)
        self._advance_playback_time(nsteps)
        physics_ms = (time.perf_counter() - t0) * 1000.0
        if self._body_pair_contact_batches:
            self.refresh_body_pair_contact_views()

        t0 = time.perf_counter()
        self._invalidate_link_pose_cache()
        self._invalidate_link_velocity_cache()
        refresh_cache_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "timing": {
                "set_ctrl_ms": set_ctrl_ms,
                "physics_ms": physics_ms,
                "refresh_cache_ms": refresh_cache_ms,
            }
        }

    def _step_with_pre_step_control(
        self, ctrl: np.ndarray, nsteps: int
    ) -> dict[str, dict[str, float]]:
        set_ctrl_ms = 0.0
        physics_ms = 0.0
        refresh_cache_ms = 0.0

        for _ in range(nsteps):
            t0 = time.perf_counter()
            if self._portable_mode or self._whole_model_variant_mode:
                native_ctrl = self._apply_pre_step_control(ctrl)
                self._portable_submit_controls(np.asarray(native_ctrl))
            else:
                native_ctrl = self._apply_pre_step_control(ctrl)
                self._data.actuator_ctrls = np.ascontiguousarray(native_ctrl)
            set_ctrl_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            if self._portable_mode or self._whole_model_variant_mode:
                self._portable_step_runtimes(1)
            else:
                self._stage_persistent_joint_f()
                self._model.step(self._data, post_kinematics=True)
                self._advance_playback_time(1)
            physics_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            self._invalidate_link_pose_cache()
            self._invalidate_link_velocity_cache()
            refresh_cache_ms += (time.perf_counter() - t0) * 1000.0

        if self._body_pair_contact_batches:
            self.refresh_body_pair_contact_views()

        return {
            "timing": {
                "set_ctrl_ms": set_ctrl_ms,
                "physics_ms": physics_ms,
                "refresh_cache_ms": refresh_cache_ms,
            }
        }

    def _host_reset_randomization_dict(
        self, randomization: TensorResetRandomizationPayload | None
    ) -> dict[str, np.ndarray] | None:
        """Validate a torch-first reset payload and convert it to host NumPy."""
        if randomization is None:
            return None
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError(
                "Motrix reset randomization must be a TensorResetRandomizationPayload or None"
            )
        if randomization.is_empty():
            return {}
        validate_tensor_reset_payload(randomization)
        first = getattr(randomization, sorted(randomization.requested_terms())[0])
        validate_tensor_reset_payload(randomization, device=first.device)
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(
                f"Motrix reset randomization does not support terms: {sorted(unsupported)}"
            )
        return reset_payload_to_host_dict(randomization)

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        _native_state_rows: bool = False,
    ) -> dict | None:
        # Capability preflight remains before state/runtime access, including
        # the historical unbound-method diagnostic used by optional adapters.
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "Motrix reset randomization must be a TensorResetRandomizationPayload or None"
                )
            if not randomization.is_empty():
                unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
                    randomization.requested_terms()
                )
                if unsupported:
                    raise NotImplementedError(
                        f"Motrix reset randomization does not support terms: {sorted(unsupported)}"
                    )
        host_randomization = self._host_reset_randomization_dict(randomization)
        self._invalidate_refreshed_sensors(np.asarray(env_indices, dtype=np.intp))
        if self._portable_mode:
            return self._portable_set_state(
                env_indices, qpos, qvel, randomization=host_randomization
            )
        if self._whole_model_variant_mode:
            return self._whole_model_set_state(
                env_indices,
                qpos,
                qvel,
                randomization=host_randomization,
                native_state_rows=_native_state_rows,
            )
        expected = (int(self._model.num_dof_pos), int(self._model.num_dof_vel))
        if qpos.ndim != 2 or qvel.ndim != 2 or (qpos.shape[1], qvel.shape[1]) != expected:
            raise ValueError(
                f"qpos/qvel must have native MJCF widths {expected}; "
                f"got {(qpos.shape[1], qvel.shape[1])}"
            )
        timing: dict[str, float] = {
            "set_state_mask_ms": 0.0,
            "set_state_data_slice_ms": 0.0,
            "set_state_data_reset_ms": 0.0,
            "set_state_clear_forces_ms": 0.0,
            "set_state_geom_overrides_ms": 0.0,
            "set_state_reset_rand_ms": 0.0,
            "set_state_set_dof_vel_ms": 0.0,
            "set_state_set_dof_pos_ms": 0.0,
            "set_state_actuator_ctrl_ms": 0.0,
            "set_state_forward_kinematic_ms": 0.0,
            "set_state_refresh_pose_cache_ms": 0.0,
            "set_state_invalidate_velocity_ms": 0.0,
            "set_state_qpos_convert_ms": 0.0,
            "set_state_pool_reset_ms": 0.0,
            "set_state_state_scatter_ms": 0.0,
            "set_state_reset_upload_ms": 0.0,
            "set_state_reset_forward_ms": 0.0,
            "set_state_host_cache_refresh_ms": 0.0,
            "set_state_internal_gap_ms": 0.0,
        }
        outer_t0 = time.perf_counter()

        # Pre-convert env_indices once; every downstream helper reuses this.
        env_ids_intp = np.asarray(env_indices, dtype=np.intp)

        t0 = time.perf_counter()
        if host_randomization and self._joint_contact_writes is not None:
            self._joint_contact_writes.stage(
                self._model, self._data, env_ids_intp, host_randomization
            )

        # Reuse the scratch qpos buffer when its shape matches; the reset path
        # feeds a fixed-shape (num_envs, qpos_dim) array so this holds after
        # the first call.
        scratch = self._set_state_qpos_motrix_scratch
        if scratch is None or scratch.shape != qpos.shape or scratch.dtype != qpos.dtype:
            scratch = np.empty_like(qpos)
            self._set_state_qpos_motrix_scratch = scratch
        qpos_motrix = self._mujoco_qpos_to_motrix_into(scratch, qpos)
        timing["set_state_qpos_convert_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        # Reuse the persistent bool-mask scratch; only the touched entries need
        # rewriting each call.
        mask = self._set_state_mask_scratch
        if mask.shape[0] != self._num_envs:
            mask = np.zeros(self._num_envs, dtype=bool)
            self._set_state_mask_scratch = mask
        mask.fill(False)
        mask[env_ids_intp] = True
        # A full state write restarts the playback clock for its rows, matching
        # the mujoco backend's reset-world time clear.
        self._time_view[env_ids_intp] = 0
        timing["set_state_mask_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        data_slice = self._data[mask]
        timing["set_state_data_slice_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        data_slice.reset(self._model)
        timing["set_state_data_reset_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._clear_applied_body_forces(env_indices, env_ids_intp=env_ids_intp)
        timing["set_state_clear_forces_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._apply_reset_randomization(
            data_slice, env_indices, host_randomization, env_ids_intp=env_ids_intp
        )
        if host_randomization and self._joint_contact_writes is not None:
            self._joint_contact_writes.commit(self._data, env_ids_intp, host_randomization)
        timing["set_state_reset_rand_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        data_slice.set_dof_vel(qvel)
        timing["set_state_set_dof_vel_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        data_slice.set_dof_pos(qpos_motrix, self._model)
        timing["set_state_set_dof_pos_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if self._supports_position_actuator_gains and len(self._joint_dof_pos_indices) == int(
            self.num_actuators
        ):
            # Fully-actuated model: hold every joint at its reset position (unchanged).
            if self._joint_dof_pos_slice is not None:
                ctrl = qpos_motrix[:, self._joint_dof_pos_slice]
            else:
                ctrl = qpos_motrix[:, self._joint_dof_pos_indices]
        elif self._actuator_joint_pos_indices is not None:
            # Under-actuated / parallel model: hold only the actuated joints.
            if self._actuator_joint_pos_slice is not None:
                ctrl = qpos_motrix[:, self._actuator_joint_pos_slice]
            else:
                ctrl = qpos_motrix[:, self._actuator_joint_pos_indices]
        else:
            ctrl = np.zeros((len(env_indices), self.num_actuators), dtype=self._np_dtype)
        # Only pay the copy when the underlying slice is non-contiguous; view
        # slices of a contiguous scratch buffer already satisfy the motrixsim
        # contiguous requirement.
        if not ctrl.flags.c_contiguous:
            ctrl = np.ascontiguousarray(ctrl)
        if ctrl.shape[1]:
            data_slice.actuator_ctrls = ctrl
        timing["set_state_actuator_ctrl_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._model.forward_kinematic(data_slice)
        timing["set_state_forward_kinematic_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if not self._link_poses_dirty:
            self._refresh_link_pose_cache(
                env_indices, data_slice=data_slice, env_ids_intp=env_ids_intp
            )
        timing["set_state_refresh_pose_cache_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._invalidate_link_velocity_cache()
        timing["set_state_invalidate_velocity_ms"] = (time.perf_counter() - t0) * 1000.0

        outer_total_ms = (time.perf_counter() - outer_t0) * 1000.0
        measured_ms = (
            timing["set_state_qpos_convert_ms"]
            + timing["set_state_mask_ms"]
            + timing["set_state_data_slice_ms"]
            + timing["set_state_data_reset_ms"]
            + timing["set_state_clear_forces_ms"]
            + timing["set_state_geom_overrides_ms"]
            + timing["set_state_reset_rand_ms"]
            + timing["set_state_set_dof_vel_ms"]
            + timing["set_state_set_dof_pos_ms"]
            + timing["set_state_actuator_ctrl_ms"]
            + timing["set_state_forward_kinematic_ms"]
            + timing["set_state_refresh_pose_cache_ms"]
            + timing["set_state_invalidate_velocity_ms"]
        )
        timing["set_state_internal_gap_ms"] = outer_total_ms - measured_ms
        return {"timing": timing}

    def _whole_model_public_rows_to_native(
        self,
        runtime: Any,
        qpos: np.ndarray,
        qvel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos_indices = (
            self._actuator_joint_pos_indices
            if self._actuator_joint_pos_indices is not None
            else self._joint_dof_pos_indices
        )
        vel_indices = (
            self._actuator_joint_vel_indices
            if self._actuator_joint_vel_indices is not None
            else self._joint_dof_vel_indices
        )
        expected = (7 + len(pos_indices), 6 + len(vel_indices))
        if qpos.ndim != 2 or qvel.ndim != 2 or (qpos.shape[1], qvel.shape[1]) != expected:
            raise ValueError(
                f"qpos/qvel must have public widths {expected}; "
                f"got {(qpos.shape[1], qvel.shape[1])}"
            )
        default = runtime.default_native_qpos
        if default is None:
            default = self._motrix_qpos_to_mujoco(
                np.asarray(runtime.model.compute_init_dof_pos(), dtype=self._np_dtype)
            )
        full_qpos = np.broadcast_to(default, (qpos.shape[0], int(runtime.model.num_dof_pos))).copy()
        full_qvel = np.zeros((qvel.shape[0], int(runtime.model.num_dof_vel)), dtype=self._np_dtype)
        floating_base = runtime.body.floatingbase
        if floating_base is not None:
            full_qpos[:, np.asarray(floating_base.dof_pos_indices, dtype=np.intp)] = qpos[:, :7]
            full_qvel[:, np.asarray(floating_base.dof_vel_indices, dtype=np.intp)] = qvel[:, :6]
        full_qpos[:, pos_indices] = qpos[:, 7:]
        full_qvel[:, vel_indices] = qvel[:, 6:]
        return full_qpos, full_qvel

    def _stage_reset_write_program(
        self,
        program: MotrixResetWriteProgram,
        model: Any,
        randomization: Mapping[str, np.ndarray],
        num_reset: int,
        env_ids: np.ndarray,
        *,
        base_link_id: int,
        default_body_mass_rows: np.ndarray,
        default_body_ipos_rows: np.ndarray,
        default_geom_friction: np.ndarray,
        default_geom_size: np.ndarray,
    ) -> None:
        stage_reset_randomization(
            program,
            env_ids,
            randomization,
            num_reset=num_reset,
            num_links=int(model.num_links),
            num_geoms=int(model.num_geoms),
            num_actuators=int(self.num_actuators),
            base_link_id=base_link_id,
            default_body_mass_rows=default_body_mass_rows,
            default_body_ipos_rows=default_body_ipos_rows,
            default_geom_friction=default_geom_friction,
            friction_override_ids=self._geom_friction_override_ids,
            default_geom_size=default_geom_size,
            geom_size_override_ids=self._geom_size_override_ids,
            supports_position_actuator_gains=self._supports_position_actuator_gains,
            coerce_field=self._coerce_reset_field,
        )

    def _apply_whole_model_reset_randomization(
        self,
        runtime: Any,
        data_slice: Any,
        randomization: Mapping[str, np.ndarray],
        public_rows: np.ndarray,
        local_rows: np.ndarray,
    ) -> None:
        program = runtime.reset_write_program
        if program is not None:
            self._stage_reset_write_program(
                program,
                runtime.model,
                randomization,
                public_rows.size,
                np.asarray(local_rows, dtype=np.int64),
                base_link_id=int(runtime.body_link.index),
                default_body_mass_rows=self._whole_model_default_body_mass[public_rows],
                default_body_ipos_rows=self._whole_model_default_body_ipos[public_rows],
                default_geom_friction=runtime.default_geom_friction,
                default_geom_size=runtime.default_geom_sizes,
            )
            program.program.execute(runtime.data, env_ids=np.asarray(local_rows, dtype=np.int64))
            gravity_field = randomization.get("gravity")
            if gravity_field is not None:
                gravity = self._coerce_reset_field(
                    gravity_field, name="gravity", num_reset=public_rows.size, shaped_tail=(3,)
                )
                runtime.model.set_gravity_override(
                    data_slice, np.ascontiguousarray(gravity, dtype=np.float32)
                )
            self._apply_whole_model_joint_randomization(
                runtime, data_slice, randomization, public_rows.size
            )
            self._apply_whole_model_inertia_randomization(
                runtime, data_slice, randomization, public_rows.size
            )
            return
        num_reset = public_rows.size
        body_mass_field = randomization.get("body_mass")
        base_mass_delta = randomization.get("base_mass_delta")
        if body_mass_field is not None or base_mass_delta is not None:
            if body_mass_field is None:
                body_mass = self._whole_model_default_body_mass[public_rows].copy()
            else:
                body_mass = self._coerce_reset_field(
                    body_mass_field,
                    name="body_mass",
                    num_reset=num_reset,
                    shaped_tail=(int(runtime.model.num_links),),
                )
            if base_mass_delta is not None:
                body_mass[:, int(runtime.body_link.index)] += np.asarray(
                    base_mass_delta, dtype=np.float32
                ).reshape(num_reset)
            for link_id, link in runtime.links_by_id.items():
                link.set_mass_override(
                    data_slice,
                    np.ascontiguousarray(body_mass[:, link_id], dtype=np.float32),
                )

        body_ipos_field = randomization.get("body_ipos")
        base_com_offset = randomization.get("base_com_offset")
        if body_ipos_field is not None or base_com_offset is not None:
            if body_ipos_field is None:
                body_ipos = self._whole_model_default_body_ipos[public_rows].copy()
            else:
                body_ipos = self._coerce_reset_field(
                    body_ipos_field,
                    name="body_ipos",
                    num_reset=num_reset,
                    shaped_tail=(int(runtime.model.num_links), 3),
                )
            if base_com_offset is not None:
                body_ipos[:, int(runtime.body_link.index), :] += np.asarray(
                    base_com_offset, dtype=np.float32
                ).reshape(num_reset, 3)
            for link_id, link in runtime.links_by_id.items():
                link.set_center_of_mass_override(
                    data_slice,
                    np.ascontiguousarray(body_ipos[:, link_id, :], dtype=np.float32),
                )

        geom_friction_field = randomization.get("geom_friction")
        if geom_friction_field is not None:
            geom_friction = self._coerce_reset_field(
                geom_friction_field,
                name="geom_friction",
                num_reset=num_reset,
                shaped_tail=(int(runtime.model.num_geoms), 3),
            )
            override_ids = set(self._geom_friction_override_ids)
            unsupported_ids = sorted(set(runtime.geoms_by_id) - override_ids)
            if unsupported_ids and not np.allclose(
                geom_friction[:, unsupported_ids, :],
                runtime.default_geom_friction[None, unsupported_ids, :],
            ):
                raise ValueError(
                    "Motrix geom friction override only supports collision geoms; "
                    f"non-collision geom ids were modified: {unsupported_ids}"
                )
            for geom_id in self._geom_friction_override_ids:
                runtime.geoms_by_id[geom_id].set_friction_override(
                    data_slice,
                    np.ascontiguousarray(geom_friction[:, geom_id, :], dtype=np.float32),
                )

        gravity_field = randomization.get("gravity")
        if gravity_field is not None:
            gravity = self._coerce_reset_field(
                gravity_field, name="gravity", num_reset=num_reset, shaped_tail=(3,)
            )
            runtime.model.set_gravity_override(
                data_slice, np.ascontiguousarray(gravity, dtype=np.float32)
            )

        for field_name, setter in (("kp", "set_kp_override"), ("kd", "set_damping_override")):
            field_values = randomization.get(field_name)
            if field_values is None:
                continue
            values = np.asarray(field_values, dtype=np.float32)
            expected = (num_reset, self.num_actuators)
            if values.shape != expected:
                raise ValueError(f"{field_name} must have shape {expected}, got {values.shape}")
            if not self._supports_position_actuator_gains:
                raise NotImplementedError(
                    "Motrix actuator gain override requires all-position-actuator models"
                )
            for actuator in runtime.position_actuators:
                getattr(actuator, setter)(
                    data_slice,
                    np.ascontiguousarray(values[:, int(actuator.index)]),
                )

        geom_size_field = randomization.get("geom_size")
        if geom_size_field is not None:
            geom_size = self._coerce_reset_field(
                geom_size_field,
                name="geom_size",
                num_reset=num_reset,
                shaped_tail=(int(runtime.model.num_geoms), 3),
            )
            self._set_runtime_geom_size_overrides(runtime, data_slice, geom_size)

        self._apply_whole_model_joint_randomization(runtime, data_slice, randomization, num_reset)
        self._apply_whole_model_inertia_randomization(runtime, data_slice, randomization, num_reset)

    def _whole_model_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        *,
        randomization: Mapping[str, np.ndarray] | None,
        native_state_rows: bool,
    ) -> dict | None:
        self._require_portable_healthy("set_state")
        rows = np.asarray(env_indices, dtype=np.intp)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError(f"env_indices must be one-dimensional and in [0, {self._num_envs})")
        if rows.size == 0:
            return {"timing": {}}
        self._clear_applied_body_forces(rows)
        self._time_view[rows] = 0
        assignment = self._portable_variant_assignment
        assert assignment is not None
        row_variants = assignment[rows]
        try:
            for runtime in self._whole_model_runtimes:
                selected = np.flatnonzero(row_variants == runtime.variant)
                if selected.size == 0:
                    continue
                public_rows = rows[selected]
                local_rows = runtime.local_rows(public_rows)
                if native_state_rows:
                    native_qpos = np.asarray(qpos[selected], dtype=self._np_dtype)
                    native_qvel = np.asarray(qvel[selected], dtype=self._np_dtype)
                    expected = (int(runtime.model.num_dof_pos), int(runtime.model.num_dof_vel))
                    if (native_qpos.shape[1], native_qvel.shape[1]) != expected:
                        raise ValueError(
                            f"native qpos/qvel must have widths {expected}, got "
                            f"{(native_qpos.shape[1], native_qvel.shape[1])}"
                        )
                else:
                    native_qpos, native_qvel = self._whole_model_public_rows_to_native(
                        runtime,
                        np.asarray(qpos[selected], dtype=self._np_dtype),
                        np.asarray(qvel[selected], dtype=self._np_dtype),
                    )
                qpos_motrix = self._mujoco_qpos_to_motrix(native_qpos)
                data_slice = runtime.data[mtx.DisjointIndices(local_rows)]
                data_slice.reset(runtime.model)
                if randomization:
                    self._apply_whole_model_reset_randomization(
                        runtime,
                        data_slice,
                        {
                            name: np.asarray(value)[selected]
                            for name, value in randomization.items()
                        },
                        public_rows,
                        local_rows,
                    )
                data_slice.set_dof_vel(np.ascontiguousarray(native_qvel, dtype=self._np_dtype))
                data_slice.set_dof_pos(np.ascontiguousarray(qpos_motrix), runtime.model)
                controls = self._portable_control_hold(qpos_motrix)
                if controls.shape[1]:
                    data_slice.actuator_ctrls = controls
                if runtime.sensor_names:
                    runtime.model.forward_kinematic(runtime.data)
                else:
                    runtime.model.forward_kinematic(data_slice)
            self._invalidate_link_pose_cache()
            self._invalidate_link_velocity_cache()
        except BaseException:
            self._portable_faulted = True
            raise
        return {"timing": {}}

    def _portable_control_hold(self, qpos_motrix: np.ndarray) -> np.ndarray:
        indices = self._actuator_joint_pos_indices
        if indices is not None:
            values = qpos_motrix[:, indices]
            return values if values.flags.c_contiguous else np.ascontiguousarray(values)
        return np.zeros((qpos_motrix.shape[0], self.num_actuators), dtype=self._np_dtype)

    def _portable_commit_rows(
        self,
        rows: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        *,
        controls: np.ndarray | None,
        roots: np.ndarray | None = None,
        root_mask: np.ndarray | None = None,
    ) -> None:
        layout = self.get_scene_layout()
        if (roots is None) != (root_mask is None):
            raise ValueError("kinematic roots and root mask must be supplied together")
        if roots is not None and (
            roots.ndim != 3
            or roots.shape != (rows.size, len(layout.entities), 13)
            or root_mask is None
            or root_mask.shape != (len(layout.entities), 2)
        ):
            raise ValueError("kinematic root write plan differs from the portable layout")

        qpos_motrix = self._mujoco_qpos_to_motrix(qpos)
        try:
            assignment = self._portable_variant_assignment
            row_variants = (
                np.zeros(rows.shape, dtype=np.int32) if assignment is None else assignment[rows]
            )
            for runtime in self._portable_runtimes:
                selected = (
                    np.arange(rows.size, dtype=np.intp)
                    if self._portable_uniform_mesh_variants
                    else np.flatnonzero(row_variants == runtime.variant)
                )
                if selected.size == 0:
                    continue
                public_rows = rows[selected]
                local_rows = runtime.local_rows(public_rows)
                data_slice = runtime.data[mtx.DisjointIndices(local_rows)]
                if controls is not None and controls.shape[1]:
                    data_slice.actuator_ctrls = np.ascontiguousarray(
                        controls[selected], dtype=self._np_dtype
                    )
                if roots is not None and root_mask is not None:
                    for entity_index, mocap in runtime.binding.kinematic_mocaps.items():
                        if not root_mask[entity_index, 0]:
                            continue
                        native_pose = np.asarray(
                            roots[selected, entity_index, :7], dtype=np.float32
                        ).copy()
                        # Public roots use wxyz; Motrix mocap pose storage is xyzw.
                        native_pose[:, 3:] = native_pose[:, 3:][:, [1, 2, 3, 0]]
                        mocap.set_pose(data_slice, np.ascontiguousarray(native_pose))
                data_slice.set_dof_pos(qpos_motrix[selected], runtime.model)
                data_slice.set_dof_vel(np.ascontiguousarray(qvel[selected], dtype=self._np_dtype))
                if runtime.sensor_names:
                    # Frame-sensor storage belongs to the full SceneData context
                    # and is not refreshed by forwarding only a disjoint view.
                    # Refresh the owning context after the selected write;
                    # generalized state outside the slice remains untouched.
                    runtime.model.forward_kinematic(runtime.data)
                else:
                    runtime.model.forward_kinematic(data_slice)
                if not self._link_poses_dirty:
                    self._link_poses[public_rows] = runtime.model.get_link_poses(data_slice)
            self._invalidate_link_velocity_cache()
        except BaseException:
            self._portable_faulted = True
            raise

    def _portable_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        *,
        randomization: Mapping[str, np.ndarray] | None,
    ) -> dict | None:
        self._require_portable_healthy("set_state")
        portable_randomization = (
            self._prepare_portable_reset_randomization(
                randomization,
                np.asarray(env_indices, dtype=np.intp),
            )
            if randomization
            else None
        )
        rows = np.asarray(env_indices, dtype=np.intp)
        qpos_rows = np.asarray(qpos, dtype=self._np_dtype)
        qvel_rows = np.asarray(qvel, dtype=self._np_dtype)
        layout = self.get_scene_layout()
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError(f"env_indices must be one-dimensional and in [0, {self._num_envs})")
        if qpos_rows.shape != (rows.size, layout.nq):
            raise ValueError(f"qpos must have shape ({rows.size}, {layout.nq})")
        if qvel_rows.shape != (rows.size, layout.nv):
            raise ValueError(f"qvel must have shape ({rows.size}, {layout.nv})")
        controls = self._portable_control_hold(self._mujoco_qpos_to_motrix(qpos_rows))
        self._clear_applied_body_forces(rows)
        # A full state write restarts the playback clock for its rows.
        self._time_view[rows] = 0
        self._portable_commit_rows(rows, qpos_rows, qvel_rows, controls=controls)
        if portable_randomization is not None:
            self._apply_portable_reset_randomization(portable_randomization, rows)
        return {"timing": {}}

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        self._invalidate_refreshed_sensors(
            None if env_ids is None else np.asarray(env_ids, dtype=np.intp)
        )
        if self._whole_model_variant_mode:
            rows = (
                np.arange(self._num_envs, dtype=np.intp)
                if env_ids is None
                else np.asarray(env_ids, dtype=np.intp)
            )
            if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
                raise ValueError("env_ids must be a one-dimensional in-range index array")
            if rows.size:
                self._whole_model_set_state(
                    rows,
                    self._whole_model_default_qpos[rows],
                    self._whole_model_default_qvel[rows],
                    randomization=None,
                    native_state_rows=False,
                )
            self._clear_body_pair_contact_views(rows)
            return
        if not self._portable_mode:
            rows = (
                np.arange(self._num_envs, dtype=np.intp)
                if env_ids is None
                else np.asarray(env_ids, dtype=np.intp)
            )
            if rows.size:
                nq = int(np.asarray(self.get_default_qpos()).size)
                nv = int(np.asarray(self.get_init_qvel()).size)
                qpos = np.broadcast_to(
                    np.asarray(self.get_default_qpos(), dtype=np.float32),
                    (rows.size, nq),
                )
                qvel = np.broadcast_to(
                    np.asarray(self.get_init_qvel(), dtype=np.float32),
                    (rows.size, nv),
                )
                self._host_set_state(rows, qpos.copy(), qvel.copy())
            self._clear_body_pair_contact_views(rows)
            return
        self._require_portable_healthy("reset")
        rows = (
            np.arange(self._num_envs, dtype=np.intp)
            if env_ids is None
            else np.asarray(env_ids, dtype=np.intp)
        )
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError("env_ids must be a one-dimensional in-range index array")
        self._clear_applied_body_forces(rows)
        self._time_view[rows] = 0
        self._portable_commit_rows(
            rows,
            self._portable_default_qpos[rows],
            self._portable_default_qvel[rows],
            controls=self._portable_default_controls()[rows],
            roots=self._portable_default_roots[rows],
            root_mask=self._portable_default_root_mask(),
        )
        self._clear_body_pair_contact_views(rows)

    def _portable_current_controls(self) -> np.ndarray:
        controls = np.empty((self._num_envs, self.num_actuators), dtype=self._np_dtype)
        for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
            controls[runtime.rows] = np.asarray(runtime.data.actuator_ctrls, dtype=self._np_dtype)
        return controls

    def _portable_default_controls(self) -> np.ndarray:
        controls = np.empty((self._num_envs, self.num_actuators), dtype=self._np_dtype)
        for runtime in self._portable_runtimes:
            controls[runtime.rows] = runtime.default_controls
        return controls

    @staticmethod
    def _portable_reset_control_columns(binding: BoundSceneReset) -> tuple[int, ...]:
        columns: set[int] = set()
        for item in binding.patches:
            root_changed = item.patch.root_pose is not None or item.patch.root_velocity is not None
            joint_names = {joint.name for joint in item.joints}
            columns.update(
                control
                for control, target in zip(
                    item.entity.actuator_indices,
                    item.entity.actuator_joint_names,
                    strict=True,
                )
                if root_changed or target in joint_names
            )
        return tuple(sorted(columns))

    def reset_entities(self, request: Any) -> None:
        if not self._portable_mode:
            super().reset_entities(request)
            return
        self._require_portable_healthy("reset_entities")
        layout = self.get_scene_layout()
        prepared = prepare_scene_reset(
            layout,
            request,
            self._portable_state_qpos(),
            self._portable_state_qvel(),
            self._portable_entity_roots(),
        )
        controls = None
        if request.restore_default_controls:
            columns = self._portable_reset_control_columns(prepared.binding)
            if columns:
                rows = prepared.env_ids.astype(np.intp, copy=False)
                column_array = np.asarray(columns, dtype=np.intp)
                controls = self._portable_current_controls()[rows]
                controls[:, column_array] = self._portable_default_controls()[rows][:, column_array]
        impact = self._portable_reset_impacts.select(prepared.binding)
        rows = prepared.env_ids.astype(np.intp, copy=False)
        self._invalidate_refreshed_sensors(rows)
        self._clear_applied_body_forces(rows, env_ids_intp=rows, body_ids=impact.bodies)
        self._portable_commit_rows(
            rows,
            prepared.qpos,
            prepared.qvel,
            controls=controls,
            roots=prepared.roots,
            root_mask=prepared.root_mask,
        )
        self._clear_body_pair_contact_views(rows)

    def _portable_default_root_mask(self) -> np.ndarray:
        layout = self.get_scene_layout()
        mask = np.zeros((len(layout.entities), 2), dtype=np.uint8)
        for index, entity in enumerate(layout.entities):
            if entity.root_mode == "kinematic":
                mask[index, 0] = 1
        return mask

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        # Device-resident payloads cross to host NumPy at the private boundary.
        if self._portable_mode:
            supported_interval_terms: frozenset[str] = frozenset()
            supported_reset_terms: set[str] = set()
            if self._supports_link_mass_override:
                supported_reset_terms |= {RESET_TERM_BODY_MASS, RESET_TERM_BASE_MASS}
            if self._supports_link_com_override:
                supported_reset_terms |= {RESET_TERM_BODY_IPOS, RESET_TERM_BASE_COM}
            if self._supports_joint_armature_override:
                supported_reset_terms.add(RESET_TERM_DOF_ARMATURE)
            if self._supports_joint_frictionloss_override:
                supported_reset_terms.add(RESET_TERM_DOF_FRICTIONLOSS)
            if self._supports_geom_friction_override:
                supported_reset_terms.add(RESET_TERM_GEOM_FRICTION)
            if self._supports_gravity_override:
                supported_reset_terms.add(RESET_TERM_GRAVITY)
            if self._supports_position_actuator_gains:
                supported_reset_terms.update({RESET_TERM_KP, RESET_TERM_KD})
            if self._supports_external_force:
                supported_interval_terms |= {INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_PUSH}
            if self._supports_external_force and self._supports_external_torque:
                supported_interval_terms |= {INTERVAL_TERM_BODY_TORQUE}
            if self._body_floatingbase is not None:
                supported_interval_terms |= {
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                }
            return DomainRandomizationCapabilities(
                supports_fixed_variants=self._portable_variant_assignment is not None,
                supported_fixed_variant_layouts=(
                    (
                        frozenset(
                            {
                                FixedVariantLayout.SAME_LAYOUT,
                                FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
                            }
                        )
                        if self._portable_uniform_mesh_variants
                        else frozenset({FixedVariantLayout.SAME_LAYOUT})
                    )
                    if self._portable_variant_assignment is not None
                    else frozenset()
                ),
                supports_per_env_playback=self._portable_uniform_mesh_variants,
                supported_interval_terms=supported_interval_terms,
                supported_reset_terms=frozenset(supported_reset_terms),
            )
        supported_reset_terms = {
            RESET_TERM_BASE_MASS,
            RESET_TERM_BASE_COM,
            RESET_TERM_BODY_MASS,
            RESET_TERM_BODY_IPOS,
        }
        if (writes := getattr(self, "_joint_contact_writes", None)) is not None:
            supported_reset_terms.update(writes.terms)
        if getattr(self, "_supports_position_actuator_gains", False):
            supported_reset_terms.update({RESET_TERM_KP, RESET_TERM_KD})
        if getattr(self, "_supports_geom_friction_override", False):
            supported_reset_terms.add(RESET_TERM_GEOM_FRICTION)
        if getattr(self, "_supports_geom_size_override", False):
            supported_reset_terms.add(RESET_TERM_GEOM_SIZE)
        if getattr(self, "_supports_link_inertia_override", False):
            supported_reset_terms.update({RESET_TERM_BODY_INERTIA, RESET_TERM_BODY_IQUAT})
        if getattr(self, "_supports_joint_armature_override", False):
            supported_reset_terms.add(RESET_TERM_DOF_ARMATURE)
        if getattr(self, "_supports_joint_frictionloss_override", False):
            supported_reset_terms.add(RESET_TERM_DOF_FRICTIONLOSS)
        if getattr(self, "_supports_gravity_override", False):
            supported_reset_terms.add(RESET_TERM_GRAVITY)
        supported_reset = frozenset(supported_reset_terms)
        supported_interval = frozenset(
            {INTERVAL_TERM_PUSH}
            | (
                {INTERVAL_TERM_BODY_FORCE}
                if getattr(self, "_supports_external_force", False)
                else set()
            )
            | (
                {INTERVAL_TERM_BODY_TORQUE}
                if getattr(self, "_supports_external_torque", False)
                else set()
            )
            | (
                {
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                }
                if self._body_floatingbase is not None
                else set()
            )
        )
        return DomainRandomizationCapabilities(
            supported_reset_terms=supported_reset,
            supported_interval_terms=(
                frozenset({INTERVAL_TERM_PUSH})
                if self._whole_model_variant_mode
                else supported_interval
            ),
            supports_fixed_variants=self._whole_model_variant_mode,
            supported_fixed_variant_layouts=(
                frozenset({FixedVariantLayout.SAME_LAYOUT})
                if self._whole_model_variant_mode
                else frozenset()
            ),
            supports_per_env_playback=self._whole_model_variant_mode,
        )

    def get_reset_term_default(self, term: str) -> np.ndarray:
        """Return the committed per-environment table for a curated reset term.

        Reset-term defaults serve as packed-reset baselines, so they track
        committed randomization: values are read back live from the native
        override state (unmapped portable columns keep their construction
        defaults).  Delta terms keep zero baselines.
        """
        portable_reset_terms = {
            RESET_TERM_BASE_MASS,
            RESET_TERM_BASE_COM,
            RESET_TERM_BODY_MASS,
            RESET_TERM_BODY_IPOS,
            RESET_TERM_DOF_ARMATURE,
            RESET_TERM_DOF_FRICTIONLOSS,
            RESET_TERM_GEOM_FRICTION,
            RESET_TERM_GRAVITY,
            RESET_TERM_KP,
            RESET_TERM_KD,
        }
        if self._portable_mode and term not in portable_reset_terms:
            raise NotImplementedError(f"MotrixBackend does not support reset term {term!r}")
        if self._portable_mode and not self.get_dr_capabilities().supports_reset_term(term):
            raise NotImplementedError(f"MotrixBackend does not support reset term {term!r}")
        if self._portable_mode:
            if term == RESET_TERM_BASE_MASS:
                value = np.zeros((self._num_envs,), dtype=np.float64)
            elif term == RESET_TERM_BODY_MASS:
                value = self._portable_live_link_table(
                    "get_mass_override", self._portable_default_body_mass
                )
            elif term == RESET_TERM_BASE_COM:
                value = np.zeros((self._num_envs, 3), dtype=np.float64)
            elif term == RESET_TERM_BODY_IPOS:
                value = self._portable_live_link_table(
                    "get_center_of_mass_override", self._portable_default_body_ipos
                )
            elif term == RESET_TERM_DOF_ARMATURE:
                value = self._portable_live_joint_table(
                    "get_armature_override", self._portable_default_dof_armature
                )
            elif term == RESET_TERM_DOF_FRICTIONLOSS:
                value = self._portable_live_joint_table(
                    "get_frictionloss_override", self._portable_default_dof_frictionloss
                )
            elif term == RESET_TERM_GEOM_FRICTION:
                value = self._portable_live_geom_friction_table()
            elif term == RESET_TERM_GRAVITY:
                value = self._portable_live_gravity_table()
            elif term == RESET_TERM_KP:
                value = self._portable_live_actuator_gain_table(
                    "get_kp_override", self._portable_default_actuator_kp
                )
            elif term == RESET_TERM_KD:
                value = self._portable_live_actuator_gain_table(
                    "get_kd_override", self._portable_default_actuator_kd
                )
            else:
                raise NotImplementedError(f"MotrixBackend does not support reset term {term!r}")
            result = np.array(value, dtype=np.float64, copy=True)
            result.setflags(write=False)
            return result
        if self._whole_model_variant_mode:
            if not self.get_dr_capabilities().supports_reset_term(term):
                raise NotImplementedError(f"MotrixBackend does not support reset term {term!r}")
            if term in (RESET_TERM_BASE_MASS, RESET_TERM_BASE_COM):
                value = np.zeros(
                    (self._num_envs,) if term == RESET_TERM_BASE_MASS else (self._num_envs, 3),
                    dtype=np.float64,
                )
            elif term in (RESET_TERM_BODY_MASS, RESET_TERM_BODY_IPOS):
                value = self._whole_model_live_link_table(
                    "get_mass_override"
                    if term == RESET_TERM_BODY_MASS
                    else "get_center_of_mass_override"
                )
            elif term in (RESET_TERM_KP, RESET_TERM_KD):
                value = self._whole_model_live_actuator_gain_table(
                    "get_kp_override" if term == RESET_TERM_KP else "get_kd_override"
                )
            elif term == RESET_TERM_GEOM_FRICTION:
                value = self._whole_model_live_geom_friction_table()
            elif term == RESET_TERM_GEOM_SIZE:
                value = self._whole_model_live_geom_size_table()
            elif term == RESET_TERM_DOF_ARMATURE:
                value = self._whole_model_live_joint_table(
                    "get_armature_override", self._whole_model_default_dof_armature
                )
            elif term == RESET_TERM_DOF_FRICTIONLOSS:
                value = self._whole_model_live_joint_table(
                    "get_frictionloss_override", self._whole_model_default_dof_frictionloss
                )
            elif term in (RESET_TERM_BODY_INERTIA, RESET_TERM_BODY_IQUAT):
                moments, axes = self._whole_model_live_body_inertia_table()
                value = moments if term == RESET_TERM_BODY_INERTIA else axes
            elif term == RESET_TERM_GRAVITY:
                value = self._whole_model_live_gravity_table()
            else:
                raise NotImplementedError(f"MotrixBackend does not expose reset term {term!r}")
            result = np.array(value, dtype=np.float64, copy=True)
            result.setflags(write=False)
            return result
        if term in (RESET_TERM_BASE_MASS, RESET_TERM_BASE_COM):
            value = np.zeros(() if term == RESET_TERM_BASE_MASS else (3,), dtype=np.float64)
        elif term == RESET_TERM_BODY_MASS:
            value = self._live_link_table("get_mass_override")
        elif term == RESET_TERM_BODY_IPOS:
            value = self._live_link_table("get_center_of_mass_override")
        elif term == RESET_TERM_KP:
            value = self._live_actuator_gain_table("get_kp_override")
        elif term == RESET_TERM_KD:
            value = self._live_actuator_gain_table("get_kd_override")
        elif self._joint_contact_writes is not None and term in self._joint_contact_writes.terms:
            value = self._joint_contact_writes.read(self._data, term)
        elif term == RESET_TERM_GEOM_FRICTION:
            value = self._live_geom_friction_table()
        elif term == RESET_TERM_GEOM_SIZE:
            value = self._live_geom_size_table()
        elif term == RESET_TERM_DOF_ARMATURE:
            value = self._live_dof_table("get_armature_override", self._default_dof_armature)
        elif term == RESET_TERM_DOF_FRICTIONLOSS:
            value = self._live_dof_table(
                "get_frictionloss_override", self._default_dof_frictionloss
            )
        elif term in (RESET_TERM_BODY_INERTIA, RESET_TERM_BODY_IQUAT):
            moments, axes = self._live_body_inertia_table()
            value = moments if term == RESET_TERM_BODY_INERTIA else axes
        elif term == RESET_TERM_GRAVITY:
            value = np.asarray(self._model.get_gravity_override(self._data), dtype=np.float32)
        else:
            raise NotImplementedError(f"MotrixBackend does not expose reset term {term!r}")
        result = np.array(value, dtype=np.float64, copy=True)
        result.setflags(write=False)
        return result

    def _whole_model_live_link_table(self, getter: str) -> np.ndarray:
        values: np.ndarray | None = None
        for runtime in self._whole_model_runtimes:
            columns = [
                np.asarray(getattr(link, getter)(runtime.data), dtype=np.float32)
                for link in runtime.model.links
            ]
            table = np.stack(columns, axis=1)
            if values is None:
                values = np.empty((self._num_envs, *table.shape[1:]), dtype=np.float32)
            values[runtime.rows] = table
        if values is None:
            raise RuntimeError("Motrix fixed variants have no live link table")
        return values

    def _whole_model_live_actuator_gain_table(self, getter: str) -> np.ndarray:
        values = np.empty((self._num_envs, self.num_actuators), dtype=np.float32)
        for runtime in self._whole_model_runtimes:
            values[runtime.rows] = np.stack(
                [
                    np.asarray(getattr(actuator, getter)(runtime.data), dtype=np.float32)
                    for actuator in sorted(
                        runtime.position_actuators, key=lambda actuator: int(actuator.index)
                    )
                ],
                axis=1,
            )
        return values

    def _whole_model_live_geom_friction_table(self) -> np.ndarray:
        values = np.empty((self._num_envs, int(self._model.num_geoms), 3), dtype=np.float32)
        for runtime in self._whole_model_runtimes:
            values[runtime.rows] = np.stack(
                [
                    np.asarray(geom.get_friction_override(runtime.data), dtype=np.float32)
                    for geom in runtime.model.geoms
                ],
                axis=1,
            )
        return values

    def _whole_model_live_gravity_table(self) -> np.ndarray:
        values = np.empty((self._num_envs, 3), dtype=np.float32)
        for runtime in self._whole_model_runtimes:
            values[runtime.rows] = np.asarray(
                runtime.model.get_gravity_override(runtime.data), dtype=np.float32
            ).reshape(runtime.rows.size, 3)
        return values

    def _live_link_table(self, getter: str) -> np.ndarray:
        """Assemble the committed per-env link override table from native reads."""
        columns = [
            np.asarray(getattr(self._links_by_id[link_id], getter)(self._data), dtype=np.float32)
            for link_id in range(len(self._links_by_id))
        ]
        return np.stack(columns, axis=1)

    def _live_actuator_gain_table(self, getter: str) -> np.ndarray:
        """Assemble the committed per-env actuator gain table from native reads."""
        actuators = sorted(self._position_actuators, key=lambda actuator: int(actuator.index))
        columns = [
            np.asarray(getattr(actuator, getter)(self._data), dtype=np.float32)
            for actuator in actuators
        ]
        return np.stack(columns, axis=1)

    def _live_geom_friction_table(self) -> np.ndarray:
        """Assemble the committed per-env geom friction table from native reads."""
        columns = [
            np.asarray(
                self._geoms_by_id[geom_id].get_friction_override(self._data), dtype=np.float32
            )
            for geom_id in range(len(self._geoms_by_id))
        ]
        return np.stack(columns, axis=1)

    def _portable_live_link_table(self, getter: str, defaults: np.ndarray) -> np.ndarray:
        """Read committed link overrides per env; unmapped columns keep defaults."""
        values = np.array(defaults, dtype=np.float32, copy=True)
        for runtime in self._portable_runtimes:
            for public_id, native_id in enumerate(runtime.binding.public_to_native_body):
                if native_id < 0:
                    continue
                link = runtime.binding.links_by_id[int(native_id)]
                column = np.asarray(getattr(link, getter)(runtime.data), dtype=np.float32)
                values[runtime.rows, public_id] = column.reshape(
                    len(runtime.rows), *values.shape[2:]
                )
        return values

    def _portable_live_joint_table(self, getter: str, defaults: np.ndarray) -> np.ndarray:
        """Read committed joint scalar overrides per env; unmapped DoFs keep defaults."""
        values = np.array(defaults, dtype=np.float32, copy=True)
        for runtime in self._portable_runtimes:
            for public_dof, joint in runtime.binding.joints_by_public_dof.items():
                values[runtime.rows, public_dof] = np.asarray(
                    getattr(joint, getter)(runtime.data), dtype=np.float32
                ).reshape(-1)
        return values

    def _portable_live_geom_friction_table(self) -> np.ndarray:
        """Read committed geom friction overrides per env; unmapped columns keep defaults."""
        defaults = self._default_geom_friction[self._portable_public_to_native_geom]
        values = np.broadcast_to(defaults, (self._num_envs, *defaults.shape)).copy()
        for runtime in self._portable_runtimes:
            for public_id, native_id in enumerate(runtime.binding.public_to_native_geom):
                if native_id < 0:
                    continue
                geom = runtime.binding.geoms_by_id[int(native_id)]
                values[runtime.rows, public_id] = np.asarray(
                    geom.get_friction_override(runtime.data), dtype=np.float32
                ).reshape(len(runtime.rows), 3)
        return values

    def _portable_live_gravity_table(self) -> np.ndarray:
        """Read committed gravity overrides per env through the variant runtimes."""
        values = np.array(self._portable_default_gravity, dtype=np.float32, copy=True)
        for runtime in self._portable_runtimes:
            values[runtime.rows] = np.asarray(
                runtime.model.get_gravity_override(runtime.data), dtype=np.float32
            ).reshape(len(runtime.rows), 3)
        return values

    def _portable_live_actuator_gain_table(self, getter: str, defaults: np.ndarray) -> np.ndarray:
        """Read committed actuator gains per env; public actuator order is native order."""
        values = np.array(defaults, dtype=np.float32, copy=True)
        for runtime in self._portable_runtimes:
            for actuator in runtime.model.actuators:
                index = int(actuator.index)
                values[runtime.rows, index] = np.asarray(
                    getattr(actuator, getter)(runtime.data), dtype=np.float32
                ).reshape(-1)
        return values

    def _live_dof_table(self, getter: str, defaults: np.ndarray) -> np.ndarray:
        """Read committed scalar joint overrides per env; unmapped DoFs keep defaults."""
        values = np.broadcast_to(defaults, (self._num_envs, defaults.shape[0])).copy()
        for dof, joint in self._joints_by_native_dof.items():
            column = np.asarray(getattr(joint, getter)(self._data), dtype=np.float32).reshape(-1)
            values[:, dof] = column
        return values

    def _live_body_inertia_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Decompose committed inertia tensors into principal moments/axes."""
        num_links = int(self._model.num_links)
        components = np.zeros((self._num_envs, num_links, 6), dtype=np.float32)
        for link_id, link in self._links_by_id.items():
            components[:, link_id, :] = np.asarray(
                link.get_inertia_override(self._data), dtype=np.float32
            ).reshape(self._num_envs, 6)
        moments, axes = _principal_inertia_rows(components)
        return moments, axes

    def _whole_model_live_body_inertia_table(self) -> tuple[np.ndarray, np.ndarray]:
        """Decompose committed inertia tensors across whole-model runtimes."""
        default_moments = self._whole_model_default_body_inertia
        default_axes = self._whole_model_default_body_iquat
        moments = np.empty_like(default_moments)
        axes = np.empty_like(default_axes)
        for runtime in self._whole_model_runtimes:
            components = np.zeros(
                (runtime.rows.size, int(runtime.model.num_links), 6), dtype=np.float32
            )
            for link_id, link in runtime.links_by_id.items():
                components[:, link_id, :] = np.asarray(
                    link.get_inertia_override(runtime.data), dtype=np.float32
                ).reshape(runtime.rows.size, 6)
            runtime_moments, runtime_axes = _principal_inertia_rows(components)
            moments[runtime.rows] = runtime_moments
            axes[runtime.rows] = runtime_axes
        return moments, axes

    def _live_geom_size_table(self) -> np.ndarray:
        """Read committed geom size overrides per env as public (3,) rows."""
        values = np.broadcast_to(
            self._default_geom_size, (self._num_envs, *self._default_geom_size.shape)
        ).copy()
        for geom_id in self._geom_size_override_ids:
            width = self._geom_size_widths[geom_id]
            values[:, geom_id, :width] = np.asarray(
                self._geoms_by_id[geom_id].get_size_override(self._data), dtype=np.float32
            ).reshape(self._num_envs, width)
        return values

    def _whole_model_live_joint_table(self, getter: str, default_rows: np.ndarray) -> np.ndarray:
        """Read committed scalar joint overrides per env across whole-model runtimes."""
        values = np.empty_like(default_rows)
        for runtime in self._whole_model_runtimes:
            table = np.array(default_rows[runtime.rows], dtype=np.float32, copy=True)
            for dof, joint in runtime.joints_by_native_dof.items():
                table[:, dof] = np.asarray(
                    getattr(joint, getter)(runtime.data), dtype=np.float32
                ).reshape(-1)
            values[runtime.rows] = table
        return values

    def _whole_model_live_geom_size_table(self) -> np.ndarray:
        """Read committed geom size overrides per env as public (3,) rows."""
        values = np.empty((self._num_envs, *self._default_geom_size.shape), dtype=np.float32)
        for runtime in self._whole_model_runtimes:
            assert runtime.default_geom_sizes is not None
            table = np.broadcast_to(
                runtime.default_geom_sizes,
                (runtime.rows.size, *runtime.default_geom_sizes.shape),
            ).copy()
            for geom_id in self._geom_size_override_ids:
                width = self._geom_size_widths[geom_id]
                table[:, geom_id, :width] = np.asarray(
                    runtime.geoms_by_id[geom_id].get_size_override(runtime.data), dtype=np.float32
                ).reshape(runtime.rows.size, width)
            values[runtime.rows] = table
        return values

    def _portable_base_body_public_id(self) -> int:
        matches = np.flatnonzero(self._portable_public_to_native_body == int(self._body_link.index))
        if matches.size != 1:
            raise RuntimeError(
                f"portable Motrix base link {self._body_link.name!r} matched "
                f"{matches.size} public bodies"
            )
        return int(matches[0])

    def _prepare_portable_reset_randomization(
        self,
        randomization: Mapping[str, np.ndarray],
        rows: np.ndarray,
    ) -> _MotrixPortableResetRandomization:
        body_mass: np.ndarray | None = None
        body_ipos: np.ndarray | None = None
        dof_armature: np.ndarray | None = None
        dof_frictionloss: np.ndarray | None = None

        body_mass_field = randomization.get("body_mass")
        base_mass_delta_field = randomization.get("base_mass_delta")
        if body_mass_field is not None or base_mass_delta_field is not None:
            if body_mass_field is None:
                mass_values = self._portable_default_body_mass[rows].copy()
            else:
                mass_values = np.asarray(body_mass_field, dtype=np.float32)
                mass_expected = (rows.size, self.get_scene_layout().nbody)
                if mass_values.shape != mass_expected:
                    raise ValueError(
                        f"body_mass must have shape {mass_expected}, got {mass_values.shape}"
                    )
                mass_values = mass_values.copy()
            if base_mass_delta_field is not None:
                delta = np.asarray(base_mass_delta_field, dtype=np.float32).reshape(-1)
                delta_expected = (rows.size,)
                if delta.shape != delta_expected:
                    raise ValueError(
                        f"base_mass_delta must have shape {delta_expected}, got {delta.shape}"
                    )
                if not np.isfinite(delta).all():
                    raise ValueError("base_mass_delta must contain only finite values")
                mass_values[:, self._portable_base_body_public_id()] += delta
            if not np.isfinite(mass_values).all():
                raise ValueError("body_mass must contain only finite values")
            unmapped_bodies = np.flatnonzero(self._portable_public_to_native_body < 0)
            if unmapped_bodies.size and not np.array_equal(
                mass_values[:, unmapped_bodies],
                self._portable_default_body_mass[rows][:, unmapped_bodies],
            ):
                raise ValueError(
                    "body_mass cannot randomize public columns without native Motrix links"
                )
            body_mass = mass_values

        body_ipos_field = randomization.get("body_ipos")
        base_com_offset_field = randomization.get("base_com_offset")
        if body_ipos_field is not None or base_com_offset_field is not None:
            if body_ipos_field is None:
                ipos_values = self._portable_default_body_ipos[rows].copy()
            else:
                ipos_values = np.asarray(body_ipos_field, dtype=np.float32)
                ipos_expected = (rows.size, self.get_scene_layout().nbody, 3)
                if ipos_values.shape != ipos_expected:
                    raise ValueError(
                        f"body_ipos must have shape {ipos_expected}, got {ipos_values.shape}"
                    )
                ipos_values = ipos_values.copy()
            if base_com_offset_field is not None:
                delta = np.asarray(base_com_offset_field, dtype=np.float32)
                com_delta_expected = (rows.size, 3)
                if delta.shape != com_delta_expected:
                    raise ValueError(
                        f"base_com_offset must have shape {com_delta_expected}, got {delta.shape}"
                    )
                if not np.isfinite(delta).all():
                    raise ValueError("base_com_offset must contain only finite values")
                ipos_values[:, self._portable_base_body_public_id(), :] += delta
            if not np.isfinite(ipos_values).all():
                raise ValueError("body_ipos must contain only finite values")
            unmapped_bodies = np.flatnonzero(self._portable_public_to_native_body < 0)
            if unmapped_bodies.size and not np.array_equal(
                ipos_values[:, unmapped_bodies, :],
                self._portable_default_body_ipos[rows][:, unmapped_bodies, :],
            ):
                raise ValueError(
                    "body_ipos cannot randomize public columns without native Motrix links"
                )
            body_ipos = ipos_values

        portable_dof_terms = (
            (RESET_TERM_DOF_ARMATURE, "dof_armature"),
            (RESET_TERM_DOF_FRICTIONLOSS, "dof_frictionloss"),
        )
        for term, attribute in portable_dof_terms:
            value = randomization.get(term)
            if value is None:
                continue
            values = np.asarray(value, dtype=np.float32)
            expected = (rows.size, self.get_scene_layout().nv)
            if values.shape != expected:
                raise ValueError(f"{term} must have shape {expected}, got {values.shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"{term} must contain only finite values")
            if np.any(values < 0.0):
                raise ValueError(f"{term} must contain only non-negative values")
            defaults = getattr(self, f"_portable_default_{term}")
            unmapped_dofs = np.ones(expected[1], dtype=bool)
            for runtime in self._portable_runtimes:
                unmapped_dofs[list(runtime.binding.joints_by_public_dof)] = False
            if unmapped_dofs.any() and not np.array_equal(
                values[:, unmapped_dofs],
                defaults[rows][:, unmapped_dofs],
            ):
                raise ValueError(
                    f"{term} cannot randomize public columns without native Motrix scalar joints"
                )
            if attribute == "dof_armature":
                dof_armature = values.copy()
            else:
                dof_frictionloss = values.copy()

        geom_friction = None
        geom_friction_field = randomization.get("geom_friction")
        if geom_friction_field is not None:
            values = np.asarray(geom_friction_field, dtype=np.float32)
            friction_expected = (rows.size, self.get_scene_layout().ngeom, 3)
            if values.shape != friction_expected:
                raise ValueError(
                    f"geom_friction must have shape {friction_expected}, got {values.shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError("geom_friction must contain only finite values")
            if np.any(values < 0.0):
                raise ValueError("geom_friction must contain only non-negative values")
            defaults = self._default_geom_friction[self._portable_public_to_native_geom]
            override_ids = frozenset(int(geom_id) for geom_id in self._geom_friction_override_ids)
            non_collision_ids = [
                public_id
                for public_id, native_id in enumerate(self._portable_public_to_native_geom)
                if int(native_id) < 0 or int(native_id) not in override_ids
            ]
            if non_collision_ids and not np.allclose(
                values[:, non_collision_ids, :],
                defaults[non_collision_ids, :][None],
            ):
                raise ValueError(
                    "Motrix geom friction override only supports collision geoms; "
                    f"non-collision public geom ids were modified: {non_collision_ids}"
                )
            geom_friction = values.copy()

        gravity = None
        gravity_field = randomization.get("gravity")
        if gravity_field is not None:
            values = np.asarray(gravity_field, dtype=np.float32)
            gravity_expected = (rows.size, 3)
            if values.shape != gravity_expected:
                raise ValueError(f"gravity must have shape {gravity_expected}, got {values.shape}")
            if not np.isfinite(values).all():
                raise ValueError("gravity must contain only finite values")
            gravity = values.copy()

        kp = None
        kd = None
        for term in ("kp", "kd"):
            field = randomization.get(term)
            if field is None:
                continue
            values = np.asarray(field, dtype=np.float32)
            gain_expected = (rows.size, self.get_scene_layout().nu)
            if values.shape != gain_expected:
                raise ValueError(f"{term} must have shape {gain_expected}, got {values.shape}")
            if not np.isfinite(values).all():
                raise ValueError(f"{term} must contain only finite values")
            if np.any(values < 0.0):
                raise ValueError(f"{term} must contain only non-negative values")
            if term == "kp":
                kp = values.copy()
            else:
                kd = values.copy()

        if (
            body_mass is None
            and body_ipos is None
            and dof_armature is None
            and dof_frictionloss is None
            and geom_friction is None
            and gravity is None
            and kp is None
            and kd is None
        ):
            raise ValueError("Motrix portable reset randomization contains no supported values")

        return _MotrixPortableResetRandomization(
            body_mass=body_mass,
            body_ipos=body_ipos,
            dof_armature=dof_armature,
            dof_frictionloss=dof_frictionloss,
            geom_friction=geom_friction,
            gravity=gravity,
            kp=kp,
            kd=kd,
        )

    def _apply_portable_reset_randomization(
        self,
        values: _MotrixPortableResetRandomization,
        rows: np.ndarray,
    ) -> None:
        body_mass = values.body_mass
        body_ipos = values.body_ipos
        dof_armature = values.dof_armature
        dof_frictionloss = values.dof_frictionloss
        geom_friction = values.geom_friction
        gravity = values.gravity
        kp = values.kp
        kd = values.kd
        friction_override_ids = frozenset(
            int(geom_id) for geom_id in self._geom_friction_override_ids
        )
        try:
            assignment = self._portable_variant_assignment
            row_variants = (
                np.zeros(rows.shape, dtype=np.int32) if assignment is None else assignment[rows]
            )
            for runtime in self._portable_runtimes:
                selected = (
                    np.arange(rows.size, dtype=np.intp)
                    if self._portable_uniform_mesh_variants
                    else np.flatnonzero(row_variants == runtime.variant)
                )
                if selected.size == 0:
                    continue
                data_slice = runtime.data[mtx.DisjointIndices(runtime.local_rows(rows[selected]))]
                for public_body_id, native_body_id in enumerate(
                    runtime.binding.public_to_native_body
                ):
                    if native_body_id < 0:
                        continue
                    link = runtime.binding.links_by_id[int(native_body_id)]
                    if body_mass is not None:
                        link.set_mass_override(
                            data_slice,
                            np.ascontiguousarray(
                                body_mass[selected, public_body_id],
                                dtype=np.float32,
                            ),
                        )
                    if body_ipos is not None:
                        link.set_center_of_mass_override(
                            data_slice,
                            np.ascontiguousarray(
                                body_ipos[selected, public_body_id, :],
                                dtype=np.float32,
                            ),
                        )
                    if dof_armature is not None or dof_frictionloss is not None:
                        for public_dof, joint in runtime.binding.joints_by_public_dof.items():
                            if dof_armature is not None:
                                joint.set_armature_override(
                                    data_slice,
                                    np.ascontiguousarray(
                                        dof_armature[selected, public_dof],
                                        dtype=np.float32,
                                    ),
                                )
                            if dof_frictionloss is not None:
                                joint.set_frictionloss_override(
                                    data_slice,
                                    np.ascontiguousarray(
                                        dof_frictionloss[selected, public_dof],
                                        dtype=np.float32,
                                    ),
                                )
                if geom_friction is not None:
                    # Visual-only geoms keep their construction defaults and are
                    # never written, mirroring the packed collision-geom rule.
                    for public_geom_id, native_geom_id in enumerate(
                        runtime.binding.public_to_native_geom
                    ):
                        native_geom_id = int(native_geom_id)
                        if native_geom_id < 0 or native_geom_id not in friction_override_ids:
                            continue
                        geom = runtime.binding.geoms_by_id[native_geom_id]
                        geom.set_friction_override(
                            data_slice,
                            np.ascontiguousarray(
                                geom_friction[selected, public_geom_id, :], dtype=np.float32
                            ),
                        )
                if gravity is not None:
                    runtime.model.set_gravity_override(
                        data_slice,
                        np.ascontiguousarray(gravity[selected], dtype=np.float32),
                    )
                if kp is not None or kd is not None:
                    # Public actuator order matches the native actuator order
                    # (the control gather/scatter binds them positionally).
                    for actuator in runtime.model.actuators:
                        index = int(actuator.index)
                        if kp is not None:
                            actuator.set_kp_override(
                                data_slice,
                                np.ascontiguousarray(kp[selected, index], dtype=np.float32),
                            )
                        if kd is not None:
                            actuator.set_damping_override(
                                data_slice,
                                np.ascontiguousarray(kd[selected, index], dtype=np.float32),
                            )
        except BaseException:
            self._portable_faulted = True
            raise

    _interval_term_handler_cache: dict[str, Callable[[IntervalTermOp], None]] | None = None

    def _interval_term_handlers(self) -> dict[str, Callable[[IntervalTermOp], None]]:
        # Built lazily once.  Op payloads and body_ids are torch-first; this
        # host bridge converts them through the private ``unisim.dr._host``
        # helpers at the boundary.  Wrench terms stay gated inside
        # ``apply_body_force`` on the runtime native API probes, and the
        # velocity-delta terms stay gated on the configured free root.
        if self._interval_term_handler_cache is None:
            self._interval_term_handler_cache = {
                INTERVAL_TERM_PUSH: lambda op: self.push_robots(op.payload),
                INTERVAL_TERM_BODY_FORCE: lambda op: self.apply_body_force(
                    interval_payload_to_host(require_op_body_ids(op)),
                    interval_payload_to_host(op.payload),
                ),
            }
            if self._supports_external_force and self._supports_external_torque:

                def apply_body_torque(op: IntervalTermOp) -> None:
                    ids = interval_payload_to_host(require_op_body_ids(op))
                    self.apply_body_force(
                        ids,
                        np.zeros((self._num_envs, len(ids), 3), dtype=np.float32),
                        torque=interval_payload_to_host(op.payload),
                    )

                self._interval_term_handler_cache[INTERVAL_TERM_BODY_TORQUE] = apply_body_torque
            if not self._whole_model_variant_mode:

                def apply_linear_velocity_delta(op: IntervalTermOp) -> None:
                    self._apply_body_velocity_delta(
                        interval_payload_to_host(require_op_body_ids(op)),
                        interval_payload_to_host(op.payload),
                        None,
                    )

                def apply_angular_velocity_delta(op: IntervalTermOp) -> None:
                    self._apply_body_velocity_delta(
                        interval_payload_to_host(require_op_body_ids(op)),
                        None,
                        interval_payload_to_host(op.payload),
                    )

                self._interval_term_handler_cache[INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA] = (
                    apply_linear_velocity_delta
                )
                self._interval_term_handler_cache[INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA] = (
                    apply_angular_velocity_delta
                )
        return self._interval_term_handler_cache

    def _apply_body_torque(self, body_ids: np.ndarray, torque: np.ndarray) -> None:
        """Accumulate a torque-only wrench through the shared wrench staging."""
        zero_force = np.zeros((self._num_envs, len(body_ids), 3), dtype=np.float32)
        self.apply_body_force(body_ids, zero_force, torque=torque)

    def _validate_body_velocity_delta(
        self, velocity_delta: np.ndarray | None, *, label: str
    ) -> None:
        if velocity_delta is None:
            return
        expected_shape = (self._num_envs, 1, 3)
        if velocity_delta.shape != expected_shape:
            raise ValueError(
                f"Motrix interval body {label} velocity delta has shape "
                f"{velocity_delta.shape}; expected {expected_shape}"
            )
        if not np.isfinite(velocity_delta).all():
            raise ValueError(f"Motrix interval body {label} velocity delta contains NaN or Inf")

    def _apply_body_velocity_delta(
        self,
        body_ids: np.ndarray,
        linear_delta: np.ndarray | None,
        angular_delta: np.ndarray | None,
    ) -> None:
        """Apply a row-selective world-frame velocity kick to the configured free root.

        Linear deltas are world-frame and add directly to the floating-base
        world linear velocity block; angular deltas are sampled in the world
        frame (community push contract) and converted into the root-body frame
        stored by Motrix.  Only the configured ``base_name`` free root is
        addressable, mirroring the MuJoCo backend.
        """
        floating = self._body_floatingbase
        if floating is None:
            raise NotImplementedError(
                "Motrix interval body velocity perturbation requires base_name to identify "
                "a body with exactly one floating base"
            )
        resolved_body_ids = np.asarray(body_ids, dtype=np.int32).reshape(-1)
        expected_body_id = (
            self._portable_base_body_public_id()
            if self._portable_mode
            else int(self._body_link.index)
        )
        if resolved_body_ids.size != 1 or int(resolved_body_ids[0]) != expected_body_id:
            raise NotImplementedError(
                "Motrix interval body velocity perturbation only supports the configured "
                f"free root body (id={expected_body_id}); "
                f"received body_ids={resolved_body_ids.tolist()}"
            )
        self._validate_body_velocity_delta(linear_delta, label="linear")
        self._validate_body_velocity_delta(angular_delta, label="angular")
        if linear_delta is None and angular_delta is None:
            return
        active_mask = np.zeros(self._num_envs, dtype=bool)
        if linear_delta is not None:
            active_mask |= np.any(linear_delta[:, 0, :] != 0.0, axis=1)
        if angular_delta is not None:
            active_mask |= np.any(angular_delta[:, 0, :] != 0.0, axis=1)
        active_rows = np.flatnonzero(active_mask)
        if active_rows.size == 0:
            return
        if self._portable_mode:
            dof_indices = np.asarray(floating.dof_vel_indices, dtype=np.intp)
            if dof_indices.shape[0] != 6:
                raise RuntimeError(
                    f"Motrix floating base must expose 6 DoF velocities, got {dof_indices.shape[0]}"
                )
            try:
                for runtime in self._portable_runtimes:
                    active = np.intersect1d(runtime.rows, active_rows)
                    if active.size == 0:
                        continue
                    local_active = runtime.local_rows(active)
                    dof_vel = np.asarray(runtime.data.dof_vel, dtype=np.float32).copy()
                    if linear_delta is not None:
                        dof_vel[np.ix_(local_active, dof_indices[:3])] += linear_delta[active, 0, :]
                    if angular_delta is not None:
                        link = runtime.binding.links_by_id[int(self._body_link.index)]
                        quat_wxyz = self._xyzw_to_wxyz(
                            np.asarray(link.get_rotation(runtime.data), dtype=np.float32)
                        )[local_active]
                        body_delta = np_quat_apply_inverse(quat_wxyz, angular_delta[active, 0, :])
                        dof_vel[np.ix_(local_active, dof_indices[3:])] += body_delta
                    runtime.data.set_dof_vel(np.ascontiguousarray(dof_vel))
            except BaseException:
                self._portable_faulted = True
                raise
            self._invalidate_link_velocity_cache()
            return
        dof_indices = np.asarray(floating.dof_vel_indices, dtype=np.intp)
        if dof_indices.shape[0] != 6:
            raise RuntimeError(
                f"Motrix floating base must expose 6 DoF velocities, got {dof_indices.shape[0]}"
            )
        dof_vel = np.asarray(self._data.dof_vel, dtype=np.float32).copy()
        if linear_delta is not None:
            dof_vel[active_rows[:, None], dof_indices[:3]] += linear_delta[active_rows, 0, :]
        if angular_delta is not None:
            quat_wxyz = self._xyzw_to_wxyz(
                np.asarray(floating.get_rotation(self._data), dtype=np.float32)
            )[active_rows]
            body_delta = np_quat_apply_inverse(quat_wxyz, angular_delta[active_rows, 0, :])
            dof_vel[active_rows[:, None], dof_indices[3:]] += body_delta
        self._data.set_dof_vel(np.ascontiguousarray(dof_vel))
        self._invalidate_link_velocity_cache()

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | os.PathLike[str] | None,
    ) -> PlayRenderPlan:
        mode = normalize_play_render_mode(play_render_mode)
        effective_mode = "interactive" if mode == "auto" else mode
        if effective_mode == "none":
            return PlayRenderPlan(
                mode=effective_mode,
                headless=True,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        if effective_mode == "interactive":
            return PlayRenderPlan(
                mode=effective_mode,
                headless=False,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        assert effective_mode == "record"
        if play_steps is None:
            raise ValueError("Motrix record playback requires a finite training.play_steps value.")
        if output_video is None:
            raise ValueError("Motrix record playback requires an output video path.")
        return PlayRenderPlan(
            mode=effective_mode,
            headless=True,
            record_video=True,
            num_steps=int(play_steps),
            output_video=output_video,
        )

    def run_playback(
        self,
        *,
        env: Any,
        initialize,
        step,
        num_steps: int | None,
        output_video: str | os.PathLike[str] | None = None,
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        headless: bool | None = None,
        record_video: bool | None = None,
        frame_state_getter=None,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        debug_overlay_getter=None,
        on_frame=None,
    ) -> str | None:
        del frame_state_getter
        if debug_overlay_getter is not None:
            raise unsupported_debug_overlay_error(self.__class__.__name__)
        if on_frame is not None:
            raise NotImplementedError(
                f"{self.__class__.__name__} renders through a native renderer and "
                "does not support on_frame callbacks"
            )
        if (
            (self._portable_mode or self._whole_model_variant_mode)
            and self._portable_variant_assignment is not None
            and not self._portable_uniform_mesh_variants
        ):
            raise NotImplementedError(
                "Motrix native playback does not support fixed-variant scenes yet"
            )
        camera = CameraCfg.from_kwargs(camera_kwargs)
        should_record_video = (
            bool(record_video) if record_video is not None else output_video is not None
        )
        should_run_headless = bool(headless) if headless is not None else should_record_video
        try:
            return run_motrix_playback(
                backend=self,
                env=env,
                initialize=initialize,
                step=step,
                num_steps=num_steps,
                output_video=output_video,
                render_spacing=render_spacing,
                render_offset_mode=render_offset_mode,
                headless=should_run_headless,
                record_video=should_record_video,
                camera_kwargs=camera,
            )
        except RenderClosedError:
            if not should_run_headless and not should_record_video:
                logger.info("Render window closed.")
                return None
            raise

    # ------------------------------------------------------------------ #
    # Base kinematics                                                    #
    # ------------------------------------------------------------------ #

    def _host_get_base_pos(self) -> np.ndarray:
        if self._portable_mode or self._whole_model_variant_mode:
            native_id = int(self._body_link.index)
            return self._ensure_link_pose_cache()[:, native_id, :3].copy()
        if self._body_floatingbase is not None:
            return self._body_floatingbase.get_translation(self._data)  # type: ignore[no-any-return]
        return self._body_link.get_pose(self._data)[:, :3]  # type: ignore[no-any-return]

    def _host_get_base_quat(self) -> np.ndarray:
        if self._portable_mode or self._whole_model_variant_mode:
            native_id = int(self._body_link.index)
            return self._xyzw_to_wxyz(self._ensure_link_pose_cache()[:, native_id, 3:]).copy()
        if self._body_floatingbase is not None:
            quat = self._body_floatingbase.get_rotation(self._data)
        else:
            quat = self._body_link.get_rotation(self._data)
        return self._xyzw_to_wxyz(quat)

    def _host_get_base_lin_vel(self) -> np.ndarray:
        if self._portable_mode or self._whole_model_variant_mode:
            native_id = int(self._body_link.index)
            return self._ensure_link_velocity_cache()[:, native_id, :3].copy()
        if self._body_floatingbase is not None:
            return self._body_floatingbase.get_global_linear_velocity(self._data)  # type: ignore[no-any-return]
        return self._body_link.get_linear_velocity(self._data)  # type: ignore[no-any-return]

    def _host_get_base_ang_vel(self) -> np.ndarray:
        if self._portable_mode or self._whole_model_variant_mode:
            native_id = int(self._body_link.index)
            return self._ensure_link_velocity_cache()[:, native_id, 3:].copy()
        if self._body_floatingbase is not None:
            return self._body_floatingbase.get_global_angular_velocity(self._data)  # type: ignore[no-any-return]
        return self._body_link.get_angular_velocity(self._data)  # type: ignore[no-any-return]

    # ------------------------------------------------------------------ #
    # DOF state                                                          #
    # ------------------------------------------------------------------ #

    def _host_get_state(
        self, fields: tuple[str, ...] | str | None = None
    ) -> Mapping[str, np.ndarray]:
        """Return detached public qpos/qvel snapshots assembled on the host.

        Portable and fixed-variant scenes serve their composed public layouts.
        The single-MJCF profile publishes the complete native MJCF-order rows,
        converting every freejoint quaternion to the public wxyz convention.
        """
        requested = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        unknown = set(requested) - {"qpos", "qvel", "ctrl"}
        if unknown:
            raise KeyError(f"unknown {self.backend_type} state field(s): {sorted(unknown)}")
        if "ctrl" in requested:
            raise NotImplementedError(f"{self.__class__.__name__} does not expose control state")
        result: dict[str, np.ndarray] = {}
        if self._whole_model_variant_mode:
            self._require_portable_healthy("host state read")
            return self._whole_model_state(requested)
        if self._portable_mode:
            self._require_portable_healthy("host state read")
            if "qpos" in requested:
                result["qpos"] = self._portable_state_qpos()
            if "qvel" in requested:
                result["qvel"] = self._portable_state_qvel()
            return result
        if "qpos" in requested:
            result["qpos"] = self._motrix_qpos_to_mujoco(
                np.asarray(self._data.dof_pos, dtype=self._np_dtype)
            )
        if "qvel" in requested:
            result["qvel"] = np.asarray(self._data.dof_vel, dtype=self._np_dtype).copy()
        return result

    # ------------------------------------------------------------------ #
    # Body kinematics — world frame                                      #
    # ------------------------------------------------------------------ #

    def _as_body_ids(self, body_ids: np.ndarray) -> np.ndarray:
        values = np.asarray(body_ids, dtype=np.int32)
        if self._portable_mode:
            native_values = self._portable_public_to_native_body[values]
            if np.any(native_values < 0):
                raise ValueError(
                    f"public body ids contain unowned rows: {values[native_values < 0].tolist()}"
                )
            return native_values.astype(np.int32, copy=False)
        return values

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._get_link_poses_w(body_ids)[:, :, :3]

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._xyzw_to_wxyz(self._get_link_poses_w(body_ids)[:, :, 3:])

    def _host_get_body_pose_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(env_ids, dtype=np.intp)
        poses_w = self._ensure_link_pose_cache()[rows[:, None], self._as_body_ids(body_ids), :]
        return poses_w[:, :, :3], self._xyzw_to_wxyz(poses_w[:, :, 3:])

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._get_link_lin_vel_w(body_ids)

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        return self._get_link_ang_vel_w(body_ids)

    def _host_get_body_state_w(
        self, body_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Allocating counterpart of copy_body_state_w: both share the fused
        # get_link_states read so neither materializes full-link Python arrays
        # for unselected links. Pass the original ids — _as_body_ids is not
        # idempotent for portable scenes.
        num_bodies = len(body_ids)
        dtype = np.dtype(self._np_dtype)
        out_pos = np.empty((self._num_envs, num_bodies, 3), dtype=dtype)
        out_quat = np.empty((self._num_envs, num_bodies, 4), dtype=dtype)
        out_lin_vel = np.empty((self._num_envs, num_bodies, 3), dtype=dtype)
        out_ang_vel = np.empty((self._num_envs, num_bodies, 3), dtype=dtype)
        return self._host_copy_body_state_w(body_ids, out_pos, out_quat, out_lin_vel, out_ang_vel)

    def _fused_body_state_into(
        self,
        model: "SceneModel",
        data: "SceneData",
        ids: np.ndarray,
        out_pos: np.ndarray,
        out_quat: np.ndarray,
        out_lin_vel: np.ndarray,
        out_ang_vel: np.ndarray,
    ) -> None:
        """One native selected-body read writing caller-owned buffers.

        Uses MotrixSim's fused ``get_link_states`` so only the selected links
        are gathered and no full-link Python arrays are materialized. The
        native out path requires float32 C-contiguous buffers; anything else
        keeps the dtype-agnostic SimBackend contract through one packed read
        plus a casting copy.
        """
        buffers = (out_pos, out_quat, out_lin_vel, out_ang_vel)
        indices = ids.tolist()
        if all(b.dtype == np.float32 and b.flags.c_contiguous for b in buffers):
            model.get_link_states(
                data,
                indices=indices,
                quat_order="wxyz",
                out_pos=out_pos,
                out_quat=out_quat,
                out_linvel=out_lin_vel,
                out_angvel=out_ang_vel,
            )
            return
        pos, quat, lin_vel, ang_vel = model.get_link_states(
            data, indices=indices, quat_order="wxyz"
        )
        out_pos[...] = pos
        out_quat[...] = quat
        out_lin_vel[...] = lin_vel
        out_ang_vel[...] = ang_vel

    def _host_copy_body_state_w(
        self,
        body_ids: np.ndarray,
        out_pos: np.ndarray,
        out_quat: np.ndarray,
        out_lin_vel: np.ndarray,
        out_ang_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ids = self._as_body_ids(body_ids)
        if self._portable_mode or self._whole_model_variant_mode:
            self._require_portable_healthy("copy body state")
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                rows = runtime.rows
                span = _contiguous_slice(rows)
                if span is not None:
                    # A contiguous row block lets the caller's sliced views
                    # stay C-contiguous and serve as native outputs directly.
                    self._fused_body_state_into(
                        runtime.model,
                        runtime.data,
                        ids,
                        out_pos[span.start : span.stop],
                        out_quat[span.start : span.stop],
                        out_lin_vel[span.start : span.stop],
                        out_ang_vel[span.start : span.stop],
                    )
                else:
                    pos, quat, lin_vel, ang_vel = runtime.model.get_link_states(
                        runtime.data, indices=ids.tolist(), quat_order="wxyz"
                    )
                    out_pos[rows] = pos
                    out_quat[rows] = quat
                    out_lin_vel[rows] = lin_vel
                    out_ang_vel[rows] = ang_vel
        else:
            self._fused_body_state_into(
                self._model, self._data, ids, out_pos, out_quat, out_lin_vel, out_ang_vel
            )
        return out_pos, out_quat, out_lin_vel, out_ang_vel

    def copy_body_state_w_rows(
        self,
        env_ids: np.ndarray,
        body_ids: np.ndarray,
        out_pos: np.ndarray,
        out_quat: np.ndarray,
        out_lin_vel: np.ndarray,
        out_ang_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read selected rows/bodies into caller-owned float32 buffers."""

        ids = self._as_body_ids(body_ids)
        rows = np.asarray(env_ids, dtype=np.intp)
        if self._portable_mode or self._whole_model_variant_mode:
            self._require_portable_healthy("copy selected body state")
            filled = np.zeros(rows.shape, dtype=bool)
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                selected = np.flatnonzero(np.isin(rows, runtime.rows))
                if selected.size == 0:
                    continue
                local_order = np.argsort(rows[selected], kind="stable")
                local = runtime.local_rows(rows[selected][local_order])
                # Keep the native fused read on compact standalone buffers:
                # selected sliced outputs are valid NumPy views, but MotrixSim
                # does not reliably publish into this disjoint-mode view shape.
                selected_shape = (selected.size, *out_pos.shape[1:])
                selected_pos = np.empty(selected_shape, dtype=out_pos.dtype)
                selected_quat = np.empty((selected.size, *out_quat.shape[1:]), dtype=out_quat.dtype)
                selected_lin_vel = np.empty(selected_shape, dtype=out_lin_vel.dtype)
                selected_ang_vel = np.empty(selected_shape, dtype=out_ang_vel.dtype)
                self._fused_body_state_into(
                    runtime.model,
                    runtime.data[mtx.DisjointIndices(local)],
                    ids,
                    selected_pos,
                    selected_quat,
                    selected_lin_vel,
                    selected_ang_vel,
                )
                out_pos[selected[local_order]] = selected_pos
                out_quat[selected[local_order]] = selected_quat
                out_lin_vel[selected[local_order]] = selected_lin_vel
                out_ang_vel[selected[local_order]] = selected_ang_vel
                filled[selected] = True
            if not bool(filled.all()):
                missing = rows[~filled].tolist()
                raise IndexError(f"selected body rows are outside this backend: {missing}")
        else:
            self._fused_body_state_into(
                self._model,
                self._data[mtx.DisjointIndices(rows)],
                ids,
                out_pos,
                out_quat,
                out_lin_vel,
                out_ang_vel,
            )
        return out_pos, out_quat, out_lin_vel, out_ang_vel

    def _host_get_body_lin_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        rows = np.asarray(env_ids, dtype=np.intp)
        return self._ensure_link_velocity_cache()[rows[:, None], self._as_body_ids(body_ids), :3]  # type: ignore[no-any-return]

    def _host_get_body_ang_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        rows = np.asarray(env_ids, dtype=np.intp)
        return self._ensure_link_velocity_cache()[rows[:, None], self._as_body_ids(body_ids), 3:]  # type: ignore[no-any-return]

    # ------------------------------------------------------------------ #
    # Body kinematics — baselink frame                                   #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Sensors                                                            #
    # ------------------------------------------------------------------ #

    def _step_capture_restore_sensor_state(
        self,
        model: Any,
        data: Any,
        names: tuple[str, ...],
        joint_sensors: Mapping[str, tuple[Any, ...]],
        found_contact_pairs: Mapping[str, tuple[int, int]],
    ) -> np.ndarray:
        qpos = np.asarray(data.dof_pos).copy()
        qvel = np.asarray(data.dof_vel).copy()
        controls = np.asarray(data.actuator_ctrls).copy()
        try:
            model.step(data)
            values = []
            for name in names:
                sources = joint_sensors.get(name)
                geom_pair = found_contact_pairs.get(name)
                if sources is not None:
                    value = _read_joint_actuator_force_sensor(model, data, sources)
                elif geom_pair is not None:
                    value = model.get_contact_query(data).is_colliding(
                        np.asarray((geom_pair,), dtype=np.uint32)
                    )
                else:
                    value = model.get_sensor_value(name, data)
                values.append(
                    np.asarray(value, dtype=self._np_dtype).reshape(data.dof_pos.shape[0], -1)
                )
            packed = np.concatenate(values, axis=1)
            return self._sensor_values_public_quat_order(packed, names)
        finally:
            data.set_dof_vel(qvel)
            data.set_dof_pos(qpos, model)
            if controls.shape[1]:
                data.actuator_ctrls = controls

    def _suspend_single_body_wrenches(
        self, data: Any, rows: np.ndarray
    ) -> list[tuple[Any, np.ndarray, bool]]:
        suspended: list[tuple[Any, np.ndarray, bool]] = []
        channels = (
            (self._applied_body_forces, False),
            (self._applied_body_torques, True),
        )
        for applied_by_body, is_torque in channels:
            for body_id, applied in applied_by_body.items():
                values = np.ascontiguousarray(applied[rows], dtype=np.float32)
                if not np.any(values):
                    continue
                link = self._links_by_id[int(body_id)]
                zeros = np.zeros_like(values)
                if is_torque:
                    link.add_external_torque(data, zeros, local=False)
                else:
                    link.add_external_force(data, zeros, local=False)
                suspended.append((link, values, is_torque))
        return suspended

    @staticmethod
    def _restore_single_body_wrenches(
        suspended: Sequence[tuple[Any, np.ndarray, bool]], data: Any
    ) -> None:
        for link, values, is_torque in suspended:
            if is_torque:
                link.add_external_torque(data, values, local=False)
            else:
                link.add_external_force(data, values, local=False)

    def _suspend_portable_body_wrenches(
        self, rows: np.ndarray
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        forces = {
            body_id: pending[rows].copy()
            for body_id, pending in self._portable_pending_body_forces.items()
        }
        torques = {
            body_id: pending[rows].copy()
            for body_id, pending in self._portable_pending_body_torques.items()
        }
        self._clear_portable_pending_body_forces(rows, body_ids=None)
        return forces, torques

    def _restore_portable_body_wrenches(
        self,
        rows: np.ndarray,
        suspended: tuple[dict[int, np.ndarray], dict[int, np.ndarray]],
    ) -> None:
        for pending_by_body, saved_by_body, is_torque in (
            (self._portable_pending_body_forces, suspended[0], False),
            (self._portable_pending_body_torques, suspended[1], True),
        ):
            for public_body_id, saved in saved_by_body.items():
                for runtime in self._portable_runtimes:
                    common_rows, _, row_positions = np.intersect1d(
                        runtime.rows, rows, return_indices=True
                    )
                    if common_rows.size == 0:
                        continue
                    native_id = int(runtime.binding.public_to_native_body[public_body_id])
                    link = runtime.binding.links_by_id[int(native_id)]
                    data = runtime.data[mtx.DisjointIndices(runtime.local_rows(common_rows))]
                    values = np.ascontiguousarray(saved[row_positions], dtype=np.float32)
                    if is_torque:
                        link.add_external_torque(data, values, local=False)
                    else:
                        link.add_external_force(data, values, local=False)
                pending_by_body[public_body_id][rows] = saved

    def _invalidate_refreshed_sensors(self, rows: np.ndarray | None = None) -> None:
        if rows is None:
            self._refreshed_sensor_rows.fill(False)
        else:
            self._refreshed_sensor_rows[rows] = False

    def _store_refreshed_sensors(
        self, rows: np.ndarray, names: tuple[str, ...], values: np.ndarray
    ) -> None:
        if not names:
            return
        if not self._refreshed_sensor_values:
            self._refreshed_sensor_values = {
                name: np.zeros((self._num_envs, self._sensor_widths[name]), dtype=self._np_dtype)
                for name in names
            }
        cursor = 0
        for name in names:
            width = self._sensor_widths[name]
            self._refreshed_sensor_values[name][rows] = values[:, cursor : cursor + width]
            cursor += width
        self._refreshed_sensor_rows[rows] = True

    def _sensor_values_with_refresh_cache(
        self, values: np.ndarray, names: Sequence[str], rows: np.ndarray | None = None
    ) -> np.ndarray:
        target_rows = (
            np.arange(self._num_envs, dtype=np.intp)
            if rows is None
            else np.asarray(rows, dtype=np.intp)
        )
        valid = self._refreshed_sensor_rows[target_rows]
        if not np.any(valid):
            return values
        result = np.asarray(values).copy()
        refreshed_rows = target_rows[valid]
        cursor = 0
        for name in names:
            width = self._sensor_widths[name]
            if name in self._refreshed_sensor_values:
                result[valid, cursor : cursor + width] = self._refreshed_sensor_values[name][
                    refreshed_rows
                ]
            cursor += width
        return result

    def refresh_sensors(self, rows: Sequence[int] | np.ndarray | None = None) -> None:
        """Refresh selected native sensors without retaining an integration step."""
        if self._pre_step_control_fn is not None:
            raise RuntimeError("Motrix refresh_sensors cannot run with pre-step control")
        selected = np.sort(selected_state_rows(rows, self._num_envs))
        if not selected.size or not self._sensor_names:
            return
        names = tuple(sorted(self._sensor_names))
        captured = np.empty(
            (selected.size, sum(self._sensor_widths[name] for name in names)),
            dtype=self._np_dtype,
        )
        if self._portable_mode or self._whole_model_variant_mode:
            self._require_portable_healthy("sensor refresh")
            suspended_portable = (
                self._suspend_portable_body_wrenches(selected) if self._portable_mode else ({}, {})
            )
            try:
                for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                    common_rows = np.intersect1d(runtime.rows, selected)
                    if common_rows.size == 0:
                        continue
                    data = runtime.data[mtx.DisjointIndices(runtime.local_rows(common_rows))]
                    values = self._step_capture_restore_sensor_state(
                        runtime.model,
                        data,
                        names,
                        runtime.joint_actuator_force_sensors,
                        runtime.found_contact_geom_pairs,
                    )
                    captured[np.searchsorted(selected, common_rows)] = values
            except BaseException:
                self._portable_faulted = True
                raise
            finally:
                if self._portable_mode:
                    self._restore_portable_body_wrenches(selected, suspended_portable)
        else:
            data = self._data[mtx.DisjointIndices(selected)]
            suspended = self._suspend_single_body_wrenches(data, selected)
            try:
                captured = self._step_capture_restore_sensor_state(
                    self._model, data, names, self._joint_actuator_force_sensors, {}
                )
            finally:
                self._restore_single_body_wrenches(suspended, data)
        self._store_refreshed_sensors(selected, names, captured)
        if self._portable_mode or self._whole_model_variant_mode:
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                common_rows = np.intersect1d(runtime.rows, selected)
                if common_rows.size == 0:
                    continue
                runtime_data = runtime.data[mtx.DisjointIndices(runtime.local_rows(common_rows))]
                runtime.model.forward_kinematic(runtime_data)
        else:
            self._model.forward_kinematic(self._data[mtx.DisjointIndices(selected)])
        self._invalidate_link_pose_cache()
        self._invalidate_link_velocity_cache()

    def get_sensor_names(self) -> tuple[str, ...]:
        """Return the complete public named-sensor namespace in sorted order."""

        return tuple(sorted(self._sensor_names))

    def _get_sensor_category(self, name: str) -> SensorCategory:
        """Classify one named sensor from its native group and type."""

        category = self._sensor_categories.get(str(name))
        if category is None:
            if name not in self._sensor_names:
                raise KeyError(f"Unknown Motrix sensor {name!r}")
            return "unknown"
        return cast(SensorCategory, category)

    def _validate_sensor_names(self, names: Sequence[str]) -> tuple[str, ...]:
        sensor_names = tuple(names)
        known = self._sensor_names | self._internal_sensor_names
        missing = tuple(name for name in sensor_names if name not in known)
        if missing:
            available = ", ".join(sorted(self._sensor_names))
            raise KeyError(f"Unknown Motrix sensor(s) {missing}; available sensors: {available}")
        return sensor_names

    def _host_read_sensor(self, name: str) -> np.ndarray:
        self._validate_sensor_names((name,))
        if self._whole_model_variant_mode:
            self._require_portable_healthy("get_sensor_data")
            values = self._sensor_values_public_quat_order(
                self._whole_model_sensor_value(name), (name,)
            )
        elif self._portable_mode:
            self._require_portable_healthy("get_sensor_data")
            values = self._sensor_values_public_quat_order(
                self._portable_sensor_value(name), (name,)
            )
        else:
            values = self._sensor_values_public_quat_order(
                self._read_single_sensor_value(name, self._data), (name,)
            )
        return self._sensor_values_with_refresh_cache(values, (name,))

    def _host_read_sensor_rows(self, name: str, env_ids: np.ndarray) -> np.ndarray:
        return self._host_read_sensor_rows_batch((name,), env_ids)

    def _host_read_sensor_rows_batch(self, names: Sequence[str], env_ids: np.ndarray) -> np.ndarray:
        sensor_names = self._validate_sensor_names(names)
        rows = np.asarray(env_ids, dtype=np.intp)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise IndexError(f"env_ids must be one-dimensional and in [0, {self._num_envs})")
        if not sensor_names:
            return np.empty((rows.shape[0], 0), dtype=self._np_dtype)
        if self._whole_model_variant_mode:
            self._require_portable_healthy("get_sensor_data_rows")
            values = self._whole_model_sensor_values(sensor_names)[rows]
        elif self._portable_mode:
            self._require_portable_healthy("get_sensor_data_rows")
            values = self._portable_sensor_values(sensor_names)[rows]
        else:
            mask = np.zeros(self._num_envs, dtype=bool)
            mask[rows] = True
            selected_rows = np.flatnonzero(mask)
            selected_values = self._read_native_sensor_block(sensor_names, self._data[mask])
            selected_values = self._sensor_values_public_quat_order(selected_values, sensor_names)
            values = selected_values[np.searchsorted(selected_rows, rows)]
        return self._sensor_values_with_refresh_cache(values, sensor_names, rows)

    def _host_read_sensor_batch(self, names: Sequence[str]) -> np.ndarray:
        sensor_names = self._validate_sensor_names(names)
        if not sensor_names:
            return np.empty((self._num_envs, 0), dtype=self._np_dtype)
        if self._whole_model_variant_mode:
            self._require_portable_healthy("get_sensor_data_batch")
            values = self._whole_model_sensor_values(sensor_names)
        elif self._portable_mode:
            self._require_portable_healthy("get_sensor_data_batch")
            values = self._portable_sensor_values(sensor_names)
        else:
            values = self._read_native_sensor_block(sensor_names, self._data)
            values = self._sensor_values_public_quat_order(
                np.asarray(values, dtype=self._np_dtype), sensor_names
            )
        return self._sensor_values_with_refresh_cache(values, sensor_names)

    def get_tensor_execution(self) -> TensorExecution:
        """Declare MotrixSim's CPU-authoritative tensor execution profile."""
        return TensorExecution.HOST_BRIDGE

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        """Return the MotrixSim packed host-bridge capability matrix."""
        from .tensor import tensor_capabilities

        return tensor_capabilities(self)

    def get_public_state_widths(self) -> PublicStateWidths:
        """Return the canonical public qpos/qvel tensor reset widths."""

        from .tensor import _field_widths

        widths = _field_widths(self)
        return PublicStateWidths(nq=widths["qpos"], nv=widths["qvel"])

    def bind_host_bridge_io(self, spec: TensorIOSpec) -> HostBridgeTransferPlan:
        """Compile persistent MotrixSim staging and packed device layouts."""
        from .tensor import MotrixHostBridgeTransferPlan

        plan = MotrixHostBridgeTransferPlan(self, spec)
        self._host_bridge_plans.add(plan)
        return plan

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        """Copy authoritative CPU state to an explicitly selected Torch device."""
        from .tensor import state_views

        return state_views(self, fields, device)

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Copy one authoritative CPU sensor block to a Torch device."""
        from .tensor import sensor_view

        return sensor_view(self, name, device)

    def resolve_body_pair_contact_sensor_names(
        self, body_pairs: Sequence[tuple[str, str]]
    ) -> tuple[str, ...]:
        """Resolve ordered pairs to authored full-record Motrix contact sensors."""
        if self._closed:
            raise RuntimeError("Motrix body-pair contact resolution requires an open backend")
        pairs = self._normalize_body_pair_contact_pairs(body_pairs)
        if not pairs:
            return ()
        scene_world = self._scene_world
        if scene_world is None:
            raise RuntimeError(
                "Motrix body-pair contact resolution requires a materialized backend"
            )
        candidates: dict[tuple[str, str], list[str]] = {}
        for sensor in scene_world.sensors.contact:
            if not sensor.name:
                continue
            if (
                str(sensor.match_.variant) != "link_pair"
                or sensor.reduce != mtx.msd.ContactSensorReduce.None_
                or not sensor.report.found
                or not sensor.report.force
                or sensor.report.torque
                or not sensor.report.dist
                or not sensor.report.pos
                or not sensor.report.normal
                or not sensor.report.tangent
                or int(sensor.max_num) <= 0
            ):
                continue
            body_pair = tuple(str(name) for name in sensor.match_.value)
            if len(body_pair) == 2:
                candidates.setdefault(body_pair, []).append(str(sensor.name))
        resolved: list[str] = []
        for pair in pairs:
            matches = candidates.get(pair, [])
            if len(matches) != 1:
                raise ValueError(
                    f"Motrix ordered body pair {pair!r} must have exactly one authored "
                    "link-pair contact sensor with full contact records and reduce='none'; "
                    f"found {matches}"
                )
            resolved.append(matches[0])
        return tuple(resolved)

    def bind_body_pair_contact_views(
        self, names: Sequence[str], device: Any | None = None
    ) -> BodyPairContactBatch:
        """Bind caller-ordered views over named native Motrix body-pair sensors."""
        import torch

        if self._closed:
            raise RuntimeError("Motrix body-pair contact views require an open backend")
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError("Motrix body-pair contact names must be a sequence of strings")
        requested = tuple(names)
        if not requested or any(not isinstance(name, str) or not name for name in requested):
            raise TypeError("Motrix body-pair contact names must be non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError(f"Motrix body-pair contact names must be unique: {requested}")
        target = torch.device("cpu" if device is None else device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Motrix body-pair contact views require a CPU or CUDA Torch device")
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Motrix CUDA contact view requested but CUDA is unavailable")

        scene_world = self._scene_world
        if scene_world is None:
            raise RuntimeError("Motrix body-pair contact views require a materialized backend")
        native_contacts = {
            str(sensor.name): sensor
            for sensor in scene_world.sensors.contact
            if sensor.name
        }
        for name in requested:
            if name in self._body_pair_contact_plans:
                continue
            sensor = native_contacts.get(name)
            if sensor is None:
                raise ValueError(f"Motrix body-pair contact sensor {name!r} was not found")
            report = sensor.report
            if (
                str(sensor.match_.variant) != "link_pair"
                or sensor.reduce != mtx.msd.ContactSensorReduce.None_
                or not report.found
                or not report.force
                or report.torque
                or not report.dist
                or not report.pos
                or not report.normal
                or not report.tangent
            ):
                raise ValueError(
                    f"Motrix contact sensor {name!r} must be an ordered body pair with "
                    "data='found force dist pos normal tangent' and reduce='none'"
                )
            capacity = int(sensor.max_num)
            if capacity <= 0:
                raise ValueError(f"Motrix contact sensor {name!r} must have num > 0")
            expected_width = 1 + capacity * 13
            native_values = np.asarray(self._host_read_sensor(name)).reshape(self._num_envs, -1)
            if native_values.shape[1] != expected_width:
                raise RuntimeError(
                    f"Motrix contact sensor {name!r} has width {native_values.shape[1]}; "
                    f"expected {expected_width} for max_num={capacity}"
                )
            self._body_pair_contact_plans[name] = capacity

        cached = self._body_pair_contact_batches.get(requested)
        if cached is None:
            cached = BodyPairContactBatch(
                sensor_names=requested,
                active=torch.zeros(
                    (self._num_envs, len(requested)), dtype=torch.bool, device=target
                ),
                count=torch.zeros(
                    (self._num_envs, len(requested)), dtype=torch.int32, device=target
                ),
                position_w=torch.zeros(
                    (self._num_envs, len(requested), 3), dtype=torch.float32, device=target
                ),
                force_w=torch.zeros(
                    (self._num_envs, len(requested), 3), dtype=torch.float32, device=target
                ),
            )
            self._body_pair_contact_batches[requested] = cached
        elif cached.active.device != target:
            raise ValueError(
                f"Motrix contact batch {requested} is already bound on {cached.active.device}"
            )
        self.refresh_body_pair_contact_views(requested)
        return cached

    def refresh_body_pair_contact_views(self, names: Sequence[str] | None = None) -> None:
        """Publish completed Motrix contact-sensor records into bound batches."""
        import torch

        if self._closed:
            raise RuntimeError("Motrix body-pair contact views require an open backend")
        if names is not None:
            requested_names = tuple(names)
            unknown = tuple(
                name for name in requested_names if name not in self._body_pair_contact_plans
            )
            if unknown:
                raise ValueError(f"Motrix body-pair contact views are not bound: {unknown}")
        if not self._body_pair_contact_batches:
            return
        aggregates: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for batch in self._body_pair_contact_batches.values():
            for name in batch.sensor_names:
                if name in aggregates:
                    continue
                capacity = self._body_pair_contact_plans[name]
                values = np.asarray(self._host_read_sensor(name)).reshape(self._num_envs, -1)
                native_values = np.asarray(values, dtype=np.float64)
                aggregates[name] = _aggregate_body_pair_contact_records(
                    native_values[:, 0],
                    native_values[:, 1:].reshape(self._num_envs, capacity, 13),
                    capacity,
                    sensor_name=name,
                )
        for batch in self._body_pair_contact_batches.values():
            for slot, name in enumerate(batch.sensor_names):
                active, count, position, force = aggregates[name]
                device = batch.active.device
                batch.active[:, slot].copy_(torch.as_tensor(active, device=device))
                batch.count[:, slot].copy_(torch.as_tensor(count, device=device))
                batch.position_w[:, slot].copy_(torch.as_tensor(position, device=device))
                batch.force_w[:, slot].copy_(torch.as_tensor(force, device=device))

    def _clear_body_pair_contact_views(self, rows: np.ndarray) -> None:
        if not self._body_pair_contact_batches or not rows.size:
            return
        import torch

        for batch in self._body_pair_contact_batches.values():
            indices = torch.as_tensor(rows, dtype=torch.long, device=batch.active.device)
            batch.active.index_fill_(0, indices, False)
            batch.count.index_fill_(0, indices, 0)
            batch.position_w.index_fill_(0, indices, 0.0)
            batch.force_w.index_fill_(0, indices, 0.0)

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
        """Bridge one accelerator control tensor to CPU MotrixSim physics."""
        from .tensor import step_tensor

        return step_tensor(self, ctrl, nsteps)

    def set_generalized_force_tensor(
        self,
        *,
        joint_f: Any | None = None,
        body_f: Any | None = None,
    ) -> None:
        """Persist free-root generalized forces through Motrix Link wrenches."""
        import torch

        from .tensor import require_motrix_tensor_runtime

        require_motrix_tensor_runtime(self)
        if body_f is not None:
            raise NotImplementedError("Motrix generalized-force injection supports joint_f only")
        if joint_f is None:
            raise ValueError("Motrix generalized-force injection requires joint_f")
        if not self._supports_generalized_force_injection:
            raise NotImplementedError(
                "Motrix joint_f injection requires free roots and Link external force/torque APIs"
            )
        if not isinstance(joint_f, torch.Tensor):
            raise TypeError("Motrix tensor joint_f must be a torch.Tensor")
        expected = tuple(self._persistent_joint_f.shape)
        if tuple(joint_f.shape) != expected:
            raise ValueError(f"Motrix tensor joint_f must have shape {expected}")
        if joint_f.dtype != torch.float32 or not bool(joint_f.is_contiguous()):
            raise TypeError("Motrix tensor joint_f must be contiguous float32")
        if joint_f.device.type not in {"cpu", "cuda"}:
            raise ValueError(
                f"Motrix tensor joint_f device must be CPU or CUDA, got {joint_f.device}"
            )
        values = joint_f.detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Motrix tensor joint_f must be finite")
        if np.any(values[:, ~self._free_root_joint_f_mask]):
            raise NotImplementedError(
                "Motrix joint_f currently supports only free-root columns; "
                "scalar-joint columns must remain zero"
            )
        self._persistent_joint_f[:] = values

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        """Bridge selected accelerator reset state to CPU MotrixSim physics."""
        from .tensor import set_state_tensor

        return set_state_tensor(self, env_indices, qpos, qvel, randomization)

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict | None:
        """Commit full-width accelerator reset state selected by a bool mask."""
        from .tensor import set_state_tensor_mask

        return set_state_tensor_mask(
            self, reset_mask, qpos, qvel, randomization, full_refresh=full_refresh
        )

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a host-bridge transaction with one packed reset commit boundary."""
        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Callable[[], np.ndarray]:
        """Retain the backend-owned native and aggregate sensor reader.

        MotrixSim exposes named sensor access but no public numeric sensor ID;
        the bound callable is therefore the narrowest backend-owned reader.
        It does not inspect XML or model metadata on the manager hot path.
        """
        if self._whole_model_variant_mode:

            def whole_model_read() -> np.ndarray:
                self._require_portable_healthy("sensor data reader")
                return self._sensor_values_with_refresh_cache(
                    self._whole_model_sensor_values(names), names
                )

            return whole_model_read
        if self._portable_mode:

            def portable_read() -> np.ndarray:
                self._require_portable_healthy("sensor data reader")
                return self._sensor_values_with_refresh_cache(
                    self._portable_sensor_values(names), names
                )

            return portable_read

        def read() -> np.ndarray:
            values = np.asarray(
                self._read_native_sensor_block(names, self._data), dtype=self._np_dtype
            )
            return self._sensor_values_with_refresh_cache(values, names)

        return read

    def _read_native_sensor_block(self, names: Sequence[str], data: Any) -> np.ndarray:
        """Return the requested sensors as one row-major block with one native call.

        The single-MJCF profile reads every native sensor, including the internal
        sources of ``<jointactuatorfrc>`` aggregates, through one batched
        ``get_sensor_values`` call. Only a request that names an aggregate itself
        takes the per-name path, so the packed hot path never issues per-sensor
        native calls.
        """
        sensor_names = tuple(names)
        if any(name in self._joint_actuator_force_sensors for name in sensor_names):
            return self._read_single_sensor_values(sensor_names, data)
        return np.asarray(self._model.get_sensor_values(sensor_names, data))

    # ------------------------------------------------------------------ #
    # MotrixSim-specific                                                 #
    # ------------------------------------------------------------------ #

    def _get_link_poses_w(self, body_ids: np.ndarray) -> np.ndarray:
        ids = self._as_body_ids(body_ids)
        return np.ascontiguousarray(self._ensure_link_pose_cache()[:, ids, :])

    def _get_link_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        ids = self._as_body_ids(body_ids)
        return np.ascontiguousarray(self._ensure_link_velocity_cache()[:, ids, :3])

    def _get_link_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        ids = self._as_body_ids(body_ids)
        return np.ascontiguousarray(self._ensure_link_velocity_cache()[:, ids, 3:])

    def _xyzw_to_wxyz(self, q: np.ndarray) -> np.ndarray:
        """motrix xyzw → wxyz"""
        return q[..., [3, 0, 1, 2]]

    def _mujoco_qpos_to_motrix(self, qpos: np.ndarray) -> np.ndarray:
        """Convert every MuJoCo freejoint quaternion slice from wxyz to xyzw."""
        qpos_motrix = np.array(qpos, copy=True)
        for quat_indices in self._floating_base_quat_indices:
            qpos_motrix[..., quat_indices] = qpos[..., quat_indices[[1, 2, 3, 0]]]
        return qpos_motrix

    def _mujoco_qpos_to_motrix_into(self, dst: np.ndarray, qpos: np.ndarray) -> np.ndarray:
        """Hot-path variant that writes into ``dst`` in place.

        Same conversion as :meth:`_mujoco_qpos_to_motrix` but avoids the per-call
        ``np.array(qpos, copy=True)`` allocation. Returns ``dst`` so callers can
        chain: ``qpos_motrix = self._mujoco_qpos_to_motrix_into(scratch, qpos)``.
        ``dst`` must have the same shape as ``qpos``; caller is responsible for
        sizing the scratch buffer.
        """
        np.copyto(dst, qpos, casting="same_kind")
        for quat_indices in self._floating_base_quat_indices:
            dst[..., quat_indices] = qpos[..., quat_indices[[1, 2, 3, 0]]]
        return dst

    def _motrix_qpos_to_mujoco(self, qpos: np.ndarray) -> np.ndarray:
        """Convert every Motrix freejoint quaternion slice from xyzw to wxyz."""
        qpos_mujoco = np.array(qpos, copy=True)
        for quat_indices in self._floating_base_quat_indices:
            qpos_mujoco[..., quat_indices] = qpos[..., quat_indices[[3, 0, 1, 2]]]
        return qpos_mujoco

    def _refresh_link_pose_cache(
        self,
        env_indices: np.ndarray | None = None,
        data_slice: Any | None = None,
        env_ids_intp: np.ndarray | None = None,
    ) -> None:
        if self._portable_mode or self._whole_model_variant_mode:
            self._link_poses = np.empty(
                (self._num_envs, int(self._model.num_links), 7), dtype=self._np_dtype
            )
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                self._link_poses[runtime.rows] = runtime.model.get_link_poses(runtime.data)
            self._link_poses_dirty = False
            return
        if env_indices is None:
            self._link_poses = self._model.get_link_poses(self._data)
        else:
            if data_slice is None:
                mask = np.zeros(self._num_envs, dtype=bool)
                mask[env_indices] = True
                data_slice = self._data[mask]
            # Indexing with intp is a hair faster than the arbitrary-dtype
            # ndarray path; use the pre-converted array when set_state hands
            # it down.
            idx = env_indices if env_ids_intp is None else env_ids_intp
            self._link_poses[idx] = self._model.get_link_poses(data_slice)
        self._link_poses_dirty = False

    def _invalidate_link_pose_cache(self) -> None:
        self._link_poses_dirty = True

    def _ensure_link_pose_cache(self) -> np.ndarray:
        if self._link_poses_dirty:
            self._refresh_link_pose_cache()
        return self._link_poses

    def _refresh_link_velocity_cache(self, env_indices: np.ndarray | None = None) -> None:
        if self._portable_mode or self._whole_model_variant_mode:
            self._link_velocities = np.empty(
                (self._num_envs, int(self._model.num_links), 6), dtype=self._np_dtype
            )
            for runtime in (*self._portable_runtimes, *self._whole_model_runtimes):
                self._link_velocities[runtime.rows] = runtime.model.get_link_velocities(
                    runtime.data
                )
            self._link_velocity_cache_valid = True
            return
        if env_indices is None:
            self._link_velocities = self._model.get_link_velocities(self._data)
        else:
            mask = np.zeros(self._num_envs, dtype=bool)
            mask[env_indices] = True
            if self._link_velocities is None:
                self._link_velocities = self._model.get_link_velocities(self._data)
                self._link_velocity_cache_valid = True
                return
            self._link_velocities[env_indices] = self._model.get_link_velocities(self._data[mask])
        self._link_velocity_cache_valid = True

    def _invalidate_link_velocity_cache(self) -> None:
        self._link_velocity_cache_valid = False

    def _ensure_link_velocity_cache(self) -> np.ndarray:
        if self._link_velocities is None or not self._link_velocity_cache_valid:
            self._refresh_link_velocity_cache()
        assert self._link_velocities is not None
        return self._link_velocities

    def _coerce_reset_field(
        self,
        value: np.ndarray,
        *,
        name: str,
        num_reset: int,
        shaped_tail: tuple[int, ...],
    ) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        shaped = (num_reset, *shaped_tail)
        flat_shape = (num_reset, int(np.prod(shaped_tail)))
        if arr.shape == shaped:
            return arr.copy()
        if arr.shape == flat_shape:
            return arr.reshape(shaped).copy()
        raise ValueError(f"{name} must have shape {shaped} or {flat_shape}, got {arr.shape}")

    def _set_link_mass_overrides(self, data_slice, body_mass: np.ndarray) -> None:
        for link_id, link in self._links_by_id.items():
            link.set_mass_override(
                data_slice,
                np.ascontiguousarray(np.asarray(body_mass[:, link_id], dtype=np.float32)),
            )

    def _set_link_ipos_overrides(self, data_slice, body_ipos: np.ndarray) -> None:
        for link_id, link in self._links_by_id.items():
            link.set_center_of_mass_override(
                data_slice,
                np.ascontiguousarray(np.asarray(body_ipos[:, link_id, :], dtype=np.float32)),
            )

    def _set_geom_friction_overrides(self, data_slice, geom_friction: np.ndarray) -> None:
        if not self._supports_geom_friction_override:
            raise NotImplementedError("Motrix geom friction override is not available")
        override_ids = getattr(self, "_geom_friction_override_ids", tuple(self._geoms_by_id))
        unsupported_ids = sorted(set(self._geoms_by_id) - set(override_ids))
        if unsupported_ids:
            unsupported_values = geom_friction[:, unsupported_ids, :]
            default_values = self._default_geom_friction[None, unsupported_ids, :]
            if not np.allclose(unsupported_values, default_values):
                raise ValueError(
                    "Motrix geom friction override only supports collision geoms; "
                    f"non-collision geom ids were modified: {unsupported_ids}"
                )
        for geom_id in override_ids:
            geom = self._geoms_by_id[int(geom_id)]
            geom.set_friction_override(
                data_slice,
                np.ascontiguousarray(np.asarray(geom_friction[:, geom_id, :], dtype=np.float32)),
            )

    def _clear_applied_body_forces(
        self,
        env_indices: np.ndarray,
        env_ids_intp: np.ndarray | None = None,
        body_ids: Sequence[int] | None = None,
    ) -> None:
        if self._portable_mode:
            rows = (
                np.asarray(env_indices, dtype=np.intp)
                if env_ids_intp is None
                else np.asarray(env_ids_intp, dtype=np.intp)
            )
            self._clear_portable_pending_body_forces(rows, body_ids=body_ids)
            return
        if not self._applied_body_forces and not self._applied_body_torques:
            return
        env_ids = (
            env_ids_intp if env_ids_intp is not None else np.asarray(env_indices, dtype=np.intp)
        )
        for applied_force in self._applied_body_forces.values():
            applied_force[env_ids, :] = 0.0
        for applied_torque in self._applied_body_torques.values():
            applied_torque[env_ids, :] = 0.0

    def _clear_portable_pending_body_forces(
        self,
        rows: np.ndarray,
        *,
        body_ids: Sequence[int] | None,
    ) -> None:
        """Cancel only unconsumed native wrenches in the selected reset scope."""
        if rows.size == 0:
            return
        selected_bodies = None if body_ids is None else {int(body_id) for body_id in body_ids}
        pending_channels = (
            (self._portable_pending_body_forces, False),
            (self._portable_pending_body_torques, True),
        )
        native_writes: list[tuple[Any, Any, np.ndarray, bool]] = []
        cleared: list[tuple[np.ndarray, np.ndarray]] = []
        for pending_by_body, is_torque in pending_channels:
            for public_body_id in sorted(pending_by_body):
                if selected_bodies is not None and public_body_id not in selected_bodies:
                    continue
                pending = pending_by_body[public_body_id]
                selected = pending[rows]
                if not np.any(selected):
                    cleared.append((pending, rows))
                    continue
                cancellation = np.ascontiguousarray(-selected.astype(np.float32))
                for runtime in self._portable_runtimes:
                    common_rows, runtime_positions, row_positions = np.intersect1d(
                        runtime.rows, rows, return_indices=True
                    )
                    if common_rows.size == 0:
                        continue
                    native_id = int(runtime.binding.public_to_native_body[public_body_id])
                    link = runtime.binding.links_by_id.get(native_id)
                    if link is None:
                        raise RuntimeError(
                            f"Motrix portable body {public_body_id} is missing native link "
                            f"{native_id} in variant {runtime.variant}"
                        )
                    data_slice = runtime.data[mtx.DisjointIndices(runtime.local_rows(common_rows))]
                    native_writes.append(
                        (
                            link,
                            data_slice,
                            cancellation[row_positions],
                            is_torque,
                        )
                    )
                cleared.append((pending, rows))
        try:
            for link, data_slice, cancellation, is_torque in native_writes:
                if is_torque:
                    link.add_external_torque(data_slice, cancellation, local=False)
                else:
                    link.add_external_force(data_slice, cancellation, local=False)
            for pending, selected_rows in cleared:
                pending[selected_rows] = 0.0
        except BaseException:
            self._portable_faulted = True
            raise

    def push_robots(self, push: Any) -> None:
        """Apply producer-sampled push forces through the Motrix Link API.

        The producer owns random generation. ``push`` is a full-width
        ``(num_envs, 3)`` Torch tensor or a :class:`TensorIntervalPayload`
        whose ``push_force`` carries that table; this host bridge converts it
        to NumPy at the boundary and a missing payload fails closed.
        """
        ex_force = np.asarray(_interval_push_force_host(push), dtype=np.float32)
        expected_shape = (self.num_envs, 3)
        if ex_force.shape != expected_shape:
            raise ValueError(f"push force must have shape {expected_shape}, got {ex_force.shape}")
        if not np.isfinite(ex_force).all():
            raise ValueError("push force must contain finite values")
        if self._portable_mode or self._whole_model_variant_mode:
            self._require_portable_healthy("interval push")
            try:
                bindings: list[tuple[Any, Any]]
                if self._whole_model_variant_mode:
                    bindings = [
                        (runtime, runtime.body_link) for runtime in self._whole_model_runtimes
                    ]
                else:
                    native_id = int(self._push_body_link.index)
                    bindings = [
                        (runtime, runtime.binding.links_by_id[native_id])
                        for runtime in self._portable_runtimes
                    ]
                for runtime, link in bindings:
                    link.add_external_force(
                        runtime.data,
                        np.ascontiguousarray(ex_force[runtime.rows]),
                        local=True,
                    )
            except BaseException:
                self._portable_faulted = True
                raise
            return
        self._push_body_link.add_external_force(
            self._data, np.ascontiguousarray(ex_force), local=True
        )

    def apply_body_force(
        self,
        body_ids: np.ndarray,
        force: np.ndarray,
        torque: np.ndarray | None = None,
    ) -> None:
        """Apply absolute world-frame external wrenches through Motrix Link APIs."""
        self._reject_wrench_write_inside_pre_step_control("apply_body_force")
        if self._whole_model_variant_mode:
            raise NotImplementedError(
                "whole-MJCF fixed-variant Motrix scenes do not support interval body wrenches"
            )
        if torque is not None and not self._portable_mode:
            if not getattr(self, "_supports_external_torque", False):
                raise NotImplementedError("Motrix link external-torque API is not available")
        if self._portable_mode:
            self._require_portable_healthy("apply_body_force")
            if not self._supports_external_force:
                raise NotImplementedError("Motrix link external-force API is not available")
            if torque is not None and not self._supports_external_torque:
                raise NotImplementedError("Motrix link external-torque API is not available")
            layout = self.get_scene_layout()
            body_ids_np = np.asarray(body_ids, dtype=np.int32).reshape(-1)
            force_np = np.asarray(force, dtype=np.float32)
            torque_np = None if torque is None else np.asarray(torque, dtype=np.float32)
            expected_shape = (self._num_envs, body_ids_np.size, 3)
            if force_np.shape != expected_shape:
                raise ValueError(
                    f"body force must have shape {expected_shape}, got {force_np.shape}"
                )
            if not np.isfinite(force_np).all():
                raise ValueError("body force contains NaN or Inf")
            if torque_np is not None:
                if torque_np.shape != expected_shape:
                    raise ValueError(
                        f"body torque must have shape {expected_shape}, got {torque_np.shape}"
                    )
                if not np.isfinite(torque_np).all():
                    raise ValueError("body torque contains NaN or Inf")
            if np.any(body_ids_np < 0) or np.any(body_ids_np >= layout.nbody):
                raise ValueError(f"body_ids must be in [0, {layout.nbody})")
            if np.any(self._portable_public_to_native_body[body_ids_np] < 0):
                raise ValueError("portable Motrix body ids must reference owned physical bodies")

            native_writes: list[tuple[Any, Any, np.ndarray, bool]] = []
            for body_offset, public_body_id_value in enumerate(body_ids_np):
                public_body_id = int(public_body_id_value)
                target = np.ascontiguousarray(force_np[:, body_offset, :])
                for runtime in self._portable_runtimes:
                    native_id = int(runtime.binding.public_to_native_body[public_body_id])
                    link = runtime.binding.links_by_id.get(native_id)
                    if link is None:
                        raise RuntimeError(
                            f"Motrix portable body {public_body_id} is missing native link "
                            f"{native_id} in variant {runtime.variant}"
                        )
                    native_writes.append((link, runtime.data, target[runtime.rows], False))
                    if torque_np is not None:
                        torque_target = np.ascontiguousarray(torque_np[:, body_offset, :])
                        native_writes.append(
                            (link, runtime.data, torque_target[runtime.rows], True)
                        )
            try:
                for link, data, target, is_torque in native_writes:
                    if is_torque:
                        link.add_external_torque(data, target, local=False)
                    else:
                        link.add_external_force(data, target, local=False)
                for body_offset, public_body_id_value in enumerate(body_ids_np):
                    public_body_id = int(public_body_id_value)
                    pending = self._portable_pending_body_forces.setdefault(
                        public_body_id,
                        np.zeros((self._num_envs, 3), dtype=np.float32),
                    )
                    pending += force_np[:, body_offset, :]
                    if torque_np is not None:
                        pending_torque = self._portable_pending_body_torques.setdefault(
                            public_body_id,
                            np.zeros((self._num_envs, 3), dtype=np.float32),
                        )
                        pending_torque += torque_np[:, body_offset, :]
            except BaseException:
                self._portable_faulted = True
                raise
            return
        if not getattr(self, "_supports_external_force", False):
            raise NotImplementedError("Motrix link external-force API is not available")
        body_ids_np = np.asarray(body_ids, dtype=np.int32).reshape(-1)
        force_np = np.asarray(force, dtype=np.float64)
        expected_shape = (self._num_envs, body_ids_np.size, 3)
        if force_np.shape != expected_shape:
            raise ValueError(f"body force must have shape {expected_shape}, got {force_np.shape}")
        torque_np = None
        if torque is not None:
            if not getattr(self, "_supports_external_torque", False):
                raise NotImplementedError("Motrix link external-torque API is not available")
            torque_np = np.asarray(torque, dtype=np.float64)
            if torque_np.shape != expected_shape:
                raise ValueError(
                    f"body torque must have shape {expected_shape}, got {torque_np.shape}"
                )
        for body_offset, body_id in enumerate(body_ids_np):
            link_id = int(body_id)
            link = self._links_by_id.get(link_id)
            if link is None:
                raise ValueError(f"Body id {link_id} not found in Motrix model")
            target_force = np.asarray(force_np[:, body_offset, :], dtype=np.float64)
            applied_force = self._applied_body_forces.setdefault(
                link_id,
                np.zeros((self._num_envs, 3), dtype=np.float64),
            )
            # motrixsim consumes a staged external wrench on the next step() instead
            # of persisting it, so stage the absolute target force on every call; a
            # zero target stages an explicit zero once the previous target is spent.
            if np.any(target_force) or np.any(applied_force):
                link.add_external_force(
                    self._data,
                    np.ascontiguousarray(target_force.astype(np.float32)),
                    local=False,
                )
            applied_force[:] = target_force
            if torque_np is not None:
                target_torque = np.asarray(torque_np[:, body_offset, :], dtype=np.float64)
                applied_torque = self._applied_body_torques.setdefault(
                    link_id,
                    np.zeros((self._num_envs, 3), dtype=np.float64),
                )
                if np.any(target_torque) or np.any(applied_torque):
                    link.add_external_torque(
                        self._data,
                        np.ascontiguousarray(target_torque.astype(np.float32)),
                        local=False,
                    )
                applied_torque[:] = target_torque

    def bind_height_scanner(
        self,
        *,
        hfield_geom_id: int,
        offsets: np.ndarray,
        frame_body_id: int,
        alignment: str = "yaw",
        output: str = "height",
    ) -> HeightScanner:
        offsets_np = np.ascontiguousarray(np.asarray(offsets, dtype=np.float32))
        if offsets_np.ndim != 2 or offsets_np.shape[1] != 2:
            raise ValueError(f"offsets must have shape (num_points, 2), got {offsets_np.shape}")

        if alignment != "yaw":
            raise ValueError(f"MotrixBackend only supports alignment='yaw', got {alignment!r}")
        if output not in {"height", "clearance"}:
            raise ValueError(f"Unsupported hfield sampling output: {output!r}")

        geom_id = int(hfield_geom_id)
        if geom_id < 0 or geom_id >= int(self._model.num_geoms):
            raise ValueError(f"hfield_geom_id out of range: {geom_id}")

        body_id = int(frame_body_id)
        if body_id < 0 or body_id >= int(self._model.num_links):
            raise ValueError(f"frame_body_id out of range: {body_id}")

        terrain = self._model.get_geom(geom_id)
        if terrain is None:
            raise ValueError(f"Geom id {geom_id} not found in Motrix model")
        if not isinstance(terrain, mtx.GeomHField):
            raise ValueError(f"Geom id {geom_id} is not backed by a Motrix hfield")
        frame = self._link_cache[body_id]
        scanner = mtx.TerrainScanner(
            terrain,
            frame,
            offsets_np,
            alignment=alignment,
            output=output,
        )
        return _MotrixTerrainScanner(
            scanner=scanner,
            data=self._data,
            out=np.empty((self._num_envs, offsets_np.shape[0]), dtype=self._np_dtype),
        )

    def _update_tracking_camera_view(self) -> None:
        if (
            self._render_app is None
            or self._render_tracking_camera is None
            or self._render_offsets_np is None
        ):
            return
        lookat = tracking_camera_lookat(
            self._host_get_base_pos(),
            self._render_tracking_camera,
            self._render_offsets_np,
        )
        self._render_app.system_camera.set_view(
            lookat,
            self._render_tracking_camera.distance,
            self._render_tracking_camera.elevation,
            self._render_tracking_camera.azimuth,
        )

    def _assert_render_context_available(self, *, headless: bool, capture: bool) -> None:
        if self._render_app is None:
            return
        if self._render_headless != headless:
            raise RuntimeError(
                "Motrix renderer is already initialized with "
                f"headless={self._render_headless!r}; cannot reuse it with headless={headless!r}"
            )
        if capture and not self._render_capture_enabled:
            raise RuntimeError(
                "Motrix renderer is already initialized without video capture; "
                "cannot enable capture on the existing renderer"
            )
        return

    def _build_capture_render_model(self, width: int, height: int) -> Any:
        """Rebuild a render-only model whose system camera targets an offscreen image.

        MotrixSim 1.0.0 removed ``CameraMgr.set_system_render_target``; the system
        camera render target and resolution are MSD ``World.system_camera`` settings
        consumed by ``build()``, and the built model is immutable. The physics model
        is left untouched: the renderer reads poses from ``SceneData``, which stays
        compatible with the rebuilt twin of the same world.
        """
        world = self._scene_world
        if world is None:
            raise RuntimeError(
                "Motrix video capture requires the scene world retained at construction"
            )
        import motrixsim.msd as msd

        world.system_camera.render_target = msd.RenderTarget.Image
        world.system_camera.resolution = [int(width), int(height)]
        return msd.build(world)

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
        """Initialize a Motrix renderer, optionally enabling system-camera capture."""
        if (
            (self._portable_mode or self._whole_model_variant_mode)
            and self._portable_variant_assignment is not None
            and not self._portable_uniform_mesh_variants
        ):
            raise NotImplementedError(
                "Motrix native rendering does not support fixed-variant scenes yet"
            )
        headless = bool(headless)
        capture = bool(capture)
        self._assert_render_context_available(headless=headless, capture=capture)
        if self._render_app is not None:
            return

        camera = CameraCfg.from_kwargs(camera_kwargs)
        settings = RenderSettings.performance()
        settings.enable_shadow = True
        offsets = render_offsets(
            self._num_envs,
            float(spacing),
            offset_mode=str(offset_mode),
        )
        offsets_np = np.asarray(offsets, dtype=np.float64)
        self._render_offsets_np = offsets_np
        use_configured_camera = capture or camera_kwargs is not None
        camera_view = None
        if use_configured_camera:
            base_positions = self._host_get_base_pos() if camera.cam_tracking else None
            camera_view = resolve_system_camera_view(
                self._num_envs,
                base_positions,
                offsets,
                camera,
            )
            tracking_camera = camera_view.tracking
        else:
            tracking_camera = None
        if capture:
            render_model = self._build_capture_render_model(int(width), int(height))
        else:
            render_model = self._model
        render_app = RenderApp(headless=headless)
        try:
            render_app.launch(
                render_model,
                batch=self._num_envs,
                render_offset=offsets,
                render_settings=settings,
            )
        except _MotrixRenderClosedError as e:
            # Normalize the motrixsim-private window-closed error to the
            # interface-level signal declared on SimBackend.
            raise RenderClosedError(str(e)) from e
        if camera_view is not None:
            render_app.system_camera.set_view(
                camera_view.lookat,
                camera_view.distance,
                camera_view.elevation,
                camera_view.azimuth,
            )
        self._render_app = render_app
        self._render_headless = headless
        self._render_capture_enabled = capture
        self._render_tracking_camera = tracking_camera

    def render(self):
        """Render current state (interactive visualization)"""
        if self._render_app is None:
            self.bind_renderer()
        self._assert_render_context_available(headless=False, capture=False)
        assert self._render_app is not None
        self._update_tracking_camera_view()
        try:
            self._render_app.sync(data=self._data)
        except _MotrixRenderClosedError as e:
            # Normalize the motrixsim-private window-closed error to the
            # interface-level signal declared on SimBackend.
            raise RenderClosedError(str(e)) from e

    def capture_video_frame(self) -> np.ndarray:
        """Capture one RGB frame from Motrix's system camera."""
        if self._render_app is None:
            self.bind_renderer(headless=True, capture=True)
        if not self._render_capture_enabled:
            raise RuntimeError("Motrix renderer is not initialized for video capture")
        assert self._render_app is not None

        self._update_tracking_camera_view()
        try:
            task = self._render_app.system_camera.capture()
            self._render_app.sync(data=self._data, wait=True)
            image = task.take_image()
        except _MotrixRenderClosedError as e:
            # Normalize the motrixsim-private window-closed error to the
            # interface-level signal declared on SimBackend.
            raise RenderClosedError(str(e)) from e
        if image is None:
            raise RuntimeError("Motrix system camera capture did not return an image")

        pixels = np.asarray(image.pixels)
        if pixels.ndim != 3:
            raise RuntimeError(
                f"Motrix system camera capture must return an HWC image, got shape {pixels.shape}"
            )
        if pixels.shape[-1] == 4:
            pixels = pixels[..., :3]
        if pixels.shape[-1] != 3:
            raise RuntimeError(
                "Motrix system camera capture must return RGB/RGBA pixels, "
                f"got shape {pixels.shape}"
            )
        return np.ascontiguousarray(pixels, dtype=np.uint8)

    def _apply_reset_randomization(
        self,
        data_slice,
        env_indices: np.ndarray,
        randomization: Mapping[str, np.ndarray] | None,
        env_ids_intp: np.ndarray | None = None,
    ) -> None:
        if not randomization:
            return
        unsupported = frozenset(randomization) - self.get_dr_capabilities().supported_reset_terms
        if unsupported:
            terms = ", ".join(sorted(unsupported))
            raise NotImplementedError(
                f"{self.backend_type} backend does not support reset randomization terms: {terms}"
            )

        env_ids = (
            env_ids_intp if env_ids_intp is not None else np.asarray(env_indices, dtype=np.intp)
        )
        num_reset = len(env_ids)
        program = self._reset_write_program
        if program is not None:
            env_ids_i64 = np.asarray(env_ids, dtype=np.int64)
            self._stage_reset_write_program(
                program,
                self._model,
                randomization,
                num_reset,
                env_ids_i64,
                base_link_id=int(self._body_link.index),
                default_body_mass_rows=self._default_body_mass,
                default_body_ipos_rows=self._default_body_ipos,
                default_geom_friction=self._default_geom_friction,
                default_geom_size=self._default_geom_size,
            )
            program.program.execute(self._data, env_ids=env_ids_i64)
            gravity_field = randomization.get("gravity")
            if gravity_field is not None:
                gravity = self._coerce_reset_field(
                    gravity_field, name="gravity", num_reset=num_reset, shaped_tail=(3,)
                )
                self._set_gravity_override(data_slice, gravity)
            self._apply_native_joint_randomization(data_slice, randomization, num_reset)
            self._apply_native_inertia_randomization(data_slice, randomization, num_reset)
            return
        body_mass = None
        body_mass_field = randomization.get("body_mass")
        if body_mass_field is not None:
            body_mass = self._coerce_reset_field(
                body_mass_field,
                name="body_mass",
                num_reset=num_reset,
                shaped_tail=(int(self._model.num_links),),
            )
        base_mass_delta_field = randomization.get("base_mass_delta")
        if base_mass_delta_field is not None:
            if body_mass is None:
                body_mass = np.broadcast_to(
                    self._default_body_mass,
                    (num_reset, int(self._model.num_links)),
                ).copy()
            body_mass[:, int(self._body_link.index)] += np.asarray(
                base_mass_delta_field, dtype=np.float32
            )
        if body_mass is not None:
            self._set_link_mass_overrides(data_slice, body_mass)

        body_ipos = None
        body_ipos_field = randomization.get("body_ipos")
        if body_ipos_field is not None:
            body_ipos = self._coerce_reset_field(
                body_ipos_field,
                name="body_ipos",
                num_reset=num_reset,
                shaped_tail=(int(self._model.num_links), 3),
            )
        base_com_offset_field = randomization.get("base_com_offset")
        if base_com_offset_field is not None:
            if body_ipos is None:
                body_ipos = np.broadcast_to(
                    self._default_body_ipos,
                    (num_reset, int(self._model.num_links), 3),
                ).copy()
            body_ipos[:, int(self._body_link.index), :] += np.asarray(
                base_com_offset_field, dtype=np.float32
            )
        if body_ipos is not None:
            self._set_link_ipos_overrides(data_slice, body_ipos)

        geom_friction_field = randomization.get("geom_friction")
        if geom_friction_field is not None:
            geom_friction = self._coerce_reset_field(
                geom_friction_field,
                name="geom_friction",
                num_reset=num_reset,
                shaped_tail=(int(self._model.num_geoms), 3),
            )
            self._set_geom_friction_overrides(data_slice, geom_friction)

        gravity_field = randomization.get("gravity")
        if gravity_field is not None:
            gravity = self._coerce_reset_field(
                gravity_field,
                name="gravity",
                num_reset=num_reset,
                shaped_tail=(3,),
            )
            self._set_gravity_override(data_slice, gravity)

        kp_field = randomization.get("kp")
        if kp_field is not None:
            kp = np.asarray(kp_field, dtype=np.float32)
            expected_shape = (num_reset, self.num_actuators)
            if kp.shape != expected_shape:
                raise ValueError(f"kp must have shape {expected_shape}, got {kp.shape}")
            self._set_position_actuator_kp_override(data_slice, kp)

        kd_field = randomization.get("kd")
        if kd_field is not None:
            kd = np.asarray(kd_field, dtype=np.float32)
            expected_shape = (num_reset, self.num_actuators)
            if kd.shape != expected_shape:
                raise ValueError(f"kd must have shape {expected_shape}, got {kd.shape}")
            self._set_position_actuator_kd_override(data_slice, kd)

        geom_size_field = randomization.get("geom_size")
        if geom_size_field is not None:
            geom_size = self._coerce_reset_field(
                geom_size_field,
                name="geom_size",
                num_reset=num_reset,
                shaped_tail=(int(self._model.num_geoms), 3),
            )
            self._set_geom_size_overrides(data_slice, geom_size)

        self._apply_native_joint_randomization(data_slice, randomization, num_reset)
        self._apply_native_inertia_randomization(data_slice, randomization, num_reset)

    def _native_base_dof_indices(self) -> np.ndarray:
        floating = self._body_floatingbase
        if floating is None:
            return np.zeros(0, dtype=np.intp)
        return np.asarray(floating.dof_vel_indices, dtype=np.intp)

    def _apply_native_joint_randomization(
        self,
        data_slice,
        randomization: Mapping[str, np.ndarray],
        num_reset: int,
    ) -> None:
        """Commit scalar-joint armature/friction-loss overrides through native setters.

        Keep the existing base-DOF checks and setter semantics for these two
        fields. Scalar joint damping uses a separate 1.1 write program.
        """
        nv = self._default_dof_armature.shape[0]
        base_dofs = self._native_base_dof_indices()
        for term, setter_name in (
            ("dof_armature", "set_armature_override"),
            ("dof_frictionloss", "set_frictionloss_override"),
        ):
            field = randomization.get(term)
            if field is None:
                continue
            supported = (
                self._supports_joint_armature_override
                if term == "dof_armature"
                else self._supports_joint_frictionloss_override
            )
            if not supported:
                raise NotImplementedError(f"Motrix joint {term} override is not available")
            values = self._coerce_reset_field(
                field, name=term, num_reset=num_reset, shaped_tail=(nv,)
            )
            defaults = (
                self._default_dof_armature
                if term == "dof_armature"
                else self._default_dof_frictionloss
            )
            self._validate_joint_dof_field(term, values, base_dofs, defaults)
            for dof, joint in self._joints_by_native_dof.items():
                getattr(joint, setter_name)(
                    data_slice,
                    np.ascontiguousarray(values[:, dof], dtype=np.float32),
                )

    def _apply_whole_model_joint_randomization(
        self,
        runtime: Any,
        data_slice,
        randomization: Mapping[str, np.ndarray],
        num_reset: int,
    ) -> None:
        nv = self._whole_model_default_dof_armature.shape[1]
        floating = getattr(runtime.body, "floatingbase", None)
        base_dofs = (
            np.zeros(0, dtype=np.intp)
            if floating is None
            else np.asarray(floating.dof_vel_indices, dtype=np.intp)
        )
        for term, setter_name in (
            ("dof_armature", "set_armature_override"),
            ("dof_frictionloss", "set_frictionloss_override"),
        ):
            field = randomization.get(term)
            if field is None:
                continue
            supported = (
                self._supports_joint_armature_override
                if term == "dof_armature"
                else self._supports_joint_frictionloss_override
            )
            if not supported:
                raise NotImplementedError(f"Motrix joint {term} override is not available")
            values = self._coerce_reset_field(
                field, name=term, num_reset=num_reset, shaped_tail=(nv,)
            )
            defaults = (
                runtime.default_dof_armature
                if term == "dof_armature"
                else runtime.default_dof_frictionloss
            )
            self._validate_joint_dof_field(term, values, base_dofs, defaults)
            for dof, joint in runtime.joints_by_native_dof.items():
                getattr(joint, setter_name)(
                    data_slice,
                    np.ascontiguousarray(values[:, dof], dtype=np.float32),
                )

    def _apply_native_inertia_randomization(
        self,
        data_slice,
        randomization: Mapping[str, np.ndarray],
        num_reset: int,
    ) -> None:
        """Commit ``body_inertia``/``body_iquat`` payload terms through Link overrides."""
        body_inertia_field = randomization.get("body_inertia")
        body_iquat_field = randomization.get("body_iquat")
        if body_inertia_field is None and body_iquat_field is None:
            return
        if not self._supports_link_inertia_override:
            raise NotImplementedError("Motrix link inertia override is not available")
        body_inertia = self._coerced_inertia_payload(
            body_inertia_field,
            name="body_inertia",
            num_reset=num_reset,
            num_links=int(self._model.num_links),
            width=3,
        )
        body_iquat = self._coerced_inertia_payload(
            body_iquat_field,
            name="body_iquat",
            num_reset=num_reset,
            num_links=int(self._model.num_links),
            width=4,
        )
        self._apply_link_inertia_randomization(
            self._links_by_id,
            self._default_body_inertia,
            self._default_body_iquat,
            data_slice,
            num_reset,
            body_inertia,
            body_iquat,
        )

    def _apply_whole_model_inertia_randomization(
        self,
        runtime: Any,
        data_slice,
        randomization: Mapping[str, np.ndarray],
        num_reset: int,
    ) -> None:
        """Commit ``body_inertia``/``body_iquat`` payload terms on one variant runtime."""
        body_inertia_field = randomization.get("body_inertia")
        body_iquat_field = randomization.get("body_iquat")
        if body_inertia_field is None and body_iquat_field is None:
            return
        if not self._supports_link_inertia_override:
            raise NotImplementedError("Motrix link inertia override is not available")
        body_inertia = self._coerced_inertia_payload(
            body_inertia_field,
            name="body_inertia",
            num_reset=num_reset,
            num_links=int(runtime.model.num_links),
            width=3,
        )
        body_iquat = self._coerced_inertia_payload(
            body_iquat_field,
            name="body_iquat",
            num_reset=num_reset,
            num_links=int(runtime.model.num_links),
            width=4,
        )
        self._apply_link_inertia_randomization(
            runtime.links_by_id,
            runtime.default_body_inertia,
            runtime.default_body_iquat,
            data_slice,
            num_reset,
            body_inertia,
            body_iquat,
        )

    def _coerced_inertia_payload(
        self,
        field: np.ndarray | None,
        *,
        name: str,
        num_reset: int,
        num_links: int,
        width: int,
    ) -> np.ndarray | None:
        if field is None:
            return None
        values = self._coerce_reset_field(
            field, name=name, num_reset=num_reset, shaped_tail=(num_links, width)
        )
        if name == "body_inertia":
            self._validate_body_inertia_field(values)
        else:
            self._validate_body_iquat_field(values)
        return values

    def _apply_link_inertia_randomization(
        self,
        links_by_id: Mapping[int, Any],
        default_inertia: np.ndarray,
        default_iquat: np.ndarray,
        data_slice,
        num_reset: int,
        body_inertia: np.ndarray | None,
        body_iquat: np.ndarray | None,
    ) -> None:
        """Commit principal inertia/axes overrides through the owning Link API.

        MotrixSim stores one full inertia tensor per link, and the selected-row
        reset path has already restored the slice to construction defaults by
        the time randomization runs.  Each payload term therefore composes
        with the construction principal form: the requested moments (or axes)
        replace the per-link defaults and both are written atomically through
        ``set_principal_inertia_override``.
        """
        for link_id, link in links_by_id.items():
            moments = (
                default_inertia[link_id][None, :]
                if body_inertia is None
                else (body_inertia[:, link_id, :])
            )
            axes_wxyz = (
                default_iquat[link_id][None, :]
                if body_iquat is None
                else (body_iquat[:, link_id, :])
            )
            # MotrixSim consumes [x, y, z, w] principal axes; public tables are wxyz.
            axes_xyzw = np.ascontiguousarray(axes_wxyz[..., [1, 2, 3, 0]], dtype=np.float32)
            link.set_principal_inertia_override(
                data_slice,
                np.ascontiguousarray(np.broadcast_to(moments, (num_reset, 3)), dtype=np.float32),
                np.broadcast_to(axes_xyzw, (num_reset, 4)),
            )

    @staticmethod
    def _validate_body_inertia_field(body_inertia: np.ndarray) -> None:
        # MotrixSim silently ignores per-batch tensors that are non-finite,
        # non-positive, or violate the rigid-body principal-moment triangle
        # inequalities; reject them here so the write path fails closed.
        if not np.isfinite(body_inertia).all():
            raise ValueError("body_inertia must contain only finite values")
        if np.any(body_inertia <= 0.0):
            raise ValueError("body_inertia must contain only positive values")
        ordered = np.sort(body_inertia, axis=-1)
        largest = ordered[..., 2]
        if np.any(ordered[..., 0] + ordered[..., 1] < largest * (1.0 - 1e-6)):
            raise ValueError("body_inertia must satisfy the principal-moment triangle inequalities")

    @staticmethod
    def _validate_body_iquat_field(body_iquat: np.ndarray) -> None:
        if not np.isfinite(body_iquat).all():
            raise ValueError("body_iquat must contain only finite values")
        if np.any(np.linalg.norm(body_iquat, axis=-1) <= 1e-8):
            raise ValueError("body_iquat must contain normalizable (non-zero) quaternions")

    @staticmethod
    def _validate_joint_dof_field(
        term: str,
        values: np.ndarray,
        base_dofs: np.ndarray,
        defaults: np.ndarray,
    ) -> None:
        if not np.isfinite(values).all():
            raise ValueError(f"{term} must contain only finite values")
        if np.any(values < 0.0):
            raise ValueError(f"{term} must contain only non-negative values")
        if base_dofs.size:
            expected = np.broadcast_to(defaults[base_dofs], (values.shape[0], base_dofs.size))
            if not np.array_equal(values[:, base_dofs], expected):
                raise ValueError(f"{term} must keep free-root DoF columns at construction defaults")

    def _validate_geom_size_field(self, geom_size: np.ndarray) -> None:
        if not np.isfinite(geom_size).all():
            raise ValueError("geom_size must contain only finite values")
        if not (geom_size[:, self._geom_size_required] > 0.0).all():
            raise ValueError("geom_size required components must be positive")
        if not (geom_size[:, ~self._geom_size_required] == 0.0).all():
            raise ValueError("geom_size unused components must stay zero")

    def _set_geom_size_overrides(self, data_slice, geom_size: np.ndarray) -> None:
        if not self._supports_geom_size_override:
            raise NotImplementedError("Motrix geom size override is not available")
        self._validate_geom_size_field(geom_size)
        unsupported_ids = sorted(set(self._geoms_by_id) - set(self._geom_size_override_ids))
        if unsupported_ids and not np.allclose(
            geom_size[:, unsupported_ids, :],
            self._default_geom_size[None, unsupported_ids, :],
        ):
            raise ValueError(
                "Motrix geom size override only supports primitive geoms; "
                f"unsupported geom ids were modified: {unsupported_ids}"
            )
        for geom_id in self._geom_size_override_ids:
            width = self._geom_size_widths[geom_id]
            self._geoms_by_id[int(geom_id)].set_size_override(
                data_slice,
                np.ascontiguousarray(np.asarray(geom_size[:, geom_id, :width], dtype=np.float32)),
            )

    def _set_runtime_geom_size_overrides(
        self, runtime: Any, data_slice, geom_size: np.ndarray
    ) -> None:
        if not self._supports_geom_size_override:
            raise NotImplementedError("Motrix geom size override is not available")
        self._validate_geom_size_field(geom_size)
        assert runtime.default_geom_sizes is not None
        unsupported_ids = sorted(set(runtime.geoms_by_id) - set(self._geom_size_override_ids))
        if unsupported_ids and not np.allclose(
            geom_size[:, unsupported_ids, :],
            runtime.default_geom_sizes[None, unsupported_ids, :],
        ):
            raise ValueError(
                "Motrix geom size override only supports primitive geoms; "
                f"unsupported geom ids were modified: {unsupported_ids}"
            )
        for geom_id in self._geom_size_override_ids:
            width = self._geom_size_widths[geom_id]
            runtime.geoms_by_id[int(geom_id)].set_size_override(
                data_slice,
                np.ascontiguousarray(np.asarray(geom_size[:, geom_id, :width], dtype=np.float32)),
            )

    def _set_gravity_override(self, data_slice, gravity: np.ndarray) -> None:
        if not getattr(self, "_supports_gravity_override", False):
            raise NotImplementedError("Motrix gravity override is not available")
        self._model.set_gravity_override(
            data_slice,
            np.ascontiguousarray(np.asarray(gravity, dtype=np.float32)),
        )

    def _set_position_actuator_kp_override(self, data_slice, kp: np.ndarray) -> None:
        if not self._supports_position_actuator_gains:
            raise NotImplementedError(
                "Motrix actuator kp override is only available for all-position-actuator models"
            )
        for actuator in self._position_actuators:
            # TODO(motrixsim#1384): drop the copy once strided NumPy views are accepted.
            actuator.set_kp_override(data_slice, np.ascontiguousarray(kp[:, int(actuator.index)]))

    def _set_position_actuator_kd_override(self, data_slice, kd: np.ndarray) -> None:
        if not self._supports_position_actuator_gains:
            raise NotImplementedError(
                "Motrix actuator kd override is only available for all-position-actuator models"
            )
        for actuator in self._position_actuators:
            # TODO(motrixsim#1384): drop the copy once strided NumPy views are accepted.
            actuator.set_damping_override(
                data_slice,
                np.ascontiguousarray(kd[:, int(actuator.index)]),
            )

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._supports_position_actuator_gains:
            raise NotImplementedError(
                "Motrix actuator gains are only exposed for all-position-actuator models"
            )
        if self._whole_model_variant_mode:
            kp = self._whole_model_default_actuator_kp
            kd = self._whole_model_default_actuator_kd
            if not np.all(kp == kp[0]) or not np.all(kd == kd[0]):
                raise NotImplementedError(
                    "Motrix fixed variants do not expose non-uniform public actuator gains"
                )
        return self._default_actuator_kp.copy(), self._default_actuator_kd.copy()
