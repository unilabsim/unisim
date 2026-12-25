import os
import tempfile
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from multiprocessing import cpu_count
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional, cast

import mjbatch
import mujoco
import numpy as np
from mjbatch import RecomputeLevel
from mjbatch._bindings import Batch as _RawMjBatch
from mjbatch.variants import VariantPack

from unisim.backend.floating_root_servo import (
    FLOATING_ROOT_SERVO_GAINS,
    FloatingRootServo,
    FloatingRootServoConfig,
    FloatingRootServoGainBatch,
    FloatingRootServoWrench,
    selected_servo_rows,
)
from unisim.backend.model_index import CompiledModelIndex
from unisim.capabilities import CapabilityReport, SupportLevel
from unisim.capabilities.inspection import (
    ConfigurationField,
    ConfigurationProvenance,
    ConfigurationScope,
    ImportReport,
    compare_configuration,
    mujoco_actuator_configuration,
    mujoco_model_configuration,
)
from unisim.dr._host import interval_payload_to_host, reset_payload_to_host_dict
from unisim.dr.types import (
    ACTUATOR_GAIN_MASK_FIELDS,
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
    RESET_TERM_DOF_DAMPING,
    RESET_TERM_DOF_FRICTIONLOSS,
    RESET_TERM_GEOM_FRICTION,
    RESET_TERM_GEOM_SIZE,
    RESET_TERM_GEOM_SOLIMP,
    RESET_TERM_GEOM_SOLREF,
    RESET_TERM_GRAVITY,
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    FixedVariantLayout,
    FixedVariantPlan,
    IntervalRandomizationPlan,
    IntervalTermOp,
    ModelSourceDescriptor,
    TensorIntervalPayload,
    TensorResetRandomizationPayload,
    _validate_reset_term,
    require_op_body_ids,
    validate_tensor_reset_payload,
)
from unisim.perception.ray_query import (
    RayCollisionDescription,
    RayGeometryState,
    RaySceneDescription,
)
from unisim.scene import SceneCfg, require_scene_composition_support
from unisim.scene.deformables import DeformableMesh
from unisim.scene.entities import SceneEntitySpec, SceneResetRequest
from unisim.scene.entity_state import (
    entity_state_snapshot,
    prepare_scene_reset,
    rotate_vector,
    row_columns,
    selected_state_rows,
)
from unisim.scene.layout import CompiledSceneLayout
from unisim.utils.math import np_quat_apply, np_quat_apply_inverse

from ..base import (
    BodyPairContactBatch,
    BodyPoseSource,
    CameraCfg,
    DebugOverlayGetter,
    HeightScanner,
    HostBridgeTransferPlan,
    MocapPoseBinding,
    PhysicsStateLayout,
    PlayCapabilities,
    PlayRenderPlan,
    PreStepControlFn,
    PublicStateWidths,
    RootStateLayout,
    SelectedResetPublication,
    SensorCategory,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TerrainSpawnData,
    _aggregate_body_pair_contact_records,
    normalize_play_render_mode,
    validate_torch_device,
)
from ..body_pose import BodyPoseRows
from ..body_state import copy_selected_body_state
from ..floating_root_servo import resolve_floating_root_servo_layout
from ..mujoco_projection import body_pose_rows
from ..ray_scene import (
    ray_collision_from_mujoco_model,
    ray_scene_from_mujoco_model,
    ray_site_frames_from_mujoco_model,
)
from ..render_scene import (
    RenderProjection,
    require_canonical_render_scene,
    require_pinned_render_sizes,
)
from ..reset_impact import bind_reset_impacts
from ..scene_cleanup import remove_temporary_file
from .actuators import mujoco_servo_actuator_masks, resolve_actuator_gain_target_mask
from .playback import run_mujoco_playback
from .sensor_metadata import classify_mujoco_sensor
from .state_commit import MocapWrite, ModelWrite, StateCommitPlan, selected_rows, state_values

_MUJOCO_RESET_TERMS = frozenset(
    (
        RESET_TERM_BASE_COM,
        RESET_TERM_BASE_MASS,
        RESET_TERM_BODY_IQUAT,
        RESET_TERM_BODY_INERTIA,
        RESET_TERM_BODY_IPOS,
        RESET_TERM_BODY_MASS,
        RESET_TERM_DOF_ARMATURE,
        RESET_TERM_DOF_DAMPING,
        RESET_TERM_DOF_FRICTIONLOSS,
        RESET_TERM_GEOM_FRICTION,
        RESET_TERM_GEOM_SIZE,
        RESET_TERM_GEOM_SOLIMP,
        RESET_TERM_GEOM_SOLREF,
        RESET_TERM_GRAVITY,
        RESET_TERM_KP,
        RESET_TERM_KD,
    )
)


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


def _effective_cpu_count() -> int:
    """CPUs usable by this process for pool worker sizing.

    ``os.sched_getaffinity`` respects taskset/cgroup affinity masks, unlike
    ``os.cpu_count`` which reports machine-wide CPUs. Falls back to
    ``os.cpu_count`` where the syscall is unavailable (e.g. macOS).
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, cpu_count() or 1)


def _root_state_dims(model) -> tuple[int, int]:
    if model.njnt > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7, 6
    return 0, 0


@dataclass(frozen=True)
class _StateLayout:
    """Column slices of one ``mjSTATE_INTEGRATION`` row (``bind("state")``).

    Offsets are accumulated from ``mujoco.mj_stateSize`` per state component in
    emission (bit) order, so models with delay buffers (``history``) or plugin
    state never shift the qpos/qvel columns. Only the components the adapter
    consumes are exposed; ``nstate`` pins the full row length.
    """

    time: slice
    qpos: slice
    qvel: slice
    act: slice
    ctrl: slice
    xfrc_applied: slice
    qacc_warmstart: slice
    nstate: int

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> "_StateLayout":
        state = mujoco.mjtState
        ordered = (
            ("time", state.mjSTATE_TIME),
            ("qpos", state.mjSTATE_QPOS),
            ("qvel", state.mjSTATE_QVEL),
            ("act", state.mjSTATE_ACT),
            ("history", state.mjSTATE_HISTORY),
            ("qacc_warmstart", state.mjSTATE_WARMSTART),
            ("ctrl", state.mjSTATE_CTRL),
            ("qfrc_applied", state.mjSTATE_QFRC_APPLIED),
            ("xfrc_applied", state.mjSTATE_XFRC_APPLIED),
            ("eq_active", state.mjSTATE_EQ_ACTIVE),
            ("mocap_pos", state.mjSTATE_MOCAP_POS),
            ("mocap_quat", state.mjSTATE_MOCAP_QUAT),
            ("userdata", state.mjSTATE_USERDATA),
            ("plugin_state", state.mjSTATE_PLUGIN),
        )
        slices: dict[str, slice] = {}
        offset = 0
        for name, component in ordered:
            size = int(mujoco.mj_stateSize(model, component))
            slices[name] = slice(offset, offset + size)
            offset += size
        nstate = int(mujoco.mj_stateSize(model, state.mjSTATE_INTEGRATION))
        if offset != nstate:
            raise RuntimeError(
                f"mjSTATE_INTEGRATION layout mismatch: components sum to {offset}, "
                f"mj_stateSize reports {nstate}"
            )
        return cls(
            time=slices["time"],
            qpos=slices["qpos"],
            qvel=slices["qvel"],
            act=slices["act"],
            ctrl=slices["ctrl"],
            xfrc_applied=slices["xfrc_applied"],
            qacc_warmstart=slices["qacc_warmstart"],
            nstate=nstate,
        )


@dataclass
class _MuJoCoHeightScanner(HeightScanner):
    backend: "MuJoCoBackend"
    hfield_geom_id: int
    offsets: np.ndarray
    frame_body_id: int
    alignment: str

    def scan(self) -> np.ndarray:
        pool = self.backend._pool
        transient_pool = pool is None
        if transient_pool:
            # ObservationManager evaluates terms once to infer their dimensions
            # before startup randomization and the backend's formal materialize
            # phase.  Use a real, short-lived pool for that cold-path read; the
            # scanner automatically switches to the final pool afterwards.
            pool = self.backend._build_pool()
        assert pool is not None
        backend = self.backend
        # mjbatch query ops skip the bound-field CopyOut, so the bound views
        # are untouched by this call.
        out = np.zeros((backend._num_envs, self.offsets.shape[0]), dtype=np.float64)
        # Id-based raw binding: geom/body ids are resolved once on the cold
        # path and may refer to unnamed model elements.
        _RawMjBatch.sample_hfield(
            pool,
            self.hfield_geom_id,
            self.frame_body_id,
            self.offsets,
            out,
            None,
            self.alignment,
        )
        return np.asarray(out, dtype=backend._np_dtype)


def _actuator_ids_from_selector(model, actuator_ids) -> np.ndarray:
    ids = np.arange(model.nu)[actuator_ids]
    return np.atleast_1d(np.asarray(ids, dtype=np.int32))


def _assert_position_actuator_targets(model, actuator_ids=slice(None)) -> None:
    ids = _actuator_ids_from_selector(model, actuator_ids)
    if ids.size == 0:
        return
    position, _ = mujoco_servo_actuator_masks(
        model,
        fixed_gain=int(mujoco.mjtGain.mjGAIN_FIXED),
        affine_bias=int(mujoco.mjtBias.mjBIAS_AFFINE),
    )
    invalid = ids[~position[ids]]
    if invalid.size == 0:
        return
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(idx)) or str(int(idx))
        for idx in invalid[:8]
    ]
    suffix = "" if invalid.size <= 8 else f", ... ({invalid.size} total)"
    raise ValueError(
        "position_actuator_gains can only target MuJoCo position actuators; "
        f"non-position actuator ids/names: {', '.join(names)}{suffix}"
    )


def _apply_position_actuator_gains_to_mj_model(
    model,
    *,
    kp: float | np.ndarray,
    kd: float | np.ndarray,
    actuator_ids=slice(None),
) -> None:
    _assert_position_actuator_targets(model, actuator_ids)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    model.actuator_gainprm[actuator_ids, 0] = kp_arr
    model.actuator_biasprm[actuator_ids, 1] = -kp_arr
    model.actuator_biasprm[actuator_ids, 2] = -kd_arr


class TemporaryXmlCleanup:
    """Finalizer-backed cleanup for one temporary MuJoCo XML."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._finalizer = weakref.finalize(self, remove_temporary_file, path)

    def cleanup(self) -> None:
        self._finalizer()

    def __del__(self) -> None:
        self.cleanup()


@dataclass(frozen=True)
class _FixedVariantBuild:
    """Cold-path artifacts backing one immutable fixed variant plan."""

    plan: FixedVariantPlan
    executor_assignment: np.ndarray
    pack: VariantPack
    default_tables: Mapping[str, tuple[np.ndarray, ...]]
    geom_names: tuple[tuple[str, ...], ...]
    default_qpos: np.ndarray


def _model_names(model: mujoco.MjModel, kind: str, count: int) -> tuple[str, ...]:
    accessor = getattr(model, kind)
    return tuple(str(accessor(i).name) for i in range(count))


def _public_layout(
    model: mujoco.MjModel,
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Return the layout consumed by UniSim's uniform public arrays."""
    sizes = tuple(
        int(value)
        for value in (
            model.nq,
            model.nv,
            model.na,
            model.nu,
            model.nbody,
            model.njnt,
            model.nsite,
            model.nsensor,
            model.nsensordata,
        )
    )
    names = (
        *_model_names(model, "body", model.nbody),
        *_model_names(model, "joint", model.njnt),
        *_model_names(model, "site", model.nsite),
        *_model_names(model, "actuator", model.nu),
        *_model_names(model, "sensor", model.nsensor),
    )
    topology = (
        tuple(int(value) for value in model.body_parentid),
        tuple(int(value) for value in model.jnt_type),
        tuple(int(value) for value in model.jnt_qposadr),
        tuple(int(value) for value in model.jnt_dofadr),
        tuple(int(value) for value in model.sensor_adr),
        tuple(int(value) for value in model.sensor_dim),
    )
    return sizes, names, topology


_SHARED_PARAMETER_PREFIXES = (
    "body_",
    "geom_",
    "jnt_",
    "dof_",
    "actuator_",
    "sensor_",
    "site_",
    "pair_",
    "eq_",
    "wrap_",
    "light_",
    "cam_",
    "tendon_",
    "qpos0",
    "qpos_spring",
)
_IGNORED_COMPILER_FLAGS = frozenset(
    {"body_sameframe", "body_simple", "dof_simplenum", "geom_sameframe"}
)
_IGNORED_COMPILER_METADATA_PREFIXES = ("body_geom", "body_bvh", "geom_bvh")
_ALLOWED_VARIANT_BODY_FIELDS = frozenset(
    (
        "body_mass",
        "body_subtreemass",
        "body_inertia",
        "body_invweight0",
        "body_ipos",
        "body_iquat",
    )
)
_ALLOWED_VARIANT_DOF_FIELDS = frozenset(("dof_M0", "dof_invweight0", "dof_length"))
_ALLOWED_VARIANT_GEOM_FIELDS = frozenset(
    (
        "geom_type",
        "geom_contype",
        "geom_conaffinity",
        "geom_matid",
        "geom_rgba",
        "geom_size",
        "geom_rbound",
        "geom_aabb",
        "geom_pos",
        "geom_quat",
        "geom_dataid",
    )
)
_ALLOWED_VARIANT_DERIVED_FIELDS = frozenset(
    ("tendon_length0", "tendon_invweight0", "actuator_acc0")
)


def _variant_geom_names(
    model: mujoco.MjModel,
    affected_geom_prefixes: tuple[str, ...] | None,
) -> tuple[str, ...]:
    all_geom_names = _model_names(model, "geom", model.ngeom)
    return tuple(
        name
        for name in all_geom_names
        if affected_geom_prefixes is None or name.startswith(affected_geom_prefixes)
    )


def _same_array(value: np.ndarray, reference: np.ndarray) -> bool:
    return (
        value.dtype == reference.dtype
        and value.shape == reference.shape
        and bool(np.array_equal(value, reference))
    )


def _validate_fixed_variant_model(
    variant: int,
    model: mujoco.MjModel,
    canonical: mujoco.MjModel,
    requested: FixedVariantLayout,
    affected_geom_prefixes: tuple[str, ...] | None,
) -> None:
    """Compare one transient realization with the final canonical model."""
    if _public_layout(model) != _public_layout(canonical):
        raise ValueError(
            "fixed variants must have the same public topology; heterogeneous "
            "topology groups are not supported by this MuJoCo batch"
        )

    geom_names = _variant_geom_names(model, affected_geom_prefixes)
    canonical_names = _variant_geom_names(canonical, affected_geom_prefixes)
    if geom_names != canonical_names:
        unique = len(geom_names) == len(set(geom_names)) and "" not in geom_names
        if not unique or not set(geom_names) <= set(canonical_names):
            raise ValueError(
                "fixed variants must have the same public topology; heterogeneous "
                "topology groups are not supported by this MuJoCo batch"
            )
        for name in geom_names:
            geom_id = model.geom(name).id
            canonical_id = canonical.geom(name).id
            if int(model.geom_type[geom_id]) != int(canonical.geom_type[canonical_id]):
                raise ValueError(f"variant {variant} changes the type of present geom {name!r}")
            model_body = str(model.body(int(model.geom_bodyid[geom_id])).name)
            canonical_body = str(canonical.body(int(canonical.geom_bodyid[canonical_id])).name)
            if model_body != canonical_body:
                raise ValueError(f"variant {variant} moves geom {name!r} to a different body")
        mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
        present = set(geom_names)
        if any(
            int(canonical.geom_type[canonical.geom(name).id]) != mesh_type
            for name in canonical_names
            if name not in present
        ):
            raise ValueError("only optional mesh-geom slots may be absent from a variant")
        if requested is FixedVariantLayout.SAME_LAYOUT:
            raise ValueError(
                "fixed variants have optional mesh-geom slots; declare "
                "uniform_public_layout instead of same_layout"
            )

    geom_ids = {
        name: model.geom(name).id
        for name in _model_names(model, "geom", model.ngeom)
        if affected_geom_prefixes is None or name.startswith(affected_geom_prefixes)
    }
    canonical_geom_ids = {
        name: canonical.geom(name).id
        for name in _model_names(canonical, "geom", canonical.ngeom)
        if affected_geom_prefixes is None or name.startswith(affected_geom_prefixes)
    }
    for name in dir(model):
        if (
            not name.startswith(_SHARED_PARAMETER_PREFIXES)
            or name in _IGNORED_COMPILER_FLAGS
            or name.startswith(_IGNORED_COMPILER_METADATA_PREFIXES)
            or name in _ALLOWED_VARIANT_BODY_FIELDS
            or name in _ALLOWED_VARIANT_DOF_FIELDS
            or name in _ALLOWED_VARIANT_GEOM_FIELDS
            or name in _ALLOWED_VARIANT_DERIVED_FIELDS
        ):
            continue
        value = getattr(model, name, None)
        if not isinstance(value, np.ndarray):
            continue
        reference = getattr(canonical, name, None)
        if not isinstance(reference, np.ndarray):
            raise ValueError(f"variant {variant} changes shared field {name}")
        if name.startswith("geom_"):
            for geom_name, geom_id in geom_ids.items():
                canonical_id = canonical_geom_ids.get(geom_name)
                if canonical_id is not None and not _same_array(
                    value[geom_id : geom_id + 1],
                    reference[canonical_id : canonical_id + 1],
                ):
                    raise ValueError(f"variant {variant} changes shared field {name}")
        elif not _same_array(value, reference):
            raise ValueError(f"variant {variant} changes shared field {name}")

    for name in dir(model.opt):
        if name.startswith("_") or name == "timestep":
            continue
        value = getattr(model.opt, name, None)
        reference = getattr(canonical.opt, name, None)
        if isinstance(value, np.ndarray):
            if not isinstance(reference, np.ndarray) or not _same_array(value, reference):
                raise ValueError(f"variant {variant} changes option {name}")
        elif isinstance(value, (bool, int, float)) and value != reference:
            raise ValueError(f"variant {variant} changes option {name}")


def _name_anonymous_variant_geoms(spec: mujoco.MjSpec) -> None:
    """Materialize the public fallback names required by VariantPack."""
    existing = {geom.name for geom in spec.geoms if geom.name}
    for body in spec.bodies:
        body_offset = 0
        for geom in body.geoms:
            if not geom.name:
                name = f"{body.name}::geom{body_offset}"
                if name in existing:
                    raise ValueError(f"anonymous variant geom name collides with {name!r}")
                geom.name = name
                existing.add(name)
            body_offset += 1


def _configured_variant_spec(
    spec: mujoco.MjSpec,
    *,
    sim_dt: float,
    iterations: int | None,
    position_actuator_gains: dict | None,
    report_requested: dict[str, Any] | None = None,
) -> mujoco.MjSpec:
    """Apply backend model configuration before an independent compile."""
    spec.option.timestep = sim_dt
    if iterations is not None:
        spec.option.iterations = iterations
    if position_actuator_gains is None:
        return spec

    probe = spec.compile()
    if report_requested is not None:
        report_requested["actuator_mapping"] = mujoco_actuator_configuration(probe)
    _apply_position_actuator_gains_to_mj_model(probe, **position_actuator_gains)
    for actuator, gainprm, biasprm in zip(
        spec.actuators,
        probe.actuator_gainprm,
        probe.actuator_biasprm,
        strict=True,
    ):
        actuator.gainprm = list(np.asarray(gainprm, dtype=np.float64))
        actuator.biasprm = list(np.asarray(biasprm, dtype=np.float64))
    return spec


@dataclass
class _MuJoCoSceneContext:
    model_source: str | mujoco.MjModel
    model_file: str
    visual_model_file: str | None = None
    artifacts_dir: str | None = None
    terrain_origins: np.ndarray | None = None
    terrain_surface_sampler: Any | None = None
    cleanup_handle: Any | None = None


@dataclass(frozen=True)
class _MuJoCoBodyPairContactPlan:
    sensor_adr: int
    capacity: int


def _build_mujoco_scene_context(scene: SceneCfg) -> _MuJoCoSceneContext:
    from unisim.backend.mujoco.xml import (
        materialize_hfield_attached_scene,
        materialize_scene_fragments,
    )

    if scene is None:
        raise ValueError("SceneCfg must be provided")
    if not scene.model_file:
        raise ValueError("SceneCfg.model_file must be provided")

    if scene.terrain is None:
        if not scene.fragment_files:
            return _MuJoCoSceneContext(
                model_source=scene.model_file,
                model_file=scene.model_file,
                visual_model_file=scene.visual_model_file or scene.model_file,
            )
        model_source = materialize_scene_fragments(
            scene.model_file,
            fragment_files=scene.fragment_files,
        )
        return _MuJoCoSceneContext(
            model_source=model_source,
            model_file=scene.model_file,
            visual_model_file=model_source,
            cleanup_handle=TemporaryXmlCleanup(model_source),
        )

    if scene.terrain.generator is None:
        raise ValueError("SceneCfg.terrain.generator must be configured for terrain scenes")

    output_dir = tempfile.TemporaryDirectory(prefix="unilab_scene_")
    try:
        _, terrain_origins, terrain_surface_sampler = materialize_hfield_attached_scene(
            model_file=scene.model_file,
            terrain_cfg=scene.terrain.generator,
            output_dir=output_dir.name,
            fragment_files=scene.fragment_files,
            hfield_name=scene.terrain.hfield_name,
            geom_name=scene.terrain.geom_name or "floor",
            return_surface_sampler=True,
        )
    except Exception:
        output_dir.cleanup()
        raise

    return _MuJoCoSceneContext(
        # The materializer already writes the complete composed scene.  Keep XML
        # as the physics source so manager-requested body sensors can be injected
        # before compilation just like they are for static scenes.
        model_source=os.path.join(output_dir.name, "scene.xml"),
        model_file=scene.model_file,
        visual_model_file=os.path.join(output_dir.name, "scene.xml"),
        artifacts_dir=output_dir.name,
        terrain_origins=terrain_origins,
        terrain_surface_sampler=terrain_surface_sampler,
        cleanup_handle=output_dir,
    )


class MuJoCoBackend(RenderProjection, SimBackend):
    """MuJoCo backend implementation.

    The native batch executor is ``mjbatch.Batch`` (unilabsim fork). Canonical
    state storage is the batch's bound per-field views (see ``_bind_views``);
    the adapter never ships full state rows to the pool. Behavioral contract:

    1. ``xfrc_applied`` is written absolutely before every dispatch (zero when
       nothing is staged): mjbatch persists the channel across steps, so staged
       wrenches must not be left to decay on their own.
    2. Warmstart is structurally zeroed on state upload: ``Batch.reset`` runs
       ``mj_resetData`` (zeroing ``qacc_warmstart``/act/ctrl/xfrc/time) and the
       velocity-delta path zeroes the bound warmstart view explicitly.
    3. State layout is derived per component from ``mujoco.mj_stateSize``; no
       hardcoded FULLPHYSICS offsets exist anywhere in the adapter.
    """

    # Portable FEM state. Class-level defaults keep ``object.__new__``
    # constructions (contract tests) valid without a rigid-only scene path.
    _deformable_meshes: tuple[DeformableMesh, ...] = ()
    _deformable_vertex_bodies: dict[str, list[int]] = {}
    _deformable_qpos_adr: dict[str, np.ndarray] = {}
    _deformable_qvel_adr: dict[str, np.ndarray] = {}
    _deformable_slices: dict[str, slice] = {}
    _deformable_pos_cache: dict[str, Any] = {}
    _deformable_vel_cache: dict[str, Any] = {}
    _deformable_vel_index: dict[str, np.ndarray] = {}
    _deformable_pos_view: Any = None

    _fixed_variant_build: _FixedVariantBuild | None = None
    _floating_root_servos: dict[str, FloatingRootServo] = {}
    _native_floating_root_servos: dict[str, mjbatch.FloatingRootServo] = {}

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        base_name: Optional[str] = None,
        np_dtype=None,
        add_body_sensors: bool = False,
        tracked_body_names: Sequence[str] | None = None,
        active_sensor_names: Sequence[str] | None = None,
        refresh_pre_step_body_state: bool = True,
        position_actuator_gains: dict | None = None,
        iterations: int | None = None,
        push_body_name: Optional[str] = None,
        cpu_ids: Optional[Sequence[int]] = None,
    ):
        from unisim.scene.mjcf_compiler import compose_scene

        self._composed_scene = None
        self._host_bridge_plans: weakref.WeakSet[Any] = weakref.WeakSet()
        self._mocap_pose_bindings: dict[str, MocapPoseBinding] = {}
        self._entity_layout: CompiledSceneLayout | None = None
        self._entity_faulted = False
        self._entity_closed = False
        # Portable FEM meshes become MuJoCo flex objects at model compile time.
        self._deformable_meshes = tuple(scene.deformable_meshes)
        self._deformable_vertex_bodies = {}
        self._deformable_qpos_adr = {}
        self._deformable_qvel_adr = {}
        original_scene = scene
        physical_entities = {
            entity.name: entity for entity in scene.entity_assets if entity.mirror_of is None
        }
        affected_geom_prefixes = (
            tuple(
                entity.name + "/"
                for entity in scene.entity_assets
                if physical_entities[entity.mirror_of or entity.name].name
                == scene.entity_variant.target_entity
            )
            if scene.entity_variant is not None
            else None
        )
        try:
            require_scene_composition_support(scene, "mujoco")
            if scene.entity_assets:
                self._composed_scene = compose_scene(scene, num_envs, sim_dt)
                scene = replace(
                    scene,
                    model_file=self._composed_scene.model_file,
                    entity_assets=(),
                    entity_variant=None,
                    fragment_files=[],
                    contact_excludes=(),
                    fixed_variant_plan=self._composed_scene.variant_plan,
                )
            self._initialize(
                scene,
                num_envs,
                sim_dt,
                base_name,
                np_dtype,
                add_body_sensors,
                tracked_body_names,
                active_sensor_names,
                refresh_pre_step_body_state,
                position_actuator_gains,
                iterations,
                push_body_name,
                cpu_ids,
                affected_geom_prefixes=affected_geom_prefixes,
            )
            if self._composed_scene is not None:
                self._initialize_entities(original_scene)
        except BaseException:
            self.cleanup_scene_assets()
            raise

    def _initialize(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        base_name: Optional[str] = None,
        np_dtype=None,
        add_body_sensors: bool = False,
        tracked_body_names: Sequence[str] | None = None,
        active_sensor_names: Sequence[str] | None = None,
        refresh_pre_step_body_state: bool = True,
        position_actuator_gains: dict | None = None,
        iterations: int | None = None,
        push_body_name: Optional[str] = None,
        cpu_ids: Optional[Sequence[int]] = None,
        *,
        affected_geom_prefixes: tuple[str, ...] | None = None,
    ):
        require_scene_composition_support(scene, "mujoco")
        self._floating_root_servos: dict[str, FloatingRootServo] = {}
        self._native_floating_root_servos: dict[str, mjbatch.FloatingRootServo] = {}
        if not isinstance(refresh_pre_step_body_state, bool):
            raise TypeError("refresh_pre_step_body_state must be bool")
        if tracked_body_names is not None and (
            isinstance(tracked_body_names, (str, bytes))
            or not isinstance(tracked_body_names, Sequence)
        ):
            raise TypeError("tracked_body_names must be a sequence of body names or None")
        if tracked_body_names is not None:
            names = tuple(tracked_body_names)
            if not names or any(not isinstance(name, str) or not name for name in names):
                raise ValueError("tracked_body_names must contain non-empty body names")
            tracked_body_names = tuple(dict.fromkeys(names))
            if base_name is not None and base_name not in tracked_body_names:
                raise ValueError("tracked_body_names must include base_name")
        if tracked_body_names is not None:
            if not add_body_sensors:
                raise ValueError("tracked_body_names requires add_body_sensors=True")
        if active_sensor_names is not None:
            if isinstance(active_sensor_names, (str, bytes)) or not isinstance(
                active_sensor_names, Sequence
            ):
                raise TypeError(
                    "MuJoCoBackend active_sensor_names must be a sequence of sensor names or None"
                )
            active_tuple = tuple(active_sensor_names)
            if any(not isinstance(name, str) or not name for name in active_tuple):
                raise ValueError(
                    "MuJoCoBackend active_sensor_names must contain non-empty sensor names"
                )
            if len(set(active_tuple)) != len(active_tuple):
                raise ValueError(
                    f"MuJoCoBackend active_sensor_names must be unique: {active_tuple}"
                )
            active_sensors: tuple[str, ...] | None = active_tuple
        else:
            active_sensors = None
        self._active_sensor_names = active_sensors
        scene_context = _build_mujoco_scene_context(scene)
        self.scene_model_file = scene_context.model_file
        self.scene_visual_model_file = scene_context.visual_model_file
        self.scene_artifacts_dir = scene_context.artifacts_dir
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
                    else self.terrain_surface_sampler.sample_height
                ),
            )
        )
        self._scene_cleanup_handle = scene_context.cleanup_handle
        self.add_body_sensors = add_body_sensors
        self._tracked_body_names = tracked_body_names
        self._refresh_pre_step_body_state = refresh_pre_step_body_state
        self._base_name = base_name
        self._push_body_name = push_body_name
        self._body_pair_contact_plans: dict[str, _MuJoCoBodyPairContactPlan] = {}
        self._body_pair_contact_batches: dict[tuple[str, ...], BodyPairContactBatch] = {}
        self._model_file = scene_context.model_source
        self._sim_dt = float(sim_dt)
        self._iterations = None if iterations is None else int(iterations)
        self._cpu_ids = self._validate_cpu_ids(cpu_ids)
        self._position_actuator_gains = (
            None if position_actuator_gains is None else dict(position_actuator_gains)
        )
        self._tracked_sensor_copyout_range: tuple[int, int] | None = None
        self._native_sensor_view: np.ndarray | None = None
        self._tracked_sensor_slices: tuple[slice, ...] = ()
        self._tracked_sensor_ranges: tuple[int, ...] = ()
        self._native_tracked_sensor_refresh = False
        self._tracked_body_state_dirty = np.zeros(num_envs, dtype=bool)
        self._kinematics_scratch_data: mujoco.MjData | None = None
        self._fixed_variant_build: _FixedVariantBuild | None = None
        self._static_playback_model: mujoco.MjModel | None = None
        self._num_envs = num_envs
        self._np_dtype = np_dtype if np_dtype is not None else np.dtype(np.float32)
        self.backend_type = "mujoco"

        # Thread configuration. An explicit ``cpu_ids`` affinity pins one worker
        # per CPU, so it also fixes the pool worker count. Otherwise size the
        # pool to the CPUs actually usable by this process: oversubscribing
        # (e.g. 2x) only adds contention once the physics phase saturates
        # memory bandwidth (#1328).
        self._n_threads = (
            min(num_envs, _effective_cpu_count()) if self._cpu_ids is None else len(self._cpu_ids)
        )

        self._pool: mjbatch.Batch | None = None
        # Model fields whose write makes a commit recompute derived constants,
        # classified by the executor when the pool is materialized.
        self._set_const_fields: frozenset[str] | None = None
        if scene.fixed_variant_plan is not None:
            # Complete variant sources are the authoritative cold-path inputs;
            # do not compile and initialize a canonical scene merely to discard it.
            self._install_fixed_variant_plan(
                scene.fixed_variant_plan, affected_geom_prefixes=affected_geom_prefixes
            )
            self._capture_adapter_settings()
            return

        self._model = self._load_base_model()
        self._compiled_index = CompiledModelIndex.from_model(self._model)
        self._capture_adapter_settings()
        self._base_body_id = (
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, base_name)
            if base_name is not None
            else -1
        )
        self._push_body_id = self._resolve_push_body_id(self._model)
        self._push_body_force_slice = self._resolve_push_body_force_slice(self._push_body_id)
        self._pending_xfrc_applied = np.zeros((num_envs, 6 * self._model.nbody), dtype=np.float64)
        # State indices and integration-row layout.
        self.nq = self._model.nq
        self.nv = self._model.nv
        self.nact = int(self._model.na)
        self._state_layout = _StateLayout.from_model(self._model)
        self._root_qpos_dim, self._root_qvel_dim = _root_state_dims(self._model)
        self._num_dof_pos = self.nq - self._root_qpos_dim
        self._num_dof_vel = self.nv - self._root_qvel_dim
        self._interval_root_velocity_qvel_ids = self._resolve_interval_root_velocity_qvel_ids()
        self._persistent_joint_f = np.zeros((num_envs, self.nv), dtype=np.float64)

        # Host-side state storage, replaced by the batch's bound views at
        # materialize().  Until then these arrays answer getter calls (cold
        # path: observation-dimension inference before materialize).
        self._time_view = np.zeros((num_envs,), dtype=self._np_dtype)
        self._qpos_view = np.broadcast_to(
            np.asarray(self._model.qpos0, dtype=self._np_dtype), (num_envs, self.nq)
        ).copy()
        self._qvel_view = np.zeros((num_envs, self.nv), dtype=self._np_dtype)
        self._sensor_data = np.zeros((num_envs, self._model.nsensordata), dtype=self._np_dtype)
        self._rebuild_derived_views()
        self._base_body_mass = np.broadcast_to(
            np.asarray(self._model.body_mass), (num_envs, self._model.nbody)
        ).copy()
        self._base_body_ipos = np.broadcast_to(
            np.asarray(self._model.body_ipos), (num_envs, self._model.nbody, 3)
        ).copy()
        if scene.fixed_variant_plan is not None:
            self._install_fixed_variant_plan(scene.fixed_variant_plan)

    def _initialize_entities(self, scene: SceneCfg) -> None:
        from unisim.scene.mjcf_compiler import (
            UniformVariantLayoutSummary,
            _layout_without_geoms,
            compile_scene_layout,
            summarize_uniform_variant_layout,
            uniform_variant_body_names,
            validate_uniform_entity_variant_layout_summaries,
        )

        assert self._composed_scene is not None
        # ``self._model`` is the collision-visual-discarded runtime model.  The
        # public schema freezes source geometry, including collision-disabled
        # rows, so compare against the composed source model that owns it.
        layout = compile_scene_layout(self._composed_scene.model, scene.entity_assets)
        plan_layout = (
            self._composed_scene.variant_plan.layout
            if self._composed_scene.variant_plan is not None
            else FixedVariantLayout.SAME_LAYOUT
        )
        if plan_layout is FixedVariantLayout.SAME_LAYOUT:
            self._composed_scene.layout.require_same_layout(layout)
        self._entity_layout = layout
        self._compiled_index.validate_entity_layout(layout)
        self._entity_reset_impacts = bind_reset_impacts(
            layout, self._model.actuator_actadr, self._model.actuator_actnum
        )
        self._entity_root_ids = tuple(
            entity.body_ids[entity.body_names.index(entity.root_body)] for entity in layout.entities
        )
        self._entity_mocap_ids = tuple(
            int(self._model.body_mocapid[i]) for i in self._entity_root_ids
        )
        plan = self._composed_scene.variant_plan
        files = (
            (ModelSourceDescriptor(self._composed_scene.model_file),)
            if plan is None
            else plan.variants
        )
        default_names = (
            "qpos",
            "qvel",
            "ctrl",
            "act",
            "mocap_pos",
            "mocap_quat",
            "time",
        )
        selected_variants = {0} if plan is None else {int(variant) for variant in plan.assignment}
        default_rows: dict[int, dict[str, np.ndarray]] = {
            variant: {name: np.empty(0) for name in default_names} for variant in selected_variants
        }
        entity_fields: list[ConfigurationField] = []
        source_models: dict[str, mujoco.MjModel] = {}
        variant_summaries: list[UniformVariantLayoutSummary] = []
        canonical_index = 0
        physical_entities = {
            entity.name: entity for entity in scene.entity_assets if entity.mirror_of is None
        }
        affected_entities = (
            tuple(
                entity.name
                for entity in scene.entity_assets
                if physical_entities[entity.mirror_of or entity.name].name
                == scene.entity_variant.target_entity
            )
            if scene.entity_variant is not None
            else ()
        )
        affected_body_names = (
            uniform_variant_body_names(self._composed_scene.model, layout, affected_entities)
            if plan_layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
            else frozenset()
        )
        bootstrap_core = (
            _layout_without_geoms(layout)
            if plan_layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
            else None
        )
        variant_report_entities = (
            scene.entity_assets
            if scene.entity_variant is None
            else tuple(
                entity
                for entity in scene.entity_assets
                if physical_entities[entity.mirror_of or entity.name].name
                == scene.entity_variant.target_entity
            )
        )
        invariant_report_entities = (
            ()
            if scene.entity_variant is None
            else tuple(
                entity
                for entity in scene.entity_assets
                if physical_entities[entity.mirror_of or entity.name].name
                != scene.entity_variant.target_entity
            )
        )
        for variant, descriptor in enumerate(files):
            model = mujoco.MjModel.from_xml_path(descriptor.model_file)
            source_layout = compile_scene_layout(model, scene.entity_assets)
            if plan_layout is FixedVariantLayout.SAME_LAYOUT:
                layout.require_same_layout(source_layout)
            else:
                assert bootstrap_core is not None
                try:
                    bootstrap_core.require_same_layout(_layout_without_geoms(source_layout))
                except ValueError as exc:
                    raise ValueError(
                        f"variant {variant} changes uniform entity public topology"
                    ) from exc
                variant_summaries.append(
                    summarize_uniform_variant_layout(model, source_layout, affected_body_names)
                )
            data = mujoco.MjData(model)
            if scene.default_keyframe_name is not None:
                key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, scene.default_keyframe_name)
                mujoco.mj_resetDataKeyframe(model, data, key)
            if variant in default_rows:
                for name in default_names:
                    default_rows[variant][name] = np.array(getattr(data, name), copy=True)
            entity_fields.extend(
                self._entity_initial_report_fields(
                    scene,
                    variant,
                    model,
                    data,
                    source_models,
                    declarations=variant_report_entities,
                )
            )
            del data, model
        if plan_layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT:
            canonical_index = validate_uniform_entity_variant_layout_summaries(
                summarize_uniform_variant_layout(
                    self._composed_scene.model, layout, affected_body_names
                ),
                tuple(variant_summaries),
            )
            if self._composed_scene.model_file != files[canonical_index].model_file:
                raise ValueError(
                    "composed canonical entity variant disagrees with its source catalog"
                )
        if invariant_report_entities:
            canonical_descriptor = (
                files[canonical_index]
                if plan_layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
                else files[0]
            )
            model = mujoco.MjModel.from_xml_path(canonical_descriptor.model_file)
            data = mujoco.MjData(model)
            if scene.default_keyframe_name is not None:
                key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, scene.default_keyframe_name)
                mujoco.mj_resetDataKeyframe(model, data, key)
            entity_fields.extend(
                self._entity_initial_report_fields(
                    scene,
                    None,
                    model,
                    data,
                    source_models,
                    declarations=invariant_report_entities,
                )
            )
            del data, model
        assignment = np.zeros(self._num_envs, dtype=int) if plan is None else plan.assignment
        ordered_variants = tuple(sorted(default_rows))
        variant_rows = {
            catalog_index: row_index for row_index, catalog_index in enumerate(ordered_variants)
        }
        default_row_indices = np.asarray(
            [variant_rows[int(variant)] for variant in assignment], dtype=np.intp
        )
        self._entity_defaults = {
            name: np.take(
                np.stack([default_rows[variant][name] for variant in ordered_variants]),
                default_row_indices,
                axis=0,
            )
            for name in default_names
        }
        self._qpos_view[:] = self._entity_defaults["qpos"]
        self._qvel_view[:] = self._entity_defaults["qvel"]
        self._time_view[:] = self._entity_defaults["time"]
        self._entity_mocap_pos = self._entity_defaults["mocap_pos"].copy()
        self._entity_mocap_quat = self._entity_defaults["mocap_quat"].copy()
        self._import_report = replace(
            self._import_report, fields=self._import_report.fields + tuple(entity_fields)
        )

    @staticmethod
    def _compiled_root_state(
        model: mujoco.MjModel, data: mujoco.MjData, body: int
    ) -> dict[str, list[float]]:
        """Read a cold compiled default/key state at a top-level root link."""
        from unisim.scene.mjcf_compiler import composite_floating_base_joints

        joint = int(model.body_jntadr[body])
        mocap = int(model.body_mocapid[body])
        velocity = np.zeros(6)
        if (
            int(model.body_jntnum[body]) == 1
            and joint >= 0
            and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        ):
            qa, va = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            pose = data.qpos[qa : qa + 7].copy()
            velocity = data.qvel[va : va + 6].copy()
            velocity[3:] = rotate_vector(pose[3:], velocity[3:])
        elif mocap >= 0:
            pose = np.concatenate((data.mocap_pos[mocap], data.mocap_quat[mocap]))
        else:
            composite = composite_floating_base_joints(model, body)
            if isinstance(composite, tuple):
                # Composite 3-slide+ball base: root state lives in the chain
                # columns with the same layout as a free joint.
                q_adr = [int(model.jnt_qposadr[item]) for item in composite]
                v_adr = [int(model.jnt_dofadr[item]) for item in composite]
                pose = np.concatenate((data.qpos[q_adr[:3]], data.qpos[q_adr[3] : q_adr[3] + 4]))
                velocity = np.concatenate(
                    (data.qvel[v_adr[:3]], data.qvel[v_adr[3] : v_adr[3] + 3])
                )
                velocity[3:] = rotate_vector(pose[3:], velocity[3:])
            else:
                pose = np.concatenate((model.body_pos[body], model.body_quat[body]))
        return {"root_pose": pose.tolist(), "root_velocity": velocity.tolist()}

    @classmethod
    def _compiled_initial_state(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        body: int,
        joint_names: tuple[str, ...],
        actuator_names: tuple[str, ...],
    ) -> dict[str, Any]:
        result: dict[str, Any] = cls._compiled_root_state(model, data, body)
        qpos, qvel, ctrl, act = [], [], [], []
        for name in joint_names:
            joint = model.joint(name).id
            qa, va = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            nq, nv = (4, 3) if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL else (1, 1)
            qpos.extend(data.qpos[qa : qa + nq].tolist())
            qvel.extend(data.qvel[va : va + nv].tolist())
        for name in actuator_names:
            aid = model.actuator(name).id
            ctrl.append(float(data.ctrl[aid]))
            start, width = int(model.actuator_actadr[aid]), int(model.actuator_actnum[aid])
            if width:
                act.extend(data.act[start : start + width].tolist())
        result.update(joint_positions=qpos, joint_velocities=qvel, ctrl=ctrl, act=act)
        return result

    def _entity_initial_report_fields(
        self,
        scene: SceneCfg,
        variant: int | None,
        model: mujoco.MjModel,
        initial: mujoco.MjData,
        source_models: dict[str, mujoco.MjModel],
        *,
        declarations: Sequence[SceneEntitySpec] | None = None,
    ) -> list[ConfigurationField]:
        """Record original source -> compiled/staged initial values only once."""
        assert self._entity_layout is not None
        declarations_by_name = {entity.name: entity for entity in scene.entity_assets}
        binding = scene.entity_variant
        env_ids = (
            None
            if binding is None or variant is None
            else tuple(int(i) for i in np.flatnonzero(binding.plan.assignment == variant))
        )
        fields: list[ConfigurationField] = []
        for declaration in declarations if declarations is not None else scene.entity_assets:
            source_entity = declarations_by_name[declaration.mirror_of or declaration.name]
            assert source_entity.source is not None
            source_file = source_entity.source.model_file
            if (
                binding is not None
                and variant is not None
                and binding.target_entity == source_entity.name
            ):
                variant_source = True
                source_file = binding.plan.variants[variant].model_file
                # Catalog variants are transient; only invariant entities benefit
                # from a source cache during this cold-path report.
                source = mujoco.MjModel.from_xml_path(source_file)
            else:
                variant_source = False
                if source_file not in source_models:
                    source_models[source_file] = mujoco.MjModel.from_xml_path(source_file)
                source = source_models[source_file]
            source_data = mujoco.MjData(source)
            entity = self._entity_layout.get_entity(declaration.name)
            body = entity.body_ids[entity.body_names.index(entity.root_body)]
            scope = ConfigurationScope(
                entity=entity.name,
                env_ids=env_ids,
                variant=None if binding is None or variant is None else str(variant),
            )
            provenance = ConfigurationProvenance(
                "source", f"Independently compiled original entity source {source_file}"
            )
            requested_pose = self._compiled_root_state(source, source_data, 1)["root_pose"]
            compiled_pose = self._compiled_root_state(model, mujoco.MjData(model), body)[
                "root_pose"
            ]
            fields.append(
                ConfigurationField(
                    "entity.source_root_pose",
                    requested_pose,
                    compiled_pose,
                    difference="exact" if requested_pose == compiled_pose else "overridden",
                    provenance=(
                        provenance,
                        ConfigurationProvenance(
                            "engine_readback",
                            "Compiled assembled MjModel/MjData defaults; not live batch state",
                        ),
                    ),
                    scope=scope,
                    frame="environment-world root-link xyz/wxyz",
                    reason="EntityInitialState overrides the source root pose, "
                    "including mirror pose.",
                )
            )
            requested_keys, compiled_keys = {}, {}
            for key in range(source.nkey):
                name = source.key(key).name
                mujoco.mj_resetDataKeyframe(source, source_data, key)
                requested_keys[name] = self._compiled_root_state(source, source_data, 1)
                target_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
                if target_key < 0:
                    raise ValueError(f"compiled scene lost source keyframe {name!r}")
                target_data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, target_data, target_key)
                compiled_keys[name] = self._compiled_root_state(model, target_data, body)
            fields.append(
                ConfigurationField(
                    "entity.keyframe_roots",
                    requested_keys,
                    compiled_keys,
                    difference="exact" if requested_keys == compiled_keys else "overridden",
                    provenance=(
                        provenance,
                        ConfigurationProvenance(
                            "engine_readback",
                            "Compiled assembled named key values; not current simulation state",
                        ),
                    ),
                    scope=scope,
                    frame="root-link xyz/wxyz and world linear/angular velocity",
                    reason="Declared pose replaces source key root pose; root velocity is zero. "
                    "Mirror keys use the mirror's independent mocap pose.",
                )
            )
            mujoco.mj_resetData(source, source_data)
            if scene.default_keyframe_name is not None:
                key = mujoco.mj_name2id(
                    source, mujoco.mjtObj.mjOBJ_KEY, scene.default_keyframe_name
                )
                if key >= 0:
                    mujoco.mj_resetDataKeyframe(source, source_data, key)
            # Mirror requests refer to their inherited physical source, while
            # effective staged values correctly contain no joints/controls/act.
            # Composite-base chain joints carry the root state, so they are
            # excluded exactly like a root free joint.
            from unisim.scene.mjcf_compiler import composite_floating_base_joints

            base = composite_floating_base_joints(source, 1)
            base_ids = frozenset(base) if isinstance(base, tuple) else frozenset()
            source_joints = tuple(
                source.joint(i).name
                for i in range(source.njnt)
                if source.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE and i not in base_ids
            )
            source_actuators = tuple(source.actuator(i).name for i in range(source.nu))
            requested = self._compiled_initial_state(
                source, source_data, 1, source_joints, source_actuators
            )
            effective = self._compiled_initial_state(
                model,
                initial,
                body,
                tuple(f"{entity.name}/{j.name}" for j in entity.joints),
                tuple(f"{entity.name}/{name}" for name in entity.actuator_names),
            )
            fields.append(
                ConfigurationField(
                    "entity.initial_defaults",
                    requested,
                    effective,
                    difference="exact" if requested == effective else "overridden",
                    provenance=(
                        provenance,
                        ConfigurationProvenance(
                            "adapter_setting",
                            "Adapter-staged defaults before mjbatch binding; "
                            "not native batch readback",
                        ),
                    ),
                    scope=scope,
                    frame="root-link xyz/wxyz, world root velocities, native joint coordinates",
                    reason=f"Selected scene keyframe: {scene.default_keyframe_name!r}. "
                    "Missing entity keys use source qpos0 and zero velocities/ctrl/act. "
                    "Roots use declared pose and zero velocity. Cached construction defaults "
                    "do not report current state after reset or step.",
                )
            )
            del source_data
            if variant_source:
                del source
        return fields

    def _require_entity_healthy(self) -> None:
        if getattr(self, "_entity_faulted", False):
            raise RuntimeError(
                "MuJoCo backend is faulted after a partial native commit; reconstruct it"
            )
        if getattr(self, "_entity_closed", False):
            raise RuntimeError("MuJoCo backend is closed")

    def get_scene_layout(self) -> CompiledSceneLayout:
        self._require_entity_healthy()
        if self._entity_layout is None:
            return super().get_scene_layout()
        return self._entity_layout

    def get_ray_scene_description(
        self, body_names: Sequence[str] | None = None
    ) -> RaySceneDescription:
        """Return detached ray geometry from the public MuJoCo-family model."""
        self._require_entity_healthy()
        return ray_scene_from_mujoco_model(self._model, body_names=body_names)

    def get_ray_collision_description(
        self, body_names: Sequence[str] | None = None
    ) -> RayCollisionDescription:
        """Return detached collision geometry from the public model."""
        self._require_entity_healthy()
        return ray_collision_from_mujoco_model(self._model, body_names=body_names)

    def get_ray_geometry_state(self, body_names: Sequence[str] | None = None) -> RayGeometryState:
        """Return live per-row geometry on the public ray geom axis."""
        self._require_entity_healthy()
        collision = self.get_ray_collision_description(body_names)
        names = tuple(collision.geom_names)
        all_names = _model_names(self._model, "geom", self._model.ngeom)
        selected = np.asarray([all_names.index(name) for name in names], dtype=np.intp)

        def rows(field: str, width: int) -> np.ndarray:
            static = np.asarray(getattr(self._model, field), dtype=np.float64)[selected]
            if self._pool is not None:
                return np.asarray(self._pool.expand(field), dtype=np.float64)[:, selected].copy()
            return np.broadcast_to(static, (self._num_envs, selected.size, width)).copy()

        sizes = rows("geom_size", 3)
        local_pos = rows("geom_pos", 3)
        local_quat = rows("geom_quat", 4)
        build = self._fixed_variant_build
        if build is not None:
            variant_rows = np.asarray(build.executor_assignment, dtype=np.intp)
            if self._pool is None:
                for target, field in (
                    (sizes, "geom_size"),
                    (local_pos, "geom_pos"),
                    (local_quat, "geom_quat"),
                ):
                    target[...] = np.asarray(build.pack.fields[field], dtype=np.float64)[
                        variant_rows
                    ][:, selected]
            geom_types = np.asarray(build.pack.fields["geom_type"], dtype=np.int32)
            enabled = geom_types[variant_rows][:, selected] != int(mujoco.mjtGeom.mjGEOM_NONE)
            native_mesh_ids = np.asarray(build.pack.fields["geom_dataid"], dtype=np.int32)[
                variant_rows
            ][:, selected].copy()
        else:
            enabled = np.ones((self._num_envs, selected.size), dtype=np.bool_)
            native_mesh_ids = np.broadcast_to(
                np.asarray(self._model.geom_dataid, dtype=np.int32)[selected],
                (self._num_envs, selected.size),
            ).copy()

        asset_ids = tuple(mesh.asset_id for mesh in collision.meshes)
        asset_index: dict[str, int] = {}
        for kind, count in (("mesh", self._model.nmesh), ("hfield", self._model.nhfield)):
            for data_id in range(int(count)):
                asset = getattr(self._model, kind)(data_id)
                key = f"mujoco:{kind}:{asset.name if asset.name else data_id}"
                if key in asset_ids and key not in asset_index:
                    asset_index[key] = asset_ids.index(key)
        mesh_ids = np.full((self._num_envs, selected.size), -1, dtype=np.int32)
        mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
        hfield_type = int(mujoco.mjtGeom.mjGEOM_HFIELD)
        for env in range(self._num_envs):
            for public_geom, native_geom in enumerate(selected):
                data_id = int(native_mesh_ids[env, public_geom])
                native_type = int(self._model.geom_type[native_geom])
                if data_id < 0:
                    continue
                if native_type == mesh_type:
                    asset = self._model.mesh(data_id)
                    key = f"mujoco:mesh:{asset.name if asset.name else data_id}"
                elif native_type == hfield_type:
                    asset = self._model.hfield(data_id)
                    key = f"mujoco:hfield:{asset.name if asset.name else data_id}"
                else:
                    continue
                if key not in asset_index:
                    raise NotImplementedError(
                        f"fixed-variant ray mesh asset is absent from descriptor: {key}"
                    )
                mesh_ids[env, public_geom] = asset_index[key]
        return RayGeometryState(
            num_envs=self._num_envs,
            geom_names=names,
            geom_sizes=sizes,
            geom_local_pos=local_pos,
            geom_local_quat=local_quat,
            geom_enabled=enabled,
            geom_mesh_ids=mesh_ids,
        )

    def get_ray_site_frames(self, site_names: Sequence[str]):
        """Return detached public site-to-body frames."""
        self._require_entity_healthy()
        return ray_site_frames_from_mujoco_model(self._model, site_names)

    def _require_render_projection(self) -> None:
        self._require_entity_healthy()
        require_canonical_render_scene(
            fixed_variants=self._fixed_variant_build is not None,
            generated_terrain=self.terrain_origins is not None,
        )

    def _visual_model(self):
        """Return the playback model, which carries the visual geometry."""
        return self.get_playback_model()

    def _physics_model(self):
        return self._model

    def _current_geom_sizes(self) -> np.ndarray:
        pool = self._pool
        if pool is not None:
            return np.asarray(pool.expand("geom_size"), dtype=np.float64)
        return np.asarray(self._model.geom_size, dtype=np.float64)[None]

    def _body_pose_rows(self, body_names: Sequence[str] | None) -> BodyPoseRows:
        """Resolve the pose axis through the public aliases of the physics model."""
        return body_pose_rows(
            self._model,
            body_names,
            tracked_names=self._valid_bnames,
            variants=self._fixed_variant_build is not None,
        )

    def _perception_limits(self) -> Mapping[str, str]:
        limits: dict[str, str] = {}
        if not self._valid_bnames:
            reason = (
                "mujoco publishes body poses from its injected tracking sensors; construct it "
                "with body_state_required=True, optionally with tracked_body_names"
            )
            limits.update(
                {
                    "body_pose": reason,
                    "body_pose.static_bodies": reason,
                    "body_pose.transfer": reason,
                }
            )
        return limits

    def bind_body_pose(
        self,
        body_names: Sequence[str] | None = None,
        *,
        device: Any | None = None,
        packet: HostBridgeTransferPlan | None = None,
    ) -> BodyPoseSource:
        """Bind the pose plane as one packed host-bridge packet block."""
        self._require_entity_healthy()
        if self._pool is None:
            raise RuntimeError("binding body poses requires a materialized MuJoCo backend")
        return self._bind_packet_body_pose(
            self._body_pose_rows(body_names), device=device, packet=packet
        )

    def get_entity_names(self) -> tuple[str, ...]:
        return tuple(entity.name for entity in self.get_scene_layout().entities)

    def get_entity_default_state(
        self, entity: str, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> Mapping[str, np.ndarray]:
        from unisim.scene.entity_state import selected_state_rows

        layout = self.get_scene_layout()
        owner = layout.get_entity(entity)
        ids = selected_state_rows(env_ids, self._num_envs)
        index = layout.entities.index(owner)
        roots = np.zeros((len(ids), 13), dtype=self._np_dtype)
        if owner.root_mode == "kinematic":
            mocap = self._entity_mocap_ids[index]
            roots[:, :3] = self._entity_defaults["mocap_pos"][ids, mocap]
            roots[:, 3:7] = self._entity_defaults["mocap_quat"][ids, mocap]
        elif owner.root_mode == "fixed":
            roots[:, :3] = self._model.body_pos[self._entity_root_ids[index]]
            roots[:, 3:7] = self._model.body_quat[self._entity_root_ids[index]]
        return entity_state_snapshot(
            owner, self._entity_defaults["qpos"][ids], self._entity_defaults["qvel"][ids], roots
        )

    def _entity_roots(self) -> np.ndarray:
        layout = self.get_scene_layout()
        roots = np.zeros((self._num_envs, len(layout.entities), 13), dtype=self._np_dtype)
        for index, entity in enumerate(layout.entities):
            if entity.root_mode == "floating":
                state = entity_state_snapshot(entity, self._qpos_view, self._qvel_view)
                roots[:, index, :7] = state["root_pose"]
                roots[:, index, 7:] = state["root_velocity"]
            elif entity.root_mode == "kinematic":
                mocap = self._entity_mocap_ids[index]
                roots[:, index, :3] = self._entity_mocap_pos[:, mocap]
                roots[:, index, 3:7] = self._entity_mocap_quat[:, mocap]
            else:
                body = self._entity_root_ids[index]
                roots[:, index, :3] = self._model.body_pos[body]
                roots[:, index, 3:7] = self._model.body_quat[body]
        return roots

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        layout = self.get_scene_layout()
        item = layout.get_entity(entity)
        if item.root_mode == "floating":
            return entity_state_snapshot(item, self._qpos_view, self._qvel_view)
        index = layout.entities.index(item)
        root = np.zeros((self._num_envs, 13), dtype=self._np_dtype)
        if item.root_mode == "kinematic":
            mocap = self._entity_mocap_ids[index]
            root[:, :3] = self._entity_mocap_pos[:, mocap]
            root[:, 3:7] = self._entity_mocap_quat[:, mocap]
        else:
            body = self._entity_root_ids[index]
            root[:, :3] = self._model.body_pos[body]
            root[:, 3:7] = self._model.body_quat[body]
        return entity_state_snapshot(item, self._qpos_view, self._qvel_view, root)

    def reset_entities(self, request: SceneResetRequest) -> None:
        layout = self.get_scene_layout()
        if self._pool is None:
            raise RuntimeError("entity reset requires a materialized MuJoCo backend")
        prepared = prepare_scene_reset(
            layout, request, self._qpos_view, self._qvel_view, self._entity_roots()
        )
        ids = prepared.env_ids
        qcols = np.flatnonzero(prepared.qpos_mask)
        vcols = np.flatnonzero(prepared.qvel_mask)
        # Complete native-address resolution precedes every mutable write.
        bound = prepared.binding
        impact = self._entity_reset_impacts.select(bound)
        affected_bodies, affected_dofs = impact.bodies, impact.dofs
        affected_controls, act_ids = impact.controls, impact.activations
        mocap = tuple(
            MocapWrite(self._entity_mocap_ids[index], prepared.roots[:, index, :7])
            for index, entity in enumerate(layout.entities)
            if entity.root_mode == "kinematic" and prepared.root_mask[index, 0]
        )
        self._randomize_floating_root_servos(ids)
        self._commit_state(
            StateCommitPlan(
                rows=ids,
                qpos=prepared.qpos[:, qcols],
                qvel=prepared.qvel[:, vcols],
                qpos_columns=tuple(int(i) for i in qcols),
                qvel_columns=tuple(int(i) for i in vcols),
                mocap=mocap,
                control_clear=tuple(sorted(affected_controls)),
                activation_clear=tuple(act_ids),
                force_dof_clear=tuple(sorted(affected_dofs)),
                force_body_clear=tuple(sorted(affected_bodies)),
                control_values=(
                    self._entity_defaults["ctrl"][row_columns(ids, sorted(affected_controls))]
                    if request.restore_default_controls
                    else None
                ),
                activation_values=(
                    self._entity_defaults["act"][row_columns(ids, act_ids)]
                    if request.restore_default_controls
                    else None
                ),
            )
        )

    def _commit_state(self, plan: StateCommitPlan) -> float:
        """The only native state reset/write/forward path for both reset intents.

        Returns the seconds spent uploading the plan's model fields and
        recomputing the constants they change, 0.0 for a commit without any.
        """
        self._require_entity_healthy()
        pool = self._pool
        if pool is None:
            raise RuntimeError("state commit requires a materialized MuJoCo backend")
        rows = plan.rows
        if not rows.size:
            return 0.0
        native_rows = np.sort(rows)
        try:
            if plan.reset_world:
                # Reset first so mjbatch's write-diff detector compares the
                # overlay with reset defaults, including same-value uploads.
                # This commit writes state and forwards once below, so the
                # reset's own forward is skipped: nothing reads a derived view
                # in between, and that forward only warmed the solver start of
                # the second one.
                pool.reset(native_rows, forward=False)
                # Explicitly clear persistent bindings as well: unsent dirty
                # views can otherwise resurrect their pre-reset values during
                # forward's CopyIn after mj_resetData cleared native storage.
                self._ctrl_view[rows] = 0
                self._act_view[rows] = 0
                self._time_view[rows] = 0
                self._xfrc_view[rows] = 0
                self._warm_view[rows] = 0
                self._entity_qfrc_view[rows] = self._persistent_joint_f[rows]
            model_update = 0.0
            if plan.model_writes:
                model_update_started = time.perf_counter()
                for write in plan.model_writes:
                    target = pool.expand(write.field)
                    if write.column is None:
                        target[rows] = write.values
                    else:
                        target[rows, :, write.column] = write.values
                if self._needs_set_const(plan.model_writes):
                    pool.set_const(native_rows)
                model_update = time.perf_counter() - model_update_started
            self._qpos_view[row_columns(rows, plan.qpos_columns)] = plan.qpos
            self._qvel_view[row_columns(rows, plan.qvel_columns)] = plan.qvel
            for mocap_write in plan.mocap:
                self._entity_mocap_pos[rows, mocap_write.index] = mocap_write.poses[:, :3]
                self._entity_mocap_quat[rows, mocap_write.index] = mocap_write.poses[:, 3:]
            for name, values in plan.defaults:
                view = {
                    "ctrl": self._ctrl_view,
                    "act": self._act_view,
                    "time": self._time_view,
                    "mocap_pos": self._entity_mocap_pos,
                    "mocap_quat": self._entity_mocap_quat,
                }[name]
                view[rows] = values
            if not plan.reset_world:
                self._ctrl_view[row_columns(rows, plan.control_clear)] = (
                    0 if plan.control_values is None else plan.control_values
                )
                self._act_view[row_columns(rows, plan.activation_clear)] = (
                    0 if plan.activation_values is None else plan.activation_values
                )
                selected_force_dofs = row_columns(rows, plan.force_dof_clear)
                self._entity_qfrc_view[selected_force_dofs] = self._persistent_joint_f[
                    selected_force_dofs
                ]
                self._warm_view[selected_force_dofs] = 0
                self._xfrc_view[row_columns(rows, plan.force_body_clear)] = 0
            pending = self._pending_xfrc_applied.reshape(self._num_envs, self._model.nbody, 6)
            pending[row_columns(rows, plan.force_body_clear)] = 0
            pool.forward(native_rows)
            self._sync_sensor_mirror()
            self._tracked_body_state_dirty[rows] = False
        except BaseException:
            self._entity_faulted = True
            raise
        return model_update

    def _needs_set_const(self, writes: tuple[ModelWrite, ...]) -> bool:
        """Whether model writes change a constant ``mj_setConst`` derives.

        Mass, center of mass, inertia and geometry size do. Friction, solver
        parameters, damping and actuator gains do not, yet the executor
        recomputes every group that any expanded field of the batch feeds, so a
        commit of theirs alone skips the call. The executor classifies each
        model field; unclassified ones are recomputed.
        """
        if not writes:
            return False
        fields = self._set_const_fields
        return fields is None or any(write.field in fields for write in writes)

    def cleanup_scene_assets(self) -> None:
        super().cleanup_scene_assets()
        composition = getattr(self, "_composed_scene", None)
        if composition is not None:
            composition.close()
            self._composed_scene = None

    def close(self) -> None:
        plans = list(self._host_bridge_plans)
        self._host_bridge_plans.clear()
        for plan in plans:
            plan.close()
        # Native servo handles keep their batch alive; drop them first.
        self._native_floating_root_servos.clear()
        self._pool = None
        self._entity_closed = True
        self.cleanup_scene_assets()

    # ------------------------------------------------------------------ #
    # Views                                                              #
    # ------------------------------------------------------------------ #

    def _rebuild_derived_views(self) -> None:
        """(Re)derive dof/base/sensor views rooted at the current state arrays.

        Called with the host arrays at construction and again at materialize
        once the canonical storage is re-pointed at the batch's bound views.
        """
        num_envs = self._num_envs
        if self._root_qpos_dim == 7:
            self._base_pos_view = self._qpos_view[:, 0:3]
            self._base_quat_view = self._qpos_view[:, 3:7]
            self._base_lin_vel_view = self._qvel_view[:, 0:3]
            self._base_ang_vel_view = self._qvel_view[:, 3:6]
        else:
            if self._base_body_id >= 0:
                data0 = mujoco.MjData(self._model)
                mujoco.mj_forward(self._model, data0)
                base_pos = np.asarray(data0.xpos[self._base_body_id], dtype=self._np_dtype).copy()
                base_quat = np.asarray(data0.xquat[self._base_body_id], dtype=self._np_dtype).copy()
            else:
                base_pos = np.zeros((3,), dtype=self._np_dtype)
                base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=self._np_dtype)
            self._base_pos_view = np.broadcast_to(base_pos, (num_envs, 3)).copy()
            self._base_quat_view = np.broadcast_to(base_quat, (num_envs, 4)).copy()
            self._base_lin_vel_view = np.zeros((num_envs, 3), dtype=self._np_dtype)
            self._base_ang_vel_view = np.zeros((num_envs, 3), dtype=self._np_dtype)
        self._build_sensor_views()

    def _build_sensor_views(self) -> None:
        """(Re)build named sensor slices rooted at the current ``_sensor_data``."""
        num_envs = self._num_envs
        self._sensor_indices = {}
        self._sensor_views = {}
        for i in range(self._model.nsensor):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                adr = self._model.sensor_adr[i]
                dim = self._model.sensor_dim[i]
                self._sensor_indices[name] = list(range(adr, adr + dim))
                self._sensor_views[name] = self._sensor_data[:, adr : adr + dim]

        # Zero-copy view mapping for tracked-body sensors.
        if self.add_body_sensors and self._valid_bnames:
            sensor_slices: dict[str, slice] = {}

            def _get_sensor_view(prefix, dim):
                adrs = [
                    self._model.sensor_adr[
                        mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, f"{prefix}_{nb}")
                    ]
                    for nb in self._valid_bnames
                ]
                sensor_slice = slice(int(adrs[0]), int(adrs[-1]) + dim)
                sensor_slices[prefix] = sensor_slice
                return self._sensor_data[:, sensor_slice].reshape(
                    num_envs, len(self._valid_bnames), dim
                )

            # Global (world) sensors
            self._tracked_pos_w_all = _get_sensor_view("track_pos_w", 3)
            self._tracked_quat_w_all = _get_sensor_view("track_quat_w", 4)
            self._tracked_linvel_w_all = _get_sensor_view("track_linvel_w", 3)
            self._tracked_angvel_w_all = _get_sensor_view("track_angvel_w", 3)
            # One contiguous sensordata column superset covering the four
            # world-frame blocks (they may interleave unrelated sensors only
            # between blocks, which the superset copies harmlessly).  Used as
            # the opt-in mjbatch split-substep copyout range.
            self._tracked_sensor_copyout_range = (
                min(s.start for s in sensor_slices.values()),
                max(s.stop for s in sensor_slices.values()),
            )

            # Local (baselink) sensors exist only when the scene names a base
            # link; a scene without one injects none and keeps the world-frame
            # blocks alone.
            has_base_sensors = (
                mujoco.mj_name2id(
                    self._model,
                    mujoco.mjtObj.mjOBJ_SENSOR,
                    f"track_pos_b_{self._valid_bnames[0]}",
                )
                >= 0
            )
            if has_base_sensors:
                self._tracked_pos_b_all = _get_sensor_view("track_pos_b", 3)
                self._tracked_quat_b_all = _get_sensor_view("track_quat_b", 4)
            # Merge adjacent injected blocks without including authored sensors.
            merged: list[slice] = []
            for block in sorted(sensor_slices.values(), key=lambda s: s.start):
                if merged and merged[-1].stop == block.start:
                    merged[-1] = slice(merged[-1].start, block.stop)
                else:
                    merged.append(block)
            self._tracked_sensor_slices = tuple(merged)
            self._tracked_sensor_ranges = tuple(
                boundary
                for sensor_slice in merged
                for boundary in (sensor_slice.start, sensor_slice.stop)
            )

    def _bind_views(self, batch: mjbatch.Batch) -> None:
        """Re-point canonical storage at the batch's bound per-field views.

        Upload order matters: each bound field is written from the current
        host array before the attribute is re-pointed, so no pre-materialize
        state is lost.  The batch is constructed with ``forward=False``: after
        ``step()`` the sensordata view is one substep behind qpos/qvel, matching
        mj_step itself; ``reset``/``forward`` always leave it current.  The
        closing ``forward()`` makes sensordata (and every derived field) valid
        immediately after materialize, before the first step or reset — a
        derived field bound between calls is only filled by the next call.
        """
        dtype = self._np_dtype
        self._time_view = batch.bind("time", dtype)
        self._time_view[:] = 0.0
        qpos = batch.bind("qpos", dtype)
        qpos[:] = self._qpos_view
        self._qpos_view = qpos
        qvel = batch.bind("qvel", dtype)
        qvel[:] = self._qvel_view
        self._qvel_view = qvel
        # Fresh batches start with zero act; no host upload exists for it.
        self._act_view = batch.bind("act", dtype)
        # mjbatch 0.3.3's callback-driven step (the pre-step control hook and
        # the substep sensor copyout) re-binds ctrl natively for the live
        # callback views and rejects a float32 binding, so ctrl is bound in
        # the native dtype; the one public snapshot casts back to the
        # configured dtype.
        self._ctrl_view = batch.bind("ctrl")
        self._entity_qfrc_view = batch.bind("qfrc_applied")
        self._entity_qfrc_view[:] = self._persistent_joint_f
        if self._entity_layout is not None:
            self._act_view[:] = self._entity_defaults["act"]
            self._ctrl_view[:] = self._entity_defaults["ctrl"]
            self._time_view[:] = self._entity_defaults["time"]
            self._entity_mocap_pos = batch.bind("mocap_pos", dtype)
            self._entity_mocap_quat = batch.bind("mocap_quat", dtype)
            self._entity_mocap_pos[:] = self._entity_defaults["mocap_pos"]
            self._entity_mocap_quat[:] = self._entity_defaults["mocap_quat"]
        # Staging parity: the wrench and warmstart reach the sim unrounded.
        self._xfrc_view = batch.bind("xfrc_applied")
        if self._floating_root_servos:
            # Keep body_ipos expanded per simulation so the native servos move
            # their torque from the root origin to each simulation's own COM.
            batch.expand("body_ipos")
            for servo in self._floating_root_servos.values():
                self._declare_native_floating_root_servo(batch, servo)
        self._warm_view = batch.bind("qacc_warmstart")
        # sensordata carries the same native-binding requirement (the substep
        # copyout and refresh_sensor_ranges write the bound view), so public
        # reads stay on a mirror in the configured dtype that
        # ``_sync_sensor_mirror`` refreshes after every executor call.
        self._native_sensor_view = batch.bind("sensordata")
        self._sensor_data = np.asarray(self._native_sensor_view, dtype=dtype)
        self._site_body_pos_w = batch.bind("xpos")
        self._site_body_quat_w = batch.bind("xquat")
        self._rebuild_derived_views()
        self._native_tracked_sensor_refresh = bool(self._tracked_sensor_ranges) and hasattr(
            batch, "refresh_sensor_ranges"
        )
        if self._tracked_sensor_slices:
            self._kinematics_scratch_data = mujoco.MjData(self._model)
        if self._deformable_meshes:
            self._bind_deformable_pool(batch)
        batch.forward()
        self._sync_sensor_mirror()
        self._tracked_body_state_dirty.fill(False)

    def _bind_deformable_pool(self, batch: Any) -> None:
        """Bind persistent flex vertex views and the derived sensor outputs.

        mjbatch binds ``flexvert_xpos`` but exposes no ``flexvert_xvel`` (MuJoCo
        4.2 has no such MjData field); every vertex is a free joint, so the
        world-frame linear velocity is the first three ``qvel`` columns of
        that joint. Velocities are therefore a column selection of the bound
        ``qvel`` view, not a separate transfer.
        """
        import torch

        dtype = self._np_dtype
        self._deformable_pos_view = batch.bind("flexvert_xpos", dtype)
        offsets = np.cumsum([0, *(len(mesh.vertices) for mesh in self._deformable_meshes)])
        self._deformable_slices = {
            mesh.name: slice(int(start), int(stop))
            for mesh, start, stop in zip(
                self._deformable_meshes, offsets[:-1], offsets[1:], strict=True
            )
        }
        self._deformable_vel_index = {
            name: self._deformable_qvel_adr[name][:, None] + np.arange(3)
            for name in self._deformable_slices
        }
        self._deformable_pos_cache = {
            name: torch.empty(
                (self._num_envs, part.stop - part.start, 3), dtype=torch.float32
            )
            for name, part in self._deformable_slices.items()
        }
        self._deformable_vel_cache = {
            name: torch.empty_like(value) for name, value in self._deformable_pos_cache.items()
        }
        self._publish_deformables()

    def _publish_deformables(self) -> None:
        """Copy the bound flex views into the persistent Torch caches in place."""
        if not self._deformable_meshes:
            return
        import torch
        for name, part in self._deformable_slices.items():
            self._deformable_pos_cache[name].copy_(
                torch.from_numpy(np.ascontiguousarray(self._deformable_pos_view[:, part]))
            )
            velocity = self._qvel_view[:, self._deformable_vel_index[name]]
            self._deformable_vel_cache[name].copy_(torch.from_numpy(np.ascontiguousarray(velocity)))
        self._mark_derived_deformable_sensors_stale()

    def _load_base_model(self) -> mujoco.MjModel:
        if isinstance(self._model_file, mujoco.MjModel):
            if self.add_body_sensors:
                raise ValueError("add_body_sensors is not supported for precompiled MuJoCo models")
            self._tracked_body_ids = []
            self._valid_bnames = []
            model = self._model_file
            self._configure_model(model)
            return model

        model_path, tmp_paths, tracked_body_ids, valid_bnames = self._prepare_model_xml()
        try:
            if self._deformable_meshes:
                spec = mujoco.MjSpec.from_file(model_path)
                from unisim.backend.mujoco.deformable import inject_deformables

                vertex_bodies = inject_deformables(spec, self._deformable_meshes)
                model = spec.compile()
                self._deformable_vertex_bodies = {
                    name: [
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
                        for body in bodies
                    ]
                    for name, bodies in vertex_bodies.items()
                }
                for name, body_ids in self._deformable_vertex_bodies.items():
                    joint_ids = [
                        mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}__v{index}"
                        )
                        for index in range(len(body_ids))
                    ]
                    missing = [jid for jid in joint_ids if jid < 0]
                    if missing:
                        raise ValueError(f"flex mesh {name!r} lost vertex joints at compile")
                    self._deformable_qpos_adr[name] = np.array(
                        [model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int64
                    )
                    self._deformable_qvel_adr[name] = np.array(
                        [model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int64
                    )
            else:
                model = mujoco.MjModel.from_xml_path(model_path)
        finally:
            for tmp_path in reversed(tmp_paths):
                os.remove(tmp_path)

        if self.add_body_sensors:
            # MjSpec compilation can reorder bodies expanded from <replicate>.
            # Sensor columns follow ``valid_bnames`` insertion order, so rebuild
            # the name-to-column map from the final compiled model instead of
            # retaining IDs from the pre-injection source model.
            self._tracked_body_ids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in valid_bnames
            ]
            missing = [
                name
                for name, body_id in zip(valid_bnames, self._tracked_body_ids, strict=True)
                if body_id < 0
            ]
            if missing:
                raise ValueError(
                    "Injected MuJoCo body tracking sensors reference bodies missing from "
                    f"the compiled model: {missing}"
                )
            self._body_id_to_tracked_idx = np.full(model.nbody, -1, dtype=int)
            for idx, bid in enumerate(self._tracked_body_ids):
                self._body_id_to_tracked_idx[bid] = idx
        else:
            self._tracked_body_ids = tracked_body_ids
        self._valid_bnames = valid_bnames
        self._configure_model(model)
        return model

    def _prepare_model_xml(self) -> tuple[str, list[str], list[int], list[str]]:
        from unisim.backend.mujoco.xml import (
            bind_tracking_sensors,
            create_discardvisual_xml,
            prune_unused_sensors,
        )

        model_path = create_discardvisual_xml(str(self._model_file))
        tmp_paths = [model_path]
        if self._active_sensor_names is not None:
            model_path = prune_unused_sensors(model_path, self._active_sensor_names)
            tmp_paths.append(model_path)
        if self.add_body_sensors:
            model_path, tracked_body_ids, valid_bnames = bind_tracking_sensors(
                model_path,
                baselink_name=self._base_name,
                tracked_body_names=self._tracked_body_names,
            )
            tmp_paths.append(model_path)
        else:
            tracked_body_ids = []
            valid_bnames = []
        return model_path, tmp_paths, tracked_body_ids, valid_bnames

    def _capture_adapter_settings(self) -> None:
        """Expose constructor settings through the public, detached report."""
        settings: dict[str, bool | tuple[str, ...]] = {
            "add_body_sensors": self.add_body_sensors,
            "refresh_pre_step_body_state": self._refresh_pre_step_body_state,
        }
        if self._tracked_body_names is not None:
            settings["tracked_body_names"] = self._tracked_body_names
        provenance = (
            ConfigurationProvenance("adapter_setting", "Validated MuJoCo constructor settings"),
        )
        self._import_report = replace(
            self._import_report,
            fields=self._import_report.fields
            + tuple(
                ConfigurationField(
                    name,
                    requested=value,
                    effective=value,
                    difference="exact",
                    provenance=provenance,
                )
                for name, value in settings.items()
            ),
        )

    def _configure_model(self, model: mujoco.MjModel) -> None:
        requested = mujoco_model_configuration(model, mujoco)
        model.opt.timestep = self._sim_dt
        if self._iterations is not None:
            model.opt.iterations = self._iterations
        if self._position_actuator_gains is not None:
            self._apply_position_actuator_gains_to_model(model, **self._position_actuator_gains)

        self._import_report = compare_configuration(
            "mujoco",
            requested,
            mujoco_model_configuration(model, mujoco),
            source="Composed MuJoCo source model compiled before adapter configuration",
            effective_source="MuJoCo MjModel after adapter configuration",
        )

    def _load_fixed_variant_build(
        self,
        plan: FixedVariantPlan,
        *,
        affected_geom_prefixes: tuple[str, ...] | None = None,
    ) -> tuple[_FixedVariantBuild, list[str]]:
        """Independently compile every source, then build one canonical batch.

        Construction is streaming: every variant spec/model is realized one at
        a time, validated, snapshotted into the mjbatch ``VariantPackBuilder``,
        and released, so peak build memory stays independent of the variant
        count (a compiled spec embeds the full mesh payload; retaining one per
        variant is what OOMed large pools).
        """
        from unisim.backend.mujoco.xml import (
            bind_tracking_sensors,
            create_discardvisual_xml,
        )

        if self._active_sensor_names is not None:
            raise NotImplementedError(
                "mujoco backend does not yet support active_sensor_names combined with "
                "fixed_variant_plan."
            )

        report_fields: list[ConfigurationField] = []
        temp_paths: list[str] = []
        valid_bnames: list[str] | None = None
        canonical_index = 0
        canonical_ngeom = -1
        variant_env_ids: list[list[int]] = [[] for _ in plan.variants]
        for env, variant in enumerate(plan.assignment):
            variant_env_ids[int(variant)].append(env)
        assigned_indices = {int(variant) for variant in plan.assignment}
        try:

            def compile_variant(
                descriptor: ModelSourceDescriptor,
            ) -> tuple[mujoco.MjSpec, dict[str, Any]]:
                nonlocal valid_bnames
                source = self._variant_source(descriptor)
                physics_path = create_discardvisual_xml(source)
                temp_paths.append(physics_path)
                if self.add_body_sensors:
                    physics_path, _, names = bind_tracking_sensors(
                        physics_path,
                        baselink_name=self._base_name,
                        tracked_body_names=self._tracked_body_names,
                    )
                    temp_paths.append(physics_path)
                    if valid_bnames is None:
                        valid_bnames = list(names)
                    elif valid_bnames != list(names):
                        raise ValueError("fixed variants must have the same named body layout")

                source_spec = mujoco.MjSpec.from_file(physics_path)
                if plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT:
                    # Uniform entity sources carry an unused mesh catalog for
                    # per-world geom_dataid mapping; discardvisual would prune it.
                    source_spec.compiler.discardvisual = False
                _name_anonymous_variant_geoms(source_spec)
                requested_options = {
                    "solver": str(mujoco.mjtSolver(int(source_spec.option.solver)).name),
                    "integrator": str(
                        mujoco.mjtIntegrator(int(source_spec.option.integrator)).name
                    ),
                    "dt": float(source_spec.option.timestep),
                    "gravity": list(source_spec.option.gravity),
                }
                physics_spec = _configured_variant_spec(
                    source_spec,
                    sim_dt=self._sim_dt,
                    iterations=self._iterations,
                    position_actuator_gains=self._position_actuator_gains,
                    report_requested=requested_options,
                )
                return physics_spec, requested_options

            # Pass one determines the canonical realization over the full
            # catalog without retaining any spec or model.
            for variant, descriptor in enumerate(plan.variants):
                physics_spec, _requested_options = compile_variant(descriptor)
                physics_model = physics_spec.compile()
                if physics_model.ngeom > canonical_ngeom:
                    canonical_index = variant
                    canonical_ngeom = int(physics_model.ngeom)
                del physics_spec, physics_model

            canonical_model = compile_variant(plan.variants[canonical_index])[0].compile()
            canonical_simple = np.asarray(canonical_model.body_simple).copy()
            if plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT:
                assigned_indices.add(canonical_index)
            selected_indices = tuple(sorted(assigned_indices))
            executor_index = {
                source_index: index for index, source_index in enumerate(selected_indices)
            }
            selected = frozenset(selected_indices)

            # getattr keeps typecheck green against mjbatch releases predating
            # the builder; capability probing already failed closed by here.
            builder = getattr(VariantPack, "builder")()
            collected: dict[int, dict[str, Any]] = {}
            # Pass two validates the authoritative full catalog against the
            # final canonical model and streams each selected variant into the
            # VariantPack builder, keeping one transient realization at a time.
            for variant, descriptor in enumerate(plan.variants):
                physics_spec, requested_options = compile_variant(descriptor)
                physics_model = physics_spec.compile()
                _validate_fixed_variant_model(
                    variant,
                    physics_model,
                    canonical_model,
                    plan.layout,
                    affected_geom_prefixes,
                )
                effective = mujoco_model_configuration(physics_model, mujoco)
                requested = dict(effective)
                requested.update(requested_options)
                report_fields.extend(
                    compare_configuration(
                        "mujoco",
                        requested,
                        effective,
                        source=f"Compiled fixed variant {descriptor.model_file}",
                        effective_source="Independent MuJoCo model used to construct VariantPack",
                        scope=ConfigurationScope(
                            env_ids=tuple(variant_env_ids[variant]),
                            variant=str(variant),
                        ),
                    ).fields
                )
                if variant in selected:
                    collected[variant] = {
                        "qpos0": np.array(physics_model.qpos0),
                        "terms": {
                            term: self._reset_term_default_from_model(term, physics_model)
                            for term in _MUJOCO_RESET_TERMS
                        },
                        "actuator_gainprm": np.asarray(
                            physics_model.actuator_gainprm, dtype=np.float64
                        ).copy(),
                        "actuator_biasprm": np.asarray(
                            physics_model.actuator_biasprm, dtype=np.float64
                        ).copy(),
                        "geom_names": _model_names(physics_model, "geom", physics_model.ngeom),
                    }
                    if plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT:
                        for body, simple in zip(physics_spec.bodies, canonical_simple, strict=True):
                            body.simple = bool(simple)
                        # The simple-flag hints alter the compiled snapshot, so
                        # the builder recompiles the mutated spec itself.
                        builder.add_variant(physics_spec)
                    else:
                        builder.add_variant(physics_spec, model=physics_model)
                del physics_spec, physics_model
            del canonical_model
            self._import_report = ImportReport("mujoco", tuple(report_fields))

            pack_canonical_variant = selected_indices[builder.canonical_index]
            pack_canonical_spec, _ = compile_variant(plan.variants[pack_canonical_variant])
            if plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT:
                if pack_canonical_variant != canonical_index:
                    raise AssertionError("canonical uniform variant was not retained")
                for body, simple in zip(pack_canonical_spec.bodies, canonical_simple, strict=True):
                    body.simple = bool(simple)
            pack = builder.build(pack_canonical_spec)
            del pack_canonical_spec
            default_qpos = np.stack([collected[variant]["qpos0"] for variant in selected_indices])
            default_tables = {
                term: tuple(collected[variant]["terms"][term] for variant in selected_indices)
                for term in _MUJOCO_RESET_TERMS
            }
            default_tables.update(
                {
                    "actuator_gainprm": tuple(
                        collected[variant]["actuator_gainprm"] for variant in selected_indices
                    ),
                    "actuator_biasprm": tuple(
                        collected[variant]["actuator_biasprm"] for variant in selected_indices
                    ),
                }
            )
            build = _FixedVariantBuild(
                plan=plan,
                executor_assignment=np.asarray(
                    [executor_index[int(variant)] for variant in plan.assignment],
                    dtype=np.int32,
                ),
                pack=pack,
                default_tables=MappingProxyType(default_tables),
                geom_names=tuple(collected[variant]["geom_names"] for variant in selected_indices),
                default_qpos=default_qpos,
            )
            return build, list(valid_bnames or [])
        finally:
            for path in reversed(temp_paths):
                remove_temporary_file(path)

    @staticmethod
    def _variant_source(descriptor: ModelSourceDescriptor) -> str:
        path = Path(descriptor.model_file)
        if not path.is_file():
            raise ValueError(f"fixed variant MJCF source does not exist: {descriptor.model_file}")
        return str(path.resolve())

    def _install_fixed_variant_plan(
        self,
        plan: FixedVariantPlan,
        *,
        affected_geom_prefixes: tuple[str, ...] | None = None,
    ) -> None:
        """Install immutable compiler-coherent identities during construction."""
        plan.validate(self._num_envs)
        if not self._supports_fixed_variant_executor():
            raise NotImplementedError(
                "MuJoCoBackend cannot realize the fixed variant plan: the mjbatch "
                "VariantPack API is unavailable"
            )

        build, valid_bnames = self._load_fixed_variant_build(
            plan, affected_geom_prefixes=affected_geom_prefixes
        )
        assignment = np.asarray(build.executor_assignment, dtype=np.int32)
        self._model = build.pack.model
        self._compiled_index = CompiledModelIndex.from_model(self._model)
        self._base_body_id = (
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, self._base_name)
            if self._base_name is not None
            else -1
        )
        self._push_body_id = self._resolve_push_body_id(self._model)
        self._push_body_force_slice = self._resolve_push_body_force_slice(self._push_body_id)
        self._pending_xfrc_applied = np.zeros(
            (self._num_envs, 6 * self._model.nbody), dtype=np.float64
        )

        if self.add_body_sensors:
            self._tracked_body_ids = [
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in valid_bnames
            ]
            missing = [
                name
                for name, body_id in zip(valid_bnames, self._tracked_body_ids, strict=True)
                if body_id < 0
            ]
            if missing:
                raise ValueError(
                    "Injected fixed-variant body sensors reference bodies missing "
                    f"from the canonical model: {missing}"
                )
            self._body_id_to_tracked_idx = np.full(self._model.nbody, -1, dtype=int)
            for idx, body_id in enumerate(self._tracked_body_ids):
                self._body_id_to_tracked_idx[body_id] = idx
        self._valid_bnames = valid_bnames

        self.nq = self._model.nq
        self.nv = self._model.nv
        self.nact = int(self._model.na)
        self._state_layout = _StateLayout.from_model(self._model)
        self._root_qpos_dim, self._root_qvel_dim = _root_state_dims(self._model)
        self._num_dof_pos = self.nq - self._root_qpos_dim
        self._num_dof_vel = self.nv - self._root_qvel_dim
        self._interval_root_velocity_qvel_ids = self._resolve_interval_root_velocity_qvel_ids()
        self._persistent_joint_f = np.zeros((self._num_envs, self.nv), dtype=np.float64)

        self._time_view = np.zeros((self._num_envs,), dtype=self._np_dtype)
        self._qpos_view = np.asarray(build.default_qpos[assignment], dtype=self._np_dtype).copy()
        self._qvel_view = np.zeros((self._num_envs, self.nv), dtype=self._np_dtype)
        self._sensor_data = np.zeros(
            (self._num_envs, self._model.nsensordata), dtype=self._np_dtype
        )
        self._rebuild_derived_views()
        self._base_body_mass = np.stack(build.default_tables[RESET_TERM_BODY_MASS])[
            assignment
        ].copy()
        self._base_body_ipos = np.stack(build.default_tables[RESET_TERM_BODY_IPOS])[
            assignment
        ].copy()
        self._fixed_variant_build = build

    def _resolve_push_body_id(self, model: mujoco.MjModel) -> int:
        body_name = self._push_body_name if self._push_body_name is not None else self._base_name
        if body_name is None:
            return -1
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Push body '{body_name}' not found in MuJoCo model")
        return int(body_id)

    def _resolve_push_body_force_slice(self, body_id: int) -> slice:
        if body_id < 0:
            return slice(0, 0)
        start = 6 * body_id
        return slice(start, start + 3)

    def _resolve_push_body_torque_slice(self, body_id: int) -> slice:
        if body_id < 0:
            return slice(0, 0)
        start = 6 * body_id
        return slice(start + 3, start + 6)

    @staticmethod
    def _validate_cpu_ids(cpu_ids: Optional[Sequence[int]]) -> tuple[int, ...] | None:
        """Cold-path structural validation for the optional worker CPU affinity.

        ``cpu_ids[i]`` pins pool worker thread ``i`` to one CPU, so its length
        also fixes ``nthread``. Platform/availability checks happen in mjbatch
        when the pool is created.
        """
        if cpu_ids is None:
            return None
        if isinstance(cpu_ids, (str, bytes)):
            raise TypeError("cpu_ids must be a sequence of integer CPU ids")
        entries = list(cpu_ids)
        if not entries:
            raise ValueError("cpu_ids must be non-empty")
        for cpu_id in entries:
            if isinstance(cpu_id, bool) or not isinstance(cpu_id, int) or cpu_id < 0:
                raise ValueError(f"cpu_ids entries must be non-negative integers, got {cpu_id!r}")
        ids = tuple(entries)
        if len(set(ids)) != len(ids):
            raise ValueError(f"cpu_ids entries must be unique, got {list(ids)!r}")
        return ids

    def _build_pool(self) -> mjbatch.Batch:
        """Construct a batch seeded with the current host state.

        Also used for the scanner's transient pre-materialize pool; only
        ``materialize`` re-points the backend's canonical views at the result.
        """
        kwargs: dict[str, Any] = {"num_threads": self._n_threads}
        if self._cpu_ids is not None:
            kwargs["cpu_ids"] = list(self._cpu_ids)
        if self._fixed_variant_build is None:
            batch = mjbatch.Batch(self._model, self._num_envs, forward=False, **kwargs)
        else:
            batch = mjbatch.Batch.from_variant_pack(
                self._fixed_variant_build.pack,
                self._num_envs,
                self._fixed_variant_build.executor_assignment,
                forward=False,
                **kwargs,
            )
            self._scatter_fixed_variant_defaults(batch)
        batch.bind("qpos", self._np_dtype)[:] = self._qpos_view
        batch.bind("qvel", self._np_dtype)[:] = self._qvel_view
        batch.forward()
        return batch

    def _scatter_fixed_variant_defaults(self, batch: mjbatch.Batch) -> None:
        """Seed every advertised reset field from the independent oracles."""
        build = self._fixed_variant_build
        assert build is not None
        assignment = np.asarray(build.executor_assignment, dtype=np.int64)
        direct_fields = {
            RESET_TERM_GRAVITY: "gravity",
            RESET_TERM_BODY_IQUAT: "body_iquat",
            RESET_TERM_BODY_INERTIA: "body_inertia",
            RESET_TERM_BODY_IPOS: "body_ipos",
            RESET_TERM_BODY_MASS: "body_mass",
            RESET_TERM_DOF_ARMATURE: "dof_armature",
            RESET_TERM_DOF_DAMPING: "dof_damping",
            RESET_TERM_DOF_FRICTIONLOSS: "dof_frictionloss",
            RESET_TERM_GEOM_FRICTION: "geom_friction",
            RESET_TERM_GEOM_SIZE: "geom_size",
            RESET_TERM_GEOM_SOLIMP: "geom_solimp",
            RESET_TERM_GEOM_SOLREF: "geom_solref",
        }
        pack_seeded_fields = {
            RESET_TERM_BODY_IPOS,
            RESET_TERM_BODY_IQUAT,
            RESET_TERM_BODY_INERTIA,
            RESET_TERM_BODY_MASS,
            RESET_TERM_GEOM_SIZE,
        }
        for term, field in direct_fields.items():
            if term in pack_seeded_fields:
                continue
            batch.expand(field)[:] = self.get_reset_term_default(term)
        batch.expand("actuator_gainprm")[:] = np.stack(build.default_tables["actuator_gainprm"])[
            assignment
        ]
        batch.expand("actuator_biasprm")[:] = np.stack(build.default_tables["actuator_biasprm"])[
            assignment
        ]
        batch.set_const()

    # ------------------------------------------------------------------ #
    # Properties                                                         #
    # ------------------------------------------------------------------ #

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self):
        return self._model

    # ------------------------------------------------------------------ #
    # Model properties                                                   #
    # ------------------------------------------------------------------ #

    @property
    def num_actuators(self) -> int:
        return int(self._model.nu)

    @property
    def num_dof_vel(self) -> int:
        return int(self._num_dof_vel)

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return np.array(self._model.actuator_ctrlrange, dtype=self._np_dtype)

    def get_actuator_names(self) -> tuple[str, ...]:
        return tuple(
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            or f"#{actuator_id}"
            for actuator_id in range(int(self._model.nu))
        )

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        supported_transmissions = {
            int(mujoco.mjtTrn.mjTRN_JOINT),
            int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
        }
        supported_joint_types = {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }
        names: list[str] = []
        for actuator_id in range(int(self._model.nu)):
            transmission = int(self._model.actuator_trntype[actuator_id])
            joint_id = int(self._model.actuator_trnid[actuator_id, 0])
            if transmission not in supported_transmissions or joint_id < 0:
                actuator_name = self.get_actuator_names()[actuator_id]
                raise NotImplementedError(
                    "backend 'mujoco' capability 'actuator target joint' requires "
                    f"a joint transmission; actuator '{actuator_name}' uses "
                    f"transmission type {transmission}"
                )
            if int(self._model.jnt_type[joint_id]) not in supported_joint_types:
                actuator_name = self.get_actuator_names()[actuator_id]
                raise NotImplementedError(
                    "backend 'mujoco' capability 'actuator target joint' requires "
                    f"a single-DoF joint; actuator '{actuator_name}' targets joint id {joint_id}"
                )
            joint_name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if not joint_name:
                raise NotImplementedError(
                    "backend 'mujoco' capability 'actuator target joint' requires named joints; "
                    f"actuator id {actuator_id} targets unnamed joint id {joint_id}"
                )
            names.append(joint_name)
        return tuple(names)

    def get_scene_model_file(self) -> str | None:
        return str(self.scene_model_file) if self.scene_model_file else None

    def get_scene_visual_model_file(self) -> str | None:
        return str(self.scene_visual_model_file) if self.scene_visual_model_file else None

    def get_terrain_spawn_data(self) -> TerrainSpawnData | None:
        return self._terrain_spawn_data

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        key_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_KEY, name)
        if key_id < 0:
            raise ValueError(f"Keyframe '{name}' not found in MuJoCo model")
        return np.array(self._model.key_qpos[key_id].copy(), dtype=self._np_dtype)

    def get_default_qpos(self) -> np.ndarray:
        if self._fixed_variant_build is not None:
            variant = int(self._fixed_variant_build.executor_assignment[0])
            return np.asarray(
                self._fixed_variant_build.default_qpos[variant], dtype=np.float64
            ).copy()
        return np.asarray(self._model.qpos0, dtype=np.float64).copy()

    def get_default_dof_pos(self) -> np.ndarray:
        if self._fixed_variant_build is not None:
            variant = int(self._fixed_variant_build.executor_assignment[0])
            return np.asarray(
                self._fixed_variant_build.default_qpos[variant][self._root_qpos_dim :],
                dtype=self._np_dtype,
            ).copy()
        return np.asarray(self._model.qpos0[self._root_qpos_dim :], dtype=self._np_dtype).copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros((self.nv,), dtype=self._np_dtype)

    def _host_get_state(
        self, fields: tuple[str, ...] | str | None = None
    ) -> Mapping[str, np.ndarray]:
        """Return detached full generalized-state snapshots.

        Complete MuJoCo qpos/qvel layouts already include every root and
        non-root joint.  Rebuilding them from base/dof getters would insert a
        virtual root when the first joint is not free and break ``set_state``
        and named-state index compatibility.
        """
        self._require_entity_healthy()
        requested = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        result: dict[str, np.ndarray] = {}
        if "qpos" in requested:
            result["qpos"] = self._qpos_view.copy()
        if "qvel" in requested:
            result["qvel"] = self._qvel_view.copy()
        if "ctrl" in requested:
            result["ctrl"] = (
                np.array(self._ctrl_view, dtype=self._np_dtype, copy=True)
                if self._pool is not None
                else self._entity_defaults["ctrl"].copy()
                if self._entity_layout is not None
                else np.zeros((self._num_envs, self._model.nu), dtype=self._np_dtype)
            )
        if "time" in requested:
            result["time"] = self._time_view.copy()
        unknown = set(requested) - {"qpos", "qvel", "ctrl", "time"}
        if unknown:
            raise KeyError(f"unknown {self.backend_type} state field(s): {sorted(unknown)}")
        return result

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.HOST_BRIDGE

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        dr = self.get_dr_capabilities()
        from unisim.backend.packed_reset import PACKED_RESET_MODEL_FIELDS

        packed_fields = frozenset(dr.supported_reset_terms & PACKED_RESET_MODEL_FIELDS)
        return TensorLifecycleCapabilities(
            execution=TensorExecution.HOST_BRIDGE,
            state_views=True,
            state_fields=frozenset({"qpos", "qvel", "ctrl", "time"}),
            sensor_views=True,
            stepping=True,
            generalized_force_injection=True,
            floating_root_servo=True,
            selected_reset=True,
            reset_randomization=bool(dr.supported_reset_terms),
            device_reset_randomization=bool(packed_fields),
            packed_reset=bool(packed_fields),
            packed_reset_fields=packed_fields,
            packed_reset_mocap=bool(packed_fields),
            fixed_variants=dr.supports_fixed_variants,
            packed_host_bridge=True,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.HOST_BRIDGE,
            stream_event_ownership=(
                "caller-stream-per-packed-boundary; stream synchronized at CPU bridge"
            ),
            torch_devices=("cpu", "cuda"),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            mask_selected_reset=True,
            mask_selected_reset_full_refresh=True,
            batched_body_pair_contacts=True,
        )

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self.nq, nv=self.nv)

    def bind_host_bridge_io(self, spec: TensorIOSpec) -> HostBridgeTransferPlan:
        """Compile persistent pinned staging and packed device layouts."""
        from .tensor_io import MuJoCoHostBridgeTransferPlan

        plan = MuJoCoHostBridgeTransferPlan(self, spec)
        self._host_bridge_plans.add(plan)
        return plan

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a device-composed transaction with one reset commit boundary."""
        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def bind_mocap_pose(self, body_name: str) -> MocapPoseBinding:
        """Bind one kinematic entity root's mocap pose on the cold path."""
        self._require_entity_healthy()
        layout = self._entity_layout
        pool = self._pool
        if layout is None or pool is None:
            raise NotImplementedError(
                "MuJoCo mocap pose binding requires a materialized entity scene"
            )
        body_id = int(self._compiled_index.body_id(body_name))
        try:
            entity_index = self._entity_root_ids.index(body_id)
        except ValueError as exc:
            raise ValueError(f"mocap body {body_name!r} is not an entity root") from exc
        mocap_id = self._entity_mocap_ids[entity_index]
        if layout.entities[entity_index].root_mode != "kinematic" or mocap_id < 0:
            raise ValueError(f"entity root {body_name!r} is not a mocap body")
        default = np.concatenate(
            (
                self._entity_defaults["mocap_pos"][0, mocap_id],
                self._entity_defaults["mocap_quat"][0, mocap_id],
            )
        )

        def reader() -> np.ndarray:
            return np.concatenate(
                (
                    self._entity_mocap_pos[:, mocap_id],
                    self._entity_mocap_quat[:, mocap_id],
                ),
                axis=1,
            )

        def writer(ids: np.ndarray, poses: np.ndarray) -> None:
            self._entity_mocap_pos[ids, mocap_id] = poses[:, :3]
            self._entity_mocap_quat[ids, mocap_id] = poses[:, 3:]
            pool.forward(np.sort(ids))
            self._tracked_body_state_dirty[ids] = False

        binding = MocapPoseBinding(
            backend_type=self.backend_type,
            body_name=body_name,
            num_envs=self._num_envs,
            default_pose=default,
            _reader=reader,
            _writer=writer,
        )
        self._mocap_pose_bindings[body_name] = binding
        return binding

    def set_mocap_pose_tensor(self, body_name: str, env_indices: Any, poses: Any) -> None:
        """Move one selected mocap write through the explicit host boundary."""
        import torch

        binding = self._mocap_pose_bindings.get(body_name)
        if binding is None:
            binding = self.bind_mocap_pose(body_name)
        if not isinstance(env_indices, torch.Tensor) or not isinstance(poses, torch.Tensor):
            raise TypeError("MuJoCo tensor mocap rows and poses must be torch.Tensor values")
        if env_indices.device.type == "cuda":
            torch.cuda.current_stream(env_indices.device).synchronize()
        binding.write(
            env_indices.detach().cpu().numpy(),
            poses.detach().cpu().numpy(),
        )

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        """Copy packed host state to an explicitly selected Torch device."""
        import torch

        self._require_entity_healthy()
        target = torch.device(device) if device is not None else torch.device("cpu")
        host_state = self._host_get_state(fields)
        result = {
            name: torch.from_numpy(np.ascontiguousarray(value)).to(
                target, non_blocking=bool(target.type == "cuda")
            )
            for name, value in host_state.items()
        }
        if target.type == "cuda":
            torch.cuda.current_stream(target).synchronize()
        return result

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Copy one named CPU sensor block to the selected Torch device."""
        import torch

        self._require_entity_healthy()
        target = torch.device(device) if device is not None else torch.device("cpu")
        derived = self._derived_deformable_sensor(name)
        if derived is not None:
            return derived.to(target)
        value = np.array(self._host_read_sensor(name), dtype=self._np_dtype, order="C", copy=True)
        result = torch.from_numpy(value).to(target, non_blocking=bool(target.type == "cuda"))
        if target.type == "cuda":
            torch.cuda.current_stream(target).synchronize()
        return result

    def bind_body_pair_contact_views(
        self, names: Sequence[str], device: Any | None = None
    ) -> BodyPairContactBatch:
        """Bind caller-ordered views over named native MuJoCo body-pair sensors."""
        import torch

        self._require_entity_healthy()
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError("MuJoCo body-pair contact names must be a sequence of strings")
        requested = tuple(names)
        if not requested or any(not isinstance(name, str) or not name for name in requested):
            raise TypeError("MuJoCo body-pair contact names must be non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError(f"MuJoCo body-pair contact names must be unique: {requested}")
        target = torch.device("cpu" if device is None else device)
        if target.type != "cpu":
            raise ValueError("MuJoCo body-pair contact views are CPU-resident")

        for name in requested:
            if name in self._body_pair_contact_plans:
                continue
            sensor_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sensor_id < 0:
                raise ValueError(f"MuJoCo body-pair contact sensor {name!r} was not found")
            intprm = np.asarray(self._model.sensor_intprm[sensor_id], dtype=np.int64)
            capacity = int(intprm[2])
            if (
                int(self._model.sensor_type[sensor_id]) != int(mujoco.mjtSensor.mjSENS_CONTACT)
                or int(self._model.sensor_objtype[sensor_id]) != int(mujoco.mjtObj.mjOBJ_BODY)
                or int(self._model.sensor_reftype[sensor_id]) != int(mujoco.mjtObj.mjOBJ_BODY)
                or int(intprm[0]) != 123
                or int(intprm[1]) != 0
                or capacity <= 0
                or int(self._model.sensor_dim[sensor_id]) != capacity * 14
            ):
                raise ValueError(
                    f"MuJoCo contact sensor {name!r} must be an ordered body pair with "
                    "data='found force dist pos normal tangent', reduce='none', and num > 0"
                )
            if int(self._model.sensor_objid[sensor_id]) == int(
                self._model.sensor_refid[sensor_id]
            ):
                raise ValueError(f"MuJoCo body-pair contact sensor {name!r} uses one body twice")
            self._body_pair_contact_plans[name] = _MuJoCoBodyPairContactPlan(
                sensor_adr=int(self._model.sensor_adr[sensor_id]),
                capacity=capacity,
            )

        cached = self._body_pair_contact_batches.get(requested)
        if cached is None:
            cached = BodyPairContactBatch(
                sensor_names=requested,
                active=torch.zeros((self._num_envs, len(requested)), dtype=torch.bool),
                count=torch.zeros((self._num_envs, len(requested)), dtype=torch.int32),
                position_w=torch.zeros((self._num_envs, len(requested), 3), dtype=torch.float32),
                force_w=torch.zeros((self._num_envs, len(requested), 3), dtype=torch.float32),
            )
            self._body_pair_contact_batches[requested] = cached
        self.refresh_body_pair_contact_views(requested)
        return cached

    def resolve_body_pair_contact_sensor_names(
        self, body_pairs: Sequence[tuple[str, str]]
    ) -> tuple[str, ...]:
        """Resolve ordered body pairs to authored full-record MuJoCo sensors."""
        self._require_entity_healthy()
        pairs = self._normalize_body_pair_contact_pairs(body_pairs)
        if not pairs:
            return ()
        sensor_type = int(mujoco.mjtSensor.mjSENS_CONTACT)
        body_type = int(mujoco.mjtObj.mjOBJ_BODY)
        candidates: dict[tuple[str, str], list[str]] = {}
        for sensor_id in range(int(self._model.nsensor)):
            intprm = np.asarray(self._model.sensor_intprm[sensor_id], dtype=np.int64)
            capacity = int(intprm[2])
            if (
                int(self._model.sensor_type[sensor_id]) != sensor_type
                or int(self._model.sensor_objtype[sensor_id]) != body_type
                or int(self._model.sensor_reftype[sensor_id]) != body_type
                or int(intprm[0]) != 123
                or int(intprm[1]) != 0
                or capacity <= 0
                or int(self._model.sensor_dim[sensor_id]) != capacity * 14
            ):
                continue
            body1_id = int(self._model.sensor_objid[sensor_id])
            body2_id = int(self._model.sensor_refid[sensor_id])
            body1 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, body1_id)
            body2 = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, body2_id)
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_id)
            if body1 and body2 and name:
                candidates.setdefault((str(body1), str(body2)), []).append(str(name))
        resolved: list[str] = []
        for pair in pairs:
            matches = candidates.get(pair, [])
            if len(matches) != 1:
                raise ValueError(
                    f"MuJoCo ordered body pair {pair!r} must have exactly one authored "
                    f"body-pair contact sensor with data='found force dist pos normal tangent', "
                    f"reduce='none', and num > 0; found {matches}"
                )
            resolved.append(matches[0])
        return tuple(resolved)

    def refresh_body_pair_contact_views(self, names: Sequence[str] | None = None) -> None:
        """Publish completed MuJoCo contact-sensor records into bound batches."""
        import torch

        self._require_entity_healthy()
        if names is not None:
            requested = tuple(names)
            unknown = tuple(name for name in requested if name not in self._body_pair_contact_plans)
            if unknown:
                raise ValueError(f"MuJoCo body-pair contact views are not bound: {unknown}")
        if not self._body_pair_contact_batches:
            return

        aggregates: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for batch in self._body_pair_contact_batches.values():
            for name in batch.sensor_names:
                if name in aggregates:
                    continue
                plan = self._body_pair_contact_plans[name]
                width = plan.capacity * 14
                sensor_values = self._sensor_data[
                    :, plan.sensor_adr : plan.sensor_adr + width
                ]
                slots = np.asarray(sensor_values, dtype=np.float64).reshape(
                    self._num_envs, plan.capacity, 14
                )
                aggregate = _aggregate_body_pair_contact_records(
                    slots[:, 0, 0],
                    slots[:, :, 1:],
                    plan.capacity,
                    sensor_name=name,
                )
                expected_found = np.where(
                    np.arange(plan.capacity, dtype=np.int32)[None, :] < aggregate[1][:, None],
                    aggregate[1][:, None],
                    0,
                )
                if not np.allclose(slots[:, :, 0], expected_found, rtol=0.0, atol=1e-5):
                    raise RuntimeError(
                        f"native contact sensor {name!r} returned inconsistent slot counts"
                    )
                aggregates[name] = aggregate

        for batch in self._body_pair_contact_batches.values():
            for slot, name in enumerate(batch.sensor_names):
                active, count, position, force = aggregates[name]
                batch.active[:, slot].copy_(torch.as_tensor(active))
                batch.count[:, slot].copy_(torch.as_tensor(count))
                batch.position_w[:, slot].copy_(torch.as_tensor(position))
                batch.force_w[:, slot].copy_(torch.as_tensor(force))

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

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        """Reset each world to its own fixed variant's compiler default."""
        self._require_entity_healthy()
        if self._entity_layout is not None:
            if self._pool is None:
                raise RuntimeError("reset requires a materialized MuJoCo backend")
            ids = selected_rows(
                (
                    np.arange(self._num_envs, dtype=np.int32)
                    if env_ids is None
                    else np.asarray(env_ids)
                ),
                self._num_envs,
            )
            self._randomize_floating_root_servos(ids)
            self._commit_state(
                StateCommitPlan(
                    rows=ids,
                    qpos=self._entity_defaults["qpos"][ids].copy(),
                    qvel=self._entity_defaults["qvel"][ids].copy(),
                    qpos_columns=tuple(range(self.nq)),
                    qvel_columns=tuple(range(self.nv)),
                    reset_world=True,
                    force_body_clear=tuple(range(self._model.nbody)),
                    defaults=tuple(
                        (name, self._entity_defaults[name][ids].copy())
                        for name in ("ctrl", "act", "time", "mocap_pos", "mocap_quat")
                    ),
                )
            )
            self._clear_body_pair_contact_views(ids)
            return
        if self._fixed_variant_build is None:
            ids = selected_rows(
                np.arange(self._num_envs, dtype=np.int32)
                if env_ids is None
                else np.asarray(env_ids),
                self._num_envs,
            )
            self._host_reset_default(ids)
            self._clear_body_pair_contact_views(ids)
            return
        ids = selected_rows(
            (np.arange(self.num_envs, dtype=np.int32) if env_ids is None else np.asarray(env_ids)),
            self._num_envs,
        )
        variants = np.asarray(self._fixed_variant_build.executor_assignment, dtype=np.int32)[ids]
        qpos = np.asarray(
            self._fixed_variant_build.default_qpos[variants], dtype=self._np_dtype
        ).copy()
        qvel = np.zeros((ids.size, self.nv), dtype=self._np_dtype)
        self._host_set_state(ids, qpos, qvel)
        self._clear_body_pair_contact_views(ids)

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if self._entity_layout is not None:
            entity_name, separator, local_name = str(root_body_name).partition("/")
            if separator:
                entity = self._entity_layout.get_entity(entity_name)
                if local_name == entity.root_body:
                    if entity.root_mode != "floating":
                        raise NotImplementedError(
                            f"portable entity {entity.name!r} has no floating root state"
                        )
                    return RootStateLayout(
                        tuple(entity.root_qpos_indices), tuple(entity.root_qvel_indices)
                    )
        qpos, qvel = self._compiled_index.free_root_layout(root_body_name)
        return RootStateLayout(qpos_indices=qpos, qvel_indices=qvel)

    def _resolve_interval_root_velocity_qvel_ids(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Bind the configured free root's qvel columns and quat qpos columns."""
        if self._base_name is None or self._base_body_id < 0:
            return None
        try:
            layout = self.get_root_state_layout(self._base_name)
        except (NotImplementedError, ValueError):
            return None
        qvel_ids = tuple(int(index) for index in layout.qvel_indices)
        quat_ids = tuple(int(index) for index in layout.qpos_indices[3:7])
        if len(qvel_ids) != 6 or qvel_ids != tuple(range(qvel_ids[0], qvel_ids[0] + 6)):
            return None
        if len(quat_ids) != 4 or quat_ids != tuple(range(quat_ids[0], quat_ids[0] + 4)):
            return None
        return qvel_ids, quat_ids

    def get_body_ids(self, names: "Sequence[str]") -> np.ndarray:
        ids: list[int] = []
        for name in names:
            try:
                bid = self._compiled_index.body_id(name)
            except ValueError as exc:
                raise ValueError(f"Body '{name}' not found in MuJoCo model") from exc
            ids.append(bid)
        return np.array(ids, dtype=np.int32)

    def get_body_root_ids(self) -> np.ndarray:
        """Return kinematic tree root body ID per body for link-velocity recovery."""
        return np.asarray(self._model.body_rootid, dtype=np.int32).copy()

    def get_geom_id(self, name: str) -> int:
        geom_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom_id < 0:
            raise ValueError(f"Geom '{name}' not found in MuJoCo model")
        return int(geom_id)

    def get_geom_size(self, name: str) -> np.ndarray:
        return np.asarray(self._model.geom_size[self.get_geom_id(name)], dtype=np.float64).copy()

    def bind_height_scanner(
        self,
        *,
        hfield_geom_id: int,
        offsets: np.ndarray,
        frame_body_id: int,
        alignment: str = "yaw",
        output: str = "height",
    ) -> HeightScanner:
        """Create a reusable height-field scanner on the init/cold path.

        The MuJoCo backend supports ``alignment="world"`` and
        ``alignment="yaw"`` (mjbatch rejects anything else) and only
        ``output="height"``: the sampled world z of the hfield surface.
        """
        offsets_np = np.ascontiguousarray(np.asarray(offsets, dtype=np.float64))
        if offsets_np.ndim != 2 or offsets_np.shape[1] != 2:
            raise ValueError(f"offsets must have shape (num_points, 2), got {offsets_np.shape}")
        if output != "height":
            raise ValueError(f"MuJoCoBackend only supports output='height', got {output!r}")

        return _MuJoCoHeightScanner(
            backend=self,
            hfield_geom_id=int(hfield_geom_id),
            offsets=offsets_np,
            frame_body_id=int(frame_body_id),
            alignment=alignment,
        )

    def get_body_subtree_ids(self, root_body_id: int) -> np.ndarray:
        subtree_ids = {int(root_body_id)}
        changed = True
        while changed:
            changed = False
            for body_id in range(self._model.nbody):
                parent_id = int(self._model.body_parentid[body_id])
                if body_id not in subtree_ids and parent_id in subtree_ids:
                    subtree_ids.add(body_id)
                    changed = True
        return np.asarray(sorted(subtree_ids), dtype=np.int32)

    def get_geom_names(self) -> tuple[str, ...]:
        return tuple(
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            for geom_id in range(self._model.ngeom)
        )

    def get_geom_body_ids(self) -> np.ndarray:
        return np.asarray(self._model.geom_bodyid, dtype=np.int32).copy()

    def get_geom_contact_masks(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self._model.geom_contype, dtype=np.int32).copy(),
            np.asarray(self._model.geom_conaffinity, dtype=np.int32).copy(),
        )

    def get_geom_friction(self) -> np.ndarray:
        return np.asarray(self._model.geom_friction, dtype=np.float64).copy()

    def get_gravity(self) -> np.ndarray:
        return np.asarray(self._model.opt.gravity, dtype=np.float64).copy()

    def get_body_mass(self) -> np.ndarray:
        return np.asarray(self._model.body_mass, dtype=np.float64).copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if env_ids is None:
            return np.asarray(self._model.body_ipos, dtype=np.float64).copy()
        ids = self._validate_env_ids(env_ids)
        if self._pool is None:
            # No reset can have run before materialize, so the current values
            # are the (variant-aware) default rows.
            return np.asarray(self._base_body_ipos[ids], dtype=np.float64)
        return np.asarray(self._pool.expand("body_ipos"), dtype=np.float64)[ids]

    def get_dof_armature(self) -> np.ndarray:
        return np.asarray(self._model.dof_armature, dtype=np.float64).copy()

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        return self.get_body_ids(names)

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        ids: list[int] = []
        for name in names:
            sid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, name)
            if sid < 0:
                raise ValueError(f"Site '{name}' not found in MuJoCo model")
            ids.append(sid)
        return np.array(ids, dtype=np.int32)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        indices: list[int] = []
        for name in names:
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' not found in MuJoCo model")
            indices.append(int(self._model.jnt_dofadr[jid]))
        return np.array(indices, dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        indices: list[int] = []
        single_dof_types = {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }
        for name in names:
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' not found in MuJoCo model")
            if int(self._model.jnt_type[jid]) not in single_dof_types:
                raise ValueError(f"Joint '{name}' is not a single-DoF joint")
            indices.append(int(self._model.jnt_qposadr[jid]) - self._root_qpos_dim)
        return np.array(indices, dtype=np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        return self.get_joint_dof_indices(names) - self._root_qvel_dim

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        self.get_joint_dof_pos_indices(names)  # Retain the existing scalar-only selector contract.
        return np.asarray(self._compiled_index.joint_qpos_indices(names), dtype=np.int32)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        self.get_joint_dof_vel_indices(names)
        return np.asarray(self._compiled_index.joint_qvel_indices(names), dtype=np.int32)

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        if names is None:
            jnt_range = self._model.jnt_range
            mask = self._model.jnt_type != int(mujoco.mjtJoint.mjJNT_FREE)
            return np.array(jnt_range[mask], dtype=self._np_dtype)

        single_dof_types = {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }
        ranges: list[tuple[float, float]] = []
        for name in names:
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"Joint '{name}' not found in MuJoCo model")
            joint_type = int(self._model.jnt_type[jid])
            if joint_type not in single_dof_types:
                raise ValueError(f"Joint '{name}' is not a hinge or slide joint")
            if not bool(self._model.jnt_limited[jid]):
                ranges.append((-np.inf, np.inf))
            else:
                ranges.append(
                    (float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1]))
                )
        return np.asarray(ranges, dtype=self._np_dtype).reshape(len(ranges), 2)

    # ------------------------------------------------------------------ #
    # Simulation control                                                 #
    # ------------------------------------------------------------------ #

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict | None:
        self._require_entity_healthy()
        if self._entity_layout is None:
            return self._step_native(ctrl, nsteps)
        if self._pool is None:
            raise RuntimeError("step requires a materialized MuJoCo backend")
        controls = np.asarray(ctrl)
        if controls.shape != (self._num_envs, self._model.nu) or not np.isfinite(controls).all():
            raise ValueError("ctrl must contain finite (num_envs, num_actuators) values")
        if isinstance(nsteps, bool) or not isinstance(nsteps, (int, np.integer)) or nsteps <= 0:
            raise ValueError("nsteps must be a positive integer")
        try:
            return self._step_native(ctrl, int(nsteps))
        except BaseException:
            self._entity_faulted = True
            raise

    def set_generalized_force_tensor(
        self,
        *,
        joint_f: Any | None = None,
        body_f: Any | None = None,
    ) -> None:
        """Set persistent public-qvel-order generalized forces on the host bridge.

        Free-joint columns are dual to public qvel: world force at the body
        origin followed by body-frame torque. MuJoCo consumes the same native
        coordinates through ``qfrc_applied``. The adapter-owned copy restores
        that channel after native resets. Persistent ``body_f`` is not
        implemented; the existing one-shot interval wrench remains separate.
        """
        import torch

        self._require_entity_healthy()
        self._reject_wrench_write_inside_pre_step_control("set_generalized_force_tensor")
        if joint_f is None and body_f is None:
            raise ValueError("MuJoCo generalized-force injection requires joint_f or body_f")
        if body_f is not None:
            raise NotImplementedError(
                "MuJoCo persistent generalized-force injection supports joint_f only; "
                "body_f is not implemented"
            )
        assert joint_f is not None
        if not isinstance(joint_f, torch.Tensor):
            raise TypeError("MuJoCo tensor joint_f must be a torch.Tensor")
        expected = (self._num_envs, self.nv)
        if tuple(joint_f.shape) != expected:
            raise ValueError(
                f"MuJoCo tensor joint_f must have shape {expected}, got {tuple(joint_f.shape)}"
            )
        if joint_f.dtype != torch.float32 or not bool(joint_f.is_contiguous()):
            raise TypeError("MuJoCo tensor joint_f must be contiguous float32")
        validate_torch_device(
            self.get_tensor_capabilities().torch_devices,
            joint_f.device,
            label="MuJoCo tensor joint_f",
        )
        if not bool(torch.isfinite(joint_f).all()):
            raise ValueError("MuJoCo tensor joint_f must contain finite values")
        if joint_f.is_cuda:
            torch.cuda.current_stream(joint_f.device).synchronize()
        values = joint_f.detach().cpu().numpy()
        self._persistent_joint_f[:] = values
        if self._pool is not None:
            self._entity_qfrc_view[:] = self._persistent_joint_f

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
        """Bridge an accelerator control tensor to CPU physics."""
        import torch

        self._require_entity_healthy()
        if self._pre_step_control_fn is not None:
            raise NotImplementedError(
                "MuJoCo tensor stepping does not support host pre-step control callbacks"
            )
        expected = (self._num_envs, self.num_actuators)
        if not isinstance(ctrl, torch.Tensor) or tuple(ctrl.shape) != expected:
            raise ValueError(f"MuJoCo tensor ctrl must have shape {expected}")
        if ctrl.dtype != torch.float32 or not bool(ctrl.is_contiguous()):
            raise TypeError("MuJoCo tensor ctrl must be contiguous float32")
        if not bool(torch.isfinite(ctrl).all()):
            raise ValueError("MuJoCo tensor ctrl must contain finite values")
        t0 = time.perf_counter()
        if ctrl.is_cuda:
            torch.cuda.current_stream(ctrl.device).synchronize()
        ctrl_host = ctrl.detach().cpu().numpy()
        d2h_ms = (time.perf_counter() - t0) * 1000.0
        result = self._host_step(ctrl_host, nsteps)
        if result is None:
            result = {}
        timing = dict(result.get("timing", {}))
        timing["tensor_control_d2h_ms"] = d2h_ms
        # Synchronous host bridge: the CPU boundary is already complete on
        # return, so it emits no completion receipt (async step receipts only).
        return {"timing": timing}

    def _require_euler_for_pre_step_sensor_copyout(self) -> None:
        if self._model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER:
            return
        integrator = mujoco.mjtIntegrator(self._model.opt.integrator).name
        raise ValueError(
            "MuJoCo host pre-step control with tracked-body refresh requires the Euler "
            "integrator for substep_sensor_copyout "
            f"(got {integrator}); set refresh_pre_step_body_state=False for "
            "generalized-state-only callbacks"
        )

    def set_pre_step_control(self, fn: PreStepControlFn | None) -> None:
        if (
            fn is not None
            and self._refresh_pre_step_body_state
            and self._tracked_sensor_copyout_range is not None
        ):
            self._require_euler_for_pre_step_sensor_copyout()
        super().set_pre_step_control(fn)

    def configure_floating_root_servo(self, config: FloatingRootServoConfig) -> None:
        self._require_entity_healthy()
        if not isinstance(config, FloatingRootServoConfig):
            raise TypeError("config must be a FloatingRootServoConfig")
        if config.body_name in self._floating_root_servos:
            raise ValueError(f"floating-root servo {config.body_name!r} is already declared")
        body_id, qpos_ids, qvel_ids, initial_pose = resolve_floating_root_servo_layout(
            self,
            config.body_name,
            self._qpos_view,
            model=self._model,
            entity_layout=self._entity_layout,
        )
        servo = FloatingRootServo(
            config,
            num_envs=self._num_envs,
            body_id=body_id,
            qpos_indices=qpos_ids,
            qvel_indices=qvel_ids,
            initial_pose=initial_pose,
            dtype=self._np_dtype,
        )
        if self._pool is not None:
            # Kept expanded for the native servo for the same reason as at
            # construction; the expanded view itself is not read here.
            self._pool.expand("body_ipos")
            self._declare_native_floating_root_servo(self._pool, servo)
        self._floating_root_servos[config.body_name] = servo

    def _declare_native_floating_root_servo(
        self, batch: mjbatch.Batch, servo: FloatingRootServo
    ) -> None:
        # mjbatch 0.3.4 evaluates the declared servo in its workers before
        # every substep (#587), so nsteps=k stays one batch dispatch with no
        # Python callback and no integrator restriction.  The NumPy
        # FloatingRootServo stays the owner of the host-side state (validation,
        # selected-row writes, reset randomization, wrench readback) and the
        # reference control law; its gains and target are mirrored into the
        # native views on every write.
        native = batch.floating_root_servo(
            body=servo.body_id,
            qpos=servo.qpos_indices,
            qvel=servo.qvel_indices,
            max_force=servo.config.max_force,
            max_torque=servo.config.max_torque,
        )
        native.gains[:] = servo.gains
        native.target[:] = servo.target
        self._native_floating_root_servos[servo.body_name] = native

    def _floating_root_servo(self, body_name: str) -> FloatingRootServo:
        try:
            return self._floating_root_servos[body_name]
        except KeyError:
            raise ValueError(f"floating-root servo {body_name!r} is not declared") from None

    def set_floating_root_servo_target(
        self, body_name: str, pose: Any, env_ids: Any = None
    ) -> None:
        servo = self._floating_root_servo(body_name)
        rows = selected_servo_rows(env_ids, self._num_envs)
        servo.set_target(rows, pose)
        native = self._native_floating_root_servos.get(body_name)
        if native is not None:
            native.target[rows] = servo.target[rows]

    def set_floating_root_servo_gains(
        self,
        body_name: str,
        *,
        kp_t: Any = None,
        kd_t: Any = None,
        kp_r: Any = None,
        kd_r: Any = None,
        env_ids: Any = None,
    ) -> None:
        servo = self._floating_root_servo(body_name)
        rows = selected_servo_rows(env_ids, self._num_envs)
        values = {
            name: value
            for name, value in zip(FLOATING_ROOT_SERVO_GAINS, (kp_t, kd_t, kp_r, kd_r), strict=True)
            if value is not None
        }
        if not values:
            raise ValueError("floating-root servo gain write requires at least one gain")
        servo.set_gains(rows, values)
        native = self._native_floating_root_servos.get(body_name)
        if native is not None:
            native.gains[rows] = servo.gains[rows]

    def get_floating_root_servo_gains(self, body_name: str) -> FloatingRootServoGainBatch:
        return self._floating_root_servo(body_name).gain_batch()

    def get_floating_root_servo_wrench(self, body_name: str) -> FloatingRootServoWrench:
        return self._floating_root_servo(body_name).wrench()

    def _randomize_floating_root_servos(self, rows: np.ndarray) -> None:
        for servo in self._floating_root_servos.values():
            servo.randomize(rows)
            native = self._native_floating_root_servos.get(servo.body_name)
            if native is not None:
                native.gains[rows] = servo.gains[rows]

    def _sync_floating_root_servo_wrenches(self) -> None:
        """Publish the last substep's native servo wrenches for readback."""
        for body_name, servo in self._floating_root_servos.items():
            native = self._native_floating_root_servos.get(body_name)
            if native is None:
                continue
            servo.applied_force[:] = native.force
            servo.applied_torque[:] = native.torque

    def _step_native(self, ctrl: np.ndarray, nsteps: int = 1) -> dict | None:
        """Step all envs with a constant control (zero-order hold).

        ``ctrl`` and ``xfrc_applied`` persist across the ``nsteps`` substeps
        inside the batch (mj_step never clears them), which is numerically
        identical to broadcasting the same trajectory the whole way through.
        Declared floating-root servos run natively inside the same dispatch.
        """
        self._require_entity_healthy()
        if self._pre_step_control_fn is not None:
            return self._step_with_pre_step_control(ctrl, nsteps)

        t0 = time.perf_counter()
        self._ctrl_view[:] = ctrl
        # Obligation 1: xfrc_applied is batch-persistent state, so the staged
        # wrench is written absolutely every step — an idle step writes zeros.
        self._xfrc_view.reshape(self._num_envs, -1)[:] = self._pending_xfrc_applied
        set_ctrl_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._pool.step(nstep=nsteps)  # type: ignore[union-attr]
        self._publish_deformables()
        self._sync_sensor_mirror()
        self._sync_floating_root_servo_wrenches()
        physics_ms = (time.perf_counter() - t0) * 1000.0
        self._pending_xfrc_applied.fill(0.0)
        self._tracked_body_state_dirty.fill(bool(self._tracked_sensor_slices))

        return {
            "timing": {
                "set_ctrl_ms": set_ctrl_ms,
                "physics_ms": physics_ms,
                "refresh_cache_ms": 0.0,
            }
        }

    def _step_with_pre_step_control(
        self, ctrl: np.ndarray, nsteps: int
    ) -> dict[str, dict[str, float]]:
        # The upstream pre-step control hook recomputes the Manager-Based
        # action before every substep through mjbatch's per-substep Python
        # callback (#1259 M1b). Only host callbacks pass through here:
        # declared floating-root servos run natively in the executor's
        # workers (#587), after the callback and from the state it left, so
        # they are not applied in this callback. Joint state comes from the
        # callback's state rows, and the tracked world-frame sensor views are
        # refreshed by the executor's split-substep copyout at every substep
        # boundary (including substep 0) at memcpy cost. xfrc_applied is
        # recomposed and written absolutely before every substep as the sum
        # of the staged interval wrench and the callback's dynamic wrench.
        set_ctrl_ms = 0.0
        refresh_cache_ms = 0.0
        layout = self._state_layout
        sensor_copyout = (
            self._tracked_sensor_copyout_range if self._refresh_pre_step_body_state else None
        )
        if sensor_copyout is not None:
            self._require_euler_for_pre_step_sensor_copyout()

        def _callback(k, state_view, ctrl_view, sensor_view=None) -> None:
            nonlocal set_ctrl_ms, refresh_cache_ms
            if k > 0:
                # k == 0 receives the state from before the call, which is
                # exactly what the bound views already hold.  At k > 0 the
                # callback receives full-width (num_sims, ...) rows even for
                # an ids subset, so the views can be refreshed wholesale.
                t0 = time.perf_counter()
                self._qpos_view[:] = state_view[:, layout.qpos]
                self._qvel_view[:] = state_view[:, layout.qvel]
                if self.nact:
                    self._act_view[:] = state_view[:, layout.act]
                refresh_cache_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            output = self._convert_pre_step_control(ctrl)
            ctrl_view[:] = output.ctrl
            # Absolute per-substep wrench write: fixed interval wrench + this
            # substep's dynamic callback wrench.  A substep whose callback
            # returns no wrench applies the fixed part alone, so dynamic
            # wrenches never leak across substeps of one call.
            xfrc_view = self._xfrc_view.reshape(self._num_envs, -1)
            xfrc_view[:] = self._pending_xfrc_applied
            if output.force is not None or output.torque is not None:
                for body_offset, body_id in enumerate(np.asarray(output.body_ids)):
                    if output.force is not None:
                        xfrc_view[:, self._resolve_push_body_force_slice(int(body_id))] += (
                            output.force[:, body_offset, :]
                        )
                    if output.torque is not None:
                        xfrc_view[:, self._resolve_push_body_torque_slice(int(body_id))] += (
                            output.torque[:, body_offset, :]
                        )
            set_ctrl_ms += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._pre_step_control_active = True
        try:
            if sensor_copyout is None:
                self._pool.step(  # type: ignore[union-attr]
                    nstep=nsteps,
                    callback=_callback,
                    substep_sensor_copyout=None,
                )
            else:
                # Split copyout can reuse stale converted state rows after two
                # substeps. A separate dispatch keeps each callback on the
                # just-completed native state for every configured public dtype.
                for _ in range(nsteps):
                    self._pool.step(  # type: ignore[union-attr]
                        nstep=1,
                        callback=_callback,
                        substep_sensor_copyout=sensor_copyout,
                    )
            self._sync_sensor_mirror()
            self._sync_floating_root_servo_wrenches()
        finally:
            self._pre_step_control_active = False
            self._tracked_body_state_dirty.fill(bool(self._tracked_sensor_slices))
            # Consume both wrench channels even when a callback interrupts the
            # call after completed physical substeps. Do not forward/re-solve.
            self._pending_xfrc_applied.fill(0.0)
            self._xfrc_view.fill(0.0)
        physics_ms = (time.perf_counter() - t0) * 1000.0 - set_ctrl_ms - refresh_cache_ms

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
                "MuJoCo reset randomization must be a TensorResetRandomizationPayload or None"
            )
        if randomization.is_empty():
            return {}
        validate_tensor_reset_payload(randomization, allow_actuator_gain_masks=True)
        first = getattr(randomization, sorted(randomization.requested_fields())[0])
        validate_tensor_reset_payload(
            randomization, device=first.device, allow_actuator_gain_masks=True
        )
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(
                f"MuJoCo reset randomization does not support terms: {sorted(unsupported)}"
            )
        return reset_payload_to_host_dict(randomization)

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        # Capability preflight remains before state/runtime access, including
        # the historical unbound-method diagnostic used by optional adapters.
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "MuJoCo reset randomization must be a TensorResetRandomizationPayload or None"
                )
            if not randomization.is_empty():
                unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
                    randomization.requested_terms()
                )
                if unsupported:
                    raise NotImplementedError(
                        f"MuJoCo reset randomization does not support terms: {sorted(unsupported)}"
                    )
        host_randomization = self._host_reset_randomization_dict(randomization)
        self._require_entity_healthy()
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
        rows = selected_rows(env_indices, self._num_envs)
        positions = state_values(qpos, (rows.size, self.nq), self._np_dtype, "qpos")
        velocities = state_values(qvel, (rows.size, self.nv), self._np_dtype, "qvel")
        writes = self._prepare_reset_randomization(host_randomization, rows)
        self._randomize_floating_root_servos(rows)
        if not rows.size:
            return {"timing": timing}
        timing["set_state_qpos_convert_ms"] = (time.perf_counter() - outer_t0) * 1000.0
        start = time.perf_counter()
        model_update = self._commit_state(
            StateCommitPlan(
                rows=rows,
                qpos=positions,
                qvel=velocities,
                qpos_columns=tuple(range(self.nq)),
                qvel_columns=tuple(range(self.nv)),
                reset_world=True,
                model_writes=writes,
                force_body_clear=tuple(range(self._model.nbody)),
            )
        )
        timing["set_state_pool_reset_ms"] = (time.perf_counter() - start) * 1000.0
        timing["set_state_reset_rand_ms"] = model_update * 1000.0
        return {"timing": timing}

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        """Bridge selected accelerator reset state to CPU physics."""
        import torch

        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "MuJoCo tensor reset randomization must be a "
                    "TensorResetRandomizationPayload or None"
                )
            payload_device = env_indices.device if hasattr(env_indices, "device") else None
            for field in randomization.requested_terms():
                value = getattr(randomization, field)
                if not isinstance(value, torch.Tensor):
                    raise TypeError(f"MuJoCo tensor reset {field} must be a torch.Tensor")
                if payload_device is not None and value.device != payload_device:
                    raise ValueError("MuJoCo tensor reset values must share one device")
        values = {"env_indices": env_indices, "qpos": qpos, "qvel": qvel}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"MuJoCo tensor {name} must be a torch.Tensor")
            if not bool(value.is_contiguous()):
                raise ValueError(f"MuJoCo tensor {name} must be contiguous")
        if env_indices.ndim != 1 or env_indices.dtype != torch.int64:
            raise TypeError("MuJoCo tensor env_indices must be a contiguous 1-D int64 tensor")
        expected = (env_indices.shape[0], self.nq, self.nv)
        if tuple(qpos.shape) != expected[:2]:
            raise ValueError(f"MuJoCo tensor qpos must have shape {expected[:2]}")
        if tuple(qvel.shape) != (expected[0], expected[2]):
            raise ValueError(f"MuJoCo tensor qvel must have shape {(expected[0], expected[2])}")
        if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
            raise TypeError("MuJoCo tensor qpos and qvel must be float32")
        if not bool(torch.isfinite(qpos).all()) or not bool(torch.isfinite(qvel).all()):
            raise ValueError("MuJoCo tensor qpos and qvel must contain finite values")
        source_device = env_indices.device
        if qpos.device != source_device or qvel.device != source_device:
            raise ValueError("MuJoCo reset tensors must share one device")
        if env_indices.shape[0] == 0:
            rows = env_indices.detach().cpu().numpy()
            return self._host_set_state(
                rows, qpos[:0].cpu().numpy(), qvel[:0].cpu().numpy(), randomization
            )
        if source_device.type == "cuda":
            torch.cuda.current_stream(source_device).synchronize()
        sorted_rows = env_indices.sort().values
        in_range = (sorted_rows[0] >= 0) & (sorted_rows[-1] < self._num_envs)
        unique = (sorted_rows[1:] != sorted_rows[:-1]).all()
        valid = in_range if env_indices.shape[0] < 2 else in_range & unique
        if not bool(valid.item()):
            raise ValueError(
                f"MuJoCo tensor env_indices must contain unique values in [0, {self._num_envs})"
            )
        rows = env_indices.detach().cpu().numpy()
        positions = qpos.detach().cpu().numpy()
        velocities = qvel.detach().cpu().numpy()
        return self._host_set_state(rows, positions, velocities, randomization)

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict | None:
        """Commit full-width tensors selected by a backend-owned bool mask."""
        import torch

        self._require_entity_healthy()
        if not isinstance(full_refresh, bool):
            raise TypeError("full_refresh must be bool")

        values = {"reset_mask": reset_mask, "qpos": qpos, "qvel": qvel}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"MuJoCo tensor mask {name} must be a torch.Tensor")
            if not bool(value.is_contiguous()):
                raise ValueError(f"MuJoCo tensor mask {name} must be contiguous")
        if reset_mask.ndim != 1 or reset_mask.dtype != torch.bool:
            raise TypeError("MuJoCo tensor reset_mask must be a contiguous 1-D bool tensor")
        if tuple(reset_mask.shape) != (self._num_envs,):
            raise ValueError(f"MuJoCo tensor reset_mask must have shape {(self._num_envs,)}")
        if tuple(qpos.shape) != (self._num_envs, self.nq):
            raise ValueError(f"MuJoCo tensor qpos must have shape {(self._num_envs, self.nq)}")
        if tuple(qvel.shape) != (self._num_envs, self.nv):
            raise ValueError(f"MuJoCo tensor qvel must have shape {(self._num_envs, self.nv)}")
        if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
            raise TypeError("MuJoCo tensor qpos and qvel must be float32")
        source_device = reset_mask.device
        if qpos.device != source_device or qvel.device != source_device:
            raise ValueError("MuJoCo tensor mask reset tensors must share one device")
        if not bool(torch.isfinite(qpos).all()) or not bool(torch.isfinite(qvel).all()):
            raise ValueError("MuJoCo tensor qpos and qvel must contain finite values")

        capabilities = self.get_tensor_capabilities()
        current_device = torch.cuda.current_device() if source_device.type == "cuda" else None
        validate_torch_device(
            capabilities.torch_devices,
            source_device,
            current_device=current_device,
            label="MuJoCo tensor mask reset",
        )
        started = time.perf_counter()
        if source_device.type == "cuda":
            torch.cuda.current_stream(source_device).synchronize()

        # The public carrier remains a full-width mask. MuJoCo's CPU executor
        # owns this bounded compaction and the explicit accelerator-to-host leg.
        selected_rows_tensor = torch.nonzero(reset_mask, as_tuple=False).flatten()
        rows = selected_rows_tensor.detach().cpu().numpy().astype(np.int64, copy=False)
        selected_randomization: TensorResetRandomizationPayload | None = None
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "MuJoCo tensor mask reset randomization must be a "
                    "TensorResetRandomizationPayload or None"
                )
            validate_tensor_reset_payload(
                randomization,
                device=source_device,
                allow_actuator_gain_masks=True,
            )
            # Numeric tables follow selected rows; actuator-column masks remain
            # full-model one-dimensional selectors on the source device.
            selected_values = {
                field: getattr(randomization, field).index_select(0, selected_rows_tensor)
                for field in randomization.requested_terms()
            }
            for field in ("kp_mask", "kd_mask"):
                value = getattr(randomization, field)
                if value is not None:
                    selected_values[field] = value
            selected_randomization = TensorResetRandomizationPayload(**selected_values)
        timing: dict[str, float] = {
            "set_state_tensor_mask_ms": (time.perf_counter() - started) * 1000.0,
            "set_state_tensor_commit_forward_ms": 0.0,
            "set_state_tensor_host_cache_refresh_ms": 0.0,
            "set_state_tensor_model_update_ms": 0.0,
        }
        if rows.size:
            packed = (
                torch.cat(
                    (
                        qpos.index_select(0, selected_rows_tensor),
                        qvel.index_select(0, selected_rows_tensor),
                    ),
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            positions = np.ascontiguousarray(packed[:, : self.nq])
            velocities = np.ascontiguousarray(packed[:, self.nq :])
            result = self._host_set_state(rows, positions, velocities, selected_randomization)
            for plan in tuple(self._host_bridge_plans):
                if not getattr(plan, "_closed", True):
                    plan._publish_mask_reset_rows(selected_rows_tensor, rows)
            if result is None:
                result = {}
            timing.update(result.get("timing", {}))
            timing["set_state_tensor_mask_ms"] = (time.perf_counter() - started) * 1000.0
            if selected_randomization is not None:
                timing["set_state_tensor_model_update_ms"] = timing.get(
                    "set_state_reset_rand_ms", 0.0
                )
        if full_refresh:
            refresh_started = time.perf_counter()
            pool = self._pool
            if pool is None:
                raise RuntimeError("full refresh requires a materialized MuJoCo backend")
            pool.forward()
            self._tracked_body_state_dirty.fill(False)
            timing["set_state_tensor_commit_forward_ms"] = (
                time.perf_counter() - refresh_started
            ) * 1000.0
        return {"timing": timing}

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        # Device-resident payloads cross to host NumPy at the private boundary.
        interval_terms = frozenset(
            {INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE}
            | ({INTERVAL_TERM_PUSH} if self._push_body_id >= 0 else set())
            | (
                {
                    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                }
                if self._interval_root_velocity_qvel_ids is not None
                else set()
            )
        )
        return DomainRandomizationCapabilities(
            supported_reset_terms=_MUJOCO_RESET_TERMS,
            supports_fixed_variants=self._supports_fixed_variant_executor(),
            supported_fixed_variant_layouts=(
                frozenset(
                    {FixedVariantLayout.SAME_LAYOUT, FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT}
                )
                if self._supports_fixed_variant_executor()
                else frozenset()
            ),
            supports_per_env_playback=self._fixed_variant_build is not None,
            supported_interval_terms=interval_terms,
            supports_actuator_gain_masks=True,
        )

    @staticmethod
    def _supports_fixed_variant_executor() -> bool:
        pack_type = getattr(mjbatch, "VariantPack", None)
        return (
            pack_type is not None
            and hasattr(mjbatch.Batch, "from_variant_pack")
            and hasattr(pack_type, "builder")
        )

    @staticmethod
    def _reset_term_default_from_model(term: str, model: mujoco.MjModel) -> np.ndarray:
        if term == RESET_TERM_BASE_COM:
            return np.zeros((3,), dtype=np.float64)
        if term == RESET_TERM_BASE_MASS:
            # Delta-term baselines are zeros shaped so the packed composer can
            # broadcast them per environment (canonical tail rank 0).
            return np.zeros((), dtype=np.float64)
        if term == RESET_TERM_GRAVITY:
            return np.asarray(model.opt.gravity, dtype=np.float64).copy()
        if term == RESET_TERM_BODY_IQUAT:
            return np.asarray(model.body_iquat, dtype=np.float64).copy()
        if term == RESET_TERM_BODY_INERTIA:
            return np.asarray(model.body_inertia, dtype=np.float64).copy()
        if term == RESET_TERM_BODY_IPOS:
            return np.asarray(model.body_ipos, dtype=np.float64).copy()
        if term == RESET_TERM_BODY_MASS:
            return np.asarray(model.body_mass, dtype=np.float64).copy()
        if term == RESET_TERM_DOF_ARMATURE:
            return np.asarray(model.dof_armature, dtype=np.float64).copy()
        if term == RESET_TERM_DOF_DAMPING:
            return np.asarray(model.dof_damping, dtype=np.float64).copy()
        if term == RESET_TERM_DOF_FRICTIONLOSS:
            return np.asarray(model.dof_frictionloss, dtype=np.float64).copy()
        if term == RESET_TERM_GEOM_FRICTION:
            return np.asarray(model.geom_friction, dtype=np.float64).copy()
        if term == RESET_TERM_GEOM_SIZE:
            return np.asarray(model.geom_size, dtype=np.float64).copy()
        if term == RESET_TERM_GEOM_SOLIMP:
            return np.asarray(model.geom_solimp, dtype=np.float64).copy()
        if term == RESET_TERM_GEOM_SOLREF:
            return np.asarray(model.geom_solref, dtype=np.float64).copy()
        if term == RESET_TERM_KP:
            return np.asarray(model.actuator_gainprm[:, 0], dtype=np.float64).copy()
        if term == RESET_TERM_KD:
            return np.asarray(-model.actuator_biasprm[:, 2], dtype=np.float64).copy()
        raise AssertionError(f"missing default mapping for reset term {term!r}")

    def _reset_term_default_from_pool(self, term: str) -> np.ndarray:
        """Read live committed per-environment values from the materialized pool."""
        pool = self._pool
        assert pool is not None
        if term == RESET_TERM_KP:
            return np.array(pool.expand("actuator_gainprm")[:, :, 0], dtype=np.float64)
        if term == RESET_TERM_KD:
            return np.array(-pool.expand("actuator_biasprm")[:, :, 2], dtype=np.float64)
        field = {
            RESET_TERM_GRAVITY: "gravity",
            RESET_TERM_BODY_IQUAT: "body_iquat",
            RESET_TERM_BODY_INERTIA: "body_inertia",
            RESET_TERM_BODY_IPOS: "body_ipos",
            RESET_TERM_BODY_MASS: "body_mass",
            RESET_TERM_DOF_ARMATURE: "dof_armature",
            RESET_TERM_DOF_DAMPING: "dof_damping",
            RESET_TERM_DOF_FRICTIONLOSS: "dof_frictionloss",
            RESET_TERM_GEOM_FRICTION: "geom_friction",
            RESET_TERM_GEOM_SIZE: "geom_size",
            RESET_TERM_GEOM_SOLIMP: "geom_solimp",
            RESET_TERM_GEOM_SOLREF: "geom_solref",
        }[term]
        return np.array(pool.expand(field), dtype=np.float64)

    def get_reset_term_default(self, term: str) -> np.ndarray:
        _validate_reset_term(term)
        if not self.get_dr_capabilities().supports_reset_term(term):
            raise NotImplementedError(f"MuJoCoBackend does not support reset term '{term}'")
        if self._fixed_variant_build is None:
            if self._pool is not None and term not in (RESET_TERM_BASE_COM, RESET_TERM_BASE_MASS):
                # Packed-reset baselines must reflect committed randomization,
                # so a materialized pool serves live per-environment values.
                value = self._reset_term_default_from_pool(term)
            else:
                value = self._reset_term_default_from_model(term, self._model)
        else:
            build = self._fixed_variant_build
            if term in {
                RESET_TERM_GEOM_FRICTION,
                RESET_TERM_GEOM_SIZE,
                RESET_TERM_GEOM_SOLIMP,
                RESET_TERM_GEOM_SOLREF,
            }:
                variant_values = self._canonical_variant_geom_default(term, build)
            else:
                variant_values = np.stack(build.default_tables[term])
            value = np.asarray(variant_values[np.asarray(build.executor_assignment)])
        result = np.array(value, copy=True)
        result.setflags(write=False)
        return result

    def _canonical_variant_geom_default(self, term: str, build: _FixedVariantBuild) -> np.ndarray:
        canonical_value = self._reset_term_default_from_model(term, self._model)
        if term == RESET_TERM_GEOM_SIZE:
            return np.asarray(build.pack.fields[term], dtype=np.float64).copy()

        values = np.broadcast_to(
            canonical_value, (len(build.default_tables[term]), *canonical_value.shape)
        ).copy()
        canonical_names = _model_names(self._model, "geom", self._model.ngeom)
        canonical_ids = {name: geom_id for geom_id, name in enumerate(canonical_names)}
        for variant, (names, source_values) in enumerate(
            zip(build.geom_names, build.default_tables[term], strict=True)
        ):
            for source_id, name in enumerate(names):
                values[variant, canonical_ids[name]] = source_values[source_id]
        return values

    def materialize(self) -> None:
        self._require_entity_healthy()
        if self._pool is not None:
            raise RuntimeError("MuJoCo backend pool is already materialized")
        try:
            pool = self._build_pool()
            self._pool = pool
            self._bind_views(pool)
            self._set_const_fields = frozenset(
                name
                for name, spec in pool.model_field_specs().items()
                if spec.recompute != RecomputeLevel.NONE
            )
        except BaseException:
            if self._entity_layout is not None:
                self._entity_faulted = True
            raise

    _interval_term_handler_cache: dict[str, Callable[[IntervalTermOp], None]] | None = None

    def apply_interval_randomization(self, plan: IntervalRandomizationPlan) -> None:
        if plan.is_empty():
            return
        self._reject_wrench_write_inside_pre_step_control("apply_interval_randomization")
        # A non-empty plan starts from cleared external wrenches; the force and
        # torque handlers then accumulate into ``_pending_xfrc_applied``.
        self._pending_xfrc_applied.fill(0.0)
        super().apply_interval_randomization(plan)

    def _interval_term_handlers(self) -> dict[str, Callable[[IntervalTermOp], None]]:
        # Built lazily once; the table only binds methods, so it is stable for
        # the backend lifetime and is never rebuilt per plan. Op payloads and
        # body_ids are torch-first; this host bridge converts them through the
        # private ``unisim.dr._host`` helpers at the handler boundary.
        if self._interval_term_handler_cache is None:
            self._interval_term_handler_cache = {
                INTERVAL_TERM_PUSH: lambda op: self.push_robots(op.payload),
                INTERVAL_TERM_BODY_FORCE: lambda op: self.apply_body_force(
                    interval_payload_to_host(require_op_body_ids(op)),
                    interval_payload_to_host(op.payload),
                ),
                INTERVAL_TERM_BODY_TORQUE: lambda op: self._apply_body_torque(
                    interval_payload_to_host(require_op_body_ids(op)),
                    interval_payload_to_host(op.payload),
                ),
                INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA: (
                    lambda op: self._apply_body_velocity_delta(
                        interval_payload_to_host(require_op_body_ids(op)),
                        interval_payload_to_host(op.payload),
                        None,
                    )
                ),
                INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA: (
                    lambda op: self._apply_body_velocity_delta(
                        interval_payload_to_host(require_op_body_ids(op)),
                        None,
                        interval_payload_to_host(op.payload),
                    )
                ),
            }
        return self._interval_term_handler_cache

    def _apply_body_torque(self, body_ids: np.ndarray, torque: np.ndarray) -> None:
        """Accumulate a torque-only wrench through the shared xfrc staging.

        ``apply_body_force`` accumulates force and torque channels
        independently, so a zero force keeps a plan carrying separate force
        and torque ops numerically identical to the legacy single-call form.
        """
        zero_force = np.zeros((self._num_envs, len(body_ids), 3), dtype=np.float64)
        self.apply_body_force(body_ids, zero_force, torque=torque)

    def _validate_body_velocity_delta(
        self,
        velocity_delta: np.ndarray | None,
        *,
        label: str,
    ) -> np.ndarray | None:
        if velocity_delta is None:
            return None
        if not isinstance(velocity_delta, np.ndarray):
            raise TypeError(
                f"MuJoCo interval body {label} velocity perturbation must be an np.ndarray, "
                f"got {type(velocity_delta).__name__}"
            )
        expected_shape = (self._num_envs, 1, 3)
        if velocity_delta.shape != expected_shape:
            raise ValueError(
                f"MuJoCo interval body {label} velocity perturbation has shape "
                f"{velocity_delta.shape}; expected {expected_shape}"
            )
        if not np.issubdtype(velocity_delta.dtype, np.floating):
            raise TypeError(
                f"MuJoCo interval body {label} velocity perturbation must have floating dtype, "
                f"got {velocity_delta.dtype}"
            )
        if not np.isfinite(velocity_delta).all():
            raise ValueError(
                f"MuJoCo interval body {label} velocity perturbation contains NaN or Inf"
            )
        return velocity_delta

    def _apply_body_velocity_delta(
        self,
        body_ids: np.ndarray,
        linear_delta: np.ndarray | None,
        angular_delta: np.ndarray | None,
    ) -> None:
        """Apply a row-selective world-frame velocity kick to the configured free root.

        Linear deltas are world-frame (matching the free-root qvel layout).
        Angular deltas are sampled in the world frame (community push contract)
        and converted into the root-body frame expected by the qvel columns
        using the root orientation already present in the physics state.
        """
        resolved = self._interval_root_velocity_qvel_ids
        if resolved is None:
            raise NotImplementedError(
                "MuJoCo interval body velocity perturbation requires base_name to identify "
                "a body with exactly one free joint"
            )
        qvel_ids, quat_qpos_ids = resolved

        raw_body_ids = np.asarray(body_ids)
        if (
            raw_body_ids.ndim != 1
            or not np.issubdtype(raw_body_ids.dtype, np.integer)
            or np.issubdtype(raw_body_ids.dtype, np.bool_)
        ):
            raise TypeError(
                "MuJoCo interval body velocity perturbation body_ids must be a 1-D "
                f"integer array, got shape={raw_body_ids.shape}, dtype={raw_body_ids.dtype}"
            )
        resolved_body_ids = np.asarray(raw_body_ids, dtype=np.int32)
        expected_body_ids = np.asarray([self._base_body_id], dtype=np.int32)
        if not np.array_equal(resolved_body_ids, expected_body_ids):
            raise NotImplementedError(
                "MuJoCo interval body velocity perturbation only supports the configured "
                f"free root body '{self._base_name}' (id={self._base_body_id}); "
                f"received body_ids={resolved_body_ids.tolist()}"
            )

        linear_delta = self._validate_body_velocity_delta(linear_delta, label="linear")
        angular_delta = self._validate_body_velocity_delta(angular_delta, label="angular")
        if self._pool is None:
            raise RuntimeError(
                "MuJoCo interval body velocity perturbation requires a materialized backend"
            )

        active_mask = np.zeros(self._num_envs, dtype=np.bool_)
        if linear_delta is not None:
            active_mask |= np.any(linear_delta[:, 0, :] != 0.0, axis=1)
        if angular_delta is not None:
            active_mask |= np.any(angular_delta[:, 0, :] != 0.0, axis=1)
        active_rows = np.flatnonzero(active_mask).astype(np.int32, copy=False)
        if active_rows.size == 0:
            return

        if linear_delta is not None:
            linear_columns = np.asarray(qvel_ids[:3], dtype=np.intp)
            self._qvel_view[active_rows[:, None], linear_columns] += linear_delta[active_rows, 0, :]
        if angular_delta is not None:
            quat_columns = np.asarray(quat_qpos_ids, dtype=np.intp)
            angular_columns = np.asarray(qvel_ids[3:6], dtype=np.intp)
            self._qvel_view[active_rows[:, None], angular_columns] += np_quat_apply_inverse(
                self._qpos_view[active_rows[:, None], quat_columns],
                angular_delta[active_rows, 0, :],
            )
        # Obligation 2, explicit on the re-upload path: the kick invalidates
        # the solver's warmstart guess for the touched rows.
        self._warm_view[active_rows] = 0.0
        # active_rows comes from flatnonzero: sorted and unique, as required.
        self._pool.forward(ids=active_rows)
        self._sync_sensor_mirror()
        self._tracked_body_state_dirty[active_rows] = False

    def _sync_sensor_mirror(self) -> None:
        """Refresh the public sensor mirror from the native bound sensordata view.

        mjbatch 0.3.3 writes the bound sensordata view in the native dtype
        (per-call copy-out, substep copyout, and ``refresh_sensor_ranges``);
        the configured-dtype mirror that backs the public sensor views is
        re-synced after every executor call that can touch sensordata.
        """
        if self._native_sensor_view is not None:
            self._sensor_data[:] = self._native_sensor_view
            if self._body_pair_contact_batches:
                self.refresh_body_pair_contact_views()

    def _sync_tracked_body_state(self, env_ids: np.ndarray | None = None) -> None:
        """Refresh tracked-body kinematics on the first read after a step.

        MuJoCo leaves position/velocity-stage sensordata one substep behind the
        integrated qpos/qvel after ``mj_step``.  Recompute only the injected
        tracking sensors from the final generalized state; acceleration-stage
        authored sensors (including contact forces) retain the values produced
        by the last physical substep.
        """
        # The executor supplies callback-time state. Recomputing here duplicates
        # that work and would bypass refresh_pre_step_body_state=False.
        if self._pre_step_control_active:
            return
        if env_ids is None:
            rows = np.flatnonzero(self._tracked_body_state_dirty)
        else:
            rows = np.unique(env_ids[self._tracked_body_state_dirty[env_ids]])
        if not rows.size:
            return

        if self._native_tracked_sensor_refresh:
            self._pool.refresh_sensor_ranges(  # type: ignore[union-attr]
                rows, self._tracked_sensor_ranges
            )
            self._sync_sensor_mirror()
            self._tracked_body_state_dirty[rows] = False
            return

        scratch = self._kinematics_scratch_data
        assert scratch is not None
        for env in rows:
            scratch.qpos[:] = self._qpos_view[env]
            scratch.qvel[:] = self._qvel_view[env]
            mujoco.mj_kinematics(self._model, scratch)
            mujoco.mj_comPos(self._model, scratch)
            mujoco.mj_comVel(self._model, scratch)
            mujoco.mj_sensorPos(self._model, scratch)
            mujoco.mj_sensorVel(self._model, scratch)
            for sensor_slice in self._tracked_sensor_slices:
                self._sensor_data[env, sensor_slice] = scratch.sensordata[sensor_slice]
            self._tracked_body_state_dirty[env] = False

    def push_robots(self, push: Any) -> None:
        """Stage producer-sampled world-frame push forces for the next step.

        The producer owns random generation. ``push`` is a full-width
        ``(num_envs, 3)`` Torch tensor or a :class:`TensorIntervalPayload`
        whose ``push_force`` carries that table; this host bridge converts it
        to NumPy at the boundary and a missing payload fails closed.
        """
        self._reject_wrench_write_inside_pre_step_control("push_robots")
        force = np.asarray(_interval_push_force_host(push), dtype=np.float64)
        expected_shape = (self._num_envs, 3)
        if force.shape != expected_shape:
            raise ValueError(f"push force must have shape {expected_shape}, got {force.shape}")
        if not np.isfinite(force).all():
            raise ValueError("push force must contain finite values")
        self._pending_xfrc_applied.fill(0.0)
        self._pending_xfrc_applied[:, self._push_body_force_slice] = force

    def apply_body_force(
        self,
        body_ids: np.ndarray,
        force: np.ndarray,
        torque: np.ndarray | None = None,
    ) -> None:
        """Accumulate one external world-frame wrench per target body.

        Args:
            body_ids: Body ids to perturb.
            force: Force tensor with shape ``(num_envs, len(body_ids), 3)``.
            torque: Optional world-frame torque tensor with the same shape,
                staged in the ``xfrc_applied`` torque channel.

        Returns:
            None. The wrench is staged in ``xfrc_applied`` for the next step.
        """
        self._reject_wrench_write_inside_pre_step_control("apply_body_force")
        body_ids_np = np.asarray(body_ids, dtype=np.int32).reshape(-1)
        force_np = np.asarray(force, dtype=np.float64)
        expected_shape = (self._num_envs, body_ids_np.size, 3)
        if force_np.shape != expected_shape:
            raise ValueError(f"body force must have shape {expected_shape}, got {force_np.shape}")
        torque_np = None
        if torque is not None:
            torque_np = np.asarray(torque, dtype=np.float64)
            if torque_np.shape != expected_shape:
                raise ValueError(
                    f"body torque must have shape {expected_shape}, got {torque_np.shape}"
                )
        for body_offset, body_id in enumerate(body_ids_np):
            self._pending_xfrc_applied[:, self._resolve_push_body_force_slice(int(body_id))] += (
                force_np[:, body_offset, :]
            )
            if torque_np is not None:
                self._pending_xfrc_applied[
                    :, self._resolve_push_body_torque_slice(int(body_id))
                ] += torque_np[:, body_offset, :]

    def get_capabilities(self, *, profile: str = "default") -> CapabilityReport:
        """Resolve tracking declarations against cached construction settings."""
        report = super().get_capabilities(profile=profile)
        if profile != self.get_import_report().profile:
            return report
        tracking_enabled = bool(self._tracked_sensor_slices)
        enabled = {
            "state.final_refresh": tracking_enabled,
            "state.callback_refresh": tracking_enabled and self._refresh_pre_step_body_state,
        }
        return replace(
            report,
            declarations=tuple(
                replace(
                    item,
                    support=SupportLevel.EXACT
                    if enabled[item.feature]
                    else SupportLevel.UNSUPPORTED,
                    conditions=(),
                    reason=(
                        "Tracked body state refresh is enabled by this instance's cached settings."
                        if enabled[item.feature]
                        else "Tracked body sensors or callback refresh are disabled "
                        "for this instance."
                    ),
                )
                if item.feature in enabled
                else item
                for item in report.declarations
            ),
        )

    def get_play_capabilities(self) -> PlayCapabilities:
        return PlayCapabilities(
            supports_physics_state_playback=True,
            supports_debug_overlay=True,
            supports_mocap_playback=self._playback_nmocap() > 0,
        )

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | os.PathLike[str] | None,
    ) -> PlayRenderPlan:
        mode = normalize_play_render_mode(play_render_mode)
        effective_mode = "record" if mode == "auto" else mode
        if effective_mode == "none":
            return PlayRenderPlan(
                mode=effective_mode,
                headless=True,
                record_video=False,
                num_steps=None,
                output_video=None,
            )
        if effective_mode == "interactive":
            raise NotImplementedError("MuJoCo playback does not support interactive rendering.")
        assert effective_mode == "record"
        if play_steps is None:
            raise ValueError("MuJoCo record playback requires a finite training.play_steps value.")
        if output_video is None:
            raise ValueError("MuJoCo record playback requires an output video path.")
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
        debug_overlay_getter: DebugOverlayGetter | None = None,
        on_frame=None,
    ) -> str | None:
        del render_offset_mode
        camera = CameraCfg.from_kwargs(camera_kwargs)
        should_record_video = (
            bool(record_video) if record_video is not None else output_video is not None
        )
        should_run_headless = bool(headless) if headless is not None else should_record_video
        return run_mujoco_playback(
            env=env,
            initialize=initialize,
            step=step,
            num_steps=num_steps,
            output_video=output_video,
            render_spacing=render_spacing,
            headless=should_run_headless,
            record_video=should_record_video,
            frame_state_getter=frame_state_getter,
            camera_kwargs=camera,
            debug_overlay_getter=debug_overlay_getter,
            on_frame=on_frame,
        )

    # ------------------------------------------------------------------ #
    # Base kinematics                                                    #
    # ------------------------------------------------------------------ #

    def _host_get_base_pos(self) -> np.ndarray:
        self._require_entity_healthy()
        return self._base_pos_view

    def _host_get_base_quat(self) -> np.ndarray:
        self._require_entity_healthy()
        return self._base_quat_view

    def _host_get_base_lin_vel(self) -> np.ndarray:
        self._require_entity_healthy()
        return self._base_lin_vel_view

    def _host_get_base_ang_vel(self) -> np.ndarray:
        self._require_entity_healthy()
        return self._base_ang_vel_view

    # ------------------------------------------------------------------ #
    # DOF state                                                          #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Body kinematics — world frame                                      #
    # ------------------------------------------------------------------ #

    def _get_mapped_indices(
        self, body_ids: np.ndarray, env_ids: np.ndarray | None = None
    ) -> np.ndarray:
        self._require_entity_healthy()
        mapped_indices = self._body_id_to_tracked_idx[body_ids]
        if self._tracked_body_names is not None and np.any(mapped_indices < 0):
            raise ValueError(
                "body_ids request bodies omitted from tracked_body_names; "
                "include them when constructing the MuJoCo backend"
            )
        self._sync_tracked_body_state(env_ids)
        return mapped_indices  # type: ignore[no-any-return]

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_entity_healthy()
        return self._tracked_pos_w_all[:, self._get_mapped_indices(body_ids), :]  # type: ignore[no-any-return]

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_entity_healthy()
        return self._tracked_quat_w_all[:, self._get_mapped_indices(body_ids), :]  # type: ignore[no-any-return]

    def _host_get_body_pose_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._require_entity_healthy()
        rows = np.asarray(env_ids, dtype=np.intp)
        mapped = self._get_mapped_indices(body_ids, rows)
        return self._tracked_pos_w_all[rows[:, None], mapped], self._tracked_quat_w_all[
            rows[:, None], mapped
        ]

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_entity_healthy()
        return self._tracked_linvel_w_all[:, self._get_mapped_indices(body_ids), :]  # type: ignore[no-any-return]

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._require_entity_healthy()
        return self._tracked_angvel_w_all[:, self._get_mapped_indices(body_ids), :]  # type: ignore[no-any-return]

    def _host_get_body_lin_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        self._require_entity_healthy()
        rows = np.asarray(env_ids, dtype=np.intp)
        return self._tracked_linvel_w_all[rows[:, None], self._get_mapped_indices(body_ids, rows)]  # type: ignore[no-any-return]

    def _host_get_body_ang_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        self._require_entity_healthy()
        rows = np.asarray(env_ids, dtype=np.intp)
        return self._tracked_angvel_w_all[rows[:, None], self._get_mapped_indices(body_ids, rows)]  # type: ignore[no-any-return]

    def _host_get_body_state_w(
        self, body_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mapped = self._get_mapped_indices(body_ids)
        return (
            self._tracked_pos_w_all[:, mapped, :],
            self._tracked_quat_w_all[:, mapped, :],
            self._tracked_linvel_w_all[:, mapped, :],
            self._tracked_angvel_w_all[:, mapped, :],
        )

    def _host_copy_body_state_w(
        self,
        body_ids: np.ndarray,
        out_pos: np.ndarray,
        out_quat: np.ndarray,
        out_lin_vel: np.ndarray,
        out_ang_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mapped = self._get_mapped_indices(body_ids)
        copy_selected_body_state(
            self._tracked_pos_w_all,
            self._tracked_quat_w_all,
            self._tracked_linvel_w_all,
            self._tracked_angvel_w_all,
            mapped,
            out_pos,
            out_quat,
            out_lin_vel,
            out_ang_vel,
        )
        return out_pos, out_quat, out_lin_vel, out_ang_vel

    # ------------------------------------------------------------------ #
    # Body kinematics — baselink frame                                   #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Sensors                                                            #
    # ------------------------------------------------------------------ #

    def refresh_sensors(self, rows: Sequence[int] | np.ndarray | None = None) -> None:
        """Run a complete selected-row forward without advancing simulation time."""
        self._require_entity_healthy()
        if self._pre_step_control_active:
            raise RuntimeError("MuJoCo refresh_sensors cannot run inside a pre-step callback")
        pool = self._pool
        if pool is None:
            raise RuntimeError("MuJoCo sensor refresh requires a materialized backend")
        selected = selected_state_rows(rows, self._num_envs)
        if not selected.size:
            return
        native_rows = np.sort(selected)
        try:
            pool.forward(ids=native_rows)
            self._sync_sensor_mirror()
            self._tracked_body_state_dirty[selected] = False
        except BaseException:
            self._entity_faulted = True
            raise

    # ------------------------------------------------------------------ #
    # Portable FEM meshes (MuJoCo flex)                                  #
    # ------------------------------------------------------------------ #

    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(mesh.name for mesh in self._deformable_meshes)

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        """Return persistent Torch views of the flex vertex state on ``device``.

        MuJoCo is a host-bridge adapter: the views are pinned host caches that
        ``step`` republishes in place, copied to a CUDA device on request.
        """
        import torch

        self._require_entity_healthy()
        if name not in self._deformable_slices:
            raise KeyError(f"unknown MuJoCo deformable {name!r}")
        target = torch.device(device) if device is not None else torch.device("cpu")
        positions = self._deformable_pos_cache[name].to(target)
        velocities = self._deformable_vel_cache[name].to(target)
        if target.type == "cuda":
            torch.cuda.current_stream(target).synchronize()
        return {"positions": positions, "velocities": velocities}

    def set_deformable_state_tensor(
        self, name: str, env_indices: Any, positions: Any, velocities: Any
    ) -> None:
        """Commit selected nodal rows by writing the free-joint ``qpos``/``qvel``.

        Vertex poses are free joints, so a position commit also resets each
        vertex's orientation to identity and keeps the written rows' other
        joints untouched. One ``forward`` after the write republishes
        ``flexvert_xpos`` and the derived sensors.
        """
        import torch

        self._require_entity_healthy()
        if name not in self._deformable_slices:
            raise KeyError(f"unknown MuJoCo deformable {name!r}")
        rows = self._deformable_rows(env_indices)
        count = int(len(rows))
        part = self._deformable_slices[name]
        expected = (count, part.stop - part.start, 3)
        for tensor, label in ((positions, "positions"), (velocities, "velocities")):
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != expected
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"MuJoCo deformable {name!r} {label} must be a contiguous tensor "
                    f"of shape {expected}"
                )
        if count == 0:
            return
        if self._pool is None:
            raise RuntimeError("deformable commits require a materialized MuJoCo backend")
        qpos_rows = torch.as_tensor(positions, dtype=self._np_dtype).cpu().numpy()
        qvel_rows = torch.as_tensor(velocities, dtype=self._np_dtype).cpu().numpy()
        qadr = self._deformable_qpos_adr[name]
        dadr = self._deformable_qvel_adr[name]
        try:
            for index, row in enumerate(rows):
                for vertex in range(len(qadr)):
                    self._qpos_view[row, qadr[vertex] : qadr[vertex] + 3] = qpos_rows[index, vertex]
                    self._qpos_view[row, qadr[vertex] + 3 : qadr[vertex] + 7] = (1, 0, 0, 0)
                    self._qvel_view[row, dadr[vertex] : dadr[vertex] + 3] = qvel_rows[index, vertex]
                    self._qvel_view[row, dadr[vertex] + 3 : dadr[vertex] + 6] = 0.0
            self._pool.forward()
            self._publish_deformables()
        except BaseException:
            self._entity_faulted = True
            raise

    def set_deformable_force_tensor(self, name: str, forces: Any) -> None:
        """Set persistent world-frame nodal forces as ``xfrc_applied`` on the vertex bodies.

        MuJoCo applies ``xfrc_applied`` at the body frame origin, which is the
        vertex, so no torque term is needed. Writes persist across steps and
        resets until overwritten; a zero tensor clears them.
        """
        import torch

        self._require_entity_healthy()
        if name not in self._deformable_vertex_bodies:
            raise KeyError(f"unknown MuJoCo deformable {name!r}")
        expected = (self._num_envs, len(self._deformable_vertex_bodies[name]), 3)
        if (
            not isinstance(forces, torch.Tensor)
            or tuple(forces.shape) != expected
            or not forces.is_contiguous()
        ):
            raise ValueError(
                f"MuJoCo deformable {name!r} forces must be a contiguous tensor of shape {expected}"
            )
        values = torch.as_tensor(forces, dtype=self._np_dtype).cpu().numpy()
        xfrc = self._xfrc_view.reshape(self._num_envs, self._model.nbody, 6)
        for index, body_id in enumerate(self._deformable_vertex_bodies[name]):
            xfrc[:, body_id, :3] = values[:, index]
            xfrc[:, body_id, 3:] = 0.0
        self._pending_xfrc_applied[:] = xfrc.reshape(self._num_envs, -1)

    def reset_deformables_tensor(self, env_indices: Any | None = None) -> None:
        """Restore rest positions and zero nodal velocities for selected rows."""
        import torch

        rows = self._deformable_rows(env_indices)
        for mesh in self._deformable_meshes:
            count = int(len(rows))
            rest = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32)
            positions = rest.unsqueeze(0).expand(count, *rest.shape).contiguous()
            self.set_deformable_state_tensor(
                mesh.name, rows, positions, torch.zeros_like(positions)
            )

    def _deformable_rows(self, env_indices: Any) -> np.ndarray:
        import torch

        if env_indices is None:
            return np.arange(self._num_envs, dtype=np.int64)
        if isinstance(env_indices, torch.Tensor):
            if env_indices.dtype == torch.bool:
                return torch.flatnonzero(env_indices).cpu().numpy().astype(np.int64)
            return env_indices.cpu().numpy().astype(np.int64)
        return np.asarray(env_indices, dtype=np.int64)

    def get_sensor_names(self) -> tuple[str, ...]:
        """Return every public named sensor in lexicographic order, matching MJWarp."""
        return (*sorted(self._sensor_views), *self._derived_deformable_sensor_names())

    def _get_sensor_category(self, name: str) -> SensorCategory:
        sensor_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sensor_id < 0:
            raise KeyError(f"Unknown MuJoCo sensor {name!r}")
        sensor_type = mujoco.mjtSensor(int(self._model.sensor_type[sensor_id]))
        return classify_mujoco_sensor(sensor_type.name)

    def _get_sensor_shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._host_read_sensor(name).shape)

    def _host_read_sensor(self, name: str) -> np.ndarray:
        self._require_entity_healthy()
        self._sync_tracked_body_state()
        try:
            return self._sensor_views[name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown MuJoCo sensor(s) ({name!r}); "
                f"available sensors: {', '.join(sorted(self._sensor_views))}"
            ) from exc

    def _host_read_sensor_rows(self, name: str, env_ids: np.ndarray) -> np.ndarray:
        self._require_entity_healthy()
        rows = np.asarray(env_ids, dtype=np.intp)
        self._sync_tracked_body_state(rows)
        return self._sensor_views[name][rows]

    def _host_read_sensor_batch(self, names: Sequence[str]) -> np.ndarray:
        self._require_entity_healthy()
        sensor_names = tuple(names)
        if not sensor_names:
            return np.empty((self._num_envs, 0), dtype=self._np_dtype)
        self._sync_tracked_body_state()
        values = [self._sensor_views[name].reshape(self._num_envs, -1) for name in sensor_names]
        return np.concatenate(values, axis=1)

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Callable[[], np.ndarray]:
        """Resolve MuJoCo's sensor slices at read time, not bind time.

        ``_bind_views`` re-points ``_sensor_data`` (and rebuilds
        ``_sensor_views``) at ``materialize()``; manager terms bind on the cold
        path before the pool exists and must follow the re-pointed storage
        instead of capturing the pre-materialize host arrays.
        """
        sensor_names = tuple(names)

        def read() -> np.ndarray:
            self._require_entity_healthy()
            self._sync_tracked_body_state()
            views = tuple(
                self._sensor_views[name].reshape(self._num_envs, -1) for name in sensor_names
            )
            return np.concatenate(views, axis=1)

        return read

    def get_site_jacobian_w(
        self,
        site_id: int,
        dof_indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return batched Jacobians with shape ``(num_envs, 3, len(dof_indices))``.

        This uses mjbatch's native live-state ``jac`` op, so it does not
        allocate one ``MjData`` per env.  Query ops skip the bound-field
        CopyOut, so the bound views are untouched by the call.
        """
        self._require_entity_healthy()
        site_id_int = int(site_id)
        if site_id_int < 0 or site_id_int >= int(self._model.nsite):
            raise ValueError(
                f"Invalid site_id {site_id_int}; expected 0 <= site_id < {self._model.nsite}"
            )
        dof_indices = np.asarray(dof_indices, dtype=np.int32).reshape(-1)
        if np.any(dof_indices < 0) or np.any(dof_indices >= self.nv):
            raise ValueError(f"dof_indices must be within [0, {self.nv})")
        pool = self._pool
        if pool is None:
            raise RuntimeError("MuJoCo site Jacobians require a materialized backend")
        jacp = np.zeros((self._num_envs, 3, self.nv))
        jacr = np.zeros_like(jacp)
        site_body_id = int(self._model.site_bodyid[site_id_int])
        body_ids = np.full((self._num_envs,), site_body_id, dtype=np.int32)
        # mjbatch 0.2.5 replaces the site-specific query with generic mj_jac
        # dispatch. A site is exactly a point rigidly attached to its parent
        # body, so derive the live world point here and keep using one native
        # batched query instead of one MjData per environment.
        site_pos_b = np.broadcast_to(
            np.asarray(self._model.site_pos[site_id_int], dtype=np.float64),
            (self._num_envs, 3),
        )
        site_point_w = self._site_body_pos_w[:, site_body_id, :] + np_quat_apply(
            self._site_body_quat_w[:, site_body_id, :], site_pos_b
        )
        pool.jac(jacp, jacr, site_point_w, body_ids, None)
        return (
            jacp[:, :, dof_indices].astype(self._np_dtype),
            jacr[:, :, dof_indices].astype(self._np_dtype),
        )

    # ------------------------------------------------------------------ #
    # Mujoco-specific                                                    #
    # ------------------------------------------------------------------ #

    def _playback_nmocap(self) -> int:
        """Mocap body count carried by physics-state snapshots and playback."""
        # ``getattr`` keeps capability probes safe on instances that have not
        # run the constructor (contract tests use ``__new__``).
        if getattr(self, "_entity_layout", None) is None:
            return 0
        return int(self._model.nmocap)

    def get_physics_state(self) -> np.ndarray:
        """Assemble the contract ``[time, qpos, qvel]`` snapshot rows."""
        self._require_entity_healthy()
        out = np.empty((self._num_envs, 1 + self.nq + self.nv), dtype=self._np_dtype)
        out[:, 0] = self._time_view
        out[:, 1 : 1 + self.nq] = self._qpos_view
        out[:, 1 + self.nq :] = self._qvel_view
        if self._playback_nmocap():
            out = np.concatenate(
                (
                    out,
                    self._entity_mocap_pos.reshape(self._num_envs, -1),
                    self._entity_mocap_quat.reshape(self._num_envs, -1),
                ),
                axis=1,
            )
        return out

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        """Return the snapshot layout, including the entity-driven mocap tail."""
        return PhysicsStateLayout(nq=int(self.nq), nv=int(self.nv), nmocap=self._playback_nmocap())

    def get_playback_mocap_state(self, env_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Return copied mocap pose arrays for detached visual playback."""
        self._require_entity_healthy()
        if not self._playback_nmocap():
            raise NotImplementedError(
                f"{self.__class__.__name__} has no playback mocap state for this model"
            )
        if env_index < 0 or env_index >= self._num_envs:
            raise IndexError("mujoco playback environment index is out of range")
        return (
            self._entity_mocap_pos[env_index].copy(),
            self._entity_mocap_quat[env_index].copy(),
        )

    def get_playback_model(self, env_index: int | None = None):
        """Return the MuJoCo model used by playback.

        Args:
            env_index: Optional vectorized environment index.

        Returns:
            The renderable backend model. With a fixed variant plan, this is
            that world's independently compiled visual model; runtime
            reset-randomization field snapshots are not copied into the
            playback oracle.
        """
        self._require_entity_healthy()
        if env_index is None:
            if self._fixed_variant_build is not None:
                raise ValueError("fixed-variant playback requires an explicit env_index")
            return self._get_static_playback_model()
        idx = int(env_index)
        if idx < 0 or idx >= self._num_envs:
            raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
        if self._fixed_variant_build is None:
            return self._get_static_playback_model()
        variant = int(self._fixed_variant_build.plan.assignment[env_index])
        descriptor = self._fixed_variant_build.plan.variants[variant]
        return self._compile_playback_model(self._variant_source(descriptor))

    def _get_static_playback_model(self) -> mujoco.MjModel:
        if self._static_playback_model is None:
            if self.scene_visual_model_file is None:
                return self._model
            self._static_playback_model = self._compile_playback_model(self.scene_visual_model_file)
        return self._static_playback_model

    def _compile_playback_model(self, model_file: str) -> mujoco.MjModel:
        """Cold-compile a detached visual oracle without discarding visual assets."""
        spec = _configured_variant_spec(
            mujoco.MjSpec.from_file(model_file),
            sim_dt=self._sim_dt,
            iterations=self._iterations,
            position_actuator_gains=self._position_actuator_gains,
        )
        return spec.compile()

    def _coerce_reset_field(
        self,
        value: np.ndarray,
        *,
        name: str,
        num_reset: int,
        shaped_tail: tuple[int, ...],
    ) -> np.ndarray:
        raw = np.asarray(value)
        if raw.dtype.kind not in "fi" or not np.isfinite(raw).all():
            raise ValueError(f"{name} must contain finite real values")
        if np.any(np.abs(raw) > np.finfo(np.float64).max):
            raise ValueError(f"{name} values exceed float64 range")
        arr = cast(np.ndarray, np.asarray(raw, dtype=np.float64))
        flat_tail = int(np.prod(shaped_tail))
        flat_shape = (num_reset, flat_tail)
        shaped = (num_reset, *shaped_tail)
        if arr.shape == flat_shape:
            return cast(np.ndarray, arr.copy())
        if arr.shape == shaped:
            return cast(np.ndarray, arr.reshape(num_reset, flat_tail).copy())
        raise ValueError(f"{name} must have shape {flat_shape} or {shaped}, got {arr.shape}")

    def _reset_servo_actuator_masks(self) -> tuple[np.ndarray, np.ndarray]:
        cached = getattr(self, "_reset_servo_actuator_mask_cache", None)
        if cached is None:
            cached = mujoco_servo_actuator_masks(
                self._model,
                fixed_gain=int(mujoco.mjtGain.mjGAIN_FIXED),
                affine_bias=int(mujoco.mjtBias.mjBIAS_AFFINE),
            )
            self._reset_servo_actuator_mask_cache = cached
        return cached

    def get_reset_term_target_mask(self, term: str) -> np.ndarray | None:
        if term not in {"kp", "kd"}:
            return super().get_reset_term_target_mask(term)
        position, velocity = self._reset_servo_actuator_masks()
        return position if term == "kp" else position | velocity

    def _prepare_reset_randomization(
        self,
        randomization: Mapping[str, np.ndarray] | None,
        env_indices: np.ndarray,
    ) -> tuple[ModelWrite, ...]:
        """Validate and prepare every model update before native state mutation."""
        if not randomization:
            return ()
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            name for name in randomization if name not in ACTUATOR_GAIN_MASK_FIELDS
        )
        if unsupported:
            raise NotImplementedError(
                f"MuJoCo reset randomization does not support terms: {sorted(unsupported)}"
            )
        if (
            randomization.get("base_mass_delta") is not None
            or randomization.get("base_com_offset") is not None
        ) and self._base_body_id < 0:
            raise ValueError(f"Body '{self._base_name}' not found in MuJoCo model")

        writes: list[ModelWrite] = []
        num_reset = len(env_indices)
        nbody = self._model.nbody

        body_mass = None
        body_mass_field = randomization.get("body_mass")
        if body_mass_field is not None:
            body_mass = self._coerce_reset_field(
                body_mass_field,
                name="body_mass",
                num_reset=num_reset,
                shaped_tail=(nbody,),
            )
        base_mass_delta_field = randomization.get("base_mass_delta")
        if base_mass_delta_field is not None:
            if body_mass is None:
                body_mass = np.array(self._base_body_mass[env_indices], copy=True)
            delta = self._coerce_reset_field(
                base_mass_delta_field,
                name="base_mass_delta",
                num_reset=num_reset,
                shaped_tail=(),
            )
            body_mass[:, self._base_body_id] += delta.reshape(num_reset)
        if body_mass is not None:
            writes.append(ModelWrite("body_mass", body_mass))

        body_ipos = None
        body_ipos_field = randomization.get("body_ipos")
        if body_ipos_field is not None:
            body_ipos = self._coerce_reset_field(
                body_ipos_field,
                name="body_ipos",
                num_reset=num_reset,
                shaped_tail=(nbody, 3),
            )
        base_com_offset_field = randomization.get("base_com_offset")
        if base_com_offset_field is not None:
            if body_ipos is None:
                body_ipos = np.array(self._base_body_ipos[env_indices], copy=True)
            else:
                body_ipos = body_ipos.reshape(num_reset, nbody, 3)
            offset = self._coerce_reset_field(
                base_com_offset_field,
                name="base_com_offset",
                num_reset=num_reset,
                shaped_tail=(3,),
            )
            body_ipos[:, self._base_body_id, :] += offset
        if body_ipos is not None:
            writes.append(ModelWrite("body_ipos", body_ipos.reshape(num_reset, nbody, 3)))

        gravity_field = randomization.get("gravity")
        if gravity_field is not None:
            gravity = self._coerce_reset_field(
                gravity_field,
                name="gravity",
                num_reset=num_reset,
                shaped_tail=(3,),
            )
            writes.append(ModelWrite("gravity", gravity))

        body_iquat_field = randomization.get("body_iquat")
        if body_iquat_field is not None:
            body_iquat = self._coerce_reset_field(
                body_iquat_field,
                name="body_iquat",
                num_reset=num_reset,
                shaped_tail=(nbody, 4),
            ).reshape(num_reset, nbody, 4)
            writes.append(ModelWrite("body_iquat", body_iquat))

        body_inertia_field = randomization.get("body_inertia")
        if body_inertia_field is not None:
            body_inertia = self._coerce_reset_field(
                body_inertia_field,
                name="body_inertia",
                num_reset=num_reset,
                shaped_tail=(nbody, 3),
            ).reshape(num_reset, nbody, 3)
            writes.append(ModelWrite("body_inertia", body_inertia))

        geom_friction_field = randomization.get("geom_friction")
        if geom_friction_field is not None:
            geom_friction = self._coerce_reset_field(
                geom_friction_field,
                name="geom_friction",
                num_reset=num_reset,
                shaped_tail=(self._model.ngeom, 3),
            ).reshape(num_reset, self._model.ngeom, 3)
            writes.append(ModelWrite("geom_friction", geom_friction))

        geom_size_field = randomization.get("geom_size")
        if geom_size_field is not None:
            geom_size = self._coerce_reset_field(
                geom_size_field,
                name="geom_size",
                num_reset=num_reset,
                shaped_tail=(self._model.ngeom, 3),
            ).reshape(num_reset, self._model.ngeom, 3)
            require_pinned_render_sizes(self._render_pinned_sizes, geom_size)
            writes.append(ModelWrite("geom_size", geom_size))

        geom_solref_field = randomization.get("geom_solref")
        if geom_solref_field is not None:
            geom_solref = self._coerce_reset_field(
                geom_solref_field,
                name="geom_solref",
                num_reset=num_reset,
                shaped_tail=(self._model.ngeom, mujoco.mjNREF),
            ).reshape(num_reset, self._model.ngeom, mujoco.mjNREF)
            writes.append(ModelWrite("geom_solref", geom_solref))

        geom_solimp_field = randomization.get("geom_solimp")
        if geom_solimp_field is not None:
            geom_solimp = self._coerce_reset_field(
                geom_solimp_field,
                name="geom_solimp",
                num_reset=num_reset,
                shaped_tail=(self._model.ngeom, mujoco.mjNIMP),
            ).reshape(num_reset, self._model.ngeom, mujoco.mjNIMP)
            writes.append(ModelWrite("geom_solimp", geom_solimp))

        dof_armature_field = randomization.get("dof_armature")
        if dof_armature_field is not None:
            dof_armature = self._coerce_reset_field(
                dof_armature_field,
                name="dof_armature",
                num_reset=num_reset,
                shaped_tail=(self.nv,),
            )
            writes.append(ModelWrite("dof_armature", dof_armature))

        dof_damping_field = randomization.get("dof_damping")
        if dof_damping_field is not None:
            dof_damping = self._coerce_reset_field(
                dof_damping_field,
                name="dof_damping",
                num_reset=num_reset,
                shaped_tail=(self.nv,),
            )
            writes.append(ModelWrite("dof_damping", dof_damping))

        dof_frictionloss_field = randomization.get("dof_frictionloss")
        if dof_frictionloss_field is not None:
            dof_frictionloss = self._coerce_reset_field(
                dof_frictionloss_field,
                name="dof_frictionloss",
                num_reset=num_reset,
                shaped_tail=(self.nv,),
            )
            writes.append(ModelWrite("dof_frictionloss", dof_frictionloss))

        kp_field = randomization.get("kp")
        kd_field = randomization.get("kd")
        if kp_field is not None or kd_field is not None:
            pool = self._pool
            assert pool is not None
            position, velocity = self._reset_servo_actuator_masks()
            gain0 = None
            bias1 = None
            bias2 = None
            if kp_field is not None:
                kp = self._coerce_reset_field(
                    kp_field,
                    name="kp",
                    num_reset=num_reset,
                    shaped_tail=(self._model.nu,),
                )
                if not np.isfinite(kp).all():
                    raise ValueError("computed kp must be finite")
                targets = resolve_actuator_gain_target_mask(
                    "kp",
                    randomization.get("kp_mask"),
                    position=position,
                    velocity=velocity,
                )
                if np.any(targets):
                    gain0 = np.array(pool.expand("actuator_gainprm")[env_indices, :, 0], copy=True)
                    bias1 = np.array(pool.expand("actuator_biasprm")[env_indices, :, 1], copy=True)
                    gain0[:, targets] = kp[:, targets]
                    bias1[:, targets] = -kp[:, targets]
            if kd_field is not None:
                kd = self._coerce_reset_field(
                    kd_field,
                    name="kd",
                    num_reset=num_reset,
                    shaped_tail=(self._model.nu,),
                )
                if not np.isfinite(kd).all():
                    raise ValueError("computed kd must be finite")
                targets = resolve_actuator_gain_target_mask(
                    "kd",
                    randomization.get("kd_mask"),
                    position=position,
                    velocity=velocity,
                )
                velocity_targets = targets & velocity
                if np.any(targets):
                    bias2 = np.array(pool.expand("actuator_biasprm")[env_indices, :, 2], copy=True)
                    bias2[:, targets] = -kd[:, targets]
                if np.any(velocity_targets):
                    if gain0 is None:
                        gain0 = np.array(
                            pool.expand("actuator_gainprm")[env_indices, :, 0], copy=True
                        )
                    gain0[:, velocity_targets] = kd[:, velocity_targets]
            if gain0 is not None:
                writes.append(ModelWrite("actuator_gainprm", gain0, 0))
            if bias1 is not None:
                writes.append(ModelWrite("actuator_biasprm", bias1, 1))
            if bias2 is not None:
                writes.append(ModelWrite("actuator_biasprm", bias2, 2))
        for write in writes:
            if not np.isfinite(write.values).all():
                raise ValueError(f"computed {write.field} must be finite")
            if write.field in {
                "body_mass",
                "body_inertia",
                "dof_armature",
                "dof_damping",
                "dof_frictionloss",
                "geom_size",
                "geom_friction",
            } and np.any(write.values < 0):
                raise ValueError(f"computed {write.field} must be nonnegative")
            if write.field == "body_iquat" and not np.allclose(
                np.linalg.norm(write.values, axis=-1), 1.0, rtol=0.0, atol=1e-5
            ):
                raise ValueError("body_iquat must contain unit wxyz quaternions")
        return tuple(writes)

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-joint (kp, kd) arrays read from the current model state."""
        kp = np.asarray(self._model.actuator_gainprm[:, 0], dtype=np.float64).copy()
        kd = np.asarray(-self._model.actuator_biasprm[:, 2], dtype=np.float64).copy()
        return kp, kd

    def _apply_position_actuator_gains_to_model(
        self,
        model,
        *,
        kp: float | np.ndarray,
        kd: float | np.ndarray,
        actuator_ids=slice(None),
    ) -> None:
        _apply_position_actuator_gains_to_mj_model(
            model,
            kp=kp,
            kd=kd,
            actuator_ids=actuator_ids,
        )
