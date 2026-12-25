"""Host-compatibility implementation of the independent ``mjwarp`` backend.

``mjwarp`` is not a MuJoCo backend mode.  It uploads a CPU MuJoCo model to
``mujoco_warp`` and owns its own device data and host cache.  The cache is
refreshed exactly at explicit step/reset barriers; host getters only return
views into that cache and therefore never trigger an implicit Warp ``.numpy``
transfer.
"""

from __future__ import annotations

import gc
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from os import PathLike
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np

from unisim.backend.base import (
    COMPLETION_CONTRACT_VERSION,
    BodyPairContactBatch,
    BodyPairContactData,
    CameraCfg,
    CompletionToken,
    ContactWrenchViews,
    DebugOverlayGetter,
    MocapPoseBinding,
    PhysicsStateLayout,
    PhysicsStepTensorDataView,
    PlayCapabilities,
    PlayRenderPlan,
    PublicStateWidths,
    RootStateLayout,
    SelectedResetPublication,
    SensorDescriptor,
    SimBackend,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    TensorRuntimeDiagnostic,
    TerrainSpawnData,
    TrackedBodyStateViews,
    normalize_play_render_mode,
)
from unisim.backend.floating_root_servo import (
    FLOATING_ROOT_SERVO_GAINS,
    FloatingRootServo,
    FloatingRootServoConfig,
    FloatingRootServoGainBatch,
    FloatingRootServoWrench,
    selected_servo_rows,
)
from unisim.backend.graph_capture import (
    CaptureSafeRelease,
    DeviceVerdicts,
    ExternalGraphCapture,
    GraphCaptureError,
    capture_scope_active,
    closing_capture,
    release_parked,
    warp_stream_from_torch,
)
from unisim.backend.model_index import CompiledModelIndex
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.capabilities.inspection import (
    ConfigurationField,
    ConfigurationProvenance,
    ConfigurationScope,
    ImportReport,
    compare_configuration,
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
from unisim.scene.entities import SceneResetRequest
from unisim.scene.entity_state import (
    entity_state_snapshot,
    prepare_scene_reset,
    row_columns,
    selected_state_rows,
)
from unisim.scene.layout import CompiledSceneLayout
from unisim.utils.math import np_quat_apply_inverse

from ..body_pose import BodyPoseRows
from ..body_state import copy_selected_body_state
from ..floating_root_servo import resolve_floating_root_servo_layout
from ..mujoco.actuators import mujoco_servo_actuator_masks, resolve_actuator_gain_target_mask
from ..mujoco.sensor_metadata import classify_mujoco_sensor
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
from .dependencies import load_mjwarp_dependencies
from .materialization import materialize_scene
from .playback import run_mjwarp_playback, validate_mjwarp_visual_model
from .randomization import (
    PrimitiveGeomBounds,
    expand_model_fields,
    validate_expanded_model_fields,
)
from .state_commit import ModelUpdates, StateCommitPlan, float_values
from .variants import FixedVariantRealization, install_fixed_variant_fields, prepare_fixed_variants

if TYPE_CHECKING:
    from .floating_root_servo import MjwarpFloatingRootServo
    from .physics_step_tensor_data import MjwarpPhysicsStepTensorDataView

_GRAPH_CAPTURE_MIN_DRIVER = (12, 4)
# MuJoCo compiles ``data="found force pos"`` to this sensor_intprm dataspec.
_CONTACT_DATASPEC_AGGREGATE = 19
_VECTORIZED_BODY_PAIR_CONTACT_MIN_PLANS = 8
# Virtual tracked-body sensor layout served directly from native
# ``xpos``/``xquat``/``cvel``/``subtree_com`` without injecting XML sensors.
_TRACKED_VIRTUAL_SENSOR_LAYOUT: tuple[tuple[str, str, int, str], ...] = (
    ("track_pos_w", "pos_w", 3, "position"),
    ("track_quat_w", "quat_w", 4, "position"),
    ("track_linvel_w", "lin_vel_w", 3, "velocity"),
    ("track_angvel_w", "ang_vel_w", 3, "velocity"),
)


def _expand_reset_mask(mask: Any, ndim: int) -> Any:
    return mask if ndim == 1 else mask.reshape(mask.shape + (1,) * (ndim - 1))


def _reset_payload_plane_device(payload: TensorResetRandomizationPayload) -> Any:
    """Return the shared Torch device backing a non-empty reset payload.

    The payload's tensor devices decide its data plane: ``torch.cpu`` is the
    host plane, any other device is the device plane. Mixed-device payloads
    fail closed naming the offending field.
    """
    validate_tensor_reset_payload(payload, allow_actuator_gain_masks=True)
    first = getattr(payload, sorted(payload.requested_fields())[0])
    validate_tensor_reset_payload(payload, device=first.device, allow_actuator_gain_masks=True)
    return first.device


@dataclass(frozen=True)
class MjwarpBodyPairContactPlan:
    """Cold immutable identity of one ordered MJWarp body-pair sensor."""

    sensor_id: int
    body1_id: int
    body2_id: int


@dataclass(frozen=True)
class _MjwarpBodyPairContactIndex:
    """Cold unique-pair lookup and stable aggregate/fan-out storage."""

    stride: int
    plan_names: tuple[str, ...]
    body_a: Any
    keys: Any
    groups: Any
    group_a: Any
    group_b: Any
    count: Any
    position: Any
    position_b: Any
    force: Any
    plan_count: Any
    plan_position: Any
    plan_position_b: Any
    plan_force: Any


@dataclass(frozen=True)
class _MjwarpContactRecordGuard:
    """Stable storage keeping contact-record sensors isolated from a reset.

    MuJoCo-Warp evaluates contact sensors that need only the position or
    velocity stage, and the geom distance, normal, and from-to sensors, from
    the live contact records.  A reset leaves those records unusable until the
    next step or forward, so ``preserved`` names the rows that still hold
    completed values and ``stash`` carries them across one final-state refresh.
    """

    columns: Any
    preserved: Any
    stash: Any
    values: Any
    cleared: Any


@contextmanager
def _suspend_gc() -> Iterator[None]:
    """Keep graph finalizers from running inside a new Warp capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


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


class _EventCompletionToken(CompletionToken):
    """Backend-owned completion receipt with its ordered CUDA event.

    Both read gates await the step for the backend's host bookkeeping: the
    host-blocking ``synchronize()`` and the stream-ordered ``event.wait(stream)``.
    """

    def __init__(
        self,
        token: CompletionToken,
        event: Any,
        after_wait: Callable[[], None] | None = None,
        on_await: Callable[[], None] | None = None,
    ) -> None:
        object.__setattr__(self, "contract_version", token.contract_version)
        object.__setattr__(self, "operation", token.operation)
        object.__setattr__(self, "sequence", token.sequence)
        object.__setattr__(self, "producer_id", token.producer_id)
        self.event = event
        self.after_wait = after_wait
        self.on_await = on_await

    def wait_before_read(self, stream: Any | None = None) -> None:
        if stream is None:
            self.event.synchronize()
            if self.on_await is not None:
                self.on_await()
            if self.after_wait is not None:
                self.after_wait()
            return
        self.event.wait(stream)
        if self.on_await is not None:
            self.on_await()


class _CapturedStepCompletionToken(CompletionToken):
    """Receipt for a step recorded into an external CUDA graph.

    A captured step owns no event: its work is ordered on the capture stream,
    and every replay of the owner's graph is ordered on the replay stream.
    Readers on that same stream need no extra dependency; any other reader
    must use the owner's replay ordering instead of this receipt.
    """

    def __init__(
        self, token: CompletionToken, stream: Any, on_await: Callable[[], None] | None = None
    ) -> None:
        object.__setattr__(self, "contract_version", token.contract_version)
        object.__setattr__(self, "operation", token.operation)
        object.__setattr__(self, "sequence", token.sequence)
        object.__setattr__(self, "producer_id", token.producer_id)
        self.stream = stream
        self.on_await = on_await

    def wait_before_read(self, stream: Any | None = None) -> None:
        if stream is not None and getattr(stream, "cuda_stream", None) == getattr(
            self.stream, "cuda_stream", None
        ):
            if self.on_await is not None:
                self.on_await()
            return
        raise GraphCaptureError(
            "a captured mjwarp step receipt orders only readers on its capture/replay stream"
        )


@dataclass(frozen=True)
class MjwarpNativeHandles:
    """Read-only references to the underlying MuJoCo and MJWarp model/data handles."""

    cpu_model: Any
    device_model: Any
    device_data: Any


class MjwarpBackend(RenderProjection, SimBackend):
    """Independent CUDA backend exposed through the host NumPy profile.

    State and control cross the host/device boundary only at explicit
    step/reset barriers with bounded, statically declared transfers.  Reset DR
    writes per-world rows of cold-path-expanded model arrays in place and
    recomputes derived constants with the graded ``set_const*`` family;
    interval DR stages ``xfrc_applied`` pushes/body forces for the next step
    barrier or kicks root velocity through the reset upload+forward path.
    A registered pre-step control converter runs on the host before every
    physics substep (see ``set_pre_step_control``) and may additionally return
    a per-substep body wrench that composes with the staged interval wrenches.
    Declared floating-root servos instead evaluate in fixed-address device kernels
    before every substep, including graph replay, and compose with the same channels;
    native rendering remains fail-closed. Detached host snapshots support
    finite MuJoCo-based offline recording.
    """

    _fixed_variant_plan: FixedVariantPlan | None = None
    _fixed_variant_realization: FixedVariantRealization | None = None
    _fixed_variant_dof_invweight0: Any | None = None
    _fixed_variant_body_invweight0: Any | None = None
    # External-capture state defaults; the constructor overrides them. They are
    # declared here so constructor-free instances (contract tests built with
    # ``__new__``) take the ordinary, non-capturing, eagerly validated path.
    _external_capture: ExternalGraphCapture | None = None
    _defer_tensor_validation: bool = False
    _floating_root_servos: dict[str, MjwarpFloatingRootServo] = {}

    # Host DR mirrors bound by ``_bind_dr_host_mirrors`` on the cold path
    # (declared here because that helper assigns them by name in a loop).
    _dr_geom_size: np.ndarray
    _dr_geom_rbound: np.ndarray
    _dr_geom_aabb: np.ndarray
    _dr_geom_solref: np.ndarray
    _dr_geom_solimp: np.ndarray
    _dr_dof_damping: np.ndarray
    _dr_dof_frictionloss: np.ndarray
    _actuator_target_kinds: tuple[str, ...]
    _actuator_target_dofs: tuple[int, ...]
    _actuator_gain_scale_compatible: tuple[bool, ...]
    _physics_step_tensor_views: tuple[MjwarpPhysicsStepTensorDataView, ...] = ()
    # The eager default also covers constructor-free instances (see above), so
    # their final-state, derived-constant, and contact refreshes never look for a graph.
    _enable_internal_cuda_graphs: bool = True
    _expanded_model_fields: tuple[str, ...] | None = None
    _active_sensor_names: tuple[str, ...] | None = None
    _cuda_graph_enabled: bool = False
    _skip_intermediate_sensors: bool = False
    _device_model_nosens: Any | None = None
    _masked_set_const: Any | None = None
    _any_reset_flag: Any | None = None
    _default_mocap_pos_device: Any | None = None
    _default_mocap_quat_device: Any | None = None
    _step_graph: Any | None
    _step_skip_sensor_graph: Any | None = None
    _forward_graph: Any | None
    _reset_graph: Any | None
    # Final-state kinematics/sensor refresh shared by the tensor read paths,
    # masked derived-constant refreshes, and the optional per-body contact
    # extraction share the step/reset graph lifecycle.
    _refresh_graph: Any | None
    _masked_set_const_graphs: dict[int, Any]
    _contact_wrench_graph: Any | None = None
    _contact_wrench_views: ContactWrenchViews | None = None
    _contact_wrench_allow_decode: bool = True
    _cuda_graph_disable_reason: str | None
    _device_xfrc_pending: bool
    _kinematics_state_dirty: bool = False
    _tracked_body_names: tuple[str, ...] = ()
    _tracked_body_ids_device: Any | None = None
    _tracked_pos_device: Any | None = None
    _tracked_quat_device: Any | None = None
    _tracked_linvel_device: Any | None = None
    _tracked_angvel_device: Any | None = None
    _tracked_pos_torch: Any | None = None
    _tracked_quat_torch: Any | None = None
    _tracked_linvel_torch: Any | None = None
    _tracked_angvel_torch: Any | None = None
    _tracked_sensor_virtual_slots: dict[str, tuple[str, int, int, str]]
    _tracked_subset_buffers: dict[
        tuple[str, ...], tuple[Any, Any, Any, Any, Any, TrackedBodyStateViews]
    ]
    _kinematic_sensor_names: set[str]
    _tracked_body_state_dirty: bool = False
    _authored_sensor_state_dirty: bool = False
    _mocap_tensor_pending: bool = False
    _host_cache_stale: bool = False
    # Sequence of the newest ``step_tensor`` receipt that no read gate has
    # awaited yet (``None`` once awaited, or once the backend synchronized the
    # device after publishing it).  It is distinct from ``_host_cache_stale``:
    # awaiting a receipt orders device readers and leaves the host NumPy cache
    # behind, while a tensor reset or a mocap write makes that cache stale
    # without any step being pending.
    _pending_step_sequence: int | None = None
    # Guard for the sensor columns the position/velocity kernels read from the
    # live contact records (None when the model has none).
    # ``_contact_record_frozen`` marks the interval between a reset and the
    # next step or forward; the eager defaults keep constructor-free instances
    # off the guard.
    _contact_record_guard: Any = None
    _contact_record_frozen: bool = False
    _solver_capacity: Any = None

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        base_name: str | None = None,
        push_body_name: str | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        add_body_sensors: bool = False,
        tracked_body_names: Sequence[str] | None = None,
        validate_tensor_finite: bool = True,
        defer_tensor_validation: bool = False,
        overflow_check_interval: int = 0,
        skip_intermediate_sensors: bool = True,
        expanded_model_fields: Sequence[str] | None = None,
        enable_internal_cuda_graphs: bool = True,
        active_sensor_names: Sequence[str] | None = None,
        **unexpected_kwargs: Any,
    ) -> None:
        self._composed_scene = None
        self._entity_layout: CompiledSceneLayout | None = None
        self._entity_faulted = False
        self._entity_closed = False
        self._entity_constructing = True
        original = scene
        try:
            require_scene_composition_support(scene, "mjwarp")
            if scene.entity_assets:
                from unisim.scene.mjcf_compiler import compose_scene

                self._composed_scene = compose_scene(scene, num_envs, sim_dt)
                scene = replace(
                    scene,
                    model_file=self._composed_scene.model_file,
                    fixed_variant_plan=self._composed_scene.variant_plan,
                    entity_assets=(),
                    entity_variant=None,
                    fragment_files=[],
                    contact_excludes=(),
                )
            self._initialize(
                scene,
                num_envs,
                sim_dt,
                base_name=base_name,
                push_body_name=push_body_name,
                nconmax=nconmax,
                njmax=njmax,
                add_body_sensors=add_body_sensors,
                tracked_body_names=tracked_body_names,
                validate_tensor_finite=validate_tensor_finite,
                defer_tensor_validation=defer_tensor_validation,
                overflow_check_interval=overflow_check_interval,
                skip_intermediate_sensors=skip_intermediate_sensors,
                expanded_model_fields=expanded_model_fields,
                enable_internal_cuda_graphs=enable_internal_cuda_graphs,
                active_sensor_names=active_sensor_names,
                **unexpected_kwargs,
            )
            if self._composed_scene is not None:
                self._initialize_entities(original)
        except BaseException:
            self._entity_constructing = False
            self.cleanup_scene_assets()
            raise
        self._entity_constructing = False

    def _initialize(
        self,
        scene: SceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        base_name: str | None = None,
        push_body_name: str | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        add_body_sensors: bool = False,
        tracked_body_names: Sequence[str] | None = None,
        validate_tensor_finite: bool = True,
        defer_tensor_validation: bool = False,
        overflow_check_interval: int = 0,
        skip_intermediate_sensors: bool = True,
        expanded_model_fields: Sequence[str] | None = None,
        enable_internal_cuda_graphs: bool = True,
        active_sensor_names: Sequence[str] | None = None,
        **unexpected_kwargs: Any,
    ) -> None:
        self._floating_root_servos: dict[str, MjwarpFloatingRootServo] = {}
        require_scene_composition_support(scene, "mjwarp")
        # Portable FEM meshes become MuJoCo flex objects at model compile time.
        self._deformable_meshes: tuple[DeformableMesh, ...] = tuple(scene.deformable_meshes)
        self._deformable_vertex_bodies: dict[str, list[int]] = {}
        self._deformable_qpos_adr: dict[str, Any] = {}
        self._deformable_qvel_adr: dict[str, Any] = {}
        if unexpected_kwargs:
            names = ", ".join(sorted(unexpected_kwargs))
            raise TypeError(f"MjwarpBackend does not accept backend options: {names}")
        if not isinstance(validate_tensor_finite, bool):
            raise TypeError(
                "MjwarpBackend validate_tensor_finite must be bool, got "
                f"{type(validate_tensor_finite).__name__}"
            )
        if not isinstance(defer_tensor_validation, bool):
            raise TypeError(
                "MjwarpBackend defer_tensor_validation must be bool, got "
                f"{type(defer_tensor_validation).__name__}"
            )
        if not isinstance(skip_intermediate_sensors, bool):
            raise TypeError(
                "MjwarpBackend skip_intermediate_sensors must be bool, got "
                f"{type(skip_intermediate_sensors).__name__}"
            )
        if not isinstance(enable_internal_cuda_graphs, bool):
            raise TypeError(
                "MjwarpBackend enable_internal_cuda_graphs must be bool, got "
                f"{type(enable_internal_cuda_graphs).__name__}"
            )
        expanded_selection = validate_expanded_model_fields(expanded_model_fields)
        if isinstance(num_envs, bool) or int(num_envs) <= 0:
            raise ValueError(f"num_envs must be a positive integer, got {num_envs!r}")
        if float(sim_dt) <= 0.0:
            raise ValueError(f"sim_dt must be positive, got {sim_dt!r}")
        if not isinstance(add_body_sensors, bool):
            raise TypeError(
                "MjwarpBackend add_body_sensors must be bool, got "
                f"{type(add_body_sensors).__name__}"
            )
        if tracked_body_names is not None and (
            isinstance(tracked_body_names, (str, bytes))
            or not isinstance(tracked_body_names, Sequence)
        ):
            raise TypeError(
                "MjwarpBackend tracked_body_names must be a sequence of body names or None"
            )
        selection = None if tracked_body_names is None else tuple(tracked_body_names)
        if selection is not None:
            if not selection or any(not isinstance(name, str) or not name for name in selection):
                raise ValueError(
                    "MjwarpBackend tracked_body_names must contain non-empty body names"
                )
            if len(set(selection)) != len(selection):
                raise ValueError(f"MjwarpBackend tracked_body_names must be unique: {selection}")
            if not add_body_sensors:
                raise ValueError("MjwarpBackend tracked_body_names requires add_body_sensors=True")
        nconmax = self._require_capacity(nconmax, name="nconmax", default=512)
        njmax = self._require_capacity(njmax, name="njmax", default=512)
        if push_body_name is not None and not isinstance(push_body_name, str):
            raise TypeError(
                "MjwarpBackend push_body_name must be str or None, got "
                f"{type(push_body_name).__name__}"
            )

        deps = load_mjwarp_dependencies()
        from .solver_capacity import validate_check_interval

        overflow_check_interval = validate_check_interval(overflow_check_interval)
        device = deps.warp.get_device()
        if not bool(device.is_cuda):
            raise RuntimeError(
                "mjwarp backend requires an active CUDA Warp device; choose a CUDA-capable "
                "host or select the mujoco backend."
            )

        if active_sensor_names is not None:
            if isinstance(active_sensor_names, (str, bytes)) or not isinstance(
                active_sensor_names, Sequence
            ):
                raise TypeError(
                    "MjwarpBackend active_sensor_names must be a sequence of sensor names or None"
                )
            active_tuple = tuple(active_sensor_names)
            if any(not isinstance(name, str) or not name for name in active_tuple):
                raise ValueError(
                    "MjwarpBackend active_sensor_names must contain non-empty sensor names"
                )
            if len(set(active_tuple)) != len(active_tuple):
                raise ValueError(
                    f"MjwarpBackend active_sensor_names must be unique: {active_tuple}"
                )
            active_sensors: tuple[str, ...] | None = active_tuple
        else:
            active_sensors = None
        self._active_sensor_names = active_sensors

        scene_context = materialize_scene(
            scene,
            add_body_sensors=add_body_sensors,
            tracked_body_names=selection,
            active_sensor_names=active_sensors,
        )
        self._scene_cleanup_handle = scene_context.cleanup_handle
        self.scene_model_file = scene_context.diagnostic_model_file
        self.scene_visual_model_file = str(
            scene_context.visual_model_file or scene.visual_model_file or scene.model_file
        )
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
        self._playback_model_validated = False
        self._tracked_body_state_dirty = False
        self._tracked_body_host_dirty = False
        self._host_cache_stale = False
        self.backend_type = "mjwarp"
        self._num_envs = int(num_envs)
        self._sim_dt = float(sim_dt)
        self._base_name = base_name
        self._push_body_name = push_body_name
        self._nconmax = nconmax
        self._njmax = njmax
        self._add_body_sensors = add_body_sensors
        # Hot-path tensor operands (step ctrl, generalized forces, interval
        # pushes/wrenches/velocity deltas) are checked for finiteness with a
        # blocking device-to-host read. A caller that already validates those
        # tensors on the device (for example with a deferred verdict polled at
        # a fixed boundary) may disable this check to keep stepping
        # asynchronous; structural checks and reset-path value rules remain.
        self._validate_tensor_finite = validate_tensor_finite
        # Deferred mode (or an active external capture) latches tensor value
        # verdicts into fixed-address device flags instead of reading them on
        # the host; ``flush_tensor_validation`` publishes them with one read.
        self._defer_tensor_validation = defer_tensor_validation
        self._expanded_model_fields = expanded_selection
        self._enable_internal_cuda_graphs = enable_internal_cuda_graphs
        self._tensor_verdicts = DeviceVerdicts()
        self._external_capture: ExternalGraphCapture | None = None
        self._tracked_body_names = scene_context.tracked_body_names
        self._tracked_sensor_virtual_slots: dict[str, tuple[str, int, int, str]] = {}
        self._tracked_sensor_names: set[str] = set()
        self._tracked_subset_buffers: dict[
            tuple[str, ...], tuple[Any, Any, Any, Any, Any, TrackedBodyStateViews]
        ] = {}
        self._kinematics_state_dirty = False
        self._masked_set_const_graphs: dict[int, Any] = {}
        self._masked_kinematics_refresh_graph: Any = None
        self._state_torch_views: dict[str, Any] = {}
        self._verdict_flag_wp_cache: dict[str, tuple[int, Any]] = {}
        self._sensor_torch_views: dict[str, Any] = {}
        self._body_pair_sensor_plans: dict[str, MjwarpBodyPairContactPlan] = {}
        self._mocap_pose_bindings: dict[str, MocapPoseBinding] = {}
        self._mocap_tensor_pending = False
        self._body_pair_contact_views: dict[str, BodyPairContactData] = {}
        self._body_pair_contact_batches: dict[tuple[str, ...], BodyPairContactBatch] = {}
        self._body_pair_contacts_stale = False
        self._body_pair_contacts_allow_decode = True
        self._authored_sensor_state_dirty = False
        self._dynamic_sensor_rows = np.empty(0, dtype=np.intp)
        self._dynamic_sensor_column_mask: Any | None = None
        self._dynamic_sensor_column_mask_wp: Any | None = None
        self._kinematic_sensor_names: set[str] = set()
        self._body_pair_contact_scratch_ids: Any | None = None
        self._body_pair_contact_scratch_force: Any | None = None
        self._body_pair_contact_geom_body: Any | None = None
        self._body_pair_contact_ordinals: Any | None = None
        self._body_pair_contact_index: _MjwarpBodyPairContactIndex | None = None
        self._contact_wrench_graph = None
        self._contact_wrench_views = None
        self._contact_wrench_geom_body_source: Any | None = None
        self._contact_wrench_geom_body: Any | None = None
        self._contact_wrench_ids: Any | None = None
        self._contact_wrench_forces: Any | None = None
        self._contact_wrench_wrench: Any | None = None
        self._contact_wrench_count: Any | None = None
        self._contact_wrench_position: Any | None = None
        self._contact_wrench_launch: Callable[..., None] | None = None
        self._contact_wrench_allow_decode = True
        # Live Torch views of per-world DR Model fields (separate from the
        # Data-field views above) plus the set of host mirrors a device-side
        # scatter has left stale.
        self._model_torch_views: dict[str, Any] = {}
        self._dr_mirror_stale: set[str] = set()

        self._mujoco = deps.mujoco
        self._mujoco_warp = deps.mujoco_warp
        self._warp = deps.warp
        self._skip_intermediate_sensors = bool(skip_intermediate_sensors)
        self._fixed_variant_plan: FixedVariantPlan | None = scene.fixed_variant_plan
        self._fixed_variant_realization: FixedVariantRealization | None = None
        if self._fixed_variant_plan is not None:
            self._fixed_variant_plan.validate(self._num_envs)
            self._fixed_variant_realization = prepare_fixed_variants(
                self._fixed_variant_plan,
                sim_dt=self._sim_dt,
                sensor_body_names=(),
            )
        if self._fixed_variant_realization is None:
            try:
                if self._deformable_meshes:
                    spec = deps.mujoco.MjSpec.from_file(scene_context.source_model_file)
                    from unisim.backend.mujoco.deformable import inject_deformables

                    vertex_bodies = inject_deformables(spec, self._deformable_meshes)
                    self._cpu_model = spec.compile()
                    self._deformable_vertex_bodies = {
                        name: [
                            deps.mujoco.mj_name2id(
                                self._cpu_model, deps.mujoco.mjtObj.mjOBJ_BODY, body
                            )
                            for body in bodies
                        ]
                        for name, bodies in vertex_bodies.items()
                    }
                    for name, bodies in vertex_bodies.items():
                        joint_ids = [
                            deps.mujoco.mj_name2id(
                                self._cpu_model, deps.mujoco.mjtObj.mjOBJ_JOINT, body
                            )
                            for body in bodies
                        ]
                        self._deformable_qpos_adr[name] = np.array(
                            [self._cpu_model.jnt_qposadr[j] for j in joint_ids]
                        )
                        self._deformable_qvel_adr[name] = np.array(
                            [self._cpu_model.jnt_dofadr[j] for j in joint_ids]
                        )
                else:
                    self._cpu_model = deps.mujoco.MjModel.from_xml_path(
                        scene_context.source_model_file
                    )
            finally:
                # The materialized source (fragment merge and/or injected tracking
                # sensors) is only needed to compile the model; release the
                # temporary files immediately like the MuJoCo backend does.
                self.cleanup_scene_assets()
        else:
            self._cpu_model = self._fixed_variant_realization.canonical_model
            self.cleanup_scene_assets()
        # mujoco_warp may flatten the solver body tree. Preserve the compiled
        # source parentage for public ray ancestry before the device upload.
        self._source_body_parent_ids = np.asarray(
            self._cpu_model.body_parentid, dtype=np.intp
        ).copy()
        report_requested = mujoco_model_configuration(self._cpu_model, self._mujoco)
        self._cpu_model.opt.timestep = self._sim_dt
        self._device_model = deps.mujoco_warp.put_model(self._cpu_model)
        self._device_data = deps.mujoco_warp.make_data(
            self._cpu_model,
            nworld=self._num_envs,
            # These capacities are owner-configured cold-path physical storage
            # limits.  They are intentionally not inferred or changed during a
            # rollout: a task must select and validate its own safe budget.
            nconmax=nconmax,
            njmax=njmax,
        )
        from .solver_capacity import SolverCapacityMonitor

        self._overflow_check_interval = overflow_check_interval
        self._solver_capacity = SolverCapacityMonitor(
            self._device_data,
            nconmax=nconmax,
            njmax=njmax,
            interval=overflow_check_interval,
        )

        # Persistent generalized-force injection uses fixed-address storage.
        # qfrc_applied is native persistent control state. xfrc_applied is also
        # the one-shot interval channel, so persistent body wrenches are kept
        # separately and composed into it at each public step boundary.
        self._persistent_joint_f = self._torch_view(self._device_data.qfrc_applied)
        import torch

        self._persistent_joint_f_scratch = torch.empty_like(self._persistent_joint_f)

        self._nq = int(self._cpu_model.nq)
        self._nv = int(self._cpu_model.nv)
        self._nu = int(self._cpu_model.nu)
        self._nbody = int(self._cpu_model.nbody)
        self._root_qpos_dim, self._root_qvel_dim = self._root_state_dims()
        self._num_dof_pos = self._nq - self._root_qpos_dim
        self._num_dof_vel = self._nv - self._root_qvel_dim

        self._sensor_slots, self._sensor_id_by_name = self._bind_sensor_slots()
        self._body_pair_sensor_plans = self._scan_body_pair_contact_sensors()
        self._dynamic_sensor_rows = self._resolve_dynamic_sensor_rows()
        if self._dynamic_sensor_rows.size:
            import torch

            sensor_device = self._torch_view(self._device_data.sensordata).device
            columns = torch.as_tensor(
                self._dynamic_sensor_rows, dtype=torch.int64, device=sensor_device
            )
            mask = torch.zeros(
                self._device_data.sensordata.shape[1], dtype=torch.bool, device=sensor_device
            )
            mask[columns] = True
            self._dynamic_sensor_column_mask = mask
            self._dynamic_sensor_column_mask_wp = self._warp.from_torch(mask)
        self._kinematic_sensor_names = self._resolve_kinematic_sensor_names()
        self._bind_contact_record_sensors()
        self._keyframe_qpos = self._bind_keyframes()
        self._body_ids = self._bind_names(deps.mujoco.mjtObj.mjOBJ_BODY, self._nbody)
        self._joint_ids = self._bind_names(
            deps.mujoco.mjtObj.mjOBJ_JOINT,
            int(self._cpu_model.njnt),
        )
        if self._base_name is None:
            self._base_body_id: int | None = None
        else:
            try:
                self._base_body_id = self._body_ids[self._base_name]
            except KeyError as exc:
                raise ValueError(
                    f"Base body {self._base_name!r} not found in mjwarp model"
                ) from exc
        self._geom_ids = self._bind_names(deps.mujoco.mjtObj.mjOBJ_GEOM, int(self._cpu_model.ngeom))
        self._site_ids = self._bind_names(deps.mujoco.mjtObj.mjOBJ_SITE, int(self._cpu_model.nsite))
        self._push_body_id = self._resolve_push_body_id()
        self._compiled_index = CompiledModelIndex.from_model(self._cpu_model)
        self._interval_root_velocity_qvel_ids = self._resolve_interval_root_velocity_qvel_ids()
        # Per-world DR expansion replaces model arrays, so it must run on the
        # cold path before the first forward and before CUDA graph capture
        # (captured pointers would otherwise keep reading the shared arrays).
        # Later DR writes are in-place ``assign`` uploads into the expanded
        # arrays and therefore stay graph-safe.
        expand_model_fields(
            self._warp,
            self._device_model,
            self._num_envs,
            fields=self._expanded_model_fields,
        )
        if self._fixed_variant_realization is not None:
            assert self._fixed_variant_plan is not None
            install_fixed_variant_fields(
                self._warp,
                self._device_model,
                self._fixed_variant_realization,
                self._fixed_variant_plan.assignment,
            )
            # Refresh dependent constants before any host mirror or CUDA graph
            # captures these fixed per-world allocations. The compiler's
            # inverse-weight rows are variant inputs, not set_const outputs.
            self._fixed_variant_dof_invweight0 = self._warp.clone(self._device_model.dof_invweight0)
            self._fixed_variant_body_invweight0 = self._warp.clone(
                self._device_model.body_invweight0
            )
            self._mujoco_warp.set_const(self._device_model, self._device_data)
            self._restore_fixed_variant_inputs()
            self._refresh_fixed_variant_static_frames()
        self._bind_dr_host_mirrors()
        self._geom_bounds = PrimitiveGeomBounds(self._cpu_model.geom_type, deps.mujoco.mjtGeom)
        mocap_bodies = np.flatnonzero(self._cpu_model.body_mocapid >= 0)
        mocap_bodies = mocap_bodies[np.argsort(self._cpu_model.body_mocapid[mocap_bodies])]
        self._nmocap = len(mocap_bodies)
        self._default_mocap_pos = self._cpu_model.body_pos[mocap_bodies].astype(np.float32)
        self._default_mocap_quat = self._cpu_model.body_quat[mocap_bodies].astype(np.float32)
        self._mocap_pos = np.broadcast_to(
            self._default_mocap_pos, (self._num_envs, len(mocap_bodies), 3)
        ).copy()
        self._mocap_quat = np.broadcast_to(
            self._default_mocap_quat, (self._num_envs, len(mocap_bodies), 4)
        ).copy()
        self._xfrc_staging = np.zeros((self._num_envs, self._nbody, 6), dtype=np.float32)
        self._xfrc_pending = False
        # Persistent body wrenches must not alias the one-shot native channel.
        # This adapter-owned allocation is written only by explicit force control
        # writes, while xfrc_applied is recomposed at public step boundaries.
        self._persistent_body_f = torch.zeros(
            (self._num_envs, self._nbody, 6),
            dtype=torch.float32,
            device=self._persistent_joint_f.device,
        )
        self._servo_base_xfrc = deps.warp.zeros(
            (self._num_envs, self._nbody),
            dtype=deps.warp.spatial_vector,
            device=self._device_data.qpos.device,
        )
        self._servo_base_xfrc_torch = self._torch_view(self._servo_base_xfrc)
        # Device-resident interval pushes are staged directly in xfrc_applied.
        # This flag is separate from the host mirror so tensor operation never
        # has to publish or mutate that mirror merely to stage a push.
        self._device_xfrc_pending = False
        self._actuator_names = tuple(
            deps.mujoco.mj_id2name(
                self._cpu_model,
                deps.mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_id,
            )
            or ""
            for actuator_id in range(self._nu)
        )
        self._actuator_ctrl_range = np.asarray(
            self._cpu_model.actuator_ctrlrange,
            dtype=np.float32,
        ).copy()
        self._joint_range = self._bind_joint_range()
        self._bind_actuator_gain_scale_metadata()

        # All host getters below return views into these stable pinned host
        # buffers. They are refreshed only by _refresh_host_cache(), called
        # after a device step or a reset/forward lifecycle barrier. Keeping the
        # Warp storage alive lets D2H copies target the public NumPy cache
        # directly instead of allocating a temporary array on every refresh.
        self._pinned_storage_owners: list[CaptureSafeRelease] = []
        self._qpos_cache_storage, self._qpos_cache = self._allocate_pinned_host_cache(
            self._device_data.qpos
        )
        self._qvel_cache_storage, self._qvel_cache = self._allocate_pinned_host_cache(
            self._device_data.qvel
        )
        self._time_cache = np.zeros((self._num_envs,), dtype=np.float32)
        self._sensor_cache_storage, self._sensor_cache = self._allocate_pinned_host_cache(
            self._device_data.sensordata
        )
        self._ctrl_staging = np.zeros((self._num_envs, self._nu), dtype=np.float32)
        self._reset_mask_host = np.zeros((self._num_envs,), dtype=np.bool_)
        self._reset_mask_device = deps.warp.zeros(self._num_envs, dtype=bool)
        self._any_reset_flag = deps.warp.zeros(
            1, dtype=int, device=self._device_data.qpos.device
        )
        from .fast_kernels import MaskedSetConstRunner, make_nosens_model

        if bool(getattr(self._device_model, "has_sensor_history", False)):
            self._skip_intermediate_sensors = False
        self._device_model_nosens = make_nosens_model(self._device_model)
        self._masked_set_const = MaskedSetConstRunner(
            self._cpu_model, self._device_model, self._device_data
        )
        if self._nmocap:
            self._default_mocap_pos_device = deps.warp.array(
                np.ascontiguousarray(self._default_mocap_pos, dtype=np.float32),
                dtype=deps.warp.vec3,
                device=self._device_data.qpos.device,
            )
            self._default_mocap_quat_device = deps.warp.array(
                np.ascontiguousarray(self._default_mocap_quat, dtype=np.float32),
                dtype=deps.warp.quat,
                device=self._device_data.qpos.device,
            )
        else:
            self._default_mocap_pos_device = None
            self._default_mocap_quat_device = None
        self._tensor_reset_defaults: dict[str, Any] | None = None
        self._torch_true_verdict: Any | None = None
        self._completion_sequence = 0
        self._completion_producer_id = f"mjwarp-{id(self):016x}"
        # Native tracked-body buffers are extracted directly from xpos/xquat/cvel/subtree_com
        # without injecting XML tracking sensors.
        self._body_id_to_tracked_idx: np.ndarray | None = None
        if self._add_body_sensors:
            self._bind_tracked_body_state()
        # Begin from explicit model defaults, run a forward barrier, and cache
        # the resulting sensors/kinematics.  This avoids an uninitialized host
        # cache before NpEnv's first selected-row reset.
        defaults = np.broadcast_to(
            np.asarray(self._cpu_model.qpos0, dtype=np.float32),
            (self._num_envs, self._nq),
        )
        np.copyto(self._qpos_cache, defaults)
        self._qvel_cache.fill(0.0)
        self._upload(self._device_data.qpos, self._qpos_cache)
        self._upload(self._device_data.qvel, self._qvel_cache)
        self._mujoco_warp.forward(self._device_model, self._device_data)
        self._launch_tracked_body_extract(mask=None)
        self._synchronize()
        self._refresh_host_cache()
        if self._tracked_body_names:
            self._download_tracked_body_host_cache()
        self._initialize_cuda_graphs(device)
        self._capture_import_report(report_requested)
        if self._fixed_variant_realization is not None:
            self._fixed_variant_realization = replace(
                self._fixed_variant_realization, report_requested=()
            )

    def _initialize_entities(self, scene: SceneCfg) -> None:
        from unisim.scene.mjcf_compiler import _layout_without_geoms, compile_scene_layout

        assert self._composed_scene is not None
        layout = compile_scene_layout(self._cpu_model, scene.entity_assets)
        if self._deformable_meshes:
            # Flex vertices are injected after the portable composition pass
            # and own additional qpos/qvel/body columns outside every entity.
            # The entity topology and public addresses must remain identical,
            # while the compiled dimensions grow by the external flex columns.
            if self._composed_scene.layout.entities != layout.entities:
                raise ValueError(
                    "scene entity layouts differ after portable flex injection"
                )
            self._composed_scene = replace(self._composed_scene, layout=layout)
        else:
            self._composed_scene.layout.require_same_layout(layout)
        self._entity_layout = layout
        self._compiled_index.validate_entity_layout(layout)
        self._entity_reset_impacts = bind_reset_impacts(
            layout, self._cpu_model.actuator_actadr, self._cpu_model.actuator_actnum
        )
        self._entity_root_ids = tuple(
            entity.body_ids[entity.body_names.index(entity.root_body)] for entity in layout.entities
        )
        self._entity_mocap_ids = tuple(
            int(self._cpu_model.body_mocapid[i]) for i in self._entity_root_ids
        )
        plan = self._composed_scene.variant_plan
        default_source_indices = (
            (0,) if plan is None else tuple(sorted({int(source) for source in plan.assignment}))
        )
        source_rows = {source: row for row, source in enumerate(default_source_indices)}
        files = (
            [self._composed_scene.model_file]
            if plan is None
            else [plan.variants[source].model_file for source in default_source_indices]
        )
        values: dict[str, list[np.ndarray]] = {
            name: [] for name in ("qpos", "qvel", "ctrl", "act", "time", "mocap_pos", "mocap_quat")
        }
        # Uniform-public catalogs may omit optional mesh-geom slots per variant
        # (restricted to mesh slots by prepare_fixed_variants), so per-variant
        # models only share the geom-stripped public topology.
        uniform = plan is not None and plan.layout is FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT
        core_layout = _layout_without_geoms(layout) if uniform else layout
        for file in files:
            model = self._mujoco.MjModel.from_xml_path(file)
            file_layout = compile_scene_layout(model, scene.entity_assets)
            if self._deformable_meshes:
                # The source file is the pre-injection model; its dimensions do
                # not include the externally owned flex vertex bodies. Entity
                # topology must still agree, while the compiled injected model
                # carries the final qpos/qvel/body dimensions.
                if file_layout.entities != layout.entities:
                    raise ValueError("source and injected entity layouts differ")
            elif uniform:
                core_layout.require_same_layout(_layout_without_geoms(file_layout))
            else:
                layout.require_same_layout(file_layout)
            data = self._mujoco.MjData(model)
            if scene.default_keyframe_name is not None:
                key = self._mujoco.mj_name2id(
                    model, self._mujoco.mjtObj.mjOBJ_KEY, scene.default_keyframe_name
                )
                self._mujoco.mj_resetDataKeyframe(model, data, key)
            for name in values:
                values[name].append(np.asarray(getattr(data, name), dtype=np.float32).copy())
        assignment = np.zeros(self._num_envs, dtype=int) if plan is None else plan.assignment
        default_row_indices = np.asarray(
            [source_rows[int(source)] for source in assignment], dtype=np.intp
        )
        self._entity_defaults = {
            name: np.stack(items)[default_row_indices] for name, items in values.items()
        }
        for name, array in self._entity_defaults.items():
            self._upload(getattr(self._device_data, name), array)
        self._ctrl_staging[:] = self._entity_defaults["ctrl"]
        self._mocap_pos[:] = self._entity_defaults["mocap_pos"]
        self._mocap_quat[:] = self._entity_defaults["mocap_quat"]
        self._time_cache[:] = self._entity_defaults["time"]
        self._execute_device_forward()
        self._synchronize()
        self._refresh_host_cache()
        if self._tracked_body_names:
            self._download_tracked_body_host_cache()
        fields = []
        actual = {name: getattr(self._device_data, name).numpy() for name in self._entity_defaults}
        groups = (
            ((None, np.arange(self._num_envs)),)
            if plan is None
            else tuple(
                (str(variant), np.flatnonzero(plan.assignment == variant))
                for variant in default_source_indices
            )
        )
        for variant, rows in groups:
            scope = ConfigurationScope(env_ids=tuple(int(row) for row in rows), variant=variant)
            requested = {
                name: values[rows].tolist() for name, values in self._entity_defaults.items()
            }
            effective = {name: values[rows].tolist() for name, values in actual.items()}
            fields.append(
                ConfigurationField(
                    "entity.initial_defaults",
                    requested,
                    effective,
                    difference="exact" if requested == effective else "approximate",
                    provenance=(
                        ConfigurationProvenance(
                            "adapter_setting",
                            "Per-environment defaults from composed sources and selected named key",
                        ),
                        ConfigurationProvenance(
                            "engine_readback",
                            "Warp main Data after initialization uploads and forward barrier",
                        ),
                    ),
                    scope=scope,
                    reason="Initial construction snapshot, not current state. Root pose uses "
                    "EntityInitialState and root velocity zero, overriding source/key roots. "
                    "Joint/control/activation defaults come from compiled source keys or qpos0.",
                )
            )
        self._import_report = replace(
            self._import_report, fields=self._import_report.fields + tuple(fields)
        )

    def _require_entity_healthy(self) -> None:
        release_parked()  # a host-side entry outside any capture
        if getattr(self, "_entity_faulted", False):
            raise RuntimeError("MJWarp backend is faulted after native submission; reconstruct it")
        if getattr(self, "_entity_closed", False):
            raise RuntimeError("MJWarp backend is closed")

    def get_scene_layout(self) -> CompiledSceneLayout:
        self._require_entity_healthy()
        if self._entity_layout is None:
            return super().get_scene_layout()
        return self._entity_layout

    def get_ray_scene_description(
        self, body_names: Sequence[str] | None = None
    ) -> RaySceneDescription:
        """Return detached ray geometry; native MJWarp types never cross."""
        return ray_scene_from_mujoco_model(self._cpu_model, body_names=body_names)

    def get_terrain_spawn_data(self) -> TerrainSpawnData | None:
        return self._terrain_spawn_data

    def get_ray_collision_description(
        self, body_names: Sequence[str] | None = None
    ) -> RayCollisionDescription:
        """Return detached collision geometry; native MJWarp types never cross."""
        return ray_collision_from_mujoco_model(
            self._cpu_model,
            body_names=body_names,
            body_parent_ids=self._source_body_parent_ids,
        )

    def get_ray_geometry_state(self, body_names: Sequence[str] | None = None) -> RayGeometryState:
        """Return per-world geometry state on the public ray geom axis."""
        self._require_entity_healthy()
        collision = self.get_ray_collision_description(body_names)
        names = tuple(collision.geom_names)
        all_names = tuple(
            self._cpu_model.geom(index).name or f"geom_{index}"
            for index in range(int(self._cpu_model.ngeom))
        )
        selected = np.asarray([all_names.index(name) for name in names], dtype=np.intp)
        sizes = np.asarray(self._dr_geom_size, dtype=np.float64)[:, selected].copy()
        realization = self._fixed_variant_realization
        if realization is None:
            local_pos = np.broadcast_to(
                np.asarray(self._cpu_model.geom_pos, dtype=np.float64)[selected],
                (self._num_envs, selected.size, 3),
            ).copy()
            local_quat = np.broadcast_to(
                np.asarray(self._cpu_model.geom_quat, dtype=np.float64)[selected],
                (self._num_envs, selected.size, 4),
            ).copy()
            native_mesh_ids = np.broadcast_to(
                np.asarray(self._cpu_model.geom_dataid, dtype=np.int32)[selected],
                (self._num_envs, selected.size),
            ).copy()
        else:
            rows = np.asarray(self._reset_default_assignment, dtype=np.intp)
            local_pos = np.asarray(realization.fields["geom_pos"], dtype=np.float64)[rows][
                :, selected
            ].copy()
            local_quat = np.asarray(realization.fields["geom_quat"], dtype=np.float64)[rows][
                :, selected
            ].copy()
            native_mesh_ids = np.asarray(realization.geom_dataid, dtype=np.int32)[rows][
                :, selected
            ].copy()

        native_types = np.asarray(self._cpu_model.geom_type, dtype=np.int32)[selected]
        enabled = native_mesh_ids >= 0
        enabled[:, native_types != int(self._mujoco.mjtGeom.mjGEOM_MESH)] = True
        asset_ids = tuple(mesh.asset_id for mesh in collision.meshes)
        asset_index: dict[str, int] = {}
        for kind, count in (("mesh", self._cpu_model.nmesh), ("hfield", self._cpu_model.nhfield)):
            for data_id in range(int(count)):
                asset = getattr(self._cpu_model, kind)(data_id)
                key = f"mujoco:{kind}:{asset.name if asset.name else data_id}"
                if key in asset_ids and key not in asset_index:
                    asset_index[key] = asset_ids.index(key)
        mesh_ids = np.full((self._num_envs, selected.size), -1, dtype=np.int32)
        mesh_type = int(self._mujoco.mjtGeom.mjGEOM_MESH)
        hfield_type = int(self._mujoco.mjtGeom.mjGEOM_HFIELD)
        for env in range(self._num_envs):
            for public_geom, native_geom in enumerate(selected):
                data_id = int(native_mesh_ids[env, public_geom])
                if data_id < 0:
                    continue
                if int(native_types[public_geom]) == mesh_type:
                    asset = self._cpu_model.mesh(data_id)
                    key = f"mujoco:mesh:{asset.name if asset.name else data_id}"
                elif int(native_types[public_geom]) == hfield_type:
                    asset = self._cpu_model.hfield(data_id)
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
        return ray_site_frames_from_mujoco_model(self._cpu_model, site_names)

    def _require_render_projection(self) -> None:
        self._require_entity_healthy()
        require_canonical_render_scene(
            fixed_variants=self._fixed_variant_realization is not None,
            generated_terrain=self.terrain_origins is not None,
        )

    def _visual_model(self) -> Any:
        """Compile the shared visual twin from the playback model path."""
        return self._mujoco.MjModel.from_xml_path(str(self.get_playback_model()))

    def _physics_model(self) -> Any:
        return self._cpu_model

    def _current_geom_sizes(self) -> np.ndarray:
        self._require_fresh_dr_mirror("geom_size")
        return self._dr_geom_size

    def _body_pose_rows(self, body_names: Sequence[str] | None) -> BodyPoseRows:
        """Resolve the pose axis through the public aliases of the compiled model."""
        return body_pose_rows(
            self._cpu_model,
            body_names,
            tracked_names=self._tracked_body_names or (),
            variants=getattr(self, "_fixed_variant_realization", None) is not None,
        )

    def _perception_limits(self) -> Mapping[str, str]:
        limits: dict[str, str] = {}
        if not self._tracked_body_names:
            reason = (
                "mjwarp publishes body poses from its tracked-body sensors; construct it "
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
        roots = np.zeros((len(ids), 13), dtype=np.float32)
        if owner.root_mode == "kinematic":
            mocap = self._entity_mocap_ids[index]
            roots[:, :3] = self._entity_defaults["mocap_pos"][ids, mocap]
            roots[:, 3:7] = self._entity_defaults["mocap_quat"][ids, mocap]
        elif owner.root_mode == "fixed":
            roots[:, :3] = self._cpu_model.body_pos[self._entity_root_ids[index]]
            roots[:, 3:7] = self._cpu_model.body_quat[self._entity_root_ids[index]]
        return entity_state_snapshot(
            owner, self._entity_defaults["qpos"][ids], self._entity_defaults["qvel"][ids], roots
        )

    def _entity_roots(self) -> np.ndarray:
        self._sync_host_cache()
        layout = self.get_scene_layout()
        result = np.zeros((self._num_envs, len(layout.entities), 13), dtype=np.float32)
        for index, entity in enumerate(layout.entities):
            if entity.root_mode == "floating":
                state = entity_state_snapshot(entity, self._qpos_cache, self._qvel_cache)
                result[:, index, :7] = state["root_pose"]
                result[:, index, 7:] = state["root_velocity"]
            elif entity.root_mode == "kinematic":
                mocap = self._entity_mocap_ids[index]
                result[:, index, :3] = self._mocap_pos[:, mocap]
                result[:, index, 3:7] = self._mocap_quat[:, mocap]
            else:
                body = self._entity_root_ids[index]
                result[:, index, :3] = self._cpu_model.body_pos[body]
                result[:, index, 3:7] = self._cpu_model.body_quat[body]
        return result

    def get_entity_state(self, entity: str) -> Mapping[str, np.ndarray]:
        if getattr(self, "_host_cache_stale", False):
            self._sync_host_cache()
        layout = self.get_scene_layout()
        item = layout.get_entity(entity)
        if item.root_mode == "floating":
            return entity_state_snapshot(item, self._qpos_cache, self._qvel_cache)
        index = layout.entities.index(item)
        root = np.zeros((self._num_envs, 13), dtype=np.float32)
        if item.root_mode == "kinematic":
            mocap = self._entity_mocap_ids[index]
            root[:, :3] = self._mocap_pos[:, mocap]
            root[:, 3:7] = self._mocap_quat[:, mocap]
        else:
            body = self._entity_root_ids[index]
            root[:, :3] = self._cpu_model.body_pos[body]
            root[:, 3:7] = self._cpu_model.body_quat[body]
        return entity_state_snapshot(item, self._qpos_cache, self._qvel_cache, root)

    def _entity_persistent_channels(self) -> dict[str, np.ndarray]:
        """One explicit reset-barrier download, never a query hot-path transfer."""
        return {
            name: getattr(self._device_data, name).numpy().copy()
            for name in ("ctrl", "act", "qfrc_applied", "xfrc_applied", "qacc_warmstart")
        }

    def _commit_state(self, plan: StateCommitPlan) -> dict[str, float]:
        """Submit every reset intent through one main Data/native barrier."""
        self._require_entity_healthy()
        rows = plan.rows
        timing = {
            name: 0.0
            for name in (
                "reset_upload_ms",
                "reset_forward_ms",
                "host_cache_refresh_ms",
                "model_update_ms",
            )
        }
        if not rows.size:
            return timing
        complement = np.ones(self._num_envs, dtype=bool)
        complement[rows] = False
        sensors = self._sensor_cache.copy()
        dirty = self._tracked_body_state_dirty
        updates = plan.model_updates
        try:
            start = time.perf_counter()
            self._apply_model_updates(updates)
            timing["model_update_ms"] = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            if plan.reset_world:
                with self._torch_execution_context(self._persistent_joint_f.device):
                    self._save_persistent_joint_force()
                    self._reset_mask_host.fill(False)
                    self._reset_mask_host[rows] = True
                    self._upload(self._reset_mask_device, self._reset_mask_host)
                    self._execute_device_reset()
                    self._restore_persistent_generalized_forces()
            self._upload(self._device_data.qpos, plan.qpos)
            self._upload(self._device_data.qvel, plan.qvel)
            self._upload(self._device_data.mocap_pos, plan.mocap_pos)
            self._upload(self._device_data.mocap_quat, plan.mocap_quat)
            self._upload(self._device_data.time, plan.time)
            for name, values in plan.channels.items():
                if name in ("qfrc_applied", "xfrc_applied"):
                    # Persistent generalized-force channels are control state
                    # and survive resets; skip the transient reset snapshot.
                    continue
                self._upload(getattr(self._device_data, name), values)
            timing["reset_upload_ms"] = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            self._execute_device_forward()
            self._launch_tracked_body_extract(mask=None)
            # Forward may update warmstart; retain unselected channels exactly
            # and the explicitly cleared selected warmstart for the next step.
            self._upload(self._device_data.qacc_warmstart, plan.channels["qacc_warmstart"])
            for view in self._physics_step_tensor_views:
                view._reset_host_rows(rows)
            self._clear_contact_wrench_rows(rows)
            self._synchronize()
            timing["reset_forward_ms"] = (time.perf_counter() - start) * 1000.0
            start = time.perf_counter()
            self._refresh_host_cache()
            if self._tracked_body_names:
                self._download_tracked_body_host_cache()
            self._sensor_cache[complement] = sensors[complement]
            if plan.entity_names is not None:
                # Authoritative authored force/contact snapshots on untouched
                # entities must not advance merely because another root moved.
                prefixes = tuple(name + "/" for name in plan.entity_names)
                for name, (start, width) in self._sensor_slots.items():
                    if not name.startswith(prefixes):
                        self._sensor_cache[rows, start : start + width] = sensors[
                            rows, start : start + width
                        ]
            self._ctrl_staging[:] = plan.channels["ctrl"]
            self._mocap_pos[:] = plan.mocap_pos
            self._mocap_quat[:] = plan.mocap_quat
            self._time_cache[:] = plan.time
            self._xfrc_staging[:] = plan.staged_wrenches
            self._xfrc_pending = bool(np.any(plan.staged_wrenches))
            self._device_xfrc_pending = False
            # Persistent generalized-force controls are reset-independent.
            self._kinematics_state_dirty = False
            self._tracked_body_state_dirty = dirty
            self._authored_sensor_state_dirty = dirty
            self._body_pair_contacts_stale = dirty
            self._host_cache_stale = False
            timing["host_cache_refresh_ms"] = (time.perf_counter() - start) * 1000.0
        except BaseException:
            self._entity_faulted = True
            raise
        return timing

    def _apply_model_updates(self, updates: ModelUpdates) -> None:
        """Upload validated per-world model fields and refresh derived constants."""
        for name, values in updates.fields.items():
            mirror = getattr(self, f"_dr_{name}")
            mirror[:] = values
            target = (
                self._device_model.opt.gravity
                if name == "gravity"
                else getattr(self._device_model, name)
            )
            self._upload(target, mirror)
        if updates.refresh in (1, 2):
            self._refresh_derived_constants(updates.refresh, restore=True)
        for name, values in updates.actuator_fields.items():
            mirror = getattr(self, f"_dr_{name}")
            mirror[:] = values
            self._upload(getattr(self._device_model, name), mirror)

    def reset_entities(self, request: SceneResetRequest) -> None:
        self._sync_host_cache()
        layout = self.get_scene_layout()
        prepared = prepare_scene_reset(
            layout, request, self._qpos_cache, self._qvel_cache, self._entity_roots()
        )
        bound = prepared.binding
        rows = prepared.env_ids
        qpos, qvel = self._qpos_cache.copy(), self._qvel_cache.copy()
        qcols, vcols = np.flatnonzero(prepared.qpos_mask), np.flatnonzero(prepared.qvel_mask)
        qpos[np.ix_(rows, qcols)] = prepared.qpos[:, qcols]
        qvel[np.ix_(rows, vcols)] = prepared.qvel[:, vcols]
        mpos, mquat = self._mocap_pos.copy(), self._mocap_quat.copy()
        for index, entity in enumerate(layout.entities):
            if entity.root_mode == "kinematic" and prepared.root_mask[index, 0]:
                mocap = self._entity_mocap_ids[index]
                mpos[rows, mocap] = prepared.roots[:, index, :3]
                mquat[rows, mocap] = prepared.roots[:, index, 3:7]
        impact = self._entity_reset_impacts.select(bound)
        bodies, dofs, controls, act = (
            impact.bodies,
            impact.dofs,
            impact.controls,
            impact.activations,
        )
        channels = self._entity_persistent_channels()
        channels["ctrl"][row_columns(rows, controls)] = 0
        channels["act"][row_columns(rows, act)] = 0
        if request.restore_default_controls:
            channels["ctrl"][row_columns(rows, sorted(controls))] = self._entity_defaults["ctrl"][
                row_columns(rows, sorted(controls))
            ]
            channels["act"][row_columns(rows, act)] = self._entity_defaults["act"][
                row_columns(rows, act)
            ]
        for name in ("qfrc_applied", "qacc_warmstart"):
            channels[name][row_columns(rows, sorted(dofs))] = 0
        channels["xfrc_applied"][row_columns(rows, sorted(bodies))] = 0
        staging = self._xfrc_staging.copy()
        staging[row_columns(rows, sorted(bodies))] = 0
        self._randomize_floating_root_servos(rows)
        self._commit_state(
            StateCommitPlan(
                rows,
                qpos,
                qvel,
                mpos,
                mquat,
                channels,
                staging,
                self._time_cache.copy(),
                entity_names=prepared.entity_names,
            )
        )

    def _host_reset(self, env_ids: np.ndarray | None = None) -> None:
        self._require_entity_healthy()
        if self._entity_layout is None:
            super()._host_reset(env_ids)
            return
        rows = (
            np.arange(self._num_envs, dtype=np.int32)
            if env_ids is None
            else self._validate_rows(env_ids)
        )
        self._sync_host_cache()
        channels = self._entity_persistent_channels()
        qpos, qvel = self._qpos_cache.copy(), self._qvel_cache.copy()
        mpos, mquat = self._mocap_pos.copy(), self._mocap_quat.copy()
        for name, values in (
            ("qpos", qpos),
            ("qvel", qvel),
            ("mocap_pos", mpos),
            ("mocap_quat", mquat),
        ):
            values[rows] = self._entity_defaults[name][rows]
        for name, values in channels.items():
            values[rows] = self._entity_defaults[name][rows] if name in ("ctrl", "act") else 0
        time_values = self._time_cache.copy()
        time_values[rows] = self._entity_defaults["time"][rows]
        staging = self._xfrc_staging.copy()
        staging[rows] = 0
        self._randomize_floating_root_servos(rows)
        self._commit_state(
            StateCommitPlan(
                rows, qpos, qvel, mpos, mquat, channels, staging, time_values, reset_world=True
            )
        )

    def cleanup_scene_assets(self) -> None:
        super().cleanup_scene_assets()
        if not getattr(self, "_entity_constructing", False):
            composed = getattr(self, "_composed_scene", None)
            if composed is not None:
                composed.close()
                self._composed_scene = None

    def close(self) -> None:
        self._entity_closed = True
        # Warp storage is stream-aware; release the contact decode scratch
        # before model/data finalizers while the CUDA runtime is still healthy.
        self._body_pair_contact_scratch_ids = None
        self._body_pair_contact_scratch_force = None
        self._body_pair_contact_index = None
        self._tracked_subset_buffers = {}
        self._masked_set_const = None
        self._masked_set_const_graphs = {}
        self._masked_kinematics_refresh_graph = None
        self.cleanup_scene_assets()

    # ------------------------------------------------------------------ #
    # Cold-path model binding                                             #
    # ------------------------------------------------------------------ #

    def _capture_import_report(self, report_requested: dict[str, Any]) -> None:
        """Read device adoption once; CPU source tables never stand in for readback."""
        model = self._device_model
        groups: dict[int | None, list[int]] = {}
        for env in range(self._num_envs):
            group_key = (
                None
                if self._fixed_variant_plan is None
                else int(self._fixed_variant_plan.assignment[env])
            )
            groups.setdefault(group_key, []).append(env)
        shared_readback: dict[str, Any] = {}
        representatives = tuple(env_ids[0] for env_ids in groups.values())
        representative_offsets = {env: index for index, env in enumerate(representatives)}
        representative_indices = None

        def readback(name: str, array: Any, env: int) -> Any:
            nonlocal representative_indices
            # A report already uses one representative per fixed-variant group.
            # Transfer only those rows instead of copying discarded worlds to CPU.
            if (
                array.shape[0] == self._num_envs
                and len(groups) < self._num_envs
                and all(array.shape)
            ):
                if len(groups) == 1:
                    return array[env : env + 1].numpy()
                if representative_indices is None:
                    representative_indices = self._warp.array(
                        representatives, dtype=self._warp.int32, device=array.device
                    )
                if name not in shared_readback:
                    shared_readback[name] = (
                        self._warp.indexedarray(array, indices=representative_indices)
                        .contiguous()
                        .numpy()
                    )
                offset = representative_offsets[env]
                return shared_readback[name][offset : offset + 1]
            if name not in shared_readback:
                shared_readback[name] = array.numpy()
            return shared_readback[name]

        effective: dict[str, Any] = {}
        option_arrays: dict[str, Any] = {}
        for name in ("dt", "gravity", "solver", "integrator"):
            attr = "timestep" if name == "dt" else name
            value = getattr(model.opt, attr, None)
            if value is not None:
                if hasattr(value, "numpy"):
                    option_arrays[name] = value
                    continue
                elif name in {"solver", "integrator"}:
                    enum = (
                        self._mujoco.mjtSolver if name == "solver" else self._mujoco.mjtIntegrator
                    )
                    value = str(enum(int(value)).name)
                elif name == "dt":
                    value = float(value)
                else:
                    value = list(value)
                effective[name] = value
        # Device fields can be expanded per world. Preserve that axis and
        # explicit env scope instead of claiming canonical source values apply.
        reports: list[ConfigurationField] = []
        device_fields = {
            name: getattr(model, name)
            for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat")
            if getattr(model, name, None) is not None
        }
        shared_fields = {
            name: getattr(model, name).numpy().tolist()
            for name in (
                "actuator_trntype",
                "actuator_trnid",
                "geom_contype",
                "geom_conaffinity",
                "exclude_signature",
                "pair_geom1",
                "pair_geom2",
                "sensor_type",
                "sensor_objtype",
                "sensor_objid",
                "sensor_dim",
            )
        }
        actuator_fields = {
            name: getattr(model, name)
            for name in ("actuator_gear", "actuator_gainprm", "actuator_biasprm")
        }
        for env_ids in groups.values():
            env = env_ids[0]
            requested = dict(report_requested)
            if self._fixed_variant_realization is not None and self._fixed_variant_plan is not None:
                variant = int(self._fixed_variant_plan.assignment[env])
                report_row = self._fixed_variant_realization.executor_rows(np.asarray([variant]))[0]
                requested = dict(self._fixed_variant_realization.report_requested[report_row])
            else:
                variant = None
            adopted = dict(effective)
            adopted.update(
                {name: readback(name, value, env).tolist() for name, value in option_arrays.items()}
            )
            adopted["actuator_mapping"] = {
                "names": requested["actuator_mapping"]["names"],
                "trntype": shared_fields["actuator_trntype"],
                "trnid": shared_fields["actuator_trnid"],
            }
            for attr, array in actuator_fields.items():
                values = readback(attr, array, env)
                if values.ndim == 3:
                    values = values[env if values.shape[0] == self._num_envs else 0]
                adopted["actuator_mapping"][attr.removeprefix("actuator_")] = values.tolist()
            adopted["collision_filter"] = {
                "geom_names": report_requested["collision_filter"]["geom_names"],
                "contype": shared_fields["geom_contype"],
                "conaffinity": shared_fields["geom_conaffinity"],
                "exclude_signature": shared_fields["exclude_signature"],
                "pair_geom1": shared_fields["pair_geom1"],
                "pair_geom2": shared_fields["pair_geom2"],
                "disableflags": int(model.opt.disableflags),
            }
            adopted["sensors"] = {
                "names": requested["sensors"]["names"],
                **{
                    name.removeprefix("sensor_"): shared_fields[name]
                    for name in ("sensor_type", "sensor_objtype", "sensor_objid", "sensor_dim")
                },
            }

            for name in ("dt", "gravity"):
                value = adopted.get(name)
                if isinstance(value, list) and (name == "dt" or isinstance(value[0], list)):
                    adopted[name] = value[env if len(value) == self._num_envs else 0]
            for name in ("body_mass", "body_inertia"):
                if name not in device_fields:
                    continue
                values = readback(name, device_fields[name], env)
                expected_ndim = 1 if name == "body_mass" else 2
                if values.ndim > expected_ndim:
                    values = values[env if values.shape[0] == self._num_envs else 0]
                adopted[name] = {"names": requested[name]["names"], "values": values.tolist()}
                if name == "body_inertia":
                    for key, attr in (("ipos", "body_ipos"), ("iquat_wxyz", "body_iquat")):
                        extra = readback(attr, device_fields[attr], env)
                        if extra.ndim == 3:
                            extra = extra[env if extra.shape[0] == self._num_envs else 0]
                        adopted[name][key] = extra.tolist()
            reports.extend(
                compare_configuration(
                    "mjwarp",
                    requested,
                    adopted,
                    source="Compiled composed MuJoCo input before Warp upload",
                    effective_source="mujoco_warp device Model cold-path readback",
                    scope=ConfigurationScope(
                        env_ids=tuple(env_ids), variant=None if variant is None else str(variant)
                    ),
                    lifecycle="materialization",
                ).fields
            )
        self._import_report = ImportReport("mjwarp", tuple(reports), lifecycle="materialization")

    @staticmethod
    def _require_capacity(value: int | None, *, name: str, default: int) -> int:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"mjwarp {name} must be a positive integer, got {value!r}")
        return value

    def _root_state_dims(self) -> tuple[int, int]:
        if int(self._cpu_model.njnt) == 0:
            return 0, 0
        free_joint = int(self._mujoco.mjtJoint.mjJNT_FREE)
        if int(self._cpu_model.jnt_type[0]) == free_joint:
            return 7, 6
        return 0, 0

    def _bind_names(self, object_type: Any, count: int) -> dict[str, int]:
        names: dict[str, int] = {}
        for object_id in range(count):
            name = self._mujoco.mj_id2name(self._cpu_model, object_type, object_id)
            if name is not None:
                names[str(name)] = object_id
        return names

    def _bind_sensor_slots(self) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
        slots: dict[str, tuple[int, int]] = {}
        ids: dict[str, int] = {}
        sensor_type = self._mujoco.mjtObj.mjOBJ_SENSOR
        for sensor_id in range(int(self._cpu_model.nsensor)):
            name = self._mujoco.mj_id2name(self._cpu_model, sensor_type, sensor_id)
            if name is None:
                continue
            sensor_name = str(name)
            slots[sensor_name] = (
                int(self._cpu_model.sensor_adr[sensor_id]),
                int(self._cpu_model.sensor_dim[sensor_id]),
            )
            ids[sensor_name] = sensor_id
        return slots, ids

    def _resolve_dynamic_sensor_rows(self) -> np.ndarray:
        """Resolve sensordata rows owned by the acceleration-phase sensor pass."""
        rows: list[int] = []
        acceleration_stage = int(self._mujoco.mjtStage.mjSTAGE_ACC)
        for name, (address, dimension) in self._sensor_slots.items():
            sensor_id = self._sensor_id_by_name[name]
            if int(self._cpu_model.sensor_needstage[sensor_id]) == acceleration_stage:
                rows.extend(range(address, address + dimension))
        if not rows:
            return np.empty(0, dtype=np.intp)
        return np.asarray(sorted(rows), dtype=np.intp)

    def _resolve_kinematic_sensor_names(self) -> set[str]:
        """Return scalar/vector sensors republished by position/velocity kernels."""
        return {
            name
            for name, (address, dimension) in self._sensor_slots.items()
            if name not in self._body_pair_sensor_plans
            and self._dynamic_sensor_kinematic_required(address, dimension)
        }

    def _resolve_contact_record_columns(self) -> np.ndarray:
        """Resolve sensor columns the position/velocity kernels read from contacts.

        MuJoCo-Warp evaluates contact sensors that need only the position or
        velocity stage, and the geom distance, normal, and from-to sensors, from
        the live contact records inside ``sensor_pos`` and ``sensor_vel``.  The
        lazy final-state refresh therefore republishes them for every world.
        """
        mujoco = self._mujoco
        contact = int(mujoco.mjtSensor.mjSENS_CONTACT)
        collision = {
            int(mujoco.mjtSensor.mjSENS_GEOMDIST),
            int(mujoco.mjtSensor.mjSENS_GEOMNORMAL),
            int(mujoco.mjtSensor.mjSENS_GEOMFROMTO),
        }
        stages = {
            int(mujoco.mjtStage.mjSTAGE_POS),
            int(mujoco.mjtStage.mjSTAGE_VEL),
        }
        columns: list[int] = []
        for name, (address, dimension) in self._sensor_slots.items():
            sensor_id = self._sensor_id_by_name[name]
            sensor_type = int(self._cpu_model.sensor_type[sensor_id])
            stage = int(self._cpu_model.sensor_needstage[sensor_id])
            if sensor_type in collision or (sensor_type == contact and stage in stages):
                columns.extend(range(address, address + dimension))
        if not columns:
            return np.empty(0, dtype=np.intp)
        return np.asarray(sorted(columns), dtype=np.intp)

    def _bind_contact_record_sensors(self) -> None:
        """Allocate the stable storage of the contact-record sensor guard."""
        import torch

        self._contact_record_guard = None
        self._contact_record_frozen = False
        columns = self._resolve_contact_record_columns()
        if not columns.size:
            return
        sensordata = self._device_data.sensordata
        device = self._torch_view(sensordata).device
        stash = torch.empty((sensordata.shape[0], columns.size), dtype=torch.float32, device=device)
        self._contact_record_guard = _MjwarpContactRecordGuard(
            columns=torch.as_tensor(columns, dtype=torch.int64, device=device),
            # Every world still holds completed contact records.
            preserved=torch.ones((sensordata.shape[0],), dtype=torch.bool, device=device),
            stash=stash,
            values=torch.empty_like(stash),
            # A reset row's contact-record sensors read as cleared.
            cleared=torch.zeros_like(stash),
        )

    def _scan_body_pair_contact_sensors(self) -> dict[str, MjwarpBodyPairContactPlan]:
        """Resolve body-pair sensors matching the aggregate contact-view contract."""
        plans: dict[str, MjwarpBodyPairContactPlan] = {}
        sensor_type = int(self._mujoco.mjtSensor.mjSENS_CONTACT)
        body_obj = int(self._mujoco.mjtObj.mjOBJ_BODY)
        for name, (_, dimension) in self._sensor_slots.items():
            sensor_id = self._sensor_id_by_name[name]
            if int(self._cpu_model.sensor_type[sensor_id]) != sensor_type:
                continue
            intprm = np.asarray(self._cpu_model.sensor_intprm[sensor_id], dtype=np.int64)
            objtype = int(self._cpu_model.sensor_objtype[sensor_id])
            reftype = int(self._cpu_model.sensor_reftype[sensor_id])
            if objtype != body_obj or reftype != body_obj:
                continue
            if (
                int(intprm[0]) != _CONTACT_DATASPEC_AGGREGATE
                or dimension != 7
                or int(intprm[1]) != 0
                or int(intprm[2]) != 1
            ):
                continue
            first = int(self._cpu_model.sensor_objid[sensor_id])
            second = int(self._cpu_model.sensor_refid[sensor_id])
            if first == second:
                raise NotImplementedError(
                    f"mjwarp body-pair contact sensor {name!r} requires two distinct bodies"
                )
            plans[name] = MjwarpBodyPairContactPlan(
                sensor_id=sensor_id,
                body1_id=first,
                body2_id=second,
            )
        return plans

    def _bind_keyframes(self) -> dict[str, np.ndarray]:
        keyframes: dict[str, np.ndarray] = {}
        key_type = self._mujoco.mjtObj.mjOBJ_KEY
        for key_id in range(int(self._cpu_model.nkey)):
            name = self._mujoco.mj_id2name(self._cpu_model, key_type, key_id)
            if name is not None:
                keyframes[str(name)] = np.asarray(
                    self._cpu_model.key_qpos[key_id],
                    dtype=np.float32,
                ).copy()
        return keyframes

    def _bind_joint_range(self) -> np.ndarray | None:
        free_joint = int(self._mujoco.mjtJoint.mjJNT_FREE)
        mask = np.asarray(self._cpu_model.jnt_type, dtype=np.int32) != free_joint
        joint_range = np.asarray(self._cpu_model.jnt_range, dtype=np.float32)[mask]
        return None if joint_range.size == 0 else joint_range.copy()

    def _resolve_push_body_id(self) -> int | None:
        """Resolve the interval-push target body on the cold path."""
        body_name = self._push_body_name if self._push_body_name is not None else self._base_name
        if body_name is None:
            return None
        try:
            return self._body_ids[body_name]
        except KeyError as exc:
            raise ValueError(f"Push body {body_name!r} not found in mjwarp model") from exc

    def _resolve_interval_root_velocity_qvel_ids(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Bind the configured free root's velocity and quaternion columns."""
        if self._base_name is None or self._base_body_id is None:
            return None
        try:
            layout = self.get_root_state_layout(self._base_name)
        except (NotImplementedError, ValueError):
            return None
        qvel_ids = layout.qvel_indices[:6]
        quat_qpos_ids = layout.qpos_indices[3:7]
        if len(qvel_ids) != 6 or len(quat_qpos_ids) != 4:
            return None
        if qvel_ids != tuple(range(qvel_ids[0], qvel_ids[0] + 6)):
            return None
        if quat_qpos_ids != tuple(range(quat_qpos_ids[0], quat_qpos_ids[0] + 4)):
            return None
        return tuple(map(int, qvel_ids)), tuple(map(int, quat_qpos_ids))

    def _bind_dr_host_mirrors(self) -> None:
        """Allocate per-world host mirrors of the DR-writable model fields.

        Reset randomization stages rows into these mirrors and uploads them
        with in-place ``assign`` into the expanded device arrays, so the
        mirrors are also the source of truth for the rows a reset did not
        touch.  Immutable model defaults are kept separately for the delta
        payload terms (``base_mass_delta`` / ``base_com_offset``).
        """
        cpu = self._cpu_model
        num_envs = self._num_envs
        self._dr_body_mass = np.broadcast_to(
            np.asarray(cpu.body_mass, dtype=np.float32), (num_envs, self._nbody)
        ).copy()
        self._dr_gravity = np.broadcast_to(
            np.asarray(cpu.opt.gravity, dtype=np.float32), (num_envs, 3)
        ).copy()
        self._dr_body_ipos = np.broadcast_to(
            np.asarray(cpu.body_ipos, dtype=np.float32), (num_envs, self._nbody, 3)
        ).copy()
        self._dr_body_iquat = np.broadcast_to(
            np.asarray(cpu.body_iquat, dtype=np.float32), (num_envs, self._nbody, 4)
        ).copy()
        self._dr_body_inertia = np.broadcast_to(
            np.asarray(cpu.body_inertia, dtype=np.float32), (num_envs, self._nbody, 3)
        ).copy()
        self._dr_dof_armature = np.broadcast_to(
            np.asarray(cpu.dof_armature, dtype=np.float32), (num_envs, self._nv)
        ).copy()
        self._dr_geom_friction = np.broadcast_to(
            np.asarray(cpu.geom_friction, dtype=np.float32), (num_envs, int(cpu.ngeom), 3)
        ).copy()
        self._dr_actuator_gainprm = np.broadcast_to(
            np.asarray(cpu.actuator_gainprm, dtype=np.float32), (num_envs, self._nu, 10)
        ).copy()
        self._dr_actuator_biasprm = np.broadcast_to(
            np.asarray(cpu.actuator_biasprm, dtype=np.float32), (num_envs, self._nu, 10)
        ).copy()
        for name in (
            "geom_size",
            "geom_rbound",
            "geom_aabb",
            "geom_solref",
            "geom_solimp",
            "dof_damping",
            "dof_frictionloss",
        ):
            default = np.asarray(getattr(cpu, name), dtype=np.float32)
            if name == "geom_aabb":
                default = default.reshape(int(cpu.ngeom), 2, 3)
            setattr(
                self, f"_dr_{name}", np.broadcast_to(default, (num_envs, *default.shape)).copy()
            )
        plan = self._fixed_variant_plan
        realization = self._fixed_variant_realization
        # Keep one immutable row for shared fields and reuse only the
        # assignment-selected compiler rows. Mutable mirrors need N rows.
        variant_count = (
            len(realization.source_indices) if realization is not None and plan is not None else 1
        )
        self._reset_default_assignment = (
            realization.executor_rows(plan.assignment)
            if realization is not None and plan is not None
            else np.zeros(num_envs, dtype=np.intp)
        )
        self._reset_field_defaults: dict[str, np.ndarray] = {}
        for name in (
            "gravity",
            "body_mass",
            "body_ipos",
            "body_iquat",
            "body_inertia",
            "dof_armature",
            "dof_damping",
            "dof_frictionloss",
            "geom_friction",
            "geom_size",
            "geom_solref",
            "geom_solimp",
            "actuator_gainprm",
            "actuator_biasprm",
        ):
            if realization is not None and name in realization.fields:
                self._reset_field_defaults[name] = realization.fields[name]
            else:
                default = getattr(self, f"_dr_{name}")[0].copy()
                self._reset_field_defaults[name] = np.broadcast_to(
                    default, (variant_count, *default.shape)
                )
        if self._fixed_variant_realization is not None and plan is not None:
            realization = self._fixed_variant_realization
            for name in (
                "geom_size",
                "geom_rbound",
                "geom_aabb",
                "body_mass",
                "body_ipos",
                "body_iquat",
                "body_inertia",
            ):
                if name in realization.fields:
                    mirror = getattr(self, f"_dr_{name}")
                    mirror[...] = realization.fields[name][self._reset_default_assignment]

    def _bind_tracked_body_state(self) -> None:
        """Bind native tracked-body device buffers directly from Data kinematics.

        Instead of injecting ``4 * K`` ``mjSENS_FRAME*`` XML sensors into the
        compiled model, one fused Warp kernel extracts link-origin ``pos_w``,
        ``quat_w``, ``lin_vel_w``, and ``ang_vel_w`` directly from native
        ``xpos``, ``xquat``, ``cvel``, and ``subtree_com`` into four persistent
        fixed-address buffers. Virtual ``track_<field>_w_<body>`` sensor views
        alias columns of those buffers directly with zero copy.
        """
        names = self._tracked_body_names
        if not names:
            raise ValueError(
                "mjwarp add_body_sensors requires at least one named body in the model"
            )
        body_type = self._mujoco.mjtObj.mjOBJ_BODY
        tracked_ids = [self._mujoco.mj_name2id(self._cpu_model, body_type, name) for name in names]
        missing = [name for name, body_id in zip(names, tracked_ids, strict=True) if body_id < 0]
        if missing:
            raise ValueError(
                "Tracked mjwarp bodies reference bodies missing from the compiled model: "
                f"{missing}"
            )
        mapping = np.full(self._nbody, -1, dtype=np.intp)
        for index, body_id in enumerate(tracked_ids):
            mapping[body_id] = index
        self._body_id_to_tracked_idx = mapping

        count = len(names)
        warp = self._warp
        device = self._device_data.xpos.device
        self._tracked_body_ids_device = warp.array(
            np.asarray(tracked_ids, dtype=np.int32), dtype=int, device=device
        )
        self._tracked_pos_device = warp.zeros(
            (self._num_envs, count), dtype=warp.vec3, device=device
        )
        self._tracked_quat_device = warp.zeros(
            (self._num_envs, count), dtype=warp.quat, device=device
        )
        self._tracked_linvel_device = warp.zeros(
            (self._num_envs, count), dtype=warp.vec3, device=device
        )
        self._tracked_angvel_device = warp.zeros(
            (self._num_envs, count), dtype=warp.vec3, device=device
        )
        self._tracked_pos_torch = self._torch_view(self._tracked_pos_device)
        self._tracked_quat_torch = self._torch_view(self._tracked_quat_device)
        self._tracked_linvel_torch = self._torch_view(self._tracked_linvel_device)
        self._tracked_angvel_torch = self._torch_view(self._tracked_angvel_device)

        self._tracked_pos_storage, self._tracked_pos_w_all = self._allocate_pinned_host_cache(
            self._tracked_pos_device
        )
        self._tracked_quat_storage, self._tracked_quat_w_all = self._allocate_pinned_host_cache(
            self._tracked_quat_device
        )
        self._tracked_linvel_storage, self._tracked_linvel_w_all = self._allocate_pinned_host_cache(
            self._tracked_linvel_device
        )
        self._tracked_angvel_storage, self._tracked_angvel_w_all = self._allocate_pinned_host_cache(
            self._tracked_angvel_device
        )

        self._tracked_sensor_virtual_slots = {}
        self._tracked_sensor_names = set()
        for prefix, field, width, category in _TRACKED_VIRTUAL_SENSOR_LAYOUT:
            for slot, body_name in enumerate(names):
                sensor_name = f"{prefix}_{body_name}"
                self._tracked_sensor_virtual_slots[sensor_name] = (field, slot, width, category)
                self._tracked_sensor_names.add(sensor_name)
        self._tracked_subset_buffers = {}

    def _launch_tracked_body_extract(self, *, mask: Any | None = None) -> None:
        """Populate persistent tracked-body buffers directly from native Data arrays."""
        if not self._tracked_body_names or self._tracked_body_ids_device is None:
            return
        from .fast_kernels import (
            _extract_tracked_body_views_all,
            _extract_tracked_body_views_masked,
        )

        count = len(self._tracked_body_names)
        data = self._device_data
        device = data.xpos.device
        if mask is None:
            self._warp.launch(
                _extract_tracked_body_views_all,
                dim=(self._num_envs, count),
                inputs=[
                    self._tracked_body_ids_device,
                    self._device_model.body_rootid,
                    data.xpos,
                    data.xquat,
                    data.subtree_com,
                    data.cvel,
                ],
                outputs=[
                    self._tracked_pos_device,
                    self._tracked_quat_device,
                    self._tracked_linvel_device,
                    self._tracked_angvel_device,
                ],
                device=device,
            )
        else:
            self._warp.launch(
                _extract_tracked_body_views_masked,
                dim=(self._num_envs, count),
                inputs=[
                    mask,
                    self._tracked_body_ids_device,
                    self._device_model.body_rootid,
                    data.xpos,
                    data.xquat,
                    data.subtree_com,
                    data.cvel,
                ],
                outputs=[
                    self._tracked_pos_device,
                    self._tracked_quat_device,
                    self._tracked_linvel_device,
                    self._tracked_angvel_device,
                ],
                device=device,
            )

    def _refresh_tracked_subset_buffers(self, *, mask_device: Any | None = None) -> None:
        """Refresh any cached reordered/subset tracked-body views in place via pure Warp."""
        if not self._tracked_subset_buffers:
            return
        from .fast_kernels import launch_gather_tracked_subset

        assert (
            self._tracked_pos_device is not None
            and self._tracked_quat_device is not None
            and self._tracked_linvel_device is not None
            and self._tracked_angvel_device is not None
        )
        device = self._device_data.qpos.device
        for col_ids_wp, dst_pos, dst_quat, dst_lin, dst_ang, _views in (
            self._tracked_subset_buffers.values()
        ):
            launch_gather_tracked_subset(
                col_ids_wp,
                src_pos=self._tracked_pos_device,
                src_quat=self._tracked_quat_device,
                src_lin=self._tracked_linvel_device,
                src_ang=self._tracked_angvel_device,
                dst_pos=dst_pos,
                dst_quat=dst_quat,
                dst_lin=dst_lin,
                dst_ang=dst_ang,
                mask=mask_device,
                device=device,
            )

    def _download_tracked_body_host_cache(self) -> None:
        """Download the four tracked-body buffers into pinned host mirrors."""
        self._download(self._tracked_pos_device, self._tracked_pos_storage)
        self._download(self._tracked_quat_device, self._tracked_quat_storage)
        self._download(self._tracked_linvel_device, self._tracked_linvel_storage)
        self._download(self._tracked_angvel_device, self._tracked_angvel_storage)
        self._synchronize()
        self._tracked_body_host_dirty = False

    def _mapped_tracked_ids(self, operation: str, body_ids: np.ndarray) -> np.ndarray:
        mapping = self._body_id_to_tracked_idx
        if mapping is None:
            self._unsupported_body_kinematics(operation)
        mapped = mapping[np.asarray(body_ids, dtype=np.intp)]
        if np.any(mapped < 0):
            raise ValueError(
                f"mjwarp {operation} received body ids without injected tracking sensors: "
                f"{np.asarray(body_ids)[mapped < 0].tolist()}"
            )
        return mapped

    # ------------------------------------------------------------------ #
    # Explicit host-cache barriers                                        #
    # ------------------------------------------------------------------ #

    def _allocate_pinned_host_cache(self, device_array: Any) -> tuple[Any, np.ndarray]:
        """Allocate stable CPU storage for one fixed-shape device-state cache."""
        storage = self._warp.empty(
            device_array.shape,
            dtype=device_array.dtype,
            device="cpu",
            pinned=True,
        )
        # Warp frees pinned memory with cudaFreeHost in the array finalizer,
        # which a capture forbids: park a storage collected during one.
        self._pinned_storage_owners.append(CaptureSafeRelease(storage))
        return storage, storage.numpy()

    def _refresh_host_cache(self) -> None:
        """Copy all host-visible device state at one explicit lifecycle barrier."""
        self._download(self._device_data.qpos, self._qpos_cache_storage)
        self._download(self._device_data.qvel, self._qvel_cache_storage)
        self._download(self._device_data.sensordata, self._sensor_cache_storage)
        self._synchronize()

    def _upload(self, device_array: Any, host_array: np.ndarray) -> None:
        device_array.assign(host_array)

    def _download(self, device_array: Any, host_array: Any) -> None:
        self._warp.copy(host_array, device_array)

    def _synchronize(self) -> None:
        if self._external_capture is not None:
            raise GraphCaptureError(
                "mjwarp host synchronization is not allowed inside an external CUDA graph capture"
            )
        self._warp.synchronize_device()
        # Nothing published before this device-wide barrier is still running,
        # so no earlier step receipt remains to be awaited.
        self._pending_step_sequence = None

    def _refresh_tracked_body_state_device(self) -> None:
        """Refresh tracked body buffers for the final generalized state and mirror to host."""
        self._refresh_tracked_body_state_device_only()
        if self._tracked_body_names:
            self._download_tracked_body_host_cache()

    def _dynamic_sensor_kinematic_required(self, address: int, dimension: int) -> bool:
        """Whether a dynamic sensor is republished by kinematic kernels.

        Acceleration/contact sensors belong to the solved last-substep phase.
        Republishing them from a final-state forward would overwrite those
        completed dynamics with reset-time (typically zero) forces and would
        also corrupt unselected rows.  All other position/velocity sensor
        classes are safe to refresh from committed qpos/qvel.
        """
        if not self._dynamic_sensor_rows.size:
            return True
        return not np.any(
            (self._dynamic_sensor_rows >= address)
            & (self._dynamic_sensor_rows < address + dimension)
        )

    def _refresh_dynamic_sensors_from_committed_state(self) -> None:
        """Refresh authored position/velocity sensors after a state mutation."""
        if not self._kinematic_sensor_names:
            self._authored_sensor_state_dirty = False
            return
        self._launch_final_state_refresh()
        self._kinematics_state_dirty = False
        self._authored_sensor_state_dirty = False
        if self._tracked_body_names:
            self._refresh_tracked_subset_buffers()
            if not self._host_cache_stale:
                self._tracked_body_host_dirty = True
            self._tracked_body_state_dirty = False

    def _publish_tensor_state_derived_views(self) -> None:
        """Publish all public views made stale by committed qpos/qvel state.

        When every kinematic and authored-sensor view is already clean, this is
        an immediate no-op (no graph launch).
        """
        needs_authored = bool(self._kinematic_sensor_names) and self._authored_sensor_state_dirty
        needs_tracked = bool(self._tracked_body_names) and self._tracked_body_state_dirty
        needs_kinematics = needs_authored or needs_tracked or self._kinematics_state_dirty
        if not needs_kinematics:
            if not self._mocap_tensor_pending:
                return
            self.flush_mocap_tensor_scatter()
            return
        self.flush_mocap_tensor_scatter()
        self._launch_final_state_refresh()
        if self._tracked_body_names:
            self._refresh_tracked_subset_buffers()
        self._host_transition("publish_tensor_views", self._after_publish_views_host)

    def _after_publish_views_host(self) -> None:
        self._kinematics_state_dirty = False
        self._authored_sensor_state_dirty = False
        if self._tracked_body_names:
            if not self._host_cache_stale:
                self._tracked_body_host_dirty = True
            self._tracked_body_state_dirty = False

    def publish_tensor_views(self) -> None:
        """Make all cold-bound state, kinematics, tracked-body, and sensor views authoritative.

        100% CUDA-graph capturable with zero host synchronization. Compiled
        MDP loops call this explicitly at post-step / post-reset boundaries so
        static tensor pointers bound once at init remain fresh every tick.
        """
        self._require_entity_healthy()
        device = self._stable_tensor_field_view("qpos").device
        with self._torch_execution_context(device):
            self._publish_tensor_state_derived_views()
            if (
                self._body_pair_contact_views
                and self._body_pair_contacts_stale
                and self._body_pair_contacts_allow_decode
            ):
                self._refresh_body_pair_contacts_device_only()

    def _clear_dynamic_sensor_rows(self, reset_mask: Any) -> None:
        """Clear acceleration/contact-phase sensor columns only on reset rows."""
        dynamic_sensor_columns = self._dynamic_sensor_column_mask
        if dynamic_sensor_columns is None:
            return
        import torch

        selected = reset_mask
        if selected.dtype != torch.bool:
            selected = torch.zeros(
                (self._num_envs,), dtype=torch.bool, device=selected.device
            ).index_fill_(0, selected, True)
        sensordata = self._stable_tensor_field_view("sensordata")
        sensordata.masked_fill_(selected[:, None] & dynamic_sensor_columns[None, :], 0.0)

    def _clear_contact_wrench_rows(self, reset_mask: Any) -> None:
        """Clear reset rows and retain every other row until the next solve."""
        views = self._contact_wrench_views
        if views is None:
            return
        import torch

        selected = reset_mask
        if isinstance(selected, np.ndarray):
            selected = torch.as_tensor(selected, dtype=torch.int64, device=views.count.device)
        if selected.dtype != torch.bool:
            selected = torch.zeros(
                (self._num_envs,), dtype=torch.bool, device=selected.device
            ).index_fill_(0, selected, True)
        views.wrench_w.masked_fill_(selected[:, None, None], 0.0)
        views.count.masked_fill_(selected[:, None], 0)
        views.position_w.masked_fill_(selected[:, None, None], 0.0)
        self._contact_wrench_allow_decode = False

    def _clear_body_pair_contact_rows(self, reset_mask: Any, *, publish_host: bool = True) -> None:
        """Clear only selected rows without touching completed false rows."""
        import torch

        selected = reset_mask
        if selected.dtype != torch.bool:
            selected = torch.zeros(
                (self._num_envs,), dtype=torch.bool, device=selected.device
            ).index_fill_(0, selected, True)
        for view in self._body_pair_contact_views.values():
            expanded = selected[:, None] if view.position_w.ndim == 2 else selected
            view.active.masked_fill_(selected, False)
            view.count.masked_fill_(selected, 0)
            view.position_w.masked_fill_(expanded, 0.0)
            view.force_w.masked_fill_(expanded, 0.0)
        self._publish_body_pair_contact_batches()
        if publish_host:
            self._body_pair_contacts_stale = False
            self._body_pair_contacts_allow_decode = False

    def _publish_kinematics_views_only(self) -> None:
        """Refresh kinematics and tracked-body views without forcing authored-sensor work."""
        needs_kinematics = (
            self._kinematics_state_dirty
            or (bool(self._tracked_body_names) and self._tracked_body_state_dirty)
        )
        if not needs_kinematics:
            if not self._mocap_tensor_pending:
                return
            self.flush_mocap_tensor_scatter()
            return
        self.flush_mocap_tensor_scatter()
        self._launch_final_state_refresh()
        if self._tracked_body_names:
            self._refresh_tracked_subset_buffers()
        self._host_transition("publish_tensor_views", self._after_publish_views_host)

    def _refresh_tracked_body_state_device_only(self) -> None:
        """Refresh tracked body buffers on device without a host transfer."""
        if not self._tracked_body_names:
            return
        self._publish_kinematics_views_only()

    def _sync_host_cache(self) -> None:
        """Lazily publish a tensor step/reset to host NumPy consumers."""
        if not getattr(self, "_host_cache_stale", False):
            return
        self._publish_tensor_state_derived_views()
        self._refresh_host_cache()
        if self._tracked_body_names:
            self._download_tracked_body_host_cache()
        self._time_cache[:] = self._device_data.time.numpy()
        self._ctrl_staging[:] = self._device_data.ctrl.numpy()
        if self._nmocap:
            self._refresh_mocap_mirrors()
        self._host_cache_stale = False
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._tracked_body_host_dirty = False

    def _torch_view(self, device_array: Any, *, require_contiguous: bool = True) -> Any:
        """Return one live DLPack view of a stable Warp state array."""
        try:
            from torch.utils.dlpack import from_dlpack
        except ImportError as exc:
            raise RuntimeError(
                "mjwarp tensor state requires Torch; install a Torch build compatible "
                "with the active Warp CUDA device"
            ) from exc
        view = from_dlpack(device_array)
        if require_contiguous and not bool(view.is_contiguous()):
            raise NotImplementedError("mjwarp tensor state requires contiguous Warp fields")
        return view

    def _stable_tensor_field_view(self, name: str) -> Any:
        """Return a live Torch view of one stable Warp state field."""
        view = self._state_torch_views.get(name)
        if view is None:
            view = self._torch_view(getattr(self._device_data, name))
            self._state_torch_views[name] = view
        return view

    def _stable_device_xfrc_view(self) -> Any:
        """Return the live Torch external-wrench field for device pushes."""
        return self._stable_tensor_field_view("xfrc_applied")

    def _verdict_flag_wp(self, name: str, rule: str, device: Any) -> Any:
        """Return a cached 1-element Warp view of one persistent ``DeviceVerdicts`` flag."""
        key = f"{name}:{rule}"
        message = (
            self._torch_rule_error(name, rule)
            if rule != "bool"
            else f"mjwarp tensor {name} is invalid"
        )
        flag = self._tensor_verdicts.ensure(key, device=device, message=message)
        ptr = int(flag.data_ptr())
        cache = getattr(self, "_verdict_flag_wp_cache", None)
        if cache is None:
            cache = {}
            self._verdict_flag_wp_cache = cache
        cached = cache.get(key)
        if cached is not None and cached[0] == ptr:
            return cached[1]
        wp_flag = self._warp.from_torch(flag.reshape(1))
        cache[key] = (ptr, wp_flag)
        return wp_flag

    def _validate_torch_operand(
        self,
        name: str,
        value: Any,
        *,
        shape: tuple[int, ...],
        dtype_name: str = "torch.float32",
        check_finite: bool = True,
    ) -> Any:
        import torch

        if not isinstance(value, torch.Tensor):
            raise TypeError(f"mjwarp tensor {name} must be a torch.Tensor")
        if value.shape != shape:
            raise ValueError(
                f"mjwarp tensor {name} must have shape {shape}, got {tuple(value.shape)}"
            )
        if str(value.dtype) != dtype_name:
            raise TypeError(f"mjwarp tensor {name} must have dtype {dtype_name}, got {value.dtype}")
        reference = self._stable_tensor_field_view("qpos")
        if value.device != reference.device:
            raise ValueError(
                f"mjwarp tensor {name} must live on {reference.device}, got {value.device}"
            )
        if not bool(value.is_contiguous()):
            raise ValueError(f"mjwarp tensor {name} must be contiguous")
        message = f"mjwarp tensor {name} must contain finite values"
        if (
            check_finite
            and self._validate_tensor_finite
            and self._tensor_validation_deferred
            and value.numel()
        ):
            wp_dev = getattr(getattr(self._device_data, "qpos", None), "device", None)
            if dtype_name == "torch.float32" and wp_dev is not None and bool(wp_dev.is_cuda):
                from .fast_kernels import launch_validate_rule

                launch_validate_rule(
                    "finite",
                    value,
                    self._verdict_flag_wp(name, "finite", value.device),
                    device=wp_dev,
                )
            else:
                self._tensor_verdicts.record(f"{name}:finite", torch.isfinite(value).all(), message)
        if (
            check_finite
            and self._validate_tensor_finite
            and not self._tensor_validation_deferred
            and value.numel()
            and not bool(torch.isfinite(value).all())
        ):
            raise ValueError(message)
        return value

    def _torch_rows_flag(self, rows: Any) -> Any:
        """Return a device-resident bool scalar for unique in-range reset rows."""
        sorted_rows = rows.sort().values
        in_range = (sorted_rows[0] >= 0) & (sorted_rows[-1] < self._num_envs)
        if rows.shape[0] < 2:
            return in_range
        return in_range & (sorted_rows[1:] != sorted_rows[:-1]).all()

    @staticmethod
    def _torch_value_flag(rule: str, value: Any) -> Any:
        """Return one device-resident bool scalar for a payload value rule.

        The rules mirror the host ``_validate_extended_randomization`` /
        ``_prepare_reset_randomization`` constraints; every flag subsumes the
        finiteness check so a single aggregate verdict is fail-closed.
        """
        import torch

        if rule == "finite":
            return torch.isfinite(value).all()
        if rule == "non_negative":
            return (torch.isfinite(value) & (value >= 0)).all()
        if rule == "solref":
            pair_ok = (value > 0).all(dim=-1) | (value <= 0).all(dim=-1)
            return (torch.isfinite(value).all(dim=-1) & pair_ok).all()
        if rule == "solimp":
            return torch.isfinite(value).all() & (
                (value[..., :2] >= 0).all()
                & (value[..., :2] <= 1).all()
                & (value[..., 2] > 0).all()
                & (value[..., 3] > 0).all()
                & (value[..., 3] < 1).all()
                & (value[..., 4] >= 1).all()
            )
        if rule == "unit_quat":
            return torch.isfinite(value).all() & ((value.norm(dim=-1) - 1.0).abs() <= 1e-5).all()
        if rule == "servo_target":
            quat = value[..., 3:7]
            return (quat.norm(dim=-1) > torch.finfo(value.dtype).tiny).all()
        raise ValueError(f"unknown mjwarp tensor value rule {rule!r}")

    def _torch_true_flag_value(self, device: Any) -> Any:
        """Return the persistent device-true verdict for structural rules."""
        import torch

        if self._torch_true_verdict is None or self._torch_true_verdict.device != device:
            self._torch_true_verdict = torch.ones((), dtype=torch.bool, device=device)
        return self._torch_true_verdict

    def _torch_rule_error(self, name: str, rule: str) -> str:
        if rule == "rows":
            return f"mjwarp tensor {name} must contain unique values in [0, {self._num_envs})"
        if rule == "finite":
            return f"mjwarp tensor {name} must contain finite values"
        if rule == "non_negative":
            return f"mjwarp tensor {name} must be non-negative"
        if rule == "servo_target":
            return "floating-root servo target quaternion must be non-zero"
        if rule == "solref":
            return f"mjwarp tensor {name} requires two positive or two non-positive values"
        if rule == "solimp":
            return (
                f"mjwarp tensor {name} requires impedance [0,1], width>0, midpoint (0,1), power>=1"
            )
        if rule == "unit_quat":
            return f"mjwarp tensor {name} requires unit wxyz quaternions"
        if rule == "actuator_targets":
            return f"mjwarp tensor {name} explicitly selects an incompatible actuator"
        raise ValueError(f"unknown mjwarp tensor value rule {rule!r}")

    def _validate_torch_fused(self, entries: list[tuple[str, str, Any, Any]]) -> None:
        """Aggregate per-operand value rules into one reduction, one D2H sync.

        Each entry is ``(name, rule, value, flag)`` with ``flag`` a
        device-resident bool scalar; structural checks (type, shape, dtype,
        device, contiguity) already ran host-side in ``_validate_torch_operand``.
        The happy path costs exactly one synchronization no matter how many
        operands are staged.  A failed aggregate re-checks each operand on the
        cold failure path so the raised error still names its field.
        """
        import torch

        live = [entry for entry in entries if entry[2].numel()]
        if not live:
            return
        if self._tensor_validation_deferred:
            for name, rule, _value, flag in live:
                message = (
                    self._torch_rule_error(name, rule)
                    if rule != "bool"
                    else f"mjwarp tensor {name} is invalid"
                )
                self._tensor_verdicts.record(f"{name}:{rule}", flag, message)
            return
        aggregate = torch.stack([flag.reshape(()) for _, _, _, flag in live]).all()
        if bool(aggregate):
            return
        for name, rule, value, flag in live:
            if bool(flag):
                continue
            if rule not in ("finite", "rows") and not bool(torch.isfinite(value).all()):
                raise ValueError(f"mjwarp tensor {name} must contain finite values")
            raise ValueError(self._torch_rule_error(name, rule))
        raise ValueError("mjwarp tensor validation failed")

    def _release_cuda_graphs(self) -> None:
        """Drop every backend-owned graph handle so none can be replayed."""
        self._step_graph = None
        self._step_skip_sensor_graph = None
        self._forward_graph = None
        self._reset_graph = None
        self._refresh_graph = None
        self._masked_set_const_graphs = {}
        self._masked_kinematics_refresh_graph = None
        self._contact_wrench_graph = None

    def _disable_cuda_graphs(self, reason: str) -> None:
        """Atomically select the eager path and release any captured graphs."""
        self._cuda_graph_enabled = False
        self._release_cuda_graphs()
        self._cuda_graph_disable_reason: str | None = reason

    def _step_completion(
        self,
        *,
        stream: Any,
    ) -> CompletionToken:
        """Publish one event-backed asynchronous step receipt on the stream."""
        import torch

        device = getattr(stream, "device", None)
        if device is None:
            raise ValueError("completion requires the ordered Torch stream device")
        if self._external_capture is not None:
            self._completion_sequence += 1
            self._pending_step_sequence = self._completion_sequence
            return _CapturedStepCompletionToken(
                CompletionToken(
                    contract_version=COMPLETION_CONTRACT_VERSION,
                    operation="step",
                    sequence=self._completion_sequence,
                    producer_id=self._completion_producer_id,
                ),
                stream,
                partial(self._note_step_receipt_awaited, self._completion_sequence),
            )
        event = torch.cuda.Event()
        event.record(stream)
        self._completion_sequence += 1
        token = CompletionToken(
            contract_version=COMPLETION_CONTRACT_VERSION,
            operation="step",
            sequence=self._completion_sequence,
            producer_id=self._completion_producer_id,
        )
        after_wait = (
            self._publish_solver_capacity_check
            if self._solver_capacity is not None and self._solver_capacity.enabled
            else None
        )
        self._pending_step_sequence = token.sequence
        return _EventCompletionToken(
            token, event, after_wait, partial(self._note_step_receipt_awaited, token.sequence)
        )

    def _note_step_receipt_awaited(self, sequence: int) -> None:
        """Release the step gate once its own receipt passed a public read gate.

        A receipt that was superseded by a newer step does not release the
        gate: the newest step is the one device interval staging follows.
        """
        if self._pending_step_sequence == sequence:
            self._pending_step_sequence = None

    def _torch_execution_stream(self, device: Any) -> Any:
        """Return the backend-owned Torch view of Warp's current stream."""
        import torch

        index = torch.device(device).index
        warp_device = self._warp.get_device(f"cuda:{index}" if index is not None else "cuda")
        return torch.cuda.ExternalStream(int(warp_device.stream.cuda_stream), device=device)

    @contextmanager
    def _torch_execution_context(self, device: Any) -> Iterator[Any]:
        """Order Torch producers and device work on Warp's execution stream."""
        import torch

        stream = self._torch_execution_stream(device)
        caller_stream = torch.cuda.current_stream(device)
        capturing = self._external_capture is not None
        if not capturing:
            stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            try:
                yield stream
            finally:
                if not capturing:
                    caller_stream.wait_stream(stream)

    def _initialize_cuda_graphs(self, device: Any) -> None:
        """Capture fixed-address device operations or retain the eager fallback.

        Current uploads mutate existing Warp arrays with ``assign``. Any future
        owner-layer operation that replaces a model or data array must call this
        method afterward so captured pointers cannot become stale.
        """
        self._cuda_graph_enabled = False
        # Graphs recorded against replaced model or data arrays must never be
        # replayed, so release them before any early return below.
        self._release_cuda_graphs()
        if not self._enable_internal_cuda_graphs:
            self._cuda_graph_disable_reason = "internal CUDA graphs disabled by configuration"
            return
        self._cuda_graph_disable_reason = "CUDA graph capture has not been initialized"
        eligible, reason = _cuda_graph_eligibility(self._warp, device)
        if not eligible:
            assert reason is not None
            self._cuda_graph_disable_reason = reason
            warnings.warn(
                f"mjwarp CUDA graphs disabled; using eager execution: {reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        try:
            # Warm masked set_const and masked kinematics kernels before graph
            # capture so Warp compiles every specialized kernel outside capture.
            runner = self._masked_set_const
            if runner is not None and self._any_reset_flag is not None:
                from .fast_kernels import launch_masked_kinematics_refresh

                for level in (2, 1):
                    if runner.can_run_masked(level):
                        runner.run_masked(
                            self._reset_mask_device, level=level, restore_qpos=True
                        )
                launch_masked_kinematics_refresh(
                    runner.sleep_model,
                    self._device_data,
                    self._reset_mask_device,
                    ntree=int(self._device_model.ntree),
                    device=device,
                )
                self._launch_tracked_body_extract(mask=self._reset_mask_device)
                self._synchronize()

            with _suspend_gc(), self._warp.ScopedDevice(device):
                with self._warp.ScopedCapture() as step_capture:
                    if self._floating_root_servos:
                        self._launch_floating_root_servos()
                    self._mujoco_warp.step(self._device_model, self._device_data)
                step_skip_sensor_capture = None
                if self._skip_intermediate_sensors and self._device_model_nosens is not None:
                    with self._warp.ScopedCapture() as step_skip_sensor_capture:
                        if self._floating_root_servos:
                            self._launch_floating_root_servos()
                        self._mujoco_warp.step(
                            self._device_model_nosens,
                            self._device_data,
                        )
                with self._warp.ScopedCapture() as forward_capture:
                    self._mujoco_warp.forward(self._device_model, self._device_data)
                    self._launch_tracked_body_extract(mask=None)
                with self._warp.ScopedCapture() as reset_capture:
                    self._mujoco_warp.reset_data(
                        self._device_model,
                        self._device_data,
                        reset=self._reset_mask_device,
                    )
                with self._warp.ScopedCapture() as refresh_capture:
                    self._launch_final_state_refresh()
                contact_wrench_capture = None
                if self._contact_wrench_views is not None:
                    with self._warp.ScopedCapture() as contact_wrench_capture:
                        self._launch_contact_wrench_refresh()
                masked_set_const_graphs: dict[int, Any] = {}
                masked_kinematics_capture = None
                if (
                    runner is not None
                    and self._any_reset_flag is not None
                    and hasattr(self._warp, "capture_if")
                ):
                    for level in (2, 1):
                        if not runner.can_run_masked(level):
                            continue

                        def _run_level(_lvl: int = level) -> None:
                            runner.run_masked(
                                self._reset_mask_device, level=_lvl, restore_qpos=False
                            )
                            self._restore_fixed_variant_inputs()
                            self._refresh_fixed_variant_static_frames()

                        with self._warp.ScopedCapture() as sc_capture:
                            self._warp.capture_if(self._any_reset_flag, on_true=_run_level)
                        masked_set_const_graphs[level] = sc_capture.graph

                    def _run_masked_kin() -> None:
                        from .fast_kernels import launch_masked_kinematics_refresh

                        launch_masked_kinematics_refresh(
                            runner.sleep_model,
                            self._device_data,
                            self._reset_mask_device,
                            ntree=int(self._device_model.ntree),
                            device=device,
                        )
                        self._launch_tracked_body_extract(mask=self._reset_mask_device)

                    with self._warp.ScopedCapture() as masked_kinematics_capture:
                        self._warp.capture_if(self._any_reset_flag, on_true=_run_masked_kin)

            step_graph = step_capture.graph
            step_skip_sensor_graph = (
                None if step_skip_sensor_capture is None else step_skip_sensor_capture.graph
            )
            forward_graph = forward_capture.graph
            reset_graph = reset_capture.graph
            refresh_graph = refresh_capture.graph
            contact_wrench_graph = (
                None if contact_wrench_capture is None else contact_wrench_capture.graph
            )
            masked_kinematics_graph = (
                None if masked_kinematics_capture is None else masked_kinematics_capture.graph
            )
        except Exception as exc:
            reason = f"capture failed: {type(exc).__name__}: {exc}"
            self._disable_cuda_graphs(reason)
            warnings.warn(
                f"mjwarp CUDA graphs disabled; using eager execution: {reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        self._step_graph = step_graph
        self._step_skip_sensor_graph = step_skip_sensor_graph
        self._forward_graph = forward_graph
        self._reset_graph = reset_graph
        self._refresh_graph = refresh_graph
        self._masked_set_const_graphs = masked_set_const_graphs
        self._masked_kinematics_refresh_graph = masked_kinematics_graph
        self._contact_wrench_graph = contact_wrench_graph
        self._cuda_graph_enabled = True
        self._cuda_graph_disable_reason = None

    @property
    def _replay_backend_graphs(self) -> bool:
        """Whether backend-owned graphs may be launched now.

        A Torch-owned capture cannot contain a nested Warp graph launch, so an
        active external capture emits the underlying MJWarp kernels directly
        onto the bridged capture stream instead.
        """
        return self._cuda_graph_enabled and self._external_capture is None

    @property
    def _tensor_validation_deferred(self) -> bool:
        return self._defer_tensor_validation or self._external_capture is not None

    def _launch_floating_root_servos(self) -> None:
        from .floating_root_servo import launch_floating_root_servos

        launch_floating_root_servos(
            servos=self._floating_root_servos.values(),
            baseline=self._servo_base_xfrc,
            xfrc=self._device_data.xfrc_applied,
            qpos=self._device_data.qpos,
            qvel=self._device_data.qvel,
            body_ipos=self._device_model.body_ipos,
            num_envs=self._num_envs,
            device=self._device_data.qpos.device,
        )

    def _execute_device_steps(self, nsteps: int) -> None:
        """Advance fixed-shape device state through graph replay or eager calls."""
        if self._floating_root_servos:
            self._servo_base_xfrc_torch.copy_(self._stable_device_xfrc_view(), non_blocking=True)
        for substep in range(nsteps):
            skip_sensor = (
                self._skip_intermediate_sensors
                and self._device_model_nosens is not None
                and substep + 1 < nsteps
            )
            for view in self._physics_step_tensor_views:
                view.before_step()
            if self._floating_root_servos and not self._replay_backend_graphs:
                self._launch_floating_root_servos()
            # Under an external capture the step kernels go directly onto the
            # bridged capture stream; a nested Warp graph launch is not allowed.
            if self._replay_backend_graphs:
                graph = self._step_skip_sensor_graph if skip_sensor else self._step_graph
                assert graph is not None
                self._warp.capture_launch(graph)
            elif skip_sensor:
                self._mujoco_warp.step(
                    self._device_model_nosens,
                    self._device_data,
                )
            else:
                self._mujoco_warp.step(self._device_model, self._device_data)
            for view in self._physics_step_tensor_views:
                view.after_step()
        self._rearm_contact_record_sensors()
        if self._contact_wrench_views is not None:
            self._contact_wrench_allow_decode = True
            self._launch_contact_wrench_refresh()

    def _execute_device_reset(self) -> None:
        """Clear selected device rows before the host state upload."""
        if self._replay_backend_graphs:
            assert self._reset_graph is not None
            self._warp.capture_launch(self._reset_graph)
            return
        self._mujoco_warp.reset_data(
            self._device_model,
            self._device_data,
            reset=self._reset_mask_device,
        )

    def _execute_device_forward(self) -> None:
        """Refresh kinematics and tracked-body views after a state upload."""
        if self._replay_backend_graphs:
            assert self._forward_graph is not None
            self._warp.capture_launch(self._forward_graph)
        else:
            self._mujoco_warp.forward(self._device_model, self._device_data)
            self._launch_tracked_body_extract(mask=None)
        self._refresh_tracked_subset_buffers()
        self._rearm_contact_record_sensors()

    def _rearm_contact_record_sensors(self) -> None:
        """Declare the contact records of every world current again."""
        self._contact_record_frozen = False
        guard = self._contact_record_guard
        if guard is not None:
            guard.preserved.fill_(True)

    def _mark_contact_record_rows_reset(self, rows: Any) -> None:
        """Mark ``rows`` (a bool mask or integer row ids) as reset on the device."""
        guard = self._contact_record_guard
        if guard is None:
            return
        preserved = guard.preserved
        if isinstance(rows, np.ndarray):
            import torch

            rows = torch.as_tensor(rows, dtype=torch.int64, device=preserved.device)
        if rows.dtype == preserved.dtype:
            preserved.masked_fill_(rows, False)
        else:
            preserved.index_fill_(0, rows, False)

    def _freeze_contact_record_sensors(self) -> None:
        """Hold contact-record sensors until a step or forward rebuilds the records.

        MuJoCo-Warp's masked ``reset_data`` drops every active contact whenever
        world 0 is reset, and zeroed records of reset worlds stay counted
        otherwise, so the records no longer describe which world is in contact.
        """
        self._contact_record_frozen = self._contact_record_guard is not None

    def _stash_contact_record_sensors(self) -> None:
        """Copy the contact-record sensor columns before the refresh republishes them."""
        import torch

        guard = self._contact_record_guard
        assert guard is not None
        torch.index_select(
            self._stable_tensor_field_view("sensordata"),
            1,
            guard.columns,
            out=guard.stash,
        )

    def _restore_contact_record_sensors(self) -> None:
        """Keep completed values on untouched rows and cleared values on reset rows."""
        import torch

        guard = self._contact_record_guard
        assert guard is not None
        torch.where(guard.preserved[:, None], guard.stash, guard.cleared, out=guard.values)
        self._stable_tensor_field_view("sensordata").index_copy_(1, guard.columns, guard.values)

    def _launch_contact_wrench_refresh(self) -> None:
        """Reduce the latest contact solve through the backend graph or eager kernels."""
        if self._replay_backend_graphs and self._contact_wrench_graph is not None:
            self._warp.capture_launch(self._contact_wrench_graph)
            return
        launch = self._contact_wrench_launch
        assert launch is not None
        launch(
            self._mujoco_warp,
            self._device_model,
            self._device_data,
            self._contact_wrench_ids,
            self._contact_wrench_forces,
            self._contact_wrench_geom_body,
            self._num_envs,
            self._nbody,
            self._contact_wrench_wrench,
            self._contact_wrench_count,
            self._contact_wrench_position,
        )

    def _launch_final_state_refresh(self) -> None:
        """Publish kinematics, tracked-body views, and authored pos/vel sensors.

        ``step`` leaves MuJoCo phase data at the last substep boundary, so this
        sequence recomputes kinematics (``xpos``, ``xquat``, ``subtree_com``,
        ``cvel``) and extracts tracked-body views without re-running constraint
        solving. ``sensor_pos`` and ``sensor_vel`` are launched ONLY when the
        model has authored position/velocity sensors, so sensor-pruned models
        pay zero sensor-pass or contact-sort cost.
        """
        has_authored_kin = bool(
            getattr(self, "_kinematic_sensor_names", None)
            or (
                not hasattr(self, "_kinematic_sensor_names")
                and getattr(self, "_contact_record_guard", None) is not None
            )
        )
        frozen = self._contact_record_frozen and has_authored_kin
        if frozen:
            self._stash_contact_record_sensors()
        if self._replay_backend_graphs and self._refresh_graph is not None:
            self._warp.capture_launch(self._refresh_graph)
        else:
            self._mujoco_warp.kinematics(self._device_model, self._device_data)
            self._mujoco_warp.com_pos(self._device_model, self._device_data)
            self._mujoco_warp.com_vel(self._device_model, self._device_data)
            if has_authored_kin:
                self._mujoco_warp.sensor_pos(self._device_model, self._device_data)
                self._mujoco_warp.sensor_vel(self._device_model, self._device_data)
            if getattr(self, "_tracked_body_names", None):
                self._launch_tracked_body_extract(mask=None)
        if frozen:
            self._restore_contact_record_sensors()

    def _refresh_fixed_variant_static_frames(self) -> None:
        """Publish static frames that MJWarp does not recompute after variant installation."""
        if getattr(self, "_fixed_variant_realization", None) is None:
            return
        from .static_frames import refresh_static_frames

        refresh_static_frames(self._device_model, self._device_data)

    def _refresh_derived_constants(
        self,
        level: int,
        *,
        restore: bool,
        reset_mask_device: Any | None = None,
    ) -> None:
        """Recompute derived model constants after a per-world model write.

        When ``reset_mask_device`` is supplied and ``restore=False``, executes
        the masked zero-allocation :class:`MaskedSetConstRunner` (either via a
        conditional internal graph or directly onto the active/capture stream),
        recomputing only masked worlds. Host/unmasked updates fall back to
        ``mujoco_warp.set_const`` with minimal group flags.
        """
        runner = getattr(self, "_masked_set_const", None)
        if (
            reset_mask_device is not None
            and not restore
            and runner is not None
            and runner.can_run_masked(level)
        ):
            if self._replay_backend_graphs:
                graph = self._masked_set_const_graphs.get(level)
                if graph is not None:
                    self._warp.capture_launch(graph)
                    return
            runner.run_masked(reset_mask_device, level=level, restore_qpos=False)
            self._restore_fixed_variant_inputs()
            self._refresh_fixed_variant_static_frames()
            return

        groups = self._mujoco_warp.SetConstGroup
        selected_groups = groups.ALL if level == 2 else groups.KIN0 | groups.INERT0
        self._mujoco_warp.set_const(
            self._device_model,
            self._device_data,
            groups=selected_groups,
            restore=restore,
        )
        self._restore_fixed_variant_inputs()
        self._refresh_fixed_variant_static_frames()

    def _restore_fixed_variant_inputs(self) -> None:
        dof_source = self._fixed_variant_dof_invweight0
        if dof_source is not None:
            self._warp.copy(self._device_model.dof_invweight0, dof_source)
        body_source = self._fixed_variant_body_invweight0
        if body_source is not None:
            self._warp.copy(self._device_model.body_invweight0, body_source)

    def _validate_rows(self, env_indices: np.ndarray) -> np.ndarray:
        raw = np.asarray(env_indices)
        if not np.issubdtype(raw.dtype, np.integer):
            raise TypeError("env_indices must contain integer row IDs")
        rows = np.asarray(env_indices, dtype=np.intp)
        if rows.ndim != 1:
            raise ValueError(f"env_indices must be one-dimensional, got shape {rows.shape}")
        if np.any(rows < 0) or np.any(rows >= self._num_envs):
            raise ValueError(f"env_indices must be in [0, {self._num_envs}), got {rows}")
        if np.unique(rows).size != rows.size:
            raise ValueError("env_indices must not contain duplicate rows")
        return rows.copy()

    # ------------------------------------------------------------------ #
    # SimBackend properties and cold metadata                             #
    # ------------------------------------------------------------------ #

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> Any:
        """Return the backend-owned device model, never a MuJoCo backend model."""
        return self._device_model

    @property
    def num_actuators(self) -> int:
        return self._nu

    @property
    def num_dof_vel(self) -> int:
        return self._num_dof_vel

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return self._actuator_ctrl_range.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        supported_transmissions = {
            int(self._mujoco.mjtTrn.mjTRN_JOINT),
            int(self._mujoco.mjtTrn.mjTRN_JOINTINPARENT),
        }
        supported_joint_types = {
            int(self._mujoco.mjtJoint.mjJNT_HINGE),
            int(self._mujoco.mjtJoint.mjJNT_SLIDE),
        }
        names: list[str] = []
        for actuator_id, actuator_name in enumerate(self._actuator_names):
            transmission = int(self._cpu_model.actuator_trntype[actuator_id])
            joint_id = int(self._cpu_model.actuator_trnid[actuator_id, 0])
            if transmission not in supported_transmissions or joint_id < 0:
                raise NotImplementedError(
                    "backend 'mjwarp' capability 'actuator target joint' requires a "
                    f"joint transmission; actuator '{actuator_name}' uses "
                    f"transmission type {transmission}"
                )
            if int(self._cpu_model.jnt_type[joint_id]) not in supported_joint_types:
                raise NotImplementedError(
                    "backend 'mjwarp' capability 'actuator target joint' requires a "
                    f"single-DoF joint; actuator '{actuator_name}' targets joint id {joint_id}"
                )
            joint_name = self._mujoco.mj_id2name(
                self._cpu_model, self._mujoco.mjtObj.mjOBJ_JOINT, joint_id
            )
            if not joint_name:
                raise NotImplementedError(
                    "backend 'mjwarp' capability 'actuator target joint' requires named "
                    f"joints; actuator '{actuator_name}' targets unnamed joint id {joint_id}"
                )
            names.append(str(joint_name))
        return tuple(names)

    def get_scene_model_file(self) -> str | None:
        return self.scene_model_file

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        try:
            return self._keyframe_qpos[name].copy()
        except KeyError as exc:
            available = ", ".join(sorted(self._keyframe_qpos))
            raise ValueError(f"Keyframe {name!r} not found; available: {available}") from exc

    def get_default_qpos(self) -> np.ndarray:
        return np.asarray(self._cpu_model.qpos0, dtype=np.float32).copy()

    def get_default_dof_pos(self) -> np.ndarray:
        return np.asarray(self._cpu_model.qpos0[self._root_qpos_dim :], dtype=np.float32).copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros((self._nv,), dtype=np.float32)

    def _host_get_state(
        self, fields: tuple[str, ...] | str | None = None
    ) -> Mapping[str, np.ndarray]:
        """Return detached full generalized-state snapshots.

        The host caches use the complete MuJoCo qpos/qvel layouts.  Copying
        them directly keeps snapshots compatible with ``set_state`` and named
        state indices even when the first model joint is not a free root.
        """
        self._require_entity_healthy()
        self._sync_host_cache()
        requested = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        result: dict[str, np.ndarray] = {}
        if "qpos" in requested:
            result["qpos"] = self._qpos_cache.copy()
        if "qvel" in requested:
            result["qvel"] = self._qvel_cache.copy()
        if "ctrl" in requested:
            result["ctrl"] = self._ctrl_staging.copy()
        unknown = set(requested) - {"qpos", "qvel", "ctrl"}
        if unknown:
            raise KeyError(f"unknown {self.backend_type} state field(s): {sorted(unknown)}")
        return result

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        from unisim.backend.packed_reset import PACKED_RESET_MODEL_FIELDS

        packed_fields = frozenset(
            PACKED_RESET_MODEL_FIELDS & self.get_dr_capabilities().supported_reset_terms
        )
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=frozenset(
                {
                    "qpos",
                    "qvel",
                    "ctrl",
                    "sensordata",
                    "time",
                    "xpos",
                    "xquat",
                    "cvel",
                    "subtree_com",
                }
            ),
            sensor_views=True,
            stepping=True,
            generalized_force_injection=True,
            floating_root_servo=True,
            actuator_gain_scaling=True,
            selected_reset=True,
            reset_randomization=True,
            device_reset_randomization=True,
            packed_reset=True,
            packed_reset_mocap=True,
            packed_reset_fields=packed_fields,
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership="backend-completes-step-and-refresh; caller owns Torch stream",
            torch_devices=("cuda",),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            tracked_body_views=True,
            batched_body_pair_contacts=True,
            physics_step_data=True,
            mask_selected_reset=True,
            mask_selected_reset_full_refresh=True,
            external_graph_capture=True,
            direct_kinematics_views=True,
            explicit_view_publication=True,
        )

    @contextmanager
    def torch_graph_capture_scope(
        self,
        torch_stream: Any | None = None,
        *,
        capture_error_mode: str = "global",
    ) -> Iterator[ExternalGraphCapture]:
        """Record MJWarp tensor stepping and mask reset into a Torch CUDA graph.

        See :meth:`SimBackend.torch_graph_capture_scope`. The active Torch
        stream (the capture stream inside ``torch.cuda.graph``) is bridged to
        Warp with ``wp.stream_from_torch``, made current with
        ``wp.ScopedStream``, and registered with Warp as an *external* capture
        so MJWarp's temporary allocations and frees become graph memory nodes
        instead of capture-invalidating calls. ``capture_error_mode`` must be
        the mode the Torch capture was opened with (``torch.cuda.graph``
        defaults to ``"global"``). Backend-owned graphs are bypassed so their
        MJWarp kernels are recorded directly, and tensor value checks latch
        into :meth:`tensor_validation_verdicts`. ``step_tensor``,
        ``set_state_tensor_mask`` and the floating-root servo target and gain
        tensor setters are capturable once each has run eagerly. The cyclic
        garbage collector is suspended while the scope is active so no graph
        finalizer runs inside the capture; a pinned host storage that a
        collection reaches during a capture is parked by
        :class:`~unisim.backend.graph_capture.CaptureSafeRelease` and released
        at the next host-side entry.
        """
        import torch

        modes = {
            "global": self._warp.CaptureMode.GLOBAL,
            "thread_local": self._warp.CaptureMode.THREAD_LOCAL,
            "relaxed": self._warp.CaptureMode.RELAXED,
        }
        if capture_error_mode not in modes:
            raise ValueError(
                f"capture_error_mode must be one of {tuple(modes)}, got {capture_error_mode!r}"
            )
        self._require_entity_healthy()
        if self._external_capture is not None:
            raise GraphCaptureError("mjwarp external graph capture scopes cannot nest")
        if self._pre_step_control_fn is not None:
            raise GraphCaptureError("mjwarp host pre-step control cannot be graph captured")
        device = self._stable_tensor_field_view("qpos").device
        stream = torch.cuda.current_stream(device) if torch_stream is None else torch_stream
        if not isinstance(stream, torch.cuda.Stream) or stream.device != device:
            raise ValueError(f"mjwarp capture stream must be a torch.cuda.Stream on {device}")
        warp_stream = warp_stream_from_torch(self._warp, stream)
        if not warp_stream.is_capturing:
            raise GraphCaptureError(
                "mjwarp torch_graph_capture_scope must run inside an active Torch CUDA graph "
                "capture on its stream (for example within torch.cuda.graph)"
            )
        capture = ExternalGraphCapture(torch_stream=stream, backend_stream=warp_stream)
        warp_capture = self._warp.ScopedCapture(
            stream=warp_stream,
            external=True,
            capture_mode=modes[capture_error_mode],
        )
        self._external_capture = capture
        with _suspend_gc(), capture_scope_active():
            try:
                with (
                    closing_capture(capture),
                    self._warp.ScopedDevice(self._warp.get_device(f"cuda:{device.index}")),
                    self._warp.ScopedStream(warp_stream, sync_enter=False),
                    warp_capture,
                ):
                    yield capture
                # Warp's handle owns the deferred frees of capture-time temporaries;
                # it must live as long as the owner's graph.
                capture.backend_graph = warp_capture.graph
            finally:
                self._external_capture = None

    def mjwarp_native_handles(self) -> MjwarpNativeHandles:
        """Return read-only references to the underlying MuJoCo/MJWarp model and data."""
        self._require_entity_healthy()
        return MjwarpNativeHandles(
            cpu_model=self._cpu_model,
            device_model=self._device_model,
            device_data=self._device_data,
        )

    def tensor_validation_verdicts(self) -> DeviceVerdicts | None:
        if not self._defer_tensor_validation and not len(self._tensor_verdicts):
            return None
        return self._tensor_verdicts

    def get_solver_occupancy(self) -> Mapping[str, Any]:
        """Synchronously snapshot occupancy, native overflow bits, and capacities."""
        self._require_entity_healthy()
        if self._external_capture is not None:
            raise GraphCaptureError("mjwarp solver occupancy host snapshots cannot be captured")
        with self._torch_execution_context(self._persistent_body_f.device):
            return cast(Mapping[str, Any], self._solver_capacity.snapshot())

    def get_solver_occupancy_views(self) -> Mapping[str, Any]:
        """Refresh and return live occupancy and overflow views without a host read."""
        self._require_entity_healthy()
        monitor = self._solver_capacity
        monitor.launch_occupancy()
        return {
            "nacon": self._torch_view(monitor.nacon),
            "nefc": self._stable_tensor_field_view("nefc"),
            "nacon_total": self._stable_tensor_field_view("nacon"),
            "overflow": self._stable_tensor_field_view("overflow"),
            "nconmax": monitor.nconmax,
            "njmax": monitor.njmax,
            "naconmax": monitor.data.naconmax,
        }

    def flush_tensor_validation(self) -> None:
        """Publish deferred operand checks and any scheduled capacity check."""
        super().flush_tensor_validation()
        self._publish_solver_capacity_check()

    def _launch_solver_capacity_check(self) -> None:
        if self._solver_capacity is not None:
            self._solver_capacity.launch_scheduled()

    def _note_solver_capacity_step(self) -> None:
        if self._solver_capacity is not None:
            self._solver_capacity.note_control_step()

    def _stage_solver_capacity_overflow(self) -> None:
        if self._solver_capacity is not None:
            self._solver_capacity.download_overflow()

    def _publish_solver_capacity_check(self, *, synchronized: bool = False) -> None:
        monitor = self._solver_capacity
        if monitor is None:
            return
        try:
            monitor.raise_for_overflow(
                self._mujoco_warp.OverflowType,
                synchronized=synchronized,
            )
        except RuntimeError:
            self._entity_faulted = True
            raise

    def _host_transition(self, name: str, transition: Callable[[], None]) -> None:
        """Apply a host-state update; under external capture, also record it."""
        capture = self._external_capture
        if capture is None:
            transition()
        else:
            capture.record_host_transition(f"mjwarp.{name}", transition)

    def _replay_guard(self, name: str, guard: Callable[[], str | None]) -> None:
        capture = self._external_capture
        if capture is not None:
            capture.record_replay_guard(f"mjwarp.{name}", guard)

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a device-resident transaction with one scatter commit boundary."""
        from unisim.backend.packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def bind_physics_step_tensor_data(
        self,
        *,
        joint_names: Sequence[str] = (),
        body_names: Sequence[str] = (),
        history_length: int = 3,
        device: Any | None = None,
    ) -> PhysicsStepTensorDataView:
        """Bind stable aliases sampled on the backend's native Warp stream."""
        import torch

        from .physics_step_tensor_data import MjwarpPhysicsStepTensorDataView

        self._require_entity_healthy()
        reference = self._stable_tensor_field_view("qvel")
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and requested.index is None:
                requested = torch.device("cuda", torch.cuda.current_device())
            if requested != reference.device:
                raise ValueError(
                    f"mjwarp physics-step tensor data must live on {reference.device}, "
                    f"requested {requested}"
                )
        view = MjwarpPhysicsStepTensorDataView(self, joint_names, body_names, history_length)
        self._physics_step_tensor_views += (view,)
        return view

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self._nq, nv=self._nv)

    # ------------------------------------------------------------------ #
    # Portable FEM meshes (MuJoCo flex)                                  #
    # ------------------------------------------------------------------ #

    def _deformable_vertex_rows(self, name: str) -> slice:
        meshes = self._deformable_meshes
        offset = 0
        for mesh in meshes:
            count = len(mesh.vertices)
            if mesh.name == name:
                return slice(offset, offset + count)
            offset += count
        raise KeyError(f"unknown mjwarp deformable {name!r}")

    def get_deformable_capabilities(self, *, profile: str = "default") -> Any:
        selected = "coupled" if profile == "default" else profile
        return get_deformable_capabilities("mjwarp", profile=selected)

    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(mesh.name for mesh in self._deformable_meshes)

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        """Return live device-resident Torch views of the flex vertex state.

        ``flexvert_xpos`` is a stable MJWarp field exposed through DLPack, so
        positions alias solver memory. MJWarp publishes no ``flexvert_xvel``;
        every vertex is a free joint, so velocities are the first three ``qvel``
        columns of each vertex joint, selected from the live ``qvel`` view.
        """
        import torch

        self._require_entity_healthy()
        part = self._deformable_vertex_rows(name)
        reference = self._stable_tensor_field_view("qpos")
        if device is not None:
            target = torch.device(device)
            if target != reference.device:
                raise ValueError(
                    f"mjwarp deformable views live on {reference.device}, requested {target}"
                )
        xpos = self._stable_tensor_field_view("flexvert_xpos")
        qvel = self._stable_tensor_field_view("qvel")
        index = torch.as_tensor(self._deformable_qvel_adr[name], device=qvel.device)
        velocities = qvel[:, index[:, None] + torch.arange(3, device=qvel.device)]
        return {"positions": xpos[:, part], "velocities": velocities}

    def set_deformable_state_tensor(
        self, name: str, env_indices: Any, positions: Any, velocities: Any
    ) -> None:
        """Commit selected nodal rows by writing the vertex free joints on device."""
        import torch

        self._require_entity_healthy()
        part = self._deformable_vertex_rows(name)
        rows = torch.as_tensor(
            env_indices if env_indices is not None else torch.arange(self.num_envs),
            device=self._stable_tensor_field_view("qpos").device,
        )
        if rows.dtype == torch.bool:
            rows = torch.flatnonzero(rows)
        rows = rows.to(torch.int64)
        count = int(rows.shape[0])
        expected = (count, part.stop - part.start, 3)
        for tensor, label in ((positions, "positions"), (velocities, "velocities")):
            self._validate_torch_operand(f"deformable {name} {label}", tensor, shape=expected)
        if count == 0:
            return
        device = rows.device
        positions = torch.as_tensor(positions, device=device)
        velocities = torch.as_tensor(velocities, device=device)
        qpos = self._stable_tensor_field_view("qpos")
        qvel = self._stable_tensor_field_view("qvel")
        qadr = torch.as_tensor(self._deformable_qpos_adr[name], device=device)
        dadr = torch.as_tensor(self._deformable_qvel_adr[name], device=device)
        try:
            for vertex in range(qadr.shape[0]):
                offset = int(qadr[vertex])
                qpos[rows, offset] = positions[:, vertex, 0]
                qpos[rows, offset + 1] = positions[:, vertex, 1]
                qpos[rows, offset + 2] = positions[:, vertex, 2]
                qpos[rows, offset + 3 : offset + 7] = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], device=device
                )
                qvel[rows, dadr[vertex] : dadr[vertex] + 3] = velocities[:, vertex]
                qvel[rows, dadr[vertex] + 3 : dadr[vertex] + 6] = 0.0
            # Vertex bodies moved, so their world poses and the derived flex
            # vertex positions must be recomputed before the views are served.
            # ``flexvert_xpos`` has no masked refresh, so a deformable commit
            # runs the whole-batch forward; commits happen at reset boundaries,
            # not on the control hot path.
            self._mujoco_warp.forward(self._device_model, self._device_data)
            self._tensor_state_stale = True
            self._tensor_body_state_stale = True
            self._mark_derived_deformable_sensors_stale()
            self.publish_tensor_views()
        except BaseException:
            self._entity_faulted = True
            raise

    def set_deformable_force_tensor(self, name: str, forces: Any) -> None:
        """Set persistent world-frame nodal forces on the vertex bodies' ``xfrc_applied``."""
        import torch

        self._require_entity_healthy()
        if name not in self._deformable_vertex_bodies:
            raise KeyError(f"unknown mjwarp deformable {name!r}")
        body_ids = self._deformable_vertex_bodies[name]
        expected = (self.num_envs, len(body_ids), 3)
        self._validate_torch_operand(f"deformable {name} forces", forces, shape=expected)
        device = self._persistent_body_f.device
        values = torch.as_tensor(forces, device=device, dtype=torch.float32)
        # The persistent body-force channel is re-published to ``xfrc_applied``
        # at every step, so a scatter into it is persistent by construction.
        for index, body_id in enumerate(body_ids):
            self._persistent_body_f[:, body_id, :3] = values[:, index]
            self._persistent_body_f[:, body_id, 3:] = 0.0
        self._mark_derived_deformable_sensors_stale()

    def reset_deformables_tensor(self, env_indices: Any | None = None) -> None:
        """Restore rest positions and zero nodal velocities for selected rows."""
        import torch

        rows = env_indices
        for mesh in self._deformable_meshes:
            device = self._stable_tensor_field_view("qpos").device
            if rows is None:
                count = self.num_envs
                selected = None
            else:
                selected_t = torch.as_tensor(rows, device=device)
                if selected_t.dtype == torch.bool:
                    selected_t = torch.flatnonzero(selected_t)
                selected = selected_t.to(torch.int64)
                count = int(selected.shape[0])
            rest = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=device)
            positions = rest.unsqueeze(0).expand(count, *rest.shape).contiguous()
            self.set_deformable_state_tensor(
                mesh.name, selected, positions, torch.zeros_like(positions)
            )

    def get_sensor_names(self) -> tuple[str, ...]:
        """Return every public named sensor in lexicographic order, matching MuJoCo."""
        names = set(self._sensor_slots)
        names.update(getattr(self, "_tracked_sensor_virtual_slots", ()))
        names.update(self._derived_deformable_sensor_names())
        return tuple(sorted(names))

    def get_sensor_inventory(self) -> tuple[SensorDescriptor, ...]:
        by_name: dict[str, SensorDescriptor] = {}
        for name, (_, width) in self._sensor_slots.items():
            sensor_id = self._sensor_id_by_name[name]
            sensor_type = self._mujoco.mjtSensor(int(self._cpu_model.sensor_type[sensor_id]))
            by_name[name] = SensorDescriptor(
                name=name,
                width=width,
                category=classify_mujoco_sensor(sensor_type.name),
            )
        for name, (_field, _slot, width, category) in getattr(
            self, "_tracked_sensor_virtual_slots", {}
        ).items():
            if name not in by_name:
                by_name[name] = SensorDescriptor(
                    name=name,
                    width=width,
                    category=cast(Any, category),
                )
        return tuple(by_name[name] for name in sorted(by_name))

    def get_tensor_runtime_diagnostics(self) -> dict[str, TensorRuntimeDiagnostic]:
        """Expose whether fixed-address MJWarp graph replay is active."""
        return {
            "cuda_graph": TensorRuntimeDiagnostic(
                requested=bool(self._enable_internal_cuda_graphs),
                enabled=bool(self._cuda_graph_enabled),
                disable_reason=self._cuda_graph_disable_reason,
            ),
            "selected_reset_sensor_refresh": TensorRuntimeDiagnostic(
                requested=True,
                enabled=True,
                disable_reason=None,
            ),
            "device_reset_randomization": TensorRuntimeDiagnostic(
                requested=True,
                enabled=True,
                disable_reason=None,
            ),
            "solver_overflow_check": TensorRuntimeDiagnostic(
                requested=self._overflow_check_interval > 0,
                enabled=self._overflow_check_interval > 0,
                disable_reason=(
                    None if self._overflow_check_interval > 0 else "overflow_check_interval=0"
                ),
            ),
        }

    def refresh_sensors(self, rows: Sequence[int] | np.ndarray | None = None) -> None:
        """Run a complete forward and publish only the selected public sensor rows."""
        self._require_entity_healthy()
        if self._external_capture is not None:
            raise GraphCaptureError(
                "mjwarp refresh_sensors is a synchronous host boundary and cannot be captured"
            )
        if self._pre_step_control_active:
            raise RuntimeError("mjwarp refresh_sensors cannot run inside a pre-step callback")
        selected = selected_state_rows(rows, self._num_envs)
        if not selected.size:
            return
        complement = np.setdiff1d(
            np.arange(self._num_envs, dtype=np.intp), selected, assume_unique=True
        )

        # Bind every declared aggregate so the complete forward is visible even
        # when its first public read happens after this boundary.
        for name in self._body_pair_sensor_plans:
            self._bind_body_pair_contact_view(name)

        import torch

        sensor_before = self._stable_tensor_field_view("sensordata").detach().clone()
        warm_before = self._stable_tensor_field_view("qacc_warmstart").detach().clone()
        contact_before = {
            name: {
                field: getattr(view, field).detach().clone()
                for field in ("active", "count", "position_w", "force_w")
            }
            for name, view in self._body_pair_contact_views.items()
        }
        contact_wrench_before = (
            {}
            if self._contact_wrench_views is None
            else {
                field: getattr(self._contact_wrench_views, field).detach().clone()
                for field in ("wrench_w", "count", "position_w")
            }
        )
        tracked_dirty = self._tracked_body_state_dirty
        authored_dirty = self._authored_sensor_state_dirty
        pending_device_xfrc = (
            self._stable_device_xfrc_view().detach().clone() if self._device_xfrc_pending else None
        )
        try:
            # Device interval staging lives in the native channel. Exclude that
            # next-step wrench from this solve, then restore its exact staging.
            if pending_device_xfrc is not None:
                self._upload_persistent_body_force()
            self._execute_device_forward()
            if self._body_pair_contact_views:
                self._body_pair_contacts_allow_decode = True
                self._refresh_body_pair_contacts_device_only()
            if self._contact_wrench_views is not None:
                self._contact_wrench_allow_decode = True
                self._launch_contact_wrench_refresh()

            if complement.size:
                rows_device = torch.as_tensor(
                    complement, dtype=torch.int64, device=sensor_before.device
                )
                saved_fields = (("sensordata", sensor_before), ("qacc_warmstart", warm_before))
                for name, before in saved_fields:
                    current = self._stable_tensor_field_view(name)
                    current.index_copy_(0, rows_device, before.index_select(0, rows_device))
                for name, fields in contact_before.items():
                    view = self._body_pair_contact_views[name]
                    for field, before in fields.items():
                        getattr(view, field).index_copy_(
                            0, rows_device, before.index_select(0, rows_device)
                        )
                if self._contact_wrench_views is not None:
                    for field, before in contact_wrench_before.items():
                        getattr(self._contact_wrench_views, field).index_copy_(
                            0, rows_device, before.index_select(0, rows_device)
                        )
                self._publish_body_pair_contact_batches()
            if pending_device_xfrc is not None:
                self._stable_device_xfrc_view().copy_(pending_device_xfrc)
            if self._mocap_tensor_pending:
                self._refresh_mocap_mirrors()
                self._mocap_tensor_pending = False
            self._refresh_host_cache()
            if self._tracked_body_names:
                self._download_tracked_body_host_cache()
            self._ctrl_staging[:] = self._device_data.ctrl.numpy()
            self._host_cache_stale = False
            self._kinematics_state_dirty = False
            self._tracked_body_host_dirty = False
            self._tracked_body_state_dirty = tracked_dirty and bool(complement.size)
            self._authored_sensor_state_dirty = authored_dirty and bool(complement.size)
        except BaseException:
            self._entity_faulted = True
            raise

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        """Return live Torch views into stable MJWarp device fields."""
        import torch

        self._require_entity_healthy()
        reference = self._stable_tensor_field_view("qpos")
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"mjwarp tensor state must live on {reference.device}, requested {target}"
                )
        requested = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        available = {
            "qpos": self._device_data.qpos,
            "qvel": self._device_data.qvel,
            "ctrl": self._device_data.ctrl,
            "sensordata": self._device_data.sensordata,
            "time": self._device_data.time,
            "xpos": self._device_data.xpos,
            "xquat": self._device_data.xquat,
            "cvel": self._device_data.cvel,
            "subtree_com": self._device_data.subtree_com,
        }
        unknown = set(requested) - set(available)
        if unknown:
            raise KeyError(f"unknown mjwarp tensor state field(s): {sorted(unknown)}")
        if "sensordata" in requested:
            self._publish_tensor_state_derived_views()
        elif set(requested) & {"xpos", "xquat", "cvel", "subtree_com"}:
            self._publish_kinematics_views_only()
        result: dict[str, Any] = {}
        for name in requested:
            result[name] = self._stable_tensor_field_view(name)
        return result

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return a live named-sensor view without exposing sensor offsets."""
        import torch

        self._require_entity_healthy()
        reference = self._stable_tensor_field_view("qpos")
        derived = self._derived_deformable_sensor(name)
        if derived is not None:
            if device is not None and torch.device(device) != reference.device:
                raise ValueError(f"mjwarp deformable sensor views live on {reference.device}")
            return derived
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"mjwarp sensor {name!r} must live on {reference.device}, requested {target}"
                )
        virtual = getattr(self, "_tracked_sensor_virtual_slots", {}).get(name)
        if virtual is not None:
            self._refresh_tracked_body_state_device_only()
            view = self._sensor_torch_views.get(name)
            if view is None:
                field, slot, _width, _category = virtual
                buffer = {
                    "pos_w": self._tracked_pos_torch,
                    "quat_w": self._tracked_quat_torch,
                    "lin_vel_w": self._tracked_linvel_torch,
                    "ang_vel_w": self._tracked_angvel_torch,
                }[field]
                assert buffer is not None
                view = buffer[:, slot, :]
                self._sensor_torch_views[name] = view
            return view
        try:
            address, dimension = self._sensor_slots[name]
        except KeyError as exc:
            available = ", ".join(self.get_sensor_names())
            raise ValueError(f"Sensor {name!r} not found; available: {available}") from exc
        if self._authored_sensor_state_dirty and name in self._kinematic_sensor_names:
            self._refresh_dynamic_sensors_from_committed_state()
        if name in self._body_pair_sensor_plans:
            pair_view = self._bind_body_pair_contact_view(name)
            if self._body_pair_contacts_stale and self._body_pair_contacts_allow_decode:
                self._refresh_body_pair_contacts_device_only()
            return pair_view
        view = self._sensor_torch_views.get(name)
        if view is None:
            view = self._torch_view(
                self._device_data.sensordata[:, address : address + dimension],
                require_contiguous=False,
            )
            self._sensor_torch_views[name] = view
        return view

    def _validate_body_pair_contact_device(self, device: Any | None) -> Any:
        """Resolve one accepted body-pair-contact Torch device."""
        import torch

        reference = self._stable_tensor_field_view("qpos")
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"mjwarp body-pair contacts must live on {reference.device}, requested {target}"
                )
        return reference.device

    def _bind_body_pair_contact_view(self, name: str) -> BodyPairContactData:
        """Allocate and lazily publish one persistent body-pair contact view."""
        import torch

        device = self._validate_body_pair_contact_device(None)
        view = self._body_pair_contact_views.get(name)
        if view is not None:
            return view
        view = BodyPairContactData(
            active=torch.zeros((self._num_envs,), dtype=torch.bool, device=device),
            count=torch.zeros((self._num_envs,), dtype=torch.int32, device=device),
            position_w=torch.zeros((self._num_envs, 3), dtype=torch.float32, device=device),
            force_w=torch.zeros((self._num_envs, 3), dtype=torch.float32, device=device),
        )
        self._body_pair_contact_views[name] = view
        self._rebuild_body_pair_contact_index()
        return view

    def _rebuild_body_pair_contact_index(self) -> None:
        """Build an immutable unique-pair lookup with ordered-plan fan-out."""
        import torch

        names = tuple(self._body_pair_contact_views)
        if (
            self._body_pair_contact_index is not None
            and self._body_pair_contact_index.plan_names == names
        ):
            return
        self._body_pair_contact_index = None
        if len(names) < _VECTORIZED_BODY_PAIR_CONTACT_MIN_PLANS:
            return

        device = self._validate_body_pair_contact_device(None)
        plans = [self._body_pair_sensor_plans[name] for name in names]
        body_a = torch.tensor([plan.body1_id for plan in plans], dtype=torch.int64, device=device)[
            :, None
        ].expand(-1, self._num_envs)
        body_b = torch.tensor([plan.body2_id for plan in plans], dtype=torch.int64, device=device)[
            :, None
        ].expand(-1, self._num_envs)
        stride = int(self._cpu_model.nbody)
        maximum_key = ((self._num_envs - 1) * stride + stride - 1) * stride + stride - 1
        if maximum_key > np.iinfo(np.int64).max:
            raise NotImplementedError("mjwarp body-pair contact lookup exceeds int64 key capacity")
        worlds = torch.arange(self._num_envs, device=device, dtype=torch.int64)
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
        group_a = torch.empty(group_count, dtype=torch.int64, device=device)
        group_b = torch.empty_like(group_a)
        group_a[groups] = canonical_a
        group_b[groups] = canonical_b
        output_size = len(names) * self._num_envs
        position = torch.zeros((group_count + 1, 3), dtype=torch.float32, device=device)
        plan_position = torch.zeros((output_size, 3), dtype=torch.float32, device=device)
        self._body_pair_contact_index = _MjwarpBodyPairContactIndex(
            stride=stride,
            plan_names=names,
            body_a=body_a,
            keys=keys,
            groups=groups,
            group_a=group_a,
            group_b=group_b,
            count=torch.zeros((group_count + 1,), dtype=torch.int32, device=device),
            position=position,
            position_b=torch.zeros_like(position),
            force=torch.zeros_like(position),
            plan_count=torch.zeros((output_size,), dtype=torch.int32, device=device),
            plan_position=plan_position,
            plan_position_b=torch.zeros_like(plan_position),
            plan_force=torch.zeros_like(plan_position),
        )

    def _ensure_body_pair_contact_scratch(self, capacity: int) -> None:
        """Bind all fixed-capacity native contact decode storage once."""
        import torch

        current = self._body_pair_contact_scratch_ids
        if current is not None and int(current.shape[0]) >= capacity:
            return
        device = self._torch_view(self._device_data.qpos).device
        self._body_pair_contact_geom_body = torch.from_numpy(
            np.asarray(self._cpu_model.geom_bodyid, dtype=np.int64)
        ).to(device)
        self._body_pair_contact_ordinals = torch.arange(capacity, dtype=torch.int64, device=device)
        ids = self._warp.empty((capacity,), dtype=self._warp.int32)
        ids.assign(np.arange(capacity, dtype=np.int32))
        self._body_pair_contact_scratch_ids = ids
        self._body_pair_contact_scratch_force = self._warp.empty(
            (capacity,), dtype=self._warp.spatial_vectorf
        )

    def _refresh_vectorized_body_pair_contacts(self, snapshot: dict[str, Any]) -> None:
        """Aggregate each unordered pair once, then fan out to ordered plans."""
        import torch

        index = self._body_pair_contact_index
        assert index is not None
        indices = snapshot["valid"].nonzero(as_tuple=False).flatten()
        world = snapshot["world"][indices]
        body0 = snapshot["body0"][indices]
        body1 = snapshot["body1"][indices]
        contact_a = torch.minimum(body0, body1)
        contact_b = torch.maximum(body0, body1)
        contact_keys = (world * index.stride + contact_a) * index.stride + contact_b
        group_rows = torch.searchsorted(index.keys, contact_keys)
        group_rows = group_rows.clamp(max=index.keys.numel() - 1)
        key_matched = index.keys[group_rows] == contact_keys
        matched = (
            key_matched
            & (index.group_a[group_rows] == contact_a)
            & (index.group_b[group_rows] == contact_b)
        )
        group_rows = torch.where(
            matched, group_rows, torch.full_like(group_rows, index.keys.numel())
        )

        half_depth = 0.5 * snapshot["dist"][indices, None] * snapshot["normal"][indices]
        position0 = snapshot["position"][indices] - half_depth
        position1 = snapshot["position"][indices] + half_depth
        canonical_forward = body0 <= body1
        canonical_a_position = torch.where(canonical_forward[:, None], position0, position1)
        canonical_b_position = torch.where(canonical_forward[:, None], position1, position0)
        # contact_force reports the force applied to geom1. When geom0 is the
        # canonical first body, that force acts on canonical body B; invert it
        # to obtain the force on canonical body A. The reverse geom ordering
        # already reports force on canonical A.
        force = snapshot["force_w"][indices] * torch.where(
            canonical_forward, -1.0, 1.0
        ).to(dtype=torch.float32)[:, None]

        count = index.count
        position_a = index.position
        position_b = index.position_b
        force_sum = index.force
        count.zero_()
        position_a.zero_()
        position_b.zero_()
        force_sum.zero_()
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

        groups = index.groups
        plan_count = index.plan_count
        plan_position_a = index.plan_position
        plan_position_b = index.plan_position_b
        plan_force = index.plan_force
        plan_group_a = index.group_a.index_select(0, groups)
        torch.index_select(count, 0, groups, out=plan_count)
        torch.index_select(position_a, 0, groups, out=plan_position_a)
        torch.index_select(position_b, 0, groups, out=plan_position_b)
        torch.index_select(force_sum, 0, groups, out=plan_force)
        body_a = index.body_a.reshape(-1)
        first_is_canonical_a = body_a == plan_group_a
        direction = torch.where(first_is_canonical_a, 1.0, -1.0).to(dtype=torch.float32)[:, None]
        plan_force.mul_(direction)

        plan_total = len(index.plan_names)
        count = plan_count.reshape(plan_total, self._num_envs)
        position_a = plan_position_a.reshape(plan_total, self._num_envs, 3)
        position_b = plan_position_b.reshape(plan_total, self._num_envs, 3)
        position = torch.where(
            first_is_canonical_a.reshape(plan_total, self._num_envs, 1, 1),
            position_a.unsqueeze(2),
            position_b.unsqueeze(2),
        ).squeeze(2)
        force_sum = plan_force.reshape(plan_total, self._num_envs, 3)
        denominator = count.clamp_min(1).to(dtype=torch.float32)[..., None]
        for plan_index, name in enumerate(index.plan_names):
            output = self._body_pair_contact_views[name]
            output.count.copy_(count[plan_index])
            output.position_w.copy_(position[plan_index] / denominator[plan_index])
            output.force_w.copy_(force_sum[plan_index])
            output.active.copy_(count[plan_index] > 0)

    def _refresh_body_pair_contacts_device_only(self) -> None:
        """Aggregate the latest completed native MJWarp contacts on device."""
        import torch

        if not self._body_pair_contact_views:
            self._body_pair_contacts_stale = False
            return
        capacity = int(self._device_data.contact.dist.shape[0])
        self._ensure_body_pair_contact_scratch(capacity)
        ids = self._body_pair_contact_scratch_ids
        force = self._body_pair_contact_scratch_force
        assert ids is not None and force is not None
        self._mujoco_warp.contact_force(
            self._device_model,
            self._device_data,
            contact_ids=ids,
            to_world_frame=True,
            force=force,
        )
        force_w = self._warp.to_torch(force)[:, :3]

        contact = self._device_data.contact
        world = self._warp.to_torch(contact.worldid).to(dtype=torch.int64)
        geom = self._warp.to_torch(contact.geom).to(dtype=torch.int64)
        position = self._warp.to_torch(contact.pos).to(dtype=torch.float32)
        dist = self._warp.to_torch(contact.dist).to(dtype=torch.float32)
        native_normal = self._warp.to_torch(contact.frame)[:, 0, :].to(dtype=torch.float32)
        geom_body = self._body_pair_contact_geom_body
        valid_indices = self._body_pair_contact_ordinals
        assert geom_body is not None and valid_indices is not None
        # ``nacon`` is one scalar shared across worlds; keep it device-resident
        # as the right bound of the fixed-capacity contact arrays.
        nacon = self._warp.to_torch(self._device_data.nacon).reshape(()).to(dtype=torch.int64)
        valid = (
            (valid_indices < nacon)
            & (world >= 0)
            & (world < self._num_envs)
            & torch.all(geom >= 0, dim=1)
        )
        # Consumers select only ``valid`` rows before reading payload values, so
        # sanitizing invalid fixed-capacity entries would copy the whole buffer.
        body0 = geom_body[geom[:, 0].clamp(min=0)]
        body1 = geom_body[geom[:, 1].clamp(min=0)]

        if self._body_pair_contact_index is not None:
            self._refresh_vectorized_body_pair_contacts(
                {
                    "valid": valid,
                    "world": world,
                    "body0": body0,
                    "body1": body1,
                    "position": position,
                    "force_w": force_w,
                    "dist": dist,
                    "normal": native_normal,
                }
            )
            self._publish_body_pair_contact_batches()
            self._body_pair_contacts_stale = False
            return

        for name, view in self._body_pair_contact_views.items():
            plan = self._body_pair_sensor_plans[name]
            pair_a = torch.full_like(body0, plan.body1_id)
            pair_b = torch.full_like(body1, plan.body2_id)
            forward = valid & (body0 == pair_a) & (body1 == pair_b)
            reverse = valid & (body0 == pair_b) & (body1 == pair_a)
            matched = forward | reverse
            # Resolve declared order without scalar host reads.  The elementwise
            # float difference encodes +1 forward and -1 reverse.
            direction = reverse.to(dtype=torch.float32) - forward.to(dtype=torch.float32)
            # Contact.pos is the midpoint. Recover the first declared body's
            # witness point with the native normal (geom0 -> geom1) and depth.
            signed_half_depth = 0.5 * dist[:, None] * native_normal
            position_first = position + torch.where(
                forward[:, None], -signed_half_depth, signed_half_depth
            )

            count = torch.zeros((self._num_envs,), dtype=torch.int32, device=world.device)
            position_sum = torch.zeros(
                (self._num_envs, 3), dtype=torch.float32, device=world.device
            )
            force_sum = torch.zeros_like(position_sum)
            matched_world = world[matched]
            if matched_world.numel():
                count.index_add_(
                    0, matched_world, torch.ones_like(matched_world, dtype=torch.int32)
                )
                position_sum.index_add_(0, matched_world, position_first[matched])
                force_sum.index_add_(0, matched_world, force_w[matched] * direction[matched, None])
            view.active.copy_(count > 0)
            view.count.copy_(count)
            view.position_w.copy_(
                position_sum / count.clamp_min(1).to(dtype=torch.float32)[:, None]
            )
            view.force_w.copy_(force_sum)

        self._publish_body_pair_contact_batches()
        self._body_pair_contacts_stale = False

    def _publish_body_pair_contact_batches(self) -> None:
        for batch in self._body_pair_contact_batches.values():
            for slot, name in enumerate(batch.sensor_names):
                view = self._body_pair_contact_views[name]
                batch.active[:, slot].copy_(view.active)
                batch.count[:, slot].copy_(view.count)
                batch.position_w[:, slot].copy_(view.position_w)
                batch.force_w[:, slot].copy_(view.force_w)

    def bind_body_pair_contact_views(
        self, names: Sequence[str], device: Any | None = None
    ) -> BodyPairContactBatch:
        self._require_entity_healthy()
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise TypeError("mjwarp body-pair contact names must be a sequence of strings")
        requested = tuple(names)
        if not requested or any(not isinstance(name, str) or not name for name in requested):
            raise TypeError("mjwarp body-pair contact names must be non-empty strings")
        if len(set(requested)) != len(requested):
            raise ValueError(f"mjwarp body-pair contact names must be unique: {requested}")
        resolved_device = self._validate_body_pair_contact_device(device)
        for name in requested:
            if name not in self._body_pair_sensor_plans:
                if name not in self._sensor_slots:
                    raise ValueError(
                        f"mjwarp body-pair contact sensor {name!r} is not supported: not found"
                    )
                raise ValueError(
                    f"mjwarp body-pair contact sensor {name!r} does not match the "
                    "ordered body-pair aggregate contract"
                )

        cached = self._body_pair_contact_batches.get(requested)
        if cached is not None:
            if cached.active.device != resolved_device:
                raise ValueError(
                    f"mjwarp body-pair contact batch lives on {cached.active.device}, "
                    f"not {resolved_device}"
                )
            self.refresh_body_pair_contact_views(requested)
            return cached

        import torch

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
        self._body_pair_contact_batches[requested] = batch
        existing_names = set(requested) & set(self._body_pair_contact_views)
        for slot, name in enumerate(requested):
            if name in existing_names:
                continue
            self._body_pair_contact_views[name] = BodyPairContactData(
                active=batch.active[:, slot],
                count=batch.count[:, slot],
                position_w=batch.position_w[:, slot],
                force_w=batch.force_w[:, slot],
            )
        self._rebuild_body_pair_contact_index()
        if self._body_pair_contacts_stale and self._body_pair_contacts_allow_decode:
            self._refresh_body_pair_contacts_device_only()
        else:
            self._publish_body_pair_contact_batches()
        return batch

    def resolve_body_pair_contact_sensor_names(
        self, body_pairs: Sequence[tuple[str, str]]
    ) -> tuple[str, ...]:
        """Resolve ordered pairs to authored MJWarp aggregate contact sensors."""
        self._require_entity_healthy()
        pairs = self._normalize_body_pair_contact_pairs(body_pairs)
        if not pairs:
            return ()
        body_type = self._mujoco.mjtObj.mjOBJ_BODY
        sensor_type = self._mujoco.mjtObj.mjOBJ_SENSOR
        candidates: dict[tuple[str, str], list[str]] = {}
        for name, plan in self._body_pair_sensor_plans.items():
            body1 = self._mujoco.mj_id2name(self._cpu_model, body_type, plan.body1_id)
            body2 = self._mujoco.mj_id2name(self._cpu_model, body_type, plan.body2_id)
            sensor_name = self._mujoco.mj_id2name(
                self._cpu_model, sensor_type, int(plan.sensor_id)
            )
            if body1 and body2 and sensor_name:
                candidates.setdefault((str(body1), str(body2)), []).append(str(sensor_name))
        resolved: list[str] = []
        for pair in pairs:
            matches = candidates.get(pair, [])
            if len(matches) != 1:
                raise ValueError(
                    f"mjwarp ordered body pair {pair!r} must have exactly one authored "
                    "contact sensor matching data='found force pos', num=1; "
                    f"found {matches}"
                )
            resolved.append(matches[0])
        return tuple(resolved)

    def refresh_body_pair_contact_views(self, names: Sequence[str] | None = None) -> None:
        self._require_entity_healthy()
        requested = (
            tuple(
                dict.fromkeys(
                    name for batch_names in self._body_pair_contact_batches for name in batch_names
                )
            )
            if names is None
            else tuple(names)
        )
        if isinstance(names, (str, bytes)):
            raise TypeError("mjwarp body-pair refresh names must be a sequence of strings")
        if not requested:
            return
        for name in requested:
            if name not in self._body_pair_sensor_plans:
                raise ValueError(
                    f"mjwarp sensor {name!r} does not match the ordered body-pair "
                    "aggregate contract"
                )
            if name not in self._body_pair_contact_views:
                self._bind_body_pair_contact_view(name)
        self._body_pair_contacts_allow_decode = True
        if self._body_pair_contacts_stale:
            self._refresh_body_pair_contacts_device_only()
        else:
            self._publish_body_pair_contact_batches()

    def get_contact_wrench_views(
        self, geom_body: Any | None = None, device: Any | None = None
    ) -> ContactWrenchViews:
        """Bind one geom assignment and return stable per-body contact aggregates.

        ``wrench_w[..., :3]`` is world force and ``wrench_w[..., 3:]`` is world
        torque about each assigned body's link origin. ``position_w`` is the
        arithmetic mean of native contact midpoints. The first call cold-binds
        the assignment and its extraction graph; later calls may omit it.
        """
        self._require_entity_healthy()
        import torch

        reference = self._stable_tensor_field_view("qpos")
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"mjwarp contact wrenches must live on {reference.device}, requested {target}"
                )
        views = self._contact_wrench_views
        if views is not None:
            if geom_body is not None and geom_body is not self._contact_wrench_geom_body_source:
                raise ValueError("mjwarp contact wrench geom_body is already bound")
            return views
        if geom_body is None:
            raise ValueError("the first contact wrench read requires geom_body")
        if self._external_capture is not None:
            raise GraphCaptureError("contact wrench binding must happen outside CUDA graph capture")
        if isinstance(geom_body, torch.Tensor):
            values = np.asarray(geom_body.detach().cpu().tolist())
        else:
            values = np.asarray(geom_body)
        if values.shape != (int(self._cpu_model.ngeom),):
            raise ValueError(
                f"geom_body must have shape ({self._cpu_model.ngeom},), got {values.shape}"
            )
        if not np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.bool_):
            raise TypeError("geom_body must contain integer body IDs")
        assignment = np.asarray(values, dtype=np.int32)
        if np.any((assignment < -1) | (assignment >= self._nbody)):
            raise ValueError(f"geom_body entries must be -1 or in [0, {self._nbody})")

        from .contact_wrench import launch_contact_wrench

        warp = self._warp
        device_array = self._device_data.qpos.device
        capacity = int(self._device_data.contact.geom.shape[0])
        self._contact_wrench_geom_body_source = geom_body
        self._contact_wrench_geom_body = warp.array(
            assignment.copy(), dtype=warp.int32, device=device_array
        )
        self._contact_wrench_ids = warp.array(
            np.arange(capacity, dtype=np.int32), dtype=warp.int32, device=device_array
        )
        self._contact_wrench_forces = warp.zeros(
            capacity, dtype=warp.spatial_vector, device=device_array
        )
        self._contact_wrench_wrench = warp.zeros(
            (self._num_envs, self._nbody, 6), dtype=warp.float32, device=device_array
        )
        self._contact_wrench_count = warp.zeros(
            (self._num_envs, self._nbody), dtype=warp.int32, device=device_array
        )
        self._contact_wrench_position = warp.zeros(
            (self._num_envs, self._nbody, 3), dtype=warp.float32, device=device_array
        )
        self._contact_wrench_launch = launch_contact_wrench
        views = ContactWrenchViews(
            wrench_w=self._torch_view(self._contact_wrench_wrench),
            count=self._torch_view(self._contact_wrench_count),
            position_w=self._torch_view(self._contact_wrench_position),
        )
        self._contact_wrench_views = views
        self._initialize_cuda_graphs(device_array)
        if self._contact_wrench_allow_decode:
            self._launch_contact_wrench_refresh()
        return views

    def get_tracked_body_views(
        self,
        body_names: Sequence[str] | None = None,
        device: Any | None = None,
    ) -> TrackedBodyStateViews:
        """Return four ordered tracked-body blocks from persistent device buffers.

        The full tracked set aliases the backend's fixed-address native
        extraction buffers directly with zero copy. Subset or reordered
        requests bind persistent fixed-address buffers kept fresh in place by
        ``publish_tensor_views`` and refresh barriers.
        """
        import torch

        if not self._tracked_body_names:
            raise NotImplementedError(
                "mjwarp tracked-body views require add_body_sensors/tracked bodies"
            )
        reference = self._stable_tensor_field_view("qpos")
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"mjwarp tracked-body views must live on {reference.device}, requested {target}"
                )
        names = self._validate_tracked_body_names(body_names)
        self._publish_kinematics_views_only()
        assert (
            self._tracked_pos_torch is not None
            and self._tracked_quat_torch is not None
            and self._tracked_linvel_torch is not None
            and self._tracked_angvel_torch is not None
        )
        if names == tuple(self._tracked_body_names):
            return TrackedBodyStateViews(
                body_names=names,
                pos_w=self._tracked_pos_torch,
                quat_w=self._tracked_quat_torch,
                lin_vel_w=self._tracked_linvel_torch,
                ang_vel_w=self._tracked_angvel_torch,
            )
        cached = self._tracked_subset_buffers.get(names)
        if cached is not None:
            return cached[5]
        positions = {name: index for index, name in enumerate(self._tracked_body_names)}
        count = len(names)
        warp = self._warp
        wp_dev = self._device_data.qpos.device
        col_ids_wp = warp.array(
            np.asarray([positions[name] for name in names], dtype=np.int32),
            dtype=int,
            device=wp_dev,
        )
        dst_pos = warp.zeros((self._num_envs, count), dtype=warp.vec3, device=wp_dev)
        dst_quat = warp.zeros((self._num_envs, count), dtype=warp.quat, device=wp_dev)
        dst_lin = warp.zeros((self._num_envs, count), dtype=warp.vec3, device=wp_dev)
        dst_ang = warp.zeros((self._num_envs, count), dtype=warp.vec3, device=wp_dev)
        views = TrackedBodyStateViews(
            body_names=names,
            pos_w=self._torch_view(dst_pos),
            quat_w=self._torch_view(dst_quat),
            lin_vel_w=self._torch_view(dst_lin),
            ang_vel_w=self._torch_view(dst_ang),
        )
        from .fast_kernels import launch_gather_tracked_subset

        assert (
            self._tracked_pos_device is not None
            and self._tracked_quat_device is not None
            and self._tracked_linvel_device is not None
            and self._tracked_angvel_device is not None
        )
        launch_gather_tracked_subset(
            col_ids_wp,
            src_pos=self._tracked_pos_device,
            src_quat=self._tracked_quat_device,
            src_lin=self._tracked_linvel_device,
            src_ang=self._tracked_angvel_device,
            dst_pos=dst_pos,
            dst_quat=dst_quat,
            dst_lin=dst_lin,
            dst_ang=dst_ang,
            mask=None,
            device=wp_dev,
        )
        self._tracked_subset_buffers[names] = (
            col_ids_wp,
            dst_pos,
            dst_quat,
            dst_lin,
            dst_ang,
            views,
        )
        return views

    def _validate_tracked_body_names(self, body_names: Sequence[str] | None) -> tuple[str, ...]:
        declared = self._tracked_body_names
        assert declared is not None
        if body_names is None:
            return tuple(declared)
        if isinstance(body_names, (str, bytes)):
            raise TypeError("tracked-body view names must be a sequence of strings")
        names = tuple(body_names)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise TypeError("tracked-body view names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError(f"tracked-body view names must be unique: {names}")
        missing = [name for name in names if name not in set(declared)]
        if missing:
            raise ValueError(
                f"tracked-body views requested bodies missing from the tracked namespace: "
                f"{missing}; available={list(declared)}"
            )
        return names

    def get_body_root_ids(self) -> np.ndarray:
        """Return kinematic tree root body ID per body for link-velocity recovery."""
        return np.asarray(self._cpu_model.body_rootid, dtype=np.int32).copy()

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

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        resolved: list[int] = []
        for name in names:
            try:
                resolved.append(self._compiled_index.body_id(str(name)))
            except ValueError as exc:
                raise ValueError(f"Body {name!r} not found in mjwarp model") from exc
        return np.asarray(resolved, dtype=np.int32)

    def get_geom_id(self, name: str) -> int:
        try:
            return int(self._geom_ids[name])
        except KeyError as exc:
            raise ValueError(f"Geom {name!r} not found in mjwarp model") from exc

    def get_geom_size(self, name: str) -> np.ndarray:
        geom_id = self.get_geom_id(name)
        if self._fixed_variant_realization is not None:
            self._require_fresh_dr_mirror("geom_size")
            return np.asarray(self._dr_geom_size[:, geom_id], dtype=np.float32).copy()
        return np.asarray(self._cpu_model.geom_size[geom_id], dtype=np.float32).copy()

    def get_default_geom_sizes(self) -> np.ndarray:
        if self._fixed_variant_realization is not None:
            self._require_fresh_dr_mirror("geom_size")
            return self._dr_geom_size.copy()
        return np.asarray(self._cpu_model.geom_size, dtype=np.float32).copy()

    def get_geom_solref(self) -> np.ndarray:
        return np.asarray(self._cpu_model.geom_solref, dtype=np.float32).copy()

    def get_geom_solimp(self) -> np.ndarray:
        return np.asarray(self._cpu_model.geom_solimp, dtype=np.float32).copy()

    def get_dof_damping(self) -> np.ndarray:
        return np.asarray(self._cpu_model.dof_damping, dtype=np.float32).copy()

    def get_dof_frictionloss(self) -> np.ndarray:
        return np.asarray(self._cpu_model.dof_frictionloss, dtype=np.float32).copy()

    def bind_mocap_pose(self, body_name: str) -> MocapPoseBinding:
        if not isinstance(body_name, str) or not body_name:
            raise TypeError("mjwarp mocap body_name must be a non-empty string")
        if body_name not in self._body_ids:
            raise KeyError(f"mjwarp mocap body {body_name!r} does not exist")
        mocap_id = int(self._cpu_model.body_mocapid[self._body_ids[body_name]])
        if mocap_id < 0:
            raise NotImplementedError(f"mjwarp body {body_name!r} is not a mocap body")
        return MocapPoseBinding(
            backend_type=self.backend_type,
            body_name=body_name,
            num_envs=self.num_envs,
            default_pose=np.concatenate(
                (self._default_mocap_pos[mocap_id], self._default_mocap_quat[mocap_id])
            ),
            _reader=partial(self._read_mocap_pose, mocap_id),
            _writer=partial(self._write_mocap_pose, mocap_id),
        )

    def set_mocap_pose_tensor(self, body_name: str, env_indices: Any, poses: Any) -> None:
        """Scatter one selected mocap write on device without a forward.

        The packed reset composer hands over device Torch tensors; mirror the
        MuJoCo backend's contract by scattering straight into the device
        mocap arrays. The forward replay that publishes the new poses to
        kinematics/contacts is deferred to :meth:`flush_mocap_tensor_scatter`
        so a transaction staging several mocap bodies pays one forward
        instead of one per body. Host readers see the staged writes through
        the same flush.
        """
        import torch

        self._require_mocap_body(body_name)
        if not isinstance(env_indices, torch.Tensor) or not isinstance(poses, torch.Tensor):
            raise TypeError("MJWarp tensor mocap rows and poses must be torch.Tensor values")
        rows = env_indices.detach().to(dtype=torch.int64)
        mocap_id = self._mocap_id_of(body_name)
        mocap_pos = self._torch_view(self._device_data.mocap_pos)
        mocap_quat = self._torch_view(self._device_data.mocap_quat)
        mocap_pos[rows, mocap_id] = poses[:, :3]
        mocap_quat[rows, mocap_id] = poses[:, 3:]
        self._mocap_tensor_pending = True
        self._host_cache_stale = True

    def flush_mocap_tensor_scatter(self) -> None:
        """Publish all staged tensor mocap writes with one forward replay."""
        if not getattr(self, "_mocap_tensor_pending", False):
            return
        self._execute_device_forward()
        self._refresh_mocap_mirrors()
        self._mocap_tensor_pending = False
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._authored_sensor_state_dirty = False

    def _refresh_mocap_mirrors(self) -> None:
        """Pull the device mocap arrays back into the host mirrors."""
        import numpy as np

        pos = self._torch_view(self._device_data.mocap_pos).detach().cpu().numpy()
        quat = self._torch_view(self._device_data.mocap_quat).detach().cpu().numpy()
        np.copyto(self._mocap_pos, pos.reshape(self._mocap_pos.shape))
        np.copyto(self._mocap_quat, quat.reshape(self._mocap_quat.shape))

    def _mocap_id_of(self, body_name: str) -> int:
        body_id = self._body_ids[body_name]
        mocap_id = int(self._cpu_model.body_mocapid[body_id])
        if mocap_id < 0:
            raise NotImplementedError(f"mjwarp body {body_name!r} is not a mocap body")
        return mocap_id

    def _require_mocap_body(self, body_name: str) -> None:
        if not isinstance(body_name, str) or not body_name:
            raise TypeError("mjwarp mocap body_name must be a non-empty string")
        if body_name not in self._body_ids:
            raise KeyError(f"mjwarp mocap body {body_name!r} does not exist")

    def _read_mocap_pose(self, mocap_id: int) -> np.ndarray:
        self._require_entity_healthy()
        self._sync_host_cache()
        return np.concatenate((self._mocap_pos[:, mocap_id], self._mocap_quat[:, mocap_id]), axis=1)

    def _write_mocap_pose(self, mocap_id: int, rows: np.ndarray, poses: np.ndarray) -> None:
        self._require_entity_healthy()
        with np.errstate(over="ignore", invalid="ignore"):
            poses = np.asarray(poses, dtype=np.float32)
        if not np.isfinite(poses).all():
            raise ValueError("mjwarp mocap poses must be finite float32 values")
        # A device reset or staged tensor write can leave only the mocap mirrors
        # behind. Refresh them before this full-array upload so the host write
        # cannot restore stale poses for other rows or bodies. The forward replay
        # is stream-ordered after any in-flight physics; the remaining host state
        # still publishes lazily instead of paying a full download per write.
        if self._host_cache_stale:
            self._refresh_mocap_mirrors()
        self._mocap_pos[rows, mocap_id] = poses[:, :3]
        self._mocap_quat[rows, mocap_id] = poses[:, 3:]
        self._upload(self._device_data.mocap_pos, self._mocap_pos)
        self._upload(self._device_data.mocap_quat, self._mocap_quat)
        self._execute_device_forward()
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._host_cache_stale = True

    def get_body_subtree_ids(self, root_body_id: int) -> np.ndarray:
        root = int(root_body_id)
        if root < 0 or root >= self._nbody:
            raise ValueError(f"root_body_id must be in [0, {self._nbody}), got {root}")
        descendants = {root}
        changed = True
        parent_ids = np.asarray(self._cpu_model.body_parentid, dtype=np.int32)
        while changed:
            changed = False
            for body_id, parent_id in enumerate(parent_ids):
                if body_id not in descendants and int(parent_id) in descendants:
                    descendants.add(body_id)
                    changed = True
        return np.asarray(sorted(descendants), dtype=np.int32)

    def get_geom_names(self) -> tuple[str, ...]:
        names = [""] * int(self._cpu_model.ngeom)
        for name, geom_id in self._geom_ids.items():
            names[geom_id] = name
        return tuple(names)

    def get_geom_body_ids(self) -> np.ndarray:
        return np.asarray(self._cpu_model.geom_bodyid, dtype=np.int32).copy()

    def get_geom_contact_masks(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self._cpu_model.geom_contype, dtype=np.int32).copy(),
            np.asarray(self._cpu_model.geom_conaffinity, dtype=np.int32).copy(),
        )

    def get_geom_friction(self) -> np.ndarray:
        return np.asarray(self._cpu_model.geom_friction, dtype=np.float32).copy()

    def get_gravity(self) -> np.ndarray:
        return np.asarray(self._cpu_model.opt.gravity, dtype=np.float32).copy()

    def get_body_mass(self) -> np.ndarray:
        if self._fixed_variant_realization is not None:
            self._require_fresh_dr_mirror("body_mass")
            return self._dr_body_mass.copy()
        return np.asarray(self._cpu_model.body_mass, dtype=np.float32).copy()

    def get_body_ipos(self, env_ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        if env_ids is None:
            # Always the canonical default table, in every mode; per-env
            # variant defaults are exposed via get_reset_term_default().
            return np.asarray(self._cpu_model.body_ipos, dtype=np.float32).copy()
        ids = self._validate_env_ids(env_ids)
        self._require_fresh_dr_mirror("body_ipos")
        return self._dr_body_ipos[ids]

    def get_dof_armature(self) -> np.ndarray:
        return np.asarray(self._cpu_model.dof_armature, dtype=np.float32).copy()

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        return self.get_body_ids(names)

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        if names is None:
            return None if self._joint_range is None else self._joint_range.copy()

        single_dof_types = {
            int(self._mujoco.mjtJoint.mjJNT_HINGE),
            int(self._mujoco.mjtJoint.mjJNT_SLIDE),
        }
        ranges: list[tuple[float, float]] = []
        for name in names:
            try:
                jid = self._joint_ids[str(name)]
            except KeyError as exc:
                raise ValueError(f"Joint '{name}' not found in mjwarp model") from exc
            joint_type = int(self._cpu_model.jnt_type[jid])
            if joint_type not in single_dof_types:
                raise ValueError(f"Joint '{name}' is not a hinge or slide joint")
            if not bool(self._cpu_model.jnt_limited[jid]):
                ranges.append((-np.inf, np.inf))
            else:
                ranges.append(
                    (
                        float(self._cpu_model.jnt_range[jid, 0]),
                        float(self._cpu_model.jnt_range[jid, 1]),
                    )
                )
        return np.asarray(ranges, dtype=np.float32).reshape(len(ranges), 2)

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        resolved: list[int] = []
        for name in names:
            try:
                resolved.append(self._site_ids[str(name)])
            except KeyError as exc:
                raise ValueError(f"Site {name!r} not found in mjwarp model") from exc
        return np.asarray(resolved, dtype=np.int32)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve named joint qvel coordinates on the cold metadata path."""

        resolved: list[int] = []
        for name in names:
            try:
                joint_id = self._joint_ids[str(name)]
            except KeyError as exc:
                raise ValueError(f"Joint {name!r} not found in mjwarp model") from exc
            resolved.append(int(self._cpu_model.jnt_dofadr[joint_id]))
        return np.asarray(resolved, dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve named single-DoF qpos coordinates excluding the free root."""

        single_dof_types = {
            int(self._mujoco.mjtJoint.mjJNT_HINGE),
            int(self._mujoco.mjtJoint.mjJNT_SLIDE),
        }
        resolved: list[int] = []
        for name in names:
            try:
                joint_id = self._joint_ids[str(name)]
            except KeyError as exc:
                raise ValueError(f"Joint {name!r} not found in mjwarp model") from exc
            if int(self._cpu_model.jnt_type[joint_id]) not in single_dof_types:
                raise ValueError(f"Joint {name!r} is not a single-DoF joint")
            resolved.append(int(self._cpu_model.jnt_qposadr[joint_id]) - self._root_qpos_dim)
        return np.asarray(resolved, dtype=np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve named joint qvel coordinates excluding the free root."""

        return self.get_joint_dof_indices(names) - self._root_qvel_dim

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve named joints to full reset qpos columns."""
        self.get_joint_dof_pos_indices(names)
        return np.asarray(self._compiled_index.joint_qpos_indices(names), dtype=np.int32)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve named joints to full reset qvel columns."""
        self.get_joint_dof_vel_indices(names)
        return np.asarray(self._compiled_index.joint_qvel_indices(names), dtype=np.int32)

    def _reset_servo_actuator_masks(self) -> tuple[np.ndarray, np.ndarray]:
        cached = getattr(self, "_reset_servo_actuator_mask_cache", None)
        if cached is None:
            mujoco = getattr(self, "_mujoco", None)
            if mujoco is None:
                import importlib

                mujoco = importlib.import_module("mujoco")
            cached = mujoco_servo_actuator_masks(
                self._cpu_model,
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

    def _bind_actuator_gain_scale_metadata(self) -> None:
        """Bind cold, validated public actuator rows for explicit gain scaling."""

        mujoco = self._mujoco
        model = self._cpu_model
        self._reset_servo_actuator_masks()
        supported_transmissions = {
            int(mujoco.mjtTrn.mjTRN_JOINT),
            int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
        }
        single_dof_joints = {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }
        kinds: list[str] = []
        dofs: list[int] = []
        compatible: list[bool] = []
        for row in range(self._nu):
            joint_id = int(model.actuator_trnid[row, 0])
            if (
                int(model.actuator_trntype[row]) not in supported_transmissions
                or joint_id < 0
                or int(model.jnt_type[joint_id]) not in single_dof_joints
            ):
                kinds.append("unsupported")
                dofs.append(-1)
                compatible.append(False)
                continue
            gain = np.asarray(model.actuator_gainprm[row], dtype=np.float32)
            bias = np.asarray(model.actuator_biasprm[row], dtype=np.float32)
            if abs(float(bias[1])) > 1e-8:
                kind = "position"
                canonical = bool(gain[0] > 0.0 and gain[0] == -bias[1])
            elif abs(float(bias[2])) > 1e-8:
                kind = "velocity"
                canonical = bool(gain[0] > 0.0 and gain[0] == -bias[2] and bias[1] == 0.0)
            else:
                kind = "direct"
                canonical = False
            compatible.append(
                canonical
                and int(model.actuator_gaintype[row]) == int(mujoco.mjtGain.mjGAIN_FIXED)
                and int(model.actuator_biastype[row]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                and int(model.actuator_dyntype[row]) == int(mujoco.mjtDyn.mjDYN_NONE)
                and bias[0] == 0.0
                and not np.any(gain[1:])
                and not np.any(bias[3:])
            )
            kinds.append(kind)
            dofs.append(int(model.jnt_dofadr[joint_id]))
        self._actuator_target_kinds = tuple(kinds)
        self._actuator_target_dofs = tuple(dofs)
        self._actuator_gain_scale_compatible = tuple(compatible)

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Expose immutable model defaults; this does not advertise gain DR support."""
        kp = np.asarray(self._cpu_model.actuator_gainprm[:, 0], dtype=np.float32).copy()
        kd = np.asarray(-self._cpu_model.actuator_biasprm[:, 2], dtype=np.float32).copy()
        return kp, kd

    def set_actuator_gain_scale(
        self,
        actuator_ids: Sequence[int] | np.ndarray,
        scale: float,
        *,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Persist an absolute scale on complete target-actuator DOF pairs.

        The baseline is each environment's authored/fixed-variant default, so
        repeated calls and calls after gain randomization never compound.  This
        is an explicit model-mutation boundary; it is intentionally not part of
        ``step_tensor`` or either reset hot path.
        """
        self._require_entity_healthy()
        rows = selected_state_rows(env_ids, self._num_envs)
        actuators = np.asarray(actuator_ids)
        if actuators.ndim != 1 or (actuators.size and actuators.dtype.kind not in "iu"):
            raise ValueError("actuator_ids must be a one-dimensional integer selection")
        if (
            np.any(actuators < 0)
            or np.any(actuators >= self._nu)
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

        selected_rows = set(actuators.tolist())
        rows_by_dof: dict[int, set[int]] = {}
        for row, kind in enumerate(self._actuator_target_kinds):
            rows_by_dof.setdefault(int(self._actuator_target_dofs[row]), set()).add(int(row))
            if row not in selected_rows or kind == "direct":
                continue
            if not self._actuator_gain_scale_compatible[row]:
                raise NotImplementedError(
                    "mjwarp actuator gain scaling supports canonical fixed-gain affine "
                    f"position/velocity actuators only; unsupported public row {row}"
                )
            if kind not in {"position", "velocity"}:
                raise NotImplementedError(
                    f"mjwarp actuator gain scaling does not support {kind} actuator {row}"
                )
        for dof in {int(self._actuator_target_dofs[row]) for row in actuators}:
            owned = rows_by_dof[dof]
            if any(self._actuator_target_kinds[row] == "direct" for row in owned):
                raise NotImplementedError(
                    f"mjwarp cannot scale a mixed direct/target actuator DOF {dof}"
                )
            if owned != selected_rows & owned:
                raise ValueError(
                    "mjwarp actuator gain scaling requires the complete position/velocity "
                    f"pair for DOF {dof}"
                )
        if not rows.size or not actuators.size:
            return

        # A device reset may have scattered gain values without updating host
        # mirrors. Refresh those mirrors before applying an absolute baseline.
        for name in ("actuator_gainprm", "actuator_biasprm"):
            self._require_fresh_dr_mirror(name)
        defaults = self._reset_field_defaults
        assigned_rows = self._reset_default_assignment[rows]
        scale32 = np.float32(scale_value)
        for row in actuators:
            public_row = int(row)
            self._dr_actuator_gainprm[rows, public_row] = (
                defaults["actuator_gainprm"][assigned_rows, public_row] * scale32
            )
            self._dr_actuator_biasprm[rows, public_row] = (
                defaults["actuator_biasprm"][assigned_rows, public_row] * scale32
            )
        self._upload(self._device_model.actuator_gainprm, self._dr_actuator_gainprm)
        self._upload(self._device_model.actuator_biasprm, self._dr_actuator_biasprm)
        self._synchronize()

    def configure_floating_root_servo(self, config: FloatingRootServoConfig) -> None:
        self._require_entity_healthy()
        if not isinstance(config, FloatingRootServoConfig):
            raise TypeError("config must be a FloatingRootServoConfig")
        if config.body_name in self._floating_root_servos:
            raise ValueError(f"floating-root servo {config.body_name!r} is already declared")
        self._sync_host_cache()
        body_id, qpos_ids, qvel_ids, initial_pose = resolve_floating_root_servo_layout(
            self,
            config.body_name,
            self._qpos_cache,
            model=self._cpu_model,
            entity_layout=self._entity_layout,
        )
        host = FloatingRootServo(
            config,
            num_envs=self._num_envs,
            body_id=body_id,
            qpos_indices=qpos_ids,
            qvel_indices=qvel_ids,
            initial_pose=initial_pose,
            dtype=np.float32,
        )
        from .floating_root_servo import MjwarpFloatingRootServo

        servo = MjwarpFloatingRootServo(
            host,
            device=self._persistent_joint_f.device,
            warp_device=self._device_data.qpos.device,
            torch_view=self._torch_view,
        )
        self._floating_root_servos[config.body_name] = servo
        self._synchronize()
        self._initialize_cuda_graphs(self._device_data.qpos.device)

    def _floating_root_servo(self, body_name: str) -> MjwarpFloatingRootServo:
        try:
            return self._floating_root_servos[body_name]
        except KeyError:
            raise ValueError(f"floating-root servo {body_name!r} is not declared") from None

    def _floating_root_servo_write_stream(self, servo: MjwarpFloatingRootServo) -> Any:
        import torch

        device = servo.target.device
        producer = torch.cuda.current_stream(device)
        execution = self._torch_execution_stream(device)
        execution.wait_stream(producer)
        return execution

    def set_floating_root_servo_target(
        self, body_name: str, pose: Any, env_ids: Any = None
    ) -> None:
        import torch

        servo = self._floating_root_servo(body_name)
        rows = selected_servo_rows(env_ids, self._num_envs)
        stream = self._floating_root_servo_write_stream(servo)
        with torch.cuda.stream(stream):
            servo.set_target(rows, pose)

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
        import torch

        servo = self._floating_root_servo(body_name)
        rows = selected_servo_rows(env_ids, self._num_envs)
        values = {
            name: value
            for name, value in zip(FLOATING_ROOT_SERVO_GAINS, (kp_t, kd_t, kp_r, kd_r), strict=True)
            if value is not None
        }
        if not values:
            raise ValueError("floating-root servo gain write requires at least one gain")
        stream = self._floating_root_servo_write_stream(servo)
        with torch.cuda.stream(stream):
            servo.set_gains(rows, values)

    def get_floating_root_servo_gains(self, body_name: str) -> FloatingRootServoGainBatch:
        servo = self._floating_root_servo(body_name)
        self._torch_execution_stream(servo.gains.device).synchronize()
        return servo.gain_batch()

    def get_floating_root_servo_wrench(self, body_name: str) -> FloatingRootServoWrench:
        servo = self._floating_root_servo(body_name)
        self._torch_execution_stream(servo.applied_force.device).synchronize()
        return servo.wrench()

    def get_floating_root_servo_wrench_tensor(self, body_name: str) -> FloatingRootServoWrench:
        return self._floating_root_servo(body_name).wrench_tensor()

    def _floating_root_servo_rows(self, env_indices: Any, device: Any) -> tuple[Any, Any]:
        """Return selected rows and the device flag for unique in-range values."""
        import torch

        if not isinstance(env_indices, torch.Tensor):
            raise TypeError("floating-root servo env_indices must be a torch.Tensor")
        rows = self._validate_torch_operand(
            "floating-root servo env_indices",
            env_indices,
            shape=(int(env_indices.shape[0]),),
            dtype_name="torch.int64",
            check_finite=False,
        )
        if rows.device != device:
            raise ValueError("floating-root servo target and env_indices must share one device")
        valid = (
            self._torch_rows_flag(rows) if rows.shape[0] else self._torch_true_flag_value(device)
        )
        return rows, valid

    def _validate_floating_root_servo_write(
        self, name: str, rule: str, value: Any, rows: Any, rows_valid: Any
    ) -> None:
        """Latch the value rules of one servo write; one read when eager, none when deferred."""
        checks: list[tuple[str, str, Any, Any]] = []
        if rows is not None:
            checks.append(("floating-root servo env_indices", "rows", rows, rows_valid))
        checks.append((name, rule, value, self._torch_value_flag(rule, value)))
        self._validate_torch_fused(checks)

    def _write_floating_root_servo(self, table: Any, values: Any, rows: Any) -> None:
        """Copy full-width or selected rows on the execution stream.

        Deferred validation latches the row verdict instead of reading it, so the
        rows are clamped before the scatter: an invalid selection is reported at
        the owner's flush instead of tripping a device-side assert here.
        """
        if rows is None:
            table.copy_(values, non_blocking=True)
            return
        table.index_copy_(0, rows.clamp(0, self._num_envs - 1), values)

    def set_floating_root_servo_target_tensor(
        self, body_name: str, pose: Any, env_indices: Any = None
    ) -> None:
        import torch

        servo = self._floating_root_servo(body_name)
        device = servo.target.device
        rows, rows_valid = (
            (None, None)
            if env_indices is None
            else self._floating_root_servo_rows(env_indices, device)
        )
        count = self._num_envs if rows is None else rows.shape[0]
        target = self._validate_torch_operand("floating-root servo target", pose, shape=(count, 7))
        if target.device != device:
            raise ValueError(f"floating-root servo target must live on {device}")
        self._validate_floating_root_servo_write(
            "floating-root servo target", "servo_target", target, rows, rows_valid
        )
        normalized = target.clone()
        norm = torch.linalg.vector_norm(normalized[:, 3:7], dim=-1, keepdim=True)
        # A flagged row keeps an arbitrary direction; its verdict fails closed.
        normalized[:, 3:7] /= norm.clamp_min(torch.finfo(target.dtype).tiny)
        stream = self._floating_root_servo_write_stream(servo)
        with torch.cuda.stream(stream):
            self._write_floating_root_servo(servo.target, normalized, rows)

    def set_floating_root_servo_gains_tensor(
        self, body_name: str, gains: Any, env_indices: Any = None
    ) -> None:
        import torch

        servo = self._floating_root_servo(body_name)
        device = servo.gains.device
        rows, rows_valid = (
            (None, None)
            if env_indices is None
            else self._floating_root_servo_rows(env_indices, device)
        )
        count = self._num_envs if rows is None else rows.shape[0]
        values = self._validate_torch_operand("floating-root servo gains", gains, shape=(count, 4))
        if values.device != device:
            raise ValueError(f"floating-root servo gains must live on {device}")
        self._validate_floating_root_servo_write(
            "floating-root servo gains", "non_negative", values, rows, rows_valid
        )
        stream = self._floating_root_servo_write_stream(servo)
        with torch.cuda.stream(stream):
            self._write_floating_root_servo(servo.gains, values, rows)

    def _randomize_floating_root_servos(self, rows: np.ndarray) -> None:
        import torch

        for servo in self._floating_root_servos.values():
            stream = self._floating_root_servo_write_stream(servo)
            with torch.cuda.stream(stream):
                servo.randomize_host(rows)

    def _reject_floating_root_servo_randomization_capture(self) -> None:
        if self._external_capture is None:
            return
        if any(
            servo.config.reset_randomization is not None
            for servo in self._floating_root_servos.values()
        ):
            raise GraphCaptureError(
                "mjwarp floating-root servo reset_randomization uses a private "
                "torch.Generator and cannot be captured by an external CUDA graph"
            )

    def _randomize_floating_root_servos_device(
        self, rows: Any = None, reset_mask: Any = None
    ) -> None:
        for servo in self._floating_root_servos.values():
            servo.randomize_device(rows=rows, reset_mask=reset_mask)

    def _save_persistent_joint_force(self) -> None:
        self._persistent_joint_f_scratch.copy_(self._persistent_joint_f, non_blocking=True)

    def _restore_persistent_generalized_forces(self) -> None:
        self._persistent_joint_f.copy_(self._persistent_joint_f_scratch, non_blocking=True)
        self._upload_persistent_body_force()

    def _upload_persistent_body_force(self) -> None:
        """Resolve the native external-wrench channel from resident control.

        ``xfrc_applied`` is MJWarp's native one-shot interval channel and is
        restored to the caller's persistent body-force tensor after each public
        step. The adapter-owned persistent storage never aliases it.
        """
        self._stable_device_xfrc_view().copy_(self._persistent_body_f, non_blocking=True)

    def set_generalized_force_tensor(
        self,
        *,
        joint_f: Any | None = None,
        body_f: Any | None = None,
    ) -> None:
        """Inject persistent generalized forces consumed at every physics substep.

        ``joint_f`` is a contiguous float32 CUDA tensor with shape
        ``(num_envs, nv)`` in public qvel order and maps directly to MJWarp's
        ``qfrc_applied``. Free-joint columns are world force at the body origin
        followed by body-frame torque, dual to public qvel. Ball-joint torque
        columns use the same body frame as public angular velocity; MJWarp uses
        the same coordinates, so no conversion is applied at this boundary.

        ``body_f`` is a contiguous float32 CUDA tensor with shape
        ``(num_envs, num_bodies, 6)`` in public body order. Each row is a
        world-frame wrench ``(force, torque)`` applied at the body COM. It is
        stored in a fixed-address adapter-owned buffer, then copied into the
        native external-wrench channel at each public step boundary. ``ctrl``
        remains additive because MJWarp sums actuator, generalized, and
        body-wrench forces. A one-shot interval wrench composes with the
        persistent channel for that public step, after which the native channel
        is restored to the persistent value.

        A ``None`` channel is unchanged; an all-zero tensor clears that
        channel. Host/tensor resets do not clear either channel. Writes stay
        on the backend's Torch execution stream, so they are ordered after a
        previously launched asynchronous step and do not publish or refresh the
        host cache.
        """
        self._require_entity_healthy()
        self._reject_wrench_write_inside_pre_step_control("set_generalized_force_tensor")
        if joint_f is None and body_f is None:
            raise ValueError("mjwarp generalized-force injection requires joint_f or body_f")

        # Validate both inputs before changing either persistent channel.
        joint_tensor = None
        body_tensor = None
        if joint_f is not None:
            joint_tensor = self._validate_torch_operand(
                "joint_f",
                joint_f,
                shape=(self._num_envs, self._nv),
            )
        if body_f is not None:
            body_tensor = self._validate_torch_operand(
                "body_f",
                body_f,
                shape=(self._num_envs, self._nbody, 6),
            )

        if joint_tensor is not None:
            device = joint_tensor.device
        else:
            assert body_tensor is not None
            device = body_tensor.device
        with self._torch_execution_context(device):
            if joint_tensor is not None:
                self._persistent_joint_f.copy_(joint_tensor, non_blocking=True)
            if body_tensor is not None:
                self._persistent_body_f.copy_(body_tensor, non_blocking=True)

    def _execute_host_step(
        self,
        ctrl: np.ndarray,
        nsteps: int,
    ) -> dict[str, float]:
        with self._torch_execution_context(self._persistent_body_f.device):
            return self._execute_host_step_streamed(ctrl, nsteps)

    def _execute_host_step_streamed(
        self,
        ctrl: np.ndarray,
        nsteps: int,
    ) -> dict[str, float]:
        """Execute the owner-layer host-cache barrier for one host step."""
        import torch

        t0 = time.perf_counter()
        np.copyto(self._ctrl_staging, ctrl)
        self._upload(self._device_data.ctrl, self._ctrl_staging)
        # A device-resident plan and a host plan cannot be pending together,
        # so each public step resolves whichever one-shot representation exists.
        if self._xfrc_pending:
            self._upload_persistent_body_force()
            staged = torch.as_tensor(self._xfrc_staging, device=self._persistent_body_f.device)
            self._stable_device_xfrc_view().add_(staged)
        elif not self._device_xfrc_pending:
            self._upload_persistent_body_force()
        control_upload_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._execute_device_steps(nsteps)
        if self._xfrc_pending or self._device_xfrc_pending:
            self._upload_persistent_body_force()
        if self._xfrc_pending:
            self._xfrc_staging.fill(0.0)
            self._xfrc_pending = False
        self._device_xfrc_pending = False
        self._launch_solver_capacity_check()
        self._note_solver_capacity_step()
        self._stage_solver_capacity_overflow()
        self._synchronize()
        physics_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self._refresh_host_cache()
        self._time_cache += np.float32(nsteps * self._sim_dt)
        self._kinematics_state_dirty = True
        self._tracked_body_state_dirty = bool(self._tracked_body_names)
        self._tracked_body_host_dirty = bool(self._tracked_body_names)
        self._authored_sensor_state_dirty = False
        self._body_pair_contacts_stale = True
        self._body_pair_contacts_allow_decode = True
        self._host_cache_stale = False
        host_cache_ms = (time.perf_counter() - t0) * 1000.0
        self._publish_solver_capacity_check(synchronized=True)
        return {
            "control_upload_ms": control_upload_ms,
            "physics_ms": physics_ms,
            "host_cache_refresh_ms": host_cache_ms,
        }

    def _execute_host_step_with_pre_step_control(
        self,
        ctrl: np.ndarray,
        nsteps: int,
    ) -> dict[str, float]:
        with self._torch_execution_context(self._persistent_body_f.device):
            return self._execute_host_step_with_pre_step_control_streamed(ctrl, nsteps)

    def _execute_host_step_with_pre_step_control_streamed(
        self,
        ctrl: np.ndarray,
        nsteps: int,
    ) -> dict[str, float]:
        """Advance one step through the registered per-substep converter.

        Mirrors the MuJoCo backend's ``_step_with_pre_step_control`` substep
        boundary: before every substep the host qpos/qvel cache holds the
        substep-start state, the owner callback converts the policy control,
        and the result is uploaded as that substep's device ctrl.  A body-state
        getter lazily refreshes tracked frame sensors on the live device state
        because ``step`` leaves MuJoCo phase sensors one substep behind qpos/qvel.
        ``xfrc_applied`` is recomposed and uploaded absolutely before every
        substep as the sum of persistent body-force control, the staged interval
        wrench, and the callback's dynamic wrench. One-shot channels clear when
        the call finishes, while persistent body-force control is restored.
        """
        control_upload_ms = 0.0
        host_cache_ms = 0.0
        composed_xfrc = np.zeros_like(self._xfrc_staging)

        t0 = time.perf_counter()
        self._pre_step_control_active = True
        completed_steps = 0
        try:
            for substep in range(nsteps):
                if substep > 0:
                    t1 = time.perf_counter()
                    self._download(self._device_data.qpos, self._qpos_cache_storage)
                    self._download(self._device_data.qvel, self._qvel_cache_storage)
                    self._synchronize()
                    host_cache_ms += (time.perf_counter() - t1) * 1000.0
                t1 = time.perf_counter()
                output = self._convert_pre_step_control(ctrl)
                np.copyto(self._ctrl_staging, output.ctrl)
                self._upload(self._device_data.ctrl, self._ctrl_staging)
                # Absolute per-substep wrench write: fixed interval wrench +
                # this substep's dynamic callback wrench.  A substep whose
                # callback returns no wrench applies the fixed part alone, so
                # dynamic wrenches never leak across substeps.
                composed_xfrc[:] = self._persistent_body_f.detach().cpu().numpy()
                composed_xfrc += self._xfrc_staging
                if output.force is not None or output.torque is not None:
                    for body_offset, body_id in enumerate(np.asarray(output.body_ids)):
                        if output.force is not None:
                            composed_xfrc[:, int(body_id), 0:3] += output.force[:, body_offset, :]
                        if output.torque is not None:
                            composed_xfrc[:, int(body_id), 3:6] += output.torque[:, body_offset, :]
                self._upload(self._device_data.xfrc_applied, composed_xfrc)
                control_upload_ms += (time.perf_counter() - t1) * 1000.0
                # Replay the fixed-address step graph after each host upload.
                # The graph reads the current device ctrl/xfrc contents, while
                # the surrounding loop preserves the host callback boundary.
                try:
                    self._execute_device_steps(1)
                except BaseException:
                    self._entity_faulted = True
                    raise
                completed_steps += 1
                self._kinematics_state_dirty = True
                self._tracked_body_state_dirty = bool(self._tracked_body_names)
                self._tracked_body_host_dirty = bool(self._tracked_body_names)
            self._launch_solver_capacity_check()
            self._note_solver_capacity_step()
            self._stage_solver_capacity_overflow()
        finally:
            self._pre_step_control_active = False
            # The loop wrote absolute wrenches every substep, so the device
            # channel must be resolved unconditionally (not only when a staged
            # interval wrench existed); the final dynamic wrench must not leak
            # into the next step, including when a callback interrupts the
            # control cycle. The persistent body-force buffer itself remains
            # intact and becomes the restored native channel.
            self._xfrc_staging.fill(0.0)
            self._upload_persistent_body_force()
            self._xfrc_pending = False
            # Publish any completed substeps even when a callback interrupts
            # the cycle, so public state and time remain usable for recovery.
            t1 = time.perf_counter()
            self._refresh_host_cache()
            self._time_cache += np.float32(completed_steps * self._sim_dt)
            self._kinematics_state_dirty = True
            self._tracked_body_state_dirty = bool(self._tracked_body_names)
            self._tracked_body_host_dirty = bool(self._tracked_body_names)
            self._authored_sensor_state_dirty = False
            self._body_pair_contacts_stale = True
            self._body_pair_contacts_allow_decode = True
            self._host_cache_stale = False
            final_cache_ms = (time.perf_counter() - t1) * 1000.0
            host_cache_ms += final_cache_ms
        self._publish_solver_capacity_check(synchronized=True)
        physics_ms = (time.perf_counter() - t0) * 1000.0 - final_cache_ms
        return {
            "control_upload_ms": control_upload_ms,
            "physics_ms": physics_ms,
            "host_cache_refresh_ms": host_cache_ms,
        }

    def _sync_tracked_body_state(self) -> None:
        self._require_entity_healthy()
        """Refresh the tracked-body views on the first read of a substep."""
        self._sync_host_cache()
        if not self._tracked_body_state_dirty and not self._tracked_body_host_dirty:
            return
        self._refresh_tracked_body_state_device()
        self._refresh_dynamic_sensors_from_committed_state()

    @staticmethod
    def _validate_nsteps(nsteps: int) -> int:
        if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
            raise TypeError(f"nsteps must be a positive integer, got {nsteps!r}")
        normalized = int(nsteps)
        if normalized <= 0:
            raise ValueError(f"nsteps must be a positive integer, got {nsteps!r}")
        return normalized

    def _host_step(self, ctrl: np.ndarray, nsteps: int = 1) -> dict[str, dict[str, float]]:
        self._require_entity_healthy()
        nsteps = self._validate_nsteps(nsteps)
        ctrl_array = np.asarray(ctrl, dtype=np.float32)
        expected = (self._num_envs, self._nu)
        if ctrl_array.shape != expected:
            raise ValueError(f"ctrl must have shape {expected}, got {ctrl_array.shape}")
        if not np.isfinite(ctrl_array).all():
            raise ValueError("ctrl must contain finite values")
        try:
            if self._pre_step_control_fn is not None:
                timings = self._execute_host_step_with_pre_step_control(ctrl_array, int(nsteps))
            else:
                timings = self._execute_host_step(ctrl_array, int(nsteps))
        except BaseException:
            if self._pre_step_control_fn is None:
                self._entity_faulted = True
            raise
        return {"timing": timings}

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict[str, Any]:
        """Advance MJWarp physics without a control or state host transfer."""
        self._require_entity_healthy()
        nsteps = self._validate_nsteps(nsteps)
        if self._pre_step_control_fn is not None:
            raise NotImplementedError(
                "mjwarp tensor stepping does not support host pre-step control callbacks"
            )

        ctrl_view = self._stable_tensor_field_view("ctrl")
        ctrl_tensor = self._validate_torch_operand(
            "ctrl",
            ctrl,
            shape=(self._num_envs, self._nu),
        )

        t0 = time.perf_counter()
        # The caller owns the public action tensor and cannot mutate it until
        # step_tensor returns. Keep the control upload on the same CUDA stream
        # as physics and defer the device-wide Warp barrier until that ordered
        # stream completes; this removes one host barrier from every control
        # step on launch-latency-sensitive hosts.
        import torch

        with self._torch_execution_context(ctrl_view.device) as ctrl_stream:
            # Captured work is specialized on the wrench channel state below.
            self._replay_guard("step_tensor.wrench", self._captured_step_wrench_guard)
            ctrl_view.copy_(ctrl_tensor, non_blocking=True)
            # Resolve native body-force control at every public step boundary: the
            # resident channel and any one-shot interval wrench compose without
            # sharing storage. These same-stream device writes cannot race an
            # earlier asynchronous step.
            xfrc_view = self._stable_device_xfrc_view()
            if self._xfrc_pending:
                self._upload_persistent_body_force()
                xfrc_view.add_(
                    torch.as_tensor(self._xfrc_staging, device=ctrl_view.device),
                    alpha=1.0,
                )
            elif not self._device_xfrc_pending:
                self._upload_persistent_body_force()
            control_upload_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            try:
                self._execute_device_steps(int(nsteps))
                if self._xfrc_pending:
                    self._upload_persistent_body_force()
                    self._xfrc_staging.fill(0.0)
                    self._xfrc_pending = False
                if self._device_xfrc_pending:
                    self._upload_persistent_body_force()
                    self._device_xfrc_pending = False
                self._launch_solver_capacity_check()
            except BaseException:
                self._entity_faulted = True
                raise
        completion = self._step_completion(stream=ctrl_stream)
        # Stepping remains phase-split exactly as in #85: qpos/qvel and the
        # tracked-body kinematics describe the step boundary, while authored
        # acceleration/contact sensors describe the last completed substep.  A
        # public sensor read therefore publishes native contact aggregates but
        # never re-runs the kinematic sensor pass over that stale phase state.
        self._host_transition("step_tensor", partial(self._after_tensor_step_host, int(nsteps)))
        if self._solver_capacity is not None and self._solver_capacity.enabled:
            self._host_transition("step_tensor.solver_capacity", self._note_solver_capacity_step)
        physics_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "completion": completion,
            "timing": {
                "control_upload_ms": control_upload_ms,
                "physics_ms": physics_ms,
                "host_cache_refresh_ms": 0.0,
                "tensor_step_async": 0.0,
            },
        }

    def _captured_step_wrench_guard(self) -> str | None:
        if self._xfrc_pending or self._device_xfrc_pending:
            return "an interval wrench or push is staged; captured steps never apply it"
        return None

    def _after_tensor_step_host(self, nsteps: int) -> None:
        """Host bookkeeping of one tensor step (re-applied after graph replay)."""
        self._time_cache += np.float32(nsteps * self._sim_dt)
        self._kinematics_state_dirty = True
        self._tracked_body_state_dirty = bool(self._tracked_body_names)
        self._authored_sensor_state_dirty = False
        self._body_pair_contacts_stale = True
        self._body_pair_contacts_allow_decode = True
        self._host_cache_stale = True
        # The step rebuilt the contact records of every world.
        self._contact_record_frozen = False

    # All backends report the same set_state key set for column stability;
    # sub-keys that don't apply to the mjwarp host profile report 0.0.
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

    def _host_set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, Any]:
        self._require_entity_healthy()
        self._sync_host_cache()
        rows = self._validate_rows(env_indices)
        qpos_array = float_values("qpos", qpos, (rows.size, self._nq))
        qvel_array = float_values("qvel", qvel, (rows.size, self._nv))
        updates = self._prepare_reset_randomization(rows, randomization)
        self._randomize_floating_root_servos(rows)
        timing: dict[str, float] = {key: 0.0 for key in self._SET_STATE_TIMING_ZERO_KEYS}
        timing.update(
            {
                "set_state_reset_upload_ms": 0.0,
                "set_state_reset_forward_ms": 0.0,
                "set_state_host_cache_refresh_ms": 0.0,
                "set_state_internal_gap_ms": 0.0,
            }
        )
        if rows.size == 0:
            return {"timing": timing}

        outer_t0 = time.perf_counter()
        positions, velocities = self._qpos_cache.copy(), self._qvel_cache.copy()
        positions[rows], velocities[rows] = qpos_array, qvel_array
        mocap_pos, mocap_quat = self._mocap_pos.copy(), self._mocap_quat.copy()
        mocap_pos[rows], mocap_quat[rows] = self._default_mocap_pos, self._default_mocap_quat
        channels = self._entity_persistent_channels()
        for values in channels.values():
            values[rows] = 0
        staging = self._xfrc_staging.copy()
        staging[rows] = 0
        times = self._time_cache.copy()
        times[rows] = 0
        timings = self._commit_state(
            StateCommitPlan(
                rows,
                positions,
                velocities,
                mocap_pos,
                mocap_quat,
                channels,
                staging,
                times,
                reset_world=True,
                model_updates=updates,
                allow_scratch=True,
            )
        )
        timing["set_state_reset_rand_ms"] = timings["model_update_ms"]
        timing["set_state_reset_upload_ms"] = timings["reset_upload_ms"]
        timing["set_state_reset_forward_ms"] = timings["reset_forward_ms"]
        timing["set_state_host_cache_refresh_ms"] = timings["host_cache_refresh_ms"]
        outer_total_ms = (time.perf_counter() - outer_t0) * 1000.0
        measured_ms = (
            timing["set_state_reset_upload_ms"]
            + timing["set_state_reset_forward_ms"]
            + timing["set_state_host_cache_refresh_ms"]
        )
        timing["set_state_internal_gap_ms"] = outer_total_ms - measured_ms
        return {"timing": timing}

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict[str, Any]:
        """Commit selected generalized state with device-resident scatter kernels."""
        import torch

        self._require_entity_healthy()
        self._reject_floating_root_servo_randomization_capture()
        device_randomization = None
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "mjwarp tensor reset randomization must be a "
                    "TensorResetRandomizationPayload or None"
                )
            if not randomization.is_empty():
                if _reset_payload_plane_device(randomization).type == "cpu":
                    updates = self._prepare_reset_randomization(
                        env_indices.detach().cpu().numpy(), randomization
                    )
                    self._apply_model_updates(updates)
                elif randomization.geom_size is not None:
                    self._apply_device_reset_host_fallback(
                        env_indices.detach().cpu().numpy(), randomization
                    )
                else:
                    device_randomization = randomization
        if self._xfrc_pending or self._device_xfrc_pending:
            raise NotImplementedError(
                "mjwarp tensor reset does not support pending interval body wrenches"
            )
        if not isinstance(env_indices, torch.Tensor):
            raise TypeError("mjwarp tensor env_indices must be a torch.Tensor")
        if env_indices.ndim != 1:
            raise TypeError("mjwarp tensor env_indices must be a contiguous 1-D int64 tensor")
        # Structural checks run host-side per operand; every value rule
        # (rows range/uniqueness, qpos/qvel finiteness, and, when present,
        # the device randomization field rules) aggregates into a single
        # device-side reduction with one D2H sync inside
        # _validate_torch_fused.
        validation: list[tuple[str, str, Any, Any]] = []
        rows = self._validate_torch_operand(
            "env_indices",
            env_indices,
            shape=(int(env_indices.shape[0]),),
            dtype_name="torch.int64",
            check_finite=False,
        )
        if rows.shape[0]:
            validation.append(("env_indices", "rows", rows, self._torch_rows_flag(rows)))
        qpos_tensor = self._validate_torch_operand(
            "qpos", qpos, shape=(rows.shape[0], self._nq), check_finite=False
        )
        validation.append(
            ("qpos", "finite", qpos_tensor, self._torch_value_flag("finite", qpos_tensor))
        )
        qvel_tensor = self._validate_torch_operand(
            "qvel", qvel, shape=(rows.shape[0], self._nv), check_finite=False
        )
        validation.append(
            ("qvel", "finite", qvel_tensor, self._torch_value_flag("finite", qvel_tensor))
        )
        # Device randomization scatters must commit before the reset graph
        # replays; keep the same top-of-reset ordering as the NumPy path.
        model_update_ms = 0.0
        with self._torch_execution_context(qpos_tensor.device):
            prepared_dr = None
            if device_randomization is not None:
                t0 = time.perf_counter()
                prepared_dr = self._prepare_device_reset_randomization(
                    rows, device_randomization, validation
                )
                model_update_ms = (time.perf_counter() - t0) * 1000.0
            else:
                self._validate_torch_fused(validation)
            if rows.shape[0] == 0:
                return {
                    "timing": {
                        "set_state_tensor_mask_ms": 0.0,
                        "set_state_tensor_commit_forward_ms": 0.0,
                        "set_state_tensor_host_cache_refresh_ms": 0.0,
                        "set_state_tensor_model_update_ms": model_update_ms,
                    }
                }
            self._randomize_floating_root_servos_device(rows=rows)

            t0 = time.perf_counter()
            mask = self._state_torch_views.get("__reset_mask")
            if mask is None:
                mask = self._torch_view(self._reset_mask_device)
                self._state_torch_views["__reset_mask"] = mask
            mask.zero_()
            mask.index_fill_(0, rows, True)
            from .fast_kernels import launch_masked_kinematics_refresh, reduce_any_mask

            any_flag = getattr(self, "_any_reset_flag", None)
            if any_flag is not None:
                reduce_any_mask(
                    self._reset_mask_device,
                    any_flag,
                    device=self._device_data.qpos.device,
                )
            reset_ms = (time.perf_counter() - t0) * 1000.0

            if prepared_dr is not None:
                t0 = time.perf_counter()
                self._commit_device_reset_randomization(
                    rows,
                    prepared_dr,
                    reset_mask_device=self._reset_mask_device,
                )
                model_update_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            try:
                if self._tensor_reset_defaults is None:
                    defaults: dict[str, Any] = {}
                    for name in ("ctrl", "act", "qacc_warmstart"):
                        # Raw set_state() clears selected transient channels. A
                        # full backend reset(), by contrast, restores keyframe
                        # ctrl/act defaults; keep those public semantics distinct.
                        defaults[name] = torch.zeros_like(self._stable_tensor_field_view(name))
                    if self._nmocap:
                        # Match the host reset's canonical defaults explicitly rather
                        # than relying on per-world model rows in native reset_data.
                        for name, host_default in (
                            ("mocap_pos", self._default_mocap_pos),
                            ("mocap_quat", self._default_mocap_quat),
                        ):
                            field = self._stable_tensor_field_view(name)
                            value = torch.as_tensor(
                                host_default, dtype=field.dtype, device=field.device
                            )
                            defaults[name] = value.expand(field.shape).clone()
                    self._tensor_reset_defaults = defaults
                self._save_persistent_joint_force()
                self._execute_device_reset()
                self._synchronize()
                self._stable_tensor_field_view("qpos").index_copy_(0, rows, qpos_tensor)
                self._stable_tensor_field_view("qvel").index_copy_(0, rows, qvel_tensor)
                self._stable_tensor_field_view("time").index_fill_(0, rows, 0.0)
                assert self._tensor_reset_defaults is not None
                for name, values in self._tensor_reset_defaults.items():
                    self._stable_tensor_field_view(name).index_copy_(
                        0, rows, values.index_select(0, rows)
                    )
                # MuJoCo-Warp reset_data clears native applied forces on selected
                # rows even though they are public persistent control state.
                self._restore_persistent_generalized_forces()
                self._device_xfrc_pending = False
                if (
                    not getattr(self, "_kinematics_state_dirty", True)
                    and not self._tracked_body_state_dirty
                    and getattr(self, "_masked_set_const", None) is not None
                ):
                    if (
                        self._replay_backend_graphs
                        and getattr(self, "_masked_kinematics_refresh_graph", None) is not None
                    ):
                        self._warp.capture_launch(self._masked_kinematics_refresh_graph)
                    else:
                        assert self._masked_set_const is not None
                        launch_masked_kinematics_refresh(
                            self._masked_set_const.sleep_model,
                            self._device_data,
                            self._reset_mask_device,
                            ntree=int(self._device_model.ntree),
                            device=self._device_data.qpos.device,
                        )
                        self._launch_tracked_body_extract(mask=self._reset_mask_device)
                    self._refresh_tracked_subset_buffers()
                else:
                    self._kinematics_state_dirty = True
                    self._tracked_body_state_dirty = bool(self._tracked_body_names)
                self._authored_sensor_state_dirty = bool(
                    getattr(self, "_kinematic_sensor_names", ())
                )
                self._clear_dynamic_sensor_rows(rows)
                self._mark_contact_record_rows_reset(rows)
                self._freeze_contact_record_sensors()
                if self._body_pair_contact_views:
                    self._clear_body_pair_contact_rows(rows)
                self._clear_contact_wrench_rows(rows)
                for view in self._physics_step_tensor_views:
                    view.reset(rows)
            except BaseException:
                self._entity_faulted = True
                raise
            forward_ms = (time.perf_counter() - t0) * 1000.0
        self._host_cache_stale = True
        return {
            "timing": {
                "set_state_tensor_mask_ms": reset_ms,
                "set_state_tensor_commit_forward_ms": forward_ms,
                "set_state_tensor_host_cache_refresh_ms": 0.0,
                "set_state_tensor_model_update_ms": model_update_ms,
            },
        }

    def set_state_tensor_mask(
        self,
        reset_mask: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
        *,
        full_refresh: bool = False,
    ) -> dict[str, Any]:
        """Commit full-width tensors selected by a backend-published bool mask.

        The public full-width state payload stays fixed-shape. On the hot path
        one fused Warp kernel resets only masked worlds while preserving
        persistent generalized forces and untouched contact records. Derived
        constants (``MaskedSetConstRunner``) and masked kinematic refreshes run
        only for reset worlds and are skipped entirely on GPU via
        ``wp.capture_if`` when no world is marked for reset.
        """
        self._require_entity_healthy()
        self._reject_floating_root_servo_randomization_capture()
        if randomization is not None:
            if not isinstance(randomization, TensorResetRandomizationPayload):
                raise TypeError(
                    "mjwarp mask reset randomization must be a "
                    "TensorResetRandomizationPayload or None"
                )
            if not randomization.is_empty() and (
                _reset_payload_plane_device(randomization).type == "cpu"
            ):
                raise NotImplementedError(
                    "mjwarp mask reset requires a device-resident (non-torch.cpu) "
                    "randomization payload; the host plane is not supported on "
                    "the mask path"
                )
        if reset_mask is None:
            raise TypeError("mjwarp tensor reset_mask must be a torch.Tensor")
        mask_tensor = self._validate_torch_operand(
            "reset_mask",
            reset_mask,
            shape=(self._num_envs,),
            dtype_name="torch.bool",
            check_finite=False,
        )
        qpos_tensor = self._validate_torch_operand(
            "qpos", qpos, shape=(self._num_envs, self._nq), check_finite=False
        )
        qvel_tensor = self._validate_torch_operand(
            "qvel", qvel, shape=(self._num_envs, self._nv), check_finite=False
        )

        model_update_ms = 0.0
        prepared_dr: dict[str, Any] | None = None
        with self._torch_execution_context(mask_tensor.device):
            mask_started = time.perf_counter()
            self._stage_reset_mask_and_any_flag(mask_tensor)
            reset_ms = (time.perf_counter() - mask_started) * 1000.0

            t0 = time.perf_counter()
            if randomization is not None and randomization.geom_size is not None:
                if self._external_capture is not None:
                    raise GraphCaptureError(
                        "mjwarp geom_size mask reset randomization uses a host fallback "
                        "and cannot be graph captured"
                    )
                self._apply_masked_device_reset_host_fallback(mask_tensor, randomization)
                self._validate_and_prepare_masked_reset(
                    mask_tensor=mask_tensor,
                    qpos_tensor=qpos_tensor,
                    qvel_tensor=qvel_tensor,
                    randomization=None,
                )
            else:
                prepared_dr = self._validate_and_prepare_masked_reset(
                    mask_tensor=mask_tensor,
                    qpos_tensor=qpos_tensor,
                    qvel_tensor=qvel_tensor,
                    randomization=randomization,
                )
            if randomization is not None:
                model_update_ms = (time.perf_counter() - t0) * 1000.0

            should_refresh_masked_kin = (
                (not full_refresh)
                and (not getattr(self, "_kinematics_state_dirty", True))
                and (not self._tracked_body_state_dirty)
                and (getattr(self, "_masked_set_const", None) is not None)
            )
            forward_started = time.perf_counter()
            try:
                sensor_refresh_ms = self._execute_masked_reset_ops(
                    mask_tensor=mask_tensor,
                    qpos_tensor=qpos_tensor,
                    qvel_tensor=qvel_tensor,
                    prepared_dr=prepared_dr,
                    full_refresh=bool(full_refresh),
                    refresh_masked_kin=should_refresh_masked_kin,
                )
                self._host_transition(
                    "set_state_tensor_mask",
                    partial(
                        self._after_mask_reset_host,
                        bool(full_refresh),
                        should_refresh_masked_kin,
                    ),
                )
            except BaseException:
                self._entity_faulted = True
                raise
        return {
            "timing": {
                "set_state_tensor_mask_ms": reset_ms,
                "set_state_tensor_commit_forward_ms": (time.perf_counter() - forward_started)
                * 1000.0,
                "set_state_tensor_host_cache_refresh_ms": 0.0,
                "set_state_tensor_model_update_ms": model_update_ms,
                "set_state_tensor_sensor_refresh_ms": sensor_refresh_ms,
            },
        }

    def _stage_reset_mask_and_any_flag(self, mask_tensor: Any) -> None:
        """Copy caller bool mask into ``_reset_mask_device`` and reduce ``any_reset``."""
        wp_dev = getattr(getattr(self._device_data, "qpos", None), "device", None)
        if wp_dev is not None and bool(wp_dev.is_cuda) and hasattr(self._warp, "from_torch"):
            from .fast_kernels import copy_mask_and_any_true

            copy_mask_and_any_true(
                self._warp.from_torch(mask_tensor),
                self._reset_mask_device,
                getattr(self, "_any_reset_flag", None),
                device=wp_dev,
            )
            return
        graph_mask = self._state_torch_views.get("__reset_mask")
        if graph_mask is None:
            graph_mask = self._torch_view(self._reset_mask_device)
            self._state_torch_views["__reset_mask"] = graph_mask
        graph_mask.copy_(mask_tensor)
        any_flag = getattr(self, "_any_reset_flag", None)
        if any_flag is not None and wp_dev is not None:
            from .fast_kernels import reduce_any_mask

            reduce_any_mask(self._reset_mask_device, any_flag, device=wp_dev)

    def _validate_and_prepare_masked_reset(
        self,
        *,
        mask_tensor: Any,
        qpos_tensor: Any,
        qvel_tensor: Any,
        randomization: TensorResetRandomizationPayload | None,
    ) -> dict[str, Any] | None:
        """Validate masked-reset operands via zero-alloc Warp kernels and stage DR refs."""
        wp_dev = getattr(getattr(self._device_data, "qpos", None), "device", None)
        use_warp_validation = (
            wp_dev is not None and bool(wp_dev.is_cuda) and hasattr(self._warp, "from_torch")
        )
        if not use_warp_validation:
            validation: list[tuple[str, str, Any, Any]] = [
                (
                    "reset_mask",
                    "bool",
                    mask_tensor,
                    self._torch_true_flag_value(mask_tensor.device),
                ),
                ("qpos", "finite", qpos_tensor, self._torch_value_flag("finite", qpos_tensor)),
                ("qvel", "finite", qvel_tensor, self._torch_value_flag("finite", qvel_tensor)),
            ]
            if randomization is None:
                self._validate_torch_fused(validation)
                return None
            return self._prepare_device_reset_randomization(
                None, randomization, validation, reset_mask=mask_tensor
            )

        from .fast_kernels import (
            launch_validate_actuator_mask,
            launch_validate_base_delta,
            launch_validate_qpos_qvel,
            launch_validate_rule,
        )

        # Structural validation + zero-alloc staging of DR operands (no temp tensors).
        staged: dict[str, Any] = {}
        staged_base_deltas: dict[str, tuple[int, Any, Any]] = {}
        kp = None
        kd = None
        kp_targets = None
        kd_targets = None
        kd_velocity_targets = None
        kp_mask_sel = None
        kd_mask_sel = None
        kp_allowed = None
        kd_allowed = None
        field_checks: list[tuple[str, str, Any]] = []
        base_delta_checks: list[tuple[str, str, Any, Any]] = []
        mask_checks: list[tuple[str, Any, Any]] = []

        if randomization is not None:
            unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
                randomization.requested_terms()
            )
            if unsupported:
                raise NotImplementedError(
                    f"mjwarp does not support reset terms: {sorted(unsupported)}"
                )
            num_rows = self._num_envs
            ngeom = int(self._cpu_model.ngeom)
            for name, tail, rule in (
                ("body_mass", (self._nbody,), "non_negative"),
                ("body_ipos", (self._nbody, 3), "finite"),
                ("body_inertia", (self._nbody, 3), "non_negative"),
                ("body_iquat", (self._nbody, 4), "unit_quat"),
                ("geom_friction", (ngeom, 3), "non_negative"),
                ("geom_solref", (ngeom, 2), "solref"),
                ("geom_solimp", (ngeom, 5), "solimp"),
                ("dof_armature", (self._nv,), "non_negative"),
                ("dof_damping", (self._nv,), "non_negative"),
                ("dof_frictionloss", (self._nv,), "non_negative"),
                ("gravity", (3,), "finite"),
            ):
                value = getattr(randomization, name)
                if value is None:
                    continue
                tensor = self._validate_torch_operand(
                    name, value, shape=(num_rows, *tail), check_finite=False
                )
                staged[name] = tensor
                field_checks.append((name, rule, tensor))

            if randomization.kp is not None:
                kp = self._validate_torch_operand(
                    "kp", randomization.kp, shape=(num_rows, self._nu), check_finite=False
                )
                field_checks.append(("kp", "finite", kp))
            if randomization.kd is not None:
                kd = self._validate_torch_operand(
                    "kd", randomization.kd, shape=(num_rows, self._nu), check_finite=False
                )
                field_checks.append(("kd", "finite", kd))

            if kp is not None or kd is not None:
                if kp is not None:
                    act_device = kp.device
                else:
                    assert kd is not None
                    act_device = kd.device
                damping, position, velocity = self._reset_servo_actuator_masks_torch(act_device)
                if kp is not None:
                    if randomization.kp_mask is None:
                        kp_targets = position
                    else:
                        kp_mask_sel = self._validate_torch_operand(
                            "kp_mask",
                            randomization.kp_mask,
                            shape=(self._nu,),
                            dtype_name="torch.bool",
                            check_finite=False,
                        )
                        kp_allowed = position
                        mask_checks.append(("kp_mask", kp_mask_sel, kp_allowed))
                        kp_targets = kp_mask_sel & position
                if kd is not None:
                    if randomization.kd_mask is None:
                        kd_targets = damping
                    else:
                        kd_mask_sel = self._validate_torch_operand(
                            "kd_mask",
                            randomization.kd_mask,
                            shape=(self._nu,),
                            dtype_name="torch.bool",
                            check_finite=False,
                        )
                        kd_allowed = damping
                        mask_checks.append(("kd_mask", kd_mask_sel, kd_allowed))
                        kd_targets = kd_mask_sel & damping
                    kd_velocity_targets = kd_targets & velocity

            for delta_term, target_name, delta_tail in (
                (RESET_TERM_BASE_MASS, "body_mass", ()),
                (RESET_TERM_BASE_COM, "body_ipos", (3,)),
            ):
                delta = getattr(randomization, delta_term)
                if delta is None:
                    continue
                base_id = self._require_dr_base_body(delta_term)
                delta_tensor = self._validate_torch_operand(
                    delta_term, delta, shape=(num_rows, *delta_tail), check_finite=False
                )
                baseline = self._dr_base_default_column_torch(
                    target_name, base_id, delta_tensor.device
                )
                merged_rule = "non_negative" if target_name == "body_mass" else "finite"
                base_delta_checks.append((delta_term, merged_rule, baseline, delta_tensor))
                staged_base_deltas[target_name] = (base_id, baseline, delta_tensor)

        # Launch zero-alloc Warp validators directly into persistent verdict flags
        # (deferred mode) or a single tiny bool array (eager fail-closed mode).
        dev = mask_tensor.device
        if self._tensor_validation_deferred:
            if mask_tensor.numel():
                self._tensor_verdicts.ensure(
                    "reset_mask:bool",
                    device=dev,
                    message="mjwarp tensor reset_mask is invalid",
                )
            launch_validate_qpos_qvel(
                self._warp.from_torch(qpos_tensor.reshape(-1)),
                self._warp.from_torch(qvel_tensor.reshape(-1)),
                self._verdict_flag_wp("qpos", "finite", dev),
                self._verdict_flag_wp("qvel", "finite", dev),
                device=wp_dev,
            )
            for name, rule, tensor in field_checks:
                launch_validate_rule(
                    rule, tensor, self._verdict_flag_wp(name, rule, dev), device=wp_dev
                )
            for name, sel, allowed in mask_checks:
                launch_validate_actuator_mask(
                    self._warp.from_torch(sel),
                    self._warp.from_torch(allowed),
                    self._verdict_flag_wp(name, "actuator_targets", dev),
                    device=wp_dev,
                )
            for delta_term, merged_rule, baseline, delta_tensor in base_delta_checks:
                delta_flag = self._verdict_flag_wp(delta_term, "finite", dev)
                merged_flag = (
                    delta_flag
                    if merged_rule == "finite"
                    else self._verdict_flag_wp(delta_term, merged_rule, dev)
                )
                launch_validate_base_delta(
                    self._reset_mask_device,
                    baseline,
                    delta_tensor,
                    require_nonneg=(merged_rule == "non_negative"),
                    delta_flag=delta_flag,
                    merged_flag=merged_flag,
                    device=wp_dev,
                )
        else:
            import torch

            # Eager fail-closed mode: 1 tiny flag vector, 1 D2H sync on the happy path.
            eager_meta: list[tuple[str, str, Any]] = [
                ("qpos", "finite", qpos_tensor),
                ("qvel", "finite", qvel_tensor),
            ]
            for name, rule, tensor in field_checks:
                eager_meta.append((name, rule, tensor))
            for name, sel, _allowed in mask_checks:
                eager_meta.append((name, "actuator_targets", sel))
            delta_flag_indices: list[tuple[int, int]] = []
            for delta_term, merged_rule, _baseline, delta_tensor in base_delta_checks:
                d_idx = len(eager_meta)
                eager_meta.append((delta_term, "finite", delta_tensor))
                if merged_rule == "non_negative":
                    m_idx = len(eager_meta)
                    eager_meta.append((delta_term, merged_rule, delta_tensor))
                else:
                    m_idx = d_idx
                delta_flag_indices.append((d_idx, m_idx))

            flags = torch.ones((len(eager_meta),), dtype=torch.bool, device=dev)
            launch_validate_qpos_qvel(
                self._warp.from_torch(qpos_tensor.reshape(-1)),
                self._warp.from_torch(qvel_tensor.reshape(-1)),
                self._warp.from_torch(flags[0:1]),
                self._warp.from_torch(flags[1:2]),
                device=wp_dev,
            )
            cursor = 2
            for _name, rule, tensor in field_checks:
                launch_validate_rule(
                    rule, tensor, self._warp.from_torch(flags[cursor : cursor + 1]), device=wp_dev
                )
                cursor += 1
            for _name, sel, allowed in mask_checks:
                launch_validate_actuator_mask(
                    self._warp.from_torch(sel),
                    self._warp.from_torch(allowed),
                    self._warp.from_torch(flags[cursor : cursor + 1]),
                    device=wp_dev,
                )
                cursor += 1
            for (delta_term, merged_rule, baseline, delta_tensor), (d_idx, m_idx) in zip(
                base_delta_checks, delta_flag_indices, strict=True
            ):
                launch_validate_base_delta(
                    self._reset_mask_device,
                    baseline,
                    delta_tensor,
                    require_nonneg=(merged_rule == "non_negative"),
                    delta_flag=self._warp.from_torch(flags[d_idx : d_idx + 1]),
                    merged_flag=self._warp.from_torch(flags[m_idx : m_idx + 1]),
                    device=wp_dev,
                )

            if not bool(flags.all()):
                results = flags.cpu().tolist()
                for ok, (name, rule, value) in zip(results, eager_meta, strict=True):
                    if ok:
                        continue
                    if (
                        rule not in ("finite", "rows", "actuator_targets")
                        and not bool(torch.isfinite(value).all())
                    ):
                        raise ValueError(f"mjwarp tensor {name} must contain finite values")
                    raise ValueError(self._torch_rule_error(name, rule))
                raise ValueError("mjwarp tensor validation failed")

        if randomization is None:
            return None
        touched_fields = set(staged) | set(staged_base_deltas)
        stale_mirrors = set(touched_fields)
        if kp is not None or kd is not None:
            stale_mirrors.update(("actuator_gainprm", "actuator_biasprm"))
        refresh = (
            2
            if {"body_mass", "body_ipos", "body_iquat"} & touched_fields
            else (1 if {"body_inertia", "dof_armature"} & touched_fields else 0)
        )
        return {
            "staged": staged,
            "staged_base_columns": {},
            "staged_base_deltas": staged_base_deltas,
            "kp": kp,
            "kd": kd,
            "kp_targets": kp_targets,
            "kd_targets": kd_targets,
            "kd_velocity_targets": kd_velocity_targets,
            "refresh": refresh,
            "stale_mirrors": frozenset(stale_mirrors),
        }

    def _commit_masked_dr_warp(
        self,
        prepared: dict[str, Any],
        reset_mask_device: Any,
    ) -> None:
        """Pure zero-alloc Warp commit of masked DR fields + derived constants."""
        from .fast_kernels import (
            launch_commit_masked_base_delta,
            launch_commit_masked_kp_kd,
            launch_copy_masked_rows_2d,
        )

        device = self._device_data.qpos.device
        nworld = self._num_envs
        staged: dict[str, Any] = prepared["staged"]
        staged_base_deltas: dict[str, tuple[int, Any, Any]] = prepared.get(
            "staged_base_deltas", {}
        )
        kp = prepared["kp"]
        kd = prepared["kd"]

        for name, values in staged.items():
            target = self._model_torch_view(name)
            launch_copy_masked_rows_2d(
                reset_mask_device,
                self._warp.from_torch(values.reshape(nworld, -1)),
                self._warp.from_torch(target.reshape(nworld, -1)),
                device=device,
            )

        for name, (base_id, baseline, delta_tensor) in staged_base_deltas.items():
            launch_commit_masked_base_delta(
                reset_mask_device,
                base_id,
                baseline,
                delta_tensor,
                self._model_torch_view(name),
                device=device,
            )

        if kp is not None or kd is not None:
            launch_commit_masked_kp_kd(
                reset_mask_device,
                kp=kp,
                kd=kd,
                kp_targets=prepared["kp_targets"],
                kd_targets=prepared["kd_targets"],
                kd_velocity_targets=prepared["kd_velocity_targets"],
                gainprm=self._model_torch_view("actuator_gainprm"),
                biasprm=self._model_torch_view("actuator_biasprm"),
                device=device,
            )

        refresh: int = prepared["refresh"]
        if refresh > 0:
            self._refresh_derived_constants(
                refresh, restore=False, reset_mask_device=reset_mask_device
            )

    def _execute_masked_reset_ops(
        self,
        *,
        mask_tensor: Any,
        qpos_tensor: Any,
        qvel_tensor: Any,
        prepared_dr: dict[str, Any] | None,
        full_refresh: bool,
        refresh_masked_kin: bool,
    ) -> float:
        """Run masked DR, world reset, and kinematics refresh (pure Warp under capture_if)."""
        device = self._device_data.qpos.device
        use_fast_warp = (
            hasattr(self._device_model, "eq_active0")
            and bool(device.is_cuda)
            and hasattr(self._warp, "from_torch")
        )
        dr_refresh = 0 if prepared_dr is None else int(prepared_dr["refresh"])
        runner = getattr(self, "_masked_set_const", None)
        dr_masked_ok = (dr_refresh == 0) or (
            runner is not None and runner.can_run_masked(dr_refresh)
        )
        can_capture_if = (
            self._external_capture is not None
            and not full_refresh
            and use_fast_warp
            and self._any_reset_flag is not None
            and hasattr(self._warp, "capture_if")
            and dr_masked_ok
            and not self._floating_root_servos
        )

        qpos_wp = self._warp.from_torch(qpos_tensor) if use_fast_warp else None
        qvel_wp = self._warp.from_torch(qvel_tensor) if use_fast_warp else None
        sensor_refresh_ms = 0.0

        if prepared_dr is not None:
            stale_mirrors = prepared_dr.get("stale_mirrors")
            if stale_mirrors:
                self._host_transition(
                    "reset_randomization.mirrors",
                    partial(self._dr_mirror_stale.update, stale_mirrors),
                )

        def _masked_body_pure_warp() -> None:
            nonlocal sensor_refresh_ms
            from .fast_kernels import (
                launch_clear_body_pair_contact_batch_masked,
                launch_clear_body_pair_contact_view_masked,
                launch_clear_bool_where_mask,
                launch_clear_contact_wrench_masked,
                launch_clear_dynamic_sensors_masked,
                launch_masked_kinematics_refresh,
                launch_masked_reset,
                launch_zero_masked_rows_2d,
            )

            mask_wp = self._reset_mask_device
            if prepared_dr is not None:
                self._commit_masked_dr_warp(prepared_dr, mask_wp)
            assert qpos_wp is not None and qvel_wp is not None
            launch_masked_reset(
                self._device_model,
                self._device_data,
                mask_wp,
                qpos_wp,
                qvel_wp,
                default_mocap_pos=self._default_mocap_pos_device,
                default_mocap_quat=self._default_mocap_quat_device,
                device=device,
            )
            if not full_refresh:
                if self._dynamic_sensor_column_mask_wp is not None:
                    launch_clear_dynamic_sensors_masked(
                        mask_wp,
                        self._dynamic_sensor_column_mask_wp,
                        self._device_data.sensordata,
                        device=device,
                    )
                if self._contact_record_guard is not None:
                    launch_clear_bool_where_mask(
                        mask_wp,
                        self._warp.from_torch(self._contact_record_guard.preserved),
                        device=device,
                    )
            if self._body_pair_contact_views:
                for view in self._body_pair_contact_views.values():
                    if bool(view.active.is_contiguous()):
                        launch_clear_body_pair_contact_view_masked(mask_wp, view, device=device)
                for batch in self._body_pair_contact_batches.values():
                    launch_clear_body_pair_contact_batch_masked(mask_wp, batch, device=device)
            if self._contact_wrench_views is not None:
                assert (
                    self._contact_wrench_wrench is not None
                    and self._contact_wrench_count is not None
                    and self._contact_wrench_position is not None
                )
                launch_clear_contact_wrench_masked(
                    mask_wp,
                    self._contact_wrench_wrench,
                    self._contact_wrench_count,
                    self._contact_wrench_position,
                    device=device,
                )
            for step_view in self._physics_step_tensor_views:
                n = self._num_envs
                launch_zero_masked_rows_2d(
                    mask_wp, self._warp.from_torch(step_view._acc_tensor), device=device
                )
                launch_zero_masked_rows_2d(
                    mask_wp,
                    self._warp.from_torch(step_view._history_tensor.reshape(n, -1)),
                    device=device,
                )
                launch_zero_masked_rows_2d(
                    mask_wp, self._warp.from_torch(step_view._before_tensor), device=device
                )
            if full_refresh:
                t_sens = time.perf_counter()
                self._execute_device_forward()
                if self._dynamic_sensor_column_mask_wp is not None:
                    launch_clear_dynamic_sensors_masked(
                        mask_wp,
                        self._dynamic_sensor_column_mask_wp,
                        self._device_data.sensordata,
                        device=device,
                    )
                sensor_refresh_ms = (time.perf_counter() - t_sens) * 1000.0
            elif refresh_masked_kin:
                if (
                    self._replay_backend_graphs
                    and self._masked_kinematics_refresh_graph is not None
                ):
                    self._warp.capture_launch(self._masked_kinematics_refresh_graph)
                else:
                    assert self._masked_set_const is not None
                    launch_masked_kinematics_refresh(
                        self._masked_set_const.sleep_model,
                        self._device_data,
                        mask_wp,
                        ntree=int(self._device_model.ntree),
                        device=device,
                    )
                    self._launch_tracked_body_extract(mask=mask_wp)
                self._refresh_tracked_subset_buffers(mask_device=mask_wp)

        def _masked_body_fallback() -> None:
            nonlocal sensor_refresh_ms
            import torch

            if prepared_dr is not None:
                self._commit_device_reset_randomization(
                    None,
                    prepared_dr,
                    reset_mask=mask_tensor,
                    reset_mask_device=self._reset_mask_device,
                )
            self._randomize_floating_root_servos_device(reset_mask=mask_tensor)
            self._save_persistent_joint_force()
            self._execute_device_reset()
            stable_qpos = self._stable_tensor_field_view("qpos")
            stable_qvel = self._stable_tensor_field_view("qvel")
            torch.where(mask_tensor[:, None], qpos_tensor, stable_qpos, out=stable_qpos)
            torch.where(mask_tensor[:, None], qvel_tensor, stable_qvel, out=stable_qvel)
            self._stable_tensor_field_view("time").masked_fill_(mask_tensor, 0.0)
            self._restore_persistent_generalized_forces()
            if not full_refresh:
                self._clear_dynamic_sensor_rows(mask_tensor)
                self._mark_contact_record_rows_reset(mask_tensor)
            if self._body_pair_contact_views:
                self._clear_body_pair_contact_rows(mask_tensor, publish_host=False)
            self._clear_contact_wrench_rows(mask_tensor)
            for view in self._physics_step_tensor_views:
                view._reset_mask(mask_tensor)
            if full_refresh:
                t_sens = time.perf_counter()
                self._execute_device_forward()
                self._clear_dynamic_sensor_rows(mask_tensor)
                sensor_refresh_ms = (time.perf_counter() - t_sens) * 1000.0
            elif refresh_masked_kin:
                from .fast_kernels import launch_masked_kinematics_refresh

                assert self._masked_set_const is not None
                launch_masked_kinematics_refresh(
                    self._masked_set_const.sleep_model,
                    self._device_data,
                    self._reset_mask_device,
                    ntree=int(self._device_model.ntree),
                    device=device,
                )
                self._launch_tracked_body_extract(mask=self._reset_mask_device)
                self._refresh_tracked_subset_buffers(mask_device=self._reset_mask_device)

        if can_capture_if:
            self._warp.capture_if(self._any_reset_flag, on_true=_masked_body_pure_warp)
        elif use_fast_warp:
            if self._floating_root_servos:
                self._randomize_floating_root_servos_device(reset_mask=mask_tensor)
            _masked_body_pure_warp()
        else:
            _masked_body_fallback()
        return sensor_refresh_ms

    def _after_mask_reset_host(
        self, full_refresh: bool, refreshed_masked_kin: bool = False
    ) -> None:
        """Host bookkeeping of one mask reset (re-applied after graph replay)."""
        self._device_xfrc_pending = False
        self._host_cache_stale = True
        if full_refresh:
            self._kinematics_state_dirty = False
            self._tracked_body_state_dirty = False
            self._authored_sensor_state_dirty = False
            self._contact_record_frozen = False
        elif refreshed_masked_kin:
            # Masked kinematics and tracked-body views were refreshed for reset
            # worlds; preserve untouched worlds' kinematics cleanliness. Authored
            # pos/vel sensors (if any exist) refresh lazily outside capture_if.
            if not self._kinematics_state_dirty:
                self._tracked_body_state_dirty = False
            else:
                self._tracked_body_state_dirty = bool(self._tracked_body_names)
            self._authored_sensor_state_dirty = bool(self._kinematic_sensor_names)
            self._freeze_contact_record_sensors()
        else:
            self._kinematics_state_dirty = True
            self._tracked_body_state_dirty = bool(self._tracked_body_names)
            self._authored_sensor_state_dirty = bool(self._kinematic_sensor_names)
            self._freeze_contact_record_sensors()
        if self._body_pair_contact_views:
            self._body_pair_contacts_stale = False
            self._body_pair_contacts_allow_decode = False
        if self._contact_wrench_views is not None:
            self._contact_wrench_allow_decode = False

    def get_reset_term_default(self, term: str) -> np.ndarray:
        """Return canonical or fixed-variant authoritative reset defaults."""

        _validate_reset_term(term)
        if not self.get_dr_capabilities().supports_reset_term(term):
            raise NotImplementedError(f"MjwarpBackend does not support reset term '{term}'")
        per_env = self._fixed_variant_realization is not None
        if term == RESET_TERM_BASE_MASS:
            values = np.zeros((self._num_envs if per_env else 0), dtype=np.float32)
        elif term == RESET_TERM_BASE_COM:
            values = np.zeros(
                (self._num_envs, 3) if per_env else (3,),
                dtype=np.float32,
            )
        elif term in (RESET_TERM_KP, RESET_TERM_KD):
            values = (
                self._reset_field_defaults["actuator_gainprm"][:, :, 0]
                if term == RESET_TERM_KP
                else -self._reset_field_defaults["actuator_biasprm"][:, :, 2]
            )
            values = values[self._reset_default_assignment] if per_env else values[0]
        else:
            contract_name = {
                RESET_TERM_GRAVITY: "gravity",
                RESET_TERM_BODY_IPOS: "body_ipos",
                RESET_TERM_BODY_IQUAT: "body_iquat",
                RESET_TERM_BODY_INERTIA: "body_inertia",
                RESET_TERM_BODY_MASS: "body_mass",
                RESET_TERM_DOF_ARMATURE: "dof_armature",
                RESET_TERM_DOF_DAMPING: "dof_damping",
                RESET_TERM_DOF_FRICTIONLOSS: "dof_frictionloss",
                RESET_TERM_GEOM_FRICTION: "geom_friction",
                RESET_TERM_GEOM_SIZE: "geom_size",
                RESET_TERM_GEOM_SOLREF: "geom_solref",
                RESET_TERM_GEOM_SOLIMP: "geom_solimp",
            }[term]
            values = self._reset_field_defaults[contract_name]
            values = values[self._reset_default_assignment] if per_env else values[0]

        # Variant assignment indexing already produced a detached array.
        result = np.array(values, dtype=np.float32, copy=not per_env)
        result.setflags(write=False)
        return result

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        """Advertise the per-world model mutation set validated by effect tests."""
        return DomainRandomizationCapabilities(
            supported_reset_terms=frozenset(
                {
                    RESET_TERM_BASE_MASS,
                    RESET_TERM_BASE_COM,
                    RESET_TERM_GRAVITY,
                    RESET_TERM_BODY_IQUAT,
                    RESET_TERM_BODY_INERTIA,
                    RESET_TERM_BODY_IPOS,
                    RESET_TERM_BODY_MASS,
                    RESET_TERM_DOF_ARMATURE,
                    RESET_TERM_DOF_DAMPING,
                    RESET_TERM_DOF_FRICTIONLOSS,
                    RESET_TERM_GEOM_FRICTION,
                    RESET_TERM_GEOM_SIZE,
                    RESET_TERM_GEOM_SOLREF,
                    RESET_TERM_GEOM_SOLIMP,
                    RESET_TERM_KP,
                    RESET_TERM_KD,
                }
            ),
            supported_interval_terms=frozenset(
                {INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE}
                | (
                    {
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                        INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                    }
                    if self._interval_root_velocity_qvel_ids is not None
                    else set()
                )
                | ({INTERVAL_TERM_PUSH} if self._push_body_id is not None else set())
            ),
            supports_fixed_variants=True,
            supported_fixed_variant_layouts=frozenset(
                {FixedVariantLayout.SAME_LAYOUT, FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT}
            ),
            supports_per_env_playback=True,
            supports_actuator_gain_masks=True,
        )

    # ------------------------------------------------------------------ #
    # Reset domain randomization: per-world model row writes              #
    # ------------------------------------------------------------------ #

    def _validate_extended_randomization(
        self, rows: np.ndarray, host_values: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Validate every new field before mutating state or device buffers."""
        staged: dict[str, np.ndarray] = {}
        for name in ("geom_size", "geom_solref", "geom_solimp", "dof_damping", "dof_frictionloss"):
            values = host_values.get(name)
            if values is None:
                continue
            if not isinstance(values, np.ndarray) or not np.issubdtype(values.dtype, np.floating):
                raise TypeError(f"mjwarp {name} must be a floating NumPy array")
            mirror = getattr(self, f"_dr_{name}")
            expected = (rows.size, *mirror.shape[1:])
            if values.shape != expected:
                raise ValueError(f"mjwarp {name} must have shape {expected}, got {values.shape}")
            with np.errstate(over="ignore", invalid="ignore"):
                array = np.asarray(values, dtype=np.float32)
            if not np.isfinite(array).all():
                raise ValueError(f"mjwarp {name} must be finite float32 values")
            if name in ("dof_damping", "dof_frictionloss") and np.any(array < 0):
                raise ValueError(f"mjwarp {name} must be non-negative")
            if name == "geom_solref":
                valid = np.all(array > 0, axis=-1) | np.all(array <= 0, axis=-1)
                if not np.all(valid):
                    raise ValueError(
                        "mjwarp geom_solref requires two positive or two non-positive values"
                    )
            if name == "geom_solimp" and (
                np.any(array[..., :2] < 0)
                or np.any(array[..., :2] > 1)
                or np.any(array[..., 2] <= 0)
                or np.any(array[..., 3] <= 0)
                or np.any(array[..., 3] >= 1)
                or np.any(array[..., 4] < 1)
            ):
                raise ValueError(
                    "mjwarp geom_solimp requires impedance [0,1], width>0, midpoint (0,1), power>=1"
                )
            staged[name] = array
        if "geom_size" in staged:
            for name in ("geom_size", "geom_rbound", "geom_aabb"):
                self._require_fresh_dr_mirror(name)
            rbound, aabb = self._geom_bounds.compute(
                staged["geom_size"],
                self._dr_geom_size[rows],
                self._dr_geom_rbound[rows],
                self._dr_geom_aabb[rows],
            )
            staged["geom_rbound"] = rbound
            staged["geom_aabb"] = aabb
        return staged

    @staticmethod
    def _coerce_dr_field(
        name: str,
        values: np.ndarray,
        num_reset: int,
        shaped_tail: tuple[int, ...],
    ) -> np.ndarray:
        """Accept the flat or shaped per-row layout, matching the MuJoCo backend."""
        array = np.asarray(values)
        flat_tail = int(np.prod(shaped_tail)) if shaped_tail else 1
        shaped = (num_reset, *shaped_tail)
        if array.shape == shaped:
            return float_values(name, array, shaped)
        if array.shape == (num_reset, flat_tail):
            return float_values(name, array.reshape(shaped), shaped)
        raise ValueError(
            f"{name} must have shape {shaped} or {(num_reset, flat_tail)}, got {array.shape}"
        )

    def _require_dr_base_body(self, term: str) -> int:
        if self._base_body_id is None:
            raise ValueError(
                f"mjwarp reset randomization term {term!r} requires base_name to "
                "identify the base body"
            )
        return self._base_body_id

    def _reset_servo_actuator_masks_torch(self, device: Any) -> tuple[Any, Any, Any]:
        import torch

        cache = getattr(self, "_reset_servo_actuator_torch_cache", None)
        if cache is None:
            cache = {}
            self._reset_servo_actuator_torch_cache = cache
        cached = cache.get(device)
        if cached is None:
            position, velocity = self._reset_servo_actuator_masks()
            cached = (
                torch.as_tensor(position, dtype=torch.bool, device=device),
                torch.as_tensor(velocity, dtype=torch.bool, device=device),
            )
            cache[device] = cached
        position, velocity = cached
        return position | velocity, position, velocity

    def _model_torch_view(self, name: str) -> Any:
        """Return a cached live Torch view of one per-world DR Model field."""
        view = self._model_torch_views.get(name)
        if view is None:
            target = (
                self._device_model.opt.gravity
                if name == "gravity"
                else getattr(self._device_model, name)
            )
            view = self._torch_view(target)
            self._model_torch_views[name] = view
        return view

    def _require_fresh_dr_mirror(self, name: str) -> None:
        """Refresh one host DR mirror a device-side scatter left stale."""
        stale = getattr(self, "_dr_mirror_stale", None)
        if not stale or name not in stale:
            return
        mirror = getattr(self, f"_dr_{name}")
        target = (
            self._device_model.opt.gravity
            if name == "gravity"
            else getattr(self._device_model, name)
        )
        mirror[:] = target.numpy()
        stale.discard(name)

    def _dr_base_default_column_torch(self, name: str, base_id: int, device: Any) -> Any:
        """Return the cached per-env immutable default base column on ``device``.

        The column is cold metadata: ``_reset_field_defaults`` rows selected by
        the fixed-variant assignment at ``base_id``, uploaded once per device.
        """
        import torch

        cache = getattr(self, "_dr_base_default_columns", None)
        if cache is None:
            cache = {}
            self._dr_base_default_columns = cache
        key = (name, str(device))
        column = cache.get(key)
        if column is None:
            values = np.ascontiguousarray(
                self._reset_field_defaults[name][self._reset_default_assignment, base_id]
            )
            column = torch.as_tensor(values, dtype=torch.float32, device=device)
            cache[key] = column
        return column

    def _prepare_device_reset_randomization(
        self,
        rows: Any | None,
        payload: TensorResetRandomizationPayload,
        validation: list[tuple[str, str, Any, Any]] | None = None,
        reset_mask: Any | None = None,
    ) -> dict[str, Any]:
        """Validate a device reset-randomization payload without mutating model fields."""
        import torch

        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            payload.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(f"mjwarp does not support reset terms: {sorted(unsupported)}")
        num_rows = self._num_envs if rows is None else int(rows.shape[0])
        ngeom = int(self._cpu_model.ngeom)
        checks: list[tuple[str, str, Any, Any]] = list(validation) if validation else []
        staged: dict[str, Any] = {}
        staged_base_columns: dict[str, tuple[int, Any]] = {}
        for name, tail, rule in (
            ("body_mass", (self._nbody,), "non_negative"),
            ("body_ipos", (self._nbody, 3), "finite"),
            ("body_inertia", (self._nbody, 3), "non_negative"),
            ("body_iquat", (self._nbody, 4), "unit_quat"),
            ("geom_friction", (ngeom, 3), "non_negative"),
            ("geom_solref", (ngeom, 2), "solref"),
            ("geom_solimp", (ngeom, 5), "solimp"),
            ("dof_armature", (self._nv,), "non_negative"),
            ("dof_damping", (self._nv,), "non_negative"),
            ("dof_frictionloss", (self._nv,), "non_negative"),
            ("gravity", (3,), "finite"),
        ):
            value = getattr(payload, name)
            if value is None:
                continue
            staged[name] = self._validate_torch_operand(
                name, value, shape=(num_rows, *tail), check_finite=False
            )
            checks.append((name, rule, staged[name], self._torch_value_flag(rule, staged[name])))
        kp = (
            None
            if payload.kp is None
            else self._validate_torch_operand(
                "kp", payload.kp, shape=(num_rows, self._nu), check_finite=False
            )
        )
        if kp is not None:
            checks.append(("kp", "finite", kp, self._torch_value_flag("finite", kp)))
        kd = (
            None
            if payload.kd is None
            else self._validate_torch_operand(
                "kd", payload.kd, shape=(num_rows, self._nu), check_finite=False
            )
        )
        if kd is not None:
            checks.append(("kd", "finite", kd, self._torch_value_flag("finite", kd)))

        kp_targets = None
        kd_targets = None
        kd_velocity_targets = None
        if kp is not None or kd is not None:
            if kp is not None:
                device = kp.device
            else:
                assert kd is not None
                device = kd.device
            damping, position, velocity = self._reset_servo_actuator_masks_torch(device)
            if kp is not None:
                if payload.kp_mask is None:
                    kp_targets = position
                else:
                    selection = self._validate_torch_operand(
                        "kp_mask",
                        payload.kp_mask,
                        shape=(self._nu,),
                        dtype_name="torch.bool",
                        check_finite=False,
                    )
                    checks.append(
                        ("kp_mask", "actuator_targets", selection, (~selection | position).all())
                    )
                    kp_targets = selection & position
            if kd is not None:
                if payload.kd_mask is None:
                    kd_targets = damping
                else:
                    selection = self._validate_torch_operand(
                        "kd_mask",
                        payload.kd_mask,
                        shape=(self._nu,),
                        dtype_name="torch.bool",
                        check_finite=False,
                    )
                    checks.append(
                        ("kd_mask", "actuator_targets", selection, (~selection | damping).all())
                    )
                    kd_targets = selection & damping
                kd_velocity_targets = kd_targets & velocity

        # Delta terms merge with the immutable per-env default base column.
        # When the full body table is not also supplied, stage only the base
        # column instead of cloning all bodies.
        for delta_term, target_name, delta_tail in (
            (RESET_TERM_BASE_MASS, "body_mass", ()),
            (RESET_TERM_BASE_COM, "body_ipos", (3,)),
        ):
            delta = getattr(payload, delta_term)
            if delta is None:
                continue
            base_id = self._require_dr_base_body(delta_term)
            delta_tensor = self._validate_torch_operand(
                delta_term, delta, shape=(num_rows, *delta_tail), check_finite=False
            )
            checks.append(
                (
                    delta_term,
                    "finite",
                    delta_tensor,
                    self._torch_value_flag("finite", delta_tensor),
                )
            )
            baseline = self._dr_base_default_column_torch(target_name, base_id, delta_tensor.device)
            staged_table = staged.get(target_name)
            if rows is None:
                merged_column = baseline + delta_tensor
                if reset_mask is not None:
                    existing_col = (
                        self._model_torch_view(target_name)[:, base_id]
                        if staged_table is None
                        else staged_table[:, base_id]
                    )
                    merged_column = torch.where(
                        _expand_reset_mask(reset_mask, merged_column.ndim),
                        merged_column,
                        existing_col,
                    )
            else:
                merged_column = baseline.index_select(0, rows) + delta_tensor
            merged_rule = "non_negative" if target_name == "body_mass" else "finite"
            checks.append(
                (
                    delta_term,
                    merged_rule,
                    merged_column,
                    self._torch_value_flag(merged_rule, merged_column),
                )
            )
            if staged_table is not None:
                updated = staged_table.clone()
                updated[:, base_id] = merged_column
                staged[target_name] = updated
            else:
                staged_base_columns[target_name] = (base_id, merged_column)

        # Fail closed on any invalid field before the first device mutation.
        self._validate_torch_fused(checks)
        touched_fields = set(staged) | set(staged_base_columns)
        refresh = (
            2
            if {"body_mass", "body_ipos", "body_iquat"} & touched_fields
            else (1 if {"body_inertia", "dof_armature"} & touched_fields else 0)
        )
        return {
            "staged": staged,
            "staged_base_columns": staged_base_columns,
            "kp": kp,
            "kd": kd,
            "kp_targets": kp_targets,
            "kd_targets": kd_targets,
            "kd_velocity_targets": kd_velocity_targets,
            "refresh": refresh,
        }

    def _commit_device_reset_randomization(
        self,
        rows: Any | None,
        prepared: dict[str, Any],
        *,
        reset_mask: Any | None = None,
        reset_mask_device: Any | None = None,
    ) -> None:
        """Scatter validated device DR fields in-place and refresh masked derived constants."""
        import torch

        staged: dict[str, Any] = prepared["staged"]
        staged_base_columns: dict[str, tuple[int, Any]] = prepared["staged_base_columns"]
        kp = prepared["kp"]
        kd = prepared["kd"]
        kp_targets = prepared["kp_targets"]
        kd_targets = prepared["kd_targets"]
        kd_velocity_targets = prepared["kd_velocity_targets"]
        refresh: int = prepared["refresh"]

        stale_mirrors: set[str] = set()
        for name, values in staged.items():
            target = self._model_torch_view(name)
            if rows is None:
                if reset_mask is not None:
                    torch.where(
                        _expand_reset_mask(reset_mask, values.ndim), values, target, out=target
                    )
                else:
                    target.copy_(values)
            else:
                target.index_copy_(0, rows, values)
            stale_mirrors.add(name)

        for name, (base_id, merged_column) in staged_base_columns.items():
            col_view = self._model_torch_view(name)[:, base_id]
            if rows is None:
                if reset_mask is not None:
                    torch.where(
                        _expand_reset_mask(reset_mask, merged_column.ndim),
                        merged_column,
                        col_view,
                        out=col_view,
                    )
                else:
                    col_view.copy_(merged_column)
            else:
                col_view.index_copy_(0, rows, merged_column)
            stale_mirrors.add(name)

        if kp is not None or kd is not None:
            gainprm = self._model_torch_view("actuator_gainprm")
            biasprm = self._model_torch_view("actuator_biasprm")
            gain = gainprm if rows is None else gainprm.index_select(0, rows)
            bias = biasprm if rows is None else biasprm.index_select(0, rows)
            if kp is not None:
                assert kp_targets is not None
                targets = kp_targets.unsqueeze(0)
                if reset_mask is not None:
                    targets = targets & reset_mask.unsqueeze(1)
                torch.where(targets, kp, gain[:, :, 0], out=gain[:, :, 0])
                torch.where(targets, -kp, bias[:, :, 1], out=bias[:, :, 1])
            if kd is not None:
                assert kd_targets is not None and kd_velocity_targets is not None
                targets = kd_targets.unsqueeze(0)
                velocity_targets = kd_velocity_targets.unsqueeze(0)
                if reset_mask is not None:
                    targets = targets & reset_mask.unsqueeze(1)
                    velocity_targets = velocity_targets & reset_mask.unsqueeze(1)
                torch.where(velocity_targets, kd, gain[:, :, 0], out=gain[:, :, 0])
                torch.where(targets, -kd, bias[:, :, 2], out=bias[:, :, 2])
            if rows is not None:
                gainprm.index_copy_(0, rows, gain)
                biasprm.index_copy_(0, rows, bias)
            stale_mirrors.update(("actuator_gainprm", "actuator_biasprm"))

        self._host_transition(
            "reset_randomization.mirrors",
            partial(self._dr_mirror_stale.update, frozenset(stale_mirrors)),
        )
        if refresh == 0:
            return
        self._refresh_derived_constants(
            refresh, restore=False, reset_mask_device=reset_mask_device
        )

    def _apply_device_reset_host_fallback(
        self,
        rows: np.ndarray,
        randomization: TensorResetRandomizationPayload,
    ) -> None:
        """Apply one validated device payload through the private host model boundary."""
        import torch

        host_values = reset_payload_to_host_dict(randomization)
        host_payload = TensorResetRandomizationPayload(
            **{name: torch.as_tensor(values) for name, values in host_values.items()}
        )
        updates = self._prepare_reset_randomization(rows, host_payload)
        self._apply_model_updates(updates)

    def _apply_masked_device_reset_host_fallback(
        self,
        reset_mask: Any,
        randomization: TensorResetRandomizationPayload,
    ) -> None:
        """Compact a full-width device payload before the geom-size host fallback."""
        import torch

        rows = np.flatnonzero(reset_mask.detach().cpu().numpy())
        if rows.size == 0:
            return
        row_ids = torch.as_tensor(rows, dtype=torch.int64, device=reset_mask.device)
        selected = TensorResetRandomizationPayload(
            **{
                name: (
                    getattr(randomization, name)
                    if name in ACTUATOR_GAIN_MASK_FIELDS
                    else getattr(randomization, name).index_select(0, row_ids)
                )
                for name in randomization.requested_fields()
            }
        )
        self._apply_device_reset_host_fallback(rows, selected)

    def _prepare_reset_randomization(
        self,
        rows: np.ndarray,
        randomization: TensorResetRandomizationPayload | None,
    ) -> ModelUpdates:
        """Own and validate all model writes without touching host/device state.

        The public payload is torch-first; CPU tensors are materialized to
        NumPy at this private boundary through :mod:`unisim.dr._host`. Device
        payloads containing ``geom_size`` are converted by the backend before
        reaching this preparation step.
        """
        if randomization is None:
            return ModelUpdates()
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError("randomization must be a TensorResetRandomizationPayload or None")
        # A device-side scatter may have left host mirrors stale; refresh them
        # before any composition below reads `_dr_*` rows.
        for name in tuple(getattr(self, "_dr_mirror_stale", ())):
            self._require_fresh_dr_mirror(name)
        if randomization.is_empty():
            return ModelUpdates()
        unsupported = self.get_dr_capabilities().get_unsupported_reset_terms(
            randomization.requested_terms()
        )
        if unsupported:
            raise NotImplementedError(f"mjwarp does not support reset terms: {sorted(unsupported)}")
        validate_tensor_reset_payload(randomization, device="cpu", allow_actuator_gain_masks=True)
        host_values = reset_payload_to_host_dict(randomization)
        num_reset = rows.size
        staged: dict[str, np.ndarray] = {}
        for name, tail in (
            ("gravity", (3,)),
            ("body_mass", (self._nbody,)),
            ("body_ipos", (self._nbody, 3)),
            ("body_iquat", (self._nbody, 4)),
            ("body_inertia", (self._nbody, 3)),
            ("dof_armature", (self._nv,)),
            ("geom_friction", (int(self._cpu_model.ngeom), 3)),
        ):
            value = host_values.get(name)
            if value is not None:
                staged[name] = self._coerce_dr_field(name, value, num_reset, tail)
        base_mass_delta = host_values.get("base_mass_delta")
        if base_mass_delta is not None:
            base_id = self._require_dr_base_body("base_mass_delta")
            delta = float_values("base_mass_delta", base_mass_delta, (num_reset,))
            if "body_mass" not in staged:
                # Only the base component uses immutable defaults; preserve
                # previously randomized values of other bodies in selected rows.
                staged["body_mass"] = self._dr_body_mass[rows].copy()
                staged["body_mass"][:, base_id] = self._reset_field_defaults["body_mass"][
                    self._reset_default_assignment[rows], base_id
                ]
            with np.errstate(over="ignore", invalid="ignore"):
                staged["body_mass"][:, base_id] += delta
        base_com_offset = host_values.get("base_com_offset")
        if base_com_offset is not None:
            base_id = self._require_dr_base_body("base_com_offset")
            offset = float_values("base_com_offset", base_com_offset, (num_reset, 3))
            if "body_ipos" not in staged:
                staged["body_ipos"] = self._dr_body_ipos[rows].copy()
                staged["body_ipos"][:, base_id] = self._reset_field_defaults["body_ipos"][
                    self._reset_default_assignment[rows], base_id
                ]
            with np.errstate(over="ignore", invalid="ignore"):
                staged["body_ipos"][:, base_id] += offset
        staged.update(self._validate_extended_randomization(rows, host_values))
        if "geom_size" in staged:
            require_pinned_render_sizes(self._render_pinned_sizes, staged["geom_size"])
        for name, values in staged.items():
            if not np.isfinite(values).all():
                raise ValueError(f"computed {name} must be finite")
            if name in {
                "body_mass",
                "body_inertia",
                "dof_armature",
                "geom_friction",
                "geom_size",
                "dof_damping",
                "dof_frictionloss",
            } and np.any(values < 0):
                raise ValueError(f"computed {name} must be non-negative")
            if name == "body_iquat" and not np.allclose(
                np.linalg.norm(values, axis=-1), 1.0, rtol=0.0, atol=1e-5
            ):
                raise ValueError("body_iquat requires unit wxyz quaternions")
        fields = {}
        for name, values in staged.items():
            fields[name] = getattr(self, f"_dr_{name}").copy()
            fields[name][rows] = values
        refresh = (
            2
            if set(staged) & {"body_mass", "body_ipos", "body_iquat"}
            else (1 if set(staged) & {"body_inertia", "dof_armature"} else 0)
        )
        actuator_fields = {}
        position, velocity = self._reset_servo_actuator_masks()
        kp_value = host_values.get("kp")
        if kp_value is not None:
            kp = self._coerce_dr_field("kp", kp_value, num_reset, (self._nu,))
            targets = resolve_actuator_gain_target_mask(
                "kp",
                host_values.get("kp_mask"),
                position=position,
                velocity=velocity,
            )
            if np.any(targets):
                actuator_fields["actuator_gainprm"] = self._dr_actuator_gainprm.copy()
                actuator_fields["actuator_biasprm"] = self._dr_actuator_biasprm.copy()
                ids = np.flatnonzero(targets)
                actuator_fields["actuator_gainprm"][rows[:, None], ids[None, :], 0] = kp[:, targets]
                actuator_fields["actuator_biasprm"][rows[:, None], ids[None, :], 1] = -kp[
                    :, targets
                ]
        kd_value = host_values.get("kd")
        if kd_value is not None:
            kd = self._coerce_dr_field("kd", kd_value, num_reset, (self._nu,))
            targets = resolve_actuator_gain_target_mask(
                "kd",
                host_values.get("kd_mask"),
                position=position,
                velocity=velocity,
            )
            if np.any(targets):
                if "actuator_biasprm" not in actuator_fields:
                    actuator_fields["actuator_biasprm"] = self._dr_actuator_biasprm.copy()
                ids = np.flatnonzero(targets)
                actuator_fields["actuator_biasprm"][rows[:, None], ids[None, :], 2] = -kd[
                    :, targets
                ]
            velocity_targets = targets & velocity
            if np.any(velocity_targets):
                if "actuator_gainprm" not in actuator_fields:
                    actuator_fields["actuator_gainprm"] = self._dr_actuator_gainprm.copy()
                ids = np.flatnonzero(velocity_targets)
                actuator_fields["actuator_gainprm"][rows[:, None], ids[None, :], 0] = kd[
                    :, velocity_targets
                ]
        return ModelUpdates(fields, refresh, actuator_fields)

    # ------------------------------------------------------------------ #
    # Interval domain randomization                                       #
    # ------------------------------------------------------------------ #

    _interval_term_handler_cache: dict[str, Callable[[IntervalTermOp], None]] | None = None

    @staticmethod
    def _interval_value_is_device(value: Any) -> bool:
        device = getattr(value, "device", None)
        return device is not None and device.type != "cpu"

    def _require_step_receipt_awaited(self, operation: str) -> None:
        """Fail closed while the newest tensor step receipt is still ungated.

        Device interval staging is ordered after that step either way, because
        it is issued on the backend execution stream.  The gate is the
        producer's contract: an interval term perturbs the step boundary its
        producer sampled from, and the producer has not observed that boundary
        until the receipt passed ``wait_before_read()``.  Both read gates
        release it, and so does a backend device-wide barrier, after which
        nothing is running.
        """
        if self._pending_step_sequence is None:
            return
        raise RuntimeError(
            f"mjwarp {operation} requires the previous tensor step receipt to be awaited"
        )

    def apply_interval_randomization(self, plan: IntervalRandomizationPlan) -> None:
        if plan.is_empty():
            return
        self._reject_wrench_write_inside_pre_step_control("apply_interval_randomization")
        ops = plan.iter_ops()
        has_wrapped_device_payload = any(
            isinstance(op.payload, TensorIntervalPayload) for op in ops
        )
        if has_wrapped_device_payload:
            if len(ops) != 1:
                raise NotImplementedError(
                    "a mjwarp device interval plan must contain exactly one device payload"
                )
            super().apply_interval_randomization(plan)
            return
        has_device_payload = any(
            self._interval_value_is_device(op.payload)
            or self._interval_value_is_device(op.body_ids)
            for op in ops
        )
        if has_device_payload:
            if self._xfrc_pending:
                raise NotImplementedError(
                    "mixing host and device-resident interval wrenches is unsupported"
                )
            self._require_step_receipt_awaited("device interval randomization")
            self._device_xfrc_pending = False
            super().apply_interval_randomization(plan)
            return
        if self._device_xfrc_pending:
            raise NotImplementedError(
                "mixing device-resident and host interval wrenches is unsupported"
            )
        # No plan-level host-cache publication: every host handler that reads
        # state publishes it on entry, and the velocity-delta handler writes
        # device rows directly.  A device-resident tensor step leaves the cache
        # stale on every tick, so an unconditional publication here would pay a
        # full state download for plans that never read host state.
        # A non-empty plan starts from zero one-shot staging, matching the
        # MuJoCo backend: ops within one plan accumulate, while a later plan
        # replaces anything a previous plan staged before it was consumed.
        # Resident body-force control composes later at the step boundary.
        self._xfrc_staging.fill(0.0)
        self._xfrc_pending = False
        super().apply_interval_randomization(plan)

    def _interval_term_handlers(self) -> dict[str, Callable[[IntervalTermOp], None]]:
        if self._interval_term_handler_cache is None:
            self._interval_term_handler_cache = {
                INTERVAL_TERM_PUSH: lambda op: self.push_robots(
                    cast(TensorIntervalPayload, op.payload)
                ),
                INTERVAL_TERM_BODY_FORCE: lambda op: self._apply_interval_body_wrench(
                    op, torque=False
                ),
                INTERVAL_TERM_BODY_TORQUE: lambda op: self._apply_interval_body_wrench(
                    op, torque=True
                ),
                INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA: (
                    lambda op: self._apply_interval_root_velocity_delta(op, angular=False)
                ),
                INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA: (
                    lambda op: self._apply_interval_root_velocity_delta(op, angular=True)
                ),
            }
        return self._interval_term_handler_cache

    def push_robots(self, force_range: TensorIntervalPayload) -> None:
        """Stage caller-owned device push forces for the next tensor step.

        The producer owns random generation on the backend Torch device. This
        boundary receives final full-width forces, validates them on their
        device, and scatters directly into the live ``xfrc_applied`` field; it
        does not sample on the host, publish the host cache, or mutate the host
        wrench mirror.
        """
        self._reject_wrench_write_inside_pre_step_control("push_robots")
        if self._push_body_id is None:
            raise NotImplementedError(
                "mjwarp interval push requires base_name or push_body_name to identify "
                "a push target body"
            )
        self._require_step_receipt_awaited("device push")
        if self._xfrc_pending:
            raise NotImplementedError(
                "mixing host and device-resident interval wrenches is unsupported"
            )
        if not isinstance(force_range, TensorIntervalPayload):
            raise TypeError("mjwarp interval push requires a device-resident TensorIntervalPayload")
        sampled = self._validate_torch_operand(
            "push_force",
            force_range.push_force,
            shape=(self._num_envs, 3),
        )
        # Start a new one-shot plan from persistent body-force control so push
        # terms compose with it without aliasing its persistent storage.
        with self._torch_execution_context(sampled.device):
            xfrc = self._stable_device_xfrc_view()
            self._upload_persistent_body_force()
            xfrc[:, self._push_body_id, 0:3].add_(sampled)
        self._device_xfrc_pending = True

    def _validate_device_interval_body_ids(self, body_ids: Any) -> Any:
        import torch

        if not isinstance(body_ids, torch.Tensor):
            raise TypeError("mjwarp device interval body_ids must be a torch.Tensor")
        if body_ids.ndim != 1:
            raise ValueError("mjwarp device interval body_ids must be a 1-D tensor")
        if body_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("mjwarp device interval body_ids must have integer dtype")
        ids = self._validate_torch_operand(
            "body_ids",
            body_ids,
            shape=(int(body_ids.shape[0]),),
            dtype_name=str(body_ids.dtype),
            check_finite=False,
        )
        if ids.numel() and bool(((ids < 0) | (ids >= self._nbody)).any()):
            raise ValueError(f"mjwarp interval body_ids must be in [0, {self._nbody})")
        return ids.to(dtype=torch.int64)

    def _apply_interval_body_wrench(self, op: IntervalTermOp, *, torque: bool) -> None:
        body_ids = require_op_body_ids(op)
        if self._interval_value_is_device(op.payload):
            self._apply_device_body_wrench(body_ids, op.payload, torque=torque)
            return
        host_body_ids = interval_payload_to_host(body_ids)
        host_values = interval_payload_to_host(op.payload)
        if torque:
            self._apply_body_torque(host_body_ids, host_values)
        else:
            self.apply_body_force(host_body_ids, host_values)

    def _apply_device_body_wrench(self, body_ids: Any, values: Any, *, torque: bool) -> None:
        ids = self._validate_device_interval_body_ids(body_ids)
        name = "body_torque" if torque else "body_force"
        wrench = self._validate_torch_operand(
            name,
            values,
            shape=(self._num_envs, int(ids.shape[0]), 3),
        )
        channel = slice(3, 6) if torque else slice(0, 3)
        # A plan may contain force and torque terms. The first device wrench
        # term initializes the one-shot channel from persistent control; later
        # terms accumulate into it.
        with self._torch_execution_context(wrench.device):
            if not self._device_xfrc_pending:
                self._upload_persistent_body_force()
            self._stable_device_xfrc_view()[:, :, channel].index_add_(1, ids, wrench)
            self._device_xfrc_pending = True

    def apply_body_force(
        self,
        body_ids: np.ndarray,
        force: np.ndarray,
        torque: np.ndarray | None = None,
    ) -> None:
        """Accumulate a world-frame wrench on the staged ``xfrc_applied`` rows.

        The force acts at each target body's center of mass and the torque is
        about that center, matching MuJoCo ``xfrc_applied`` semantics.  The
        staged wrench applies to every substep of the next ``step()`` call and
        is cleared after it; repeated calls accumulate until consumed.
        """
        self._reject_wrench_write_inside_pre_step_control("apply_body_force")
        # Only the host wrench staging buffer is written here; it is uploaded
        # by the next step, so no host-cache publication is required.
        body_ids_np = np.asarray(body_ids, dtype=np.intp).reshape(-1)
        if np.any(body_ids_np < 0) or np.any(body_ids_np >= self._nbody):
            raise ValueError(f"body_ids must be in [0, {self._nbody}), got {body_ids_np}")
        force_np = np.asarray(force, dtype=np.float32)
        expected_shape = (self._num_envs, body_ids_np.size, 3)
        if force_np.shape != expected_shape:
            raise ValueError(f"body force must have shape {expected_shape}, got {force_np.shape}")
        if not np.isfinite(force_np).all():
            raise ValueError("body force contains NaN or Inf")
        torque_np = None
        if torque is not None:
            torque_np = np.asarray(torque, dtype=np.float32)
            if torque_np.shape != expected_shape:
                raise ValueError(
                    f"body torque must have shape {expected_shape}, got {torque_np.shape}"
                )
            if not np.isfinite(torque_np).all():
                raise ValueError("body torque contains NaN or Inf")
        for body_offset, body_id in enumerate(body_ids_np):
            self._xfrc_staging[:, int(body_id), 0:3] += force_np[:, body_offset, :]
            if torque_np is not None:
                self._xfrc_staging[:, int(body_id), 3:6] += torque_np[:, body_offset, :]
        self._xfrc_pending = True

    def _apply_body_torque(self, body_ids: np.ndarray, torque: np.ndarray) -> None:
        """Accumulate a torque-only wrench through the shared staging buffer."""
        zero_force = np.zeros((self._num_envs, len(body_ids), 3), dtype=np.float32)
        self.apply_body_force(body_ids, zero_force, torque=torque)

    def _apply_interval_root_velocity_delta(self, op: IntervalTermOp, *, angular: bool) -> None:
        body_ids = require_op_body_ids(op)
        if self._interval_value_is_device(op.payload):
            self._apply_device_body_velocity_delta(body_ids, op.payload, angular=angular)
            return
        host_body_ids = interval_payload_to_host(body_ids)
        host_values = interval_payload_to_host(op.payload)
        if angular:
            self._apply_body_angular_velocity_delta(host_body_ids, host_values)
        else:
            self._apply_body_linear_velocity_delta(host_body_ids, host_values)

    def _apply_device_body_velocity_delta(
        self, body_ids: Any, velocity_delta: Any, *, angular: bool
    ) -> None:
        resolved = self._interval_root_velocity_qvel_ids
        if resolved is None:
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation requires base_name to identify "
                "a body with exactly one free joint"
            )
        ids = self._validate_device_interval_body_ids(body_ids)
        if ids.numel() != 1 or bool((ids != self._base_body_id).any()):
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation only supports the configured "
                f"free root body {self._base_name!r} (id={self._base_body_id})"
            )
        label = "angular" if angular else "linear"
        delta = self._validate_torch_operand(
            f"body_{label}_velocity_delta",
            velocity_delta,
            shape=(self._num_envs, 1, 3),
        )
        qvel_ids, quat_qpos_ids = resolved
        import torch

        # The read-modify-write and the forward replay must share the backend
        # execution stream, the stream that ran the preceding step: on a
        # caller-owned stream the write would be ordered after that step, but
        # the Warp forward launched next would not be ordered after the write.
        with self._torch_execution_context(delta.device):
            qvel = self._stable_tensor_field_view("qvel")
            columns = torch.as_tensor(
                qvel_ids[3:6] if angular else qvel_ids[:3],
                dtype=torch.int64,
                device=qvel.device,
            )
            values = delta[:, 0, :]
            if angular:
                from unisim.utils import math as tensor_math

                quat_columns = torch.as_tensor(quat_qpos_ids, dtype=torch.int64, device=qvel.device)
                quat = self._stable_tensor_field_view("qpos")[:, quat_columns]
                values = tensor_math.quat_apply_inverse(quat, values)
            qvel[:, columns] += values
            self._execute_device_forward()
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._host_cache_stale = True

    def _apply_body_linear_velocity_delta(
        self,
        body_ids: np.ndarray,
        velocity_delta: np.ndarray,
    ) -> None:
        """Apply a row-selective world-frame velocity kick to the configured free root."""
        resolved = self._interval_root_velocity_qvel_ids
        if resolved is None:
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation requires base_name to identify "
                "a body with exactly one free joint"
            )
        qvel_ids, _ = resolved

        raw_body_ids = np.asarray(body_ids)
        if (
            raw_body_ids.ndim != 1
            or not np.issubdtype(raw_body_ids.dtype, np.integer)
            or np.issubdtype(raw_body_ids.dtype, np.bool_)
        ):
            raise TypeError(
                "mjwarp interval body velocity perturbation body_ids must be a 1-D "
                f"integer array, got shape={raw_body_ids.shape}, dtype={raw_body_ids.dtype}"
            )
        resolved_body_ids = np.asarray(raw_body_ids, dtype=np.int32)
        expected_body_ids = np.asarray([self._base_body_id], dtype=np.int32)
        if not np.array_equal(resolved_body_ids, expected_body_ids):
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation only supports the configured "
                f"free root body {self._base_name!r} (id={self._base_body_id}); "
                f"received body_ids={resolved_body_ids.tolist()}"
            )

        if not isinstance(velocity_delta, np.ndarray):
            raise TypeError(
                "mjwarp interval body velocity perturbation must be an np.ndarray, "
                f"got {type(velocity_delta).__name__}"
            )
        expected_shape = (self._num_envs, 1, 3)
        if velocity_delta.shape != expected_shape:
            raise ValueError(
                "mjwarp interval body velocity perturbation has shape "
                f"{velocity_delta.shape}; expected {expected_shape}"
            )
        if not np.issubdtype(velocity_delta.dtype, np.floating):
            raise TypeError(
                "mjwarp interval body velocity perturbation must have floating dtype, "
                f"got {velocity_delta.dtype}"
            )
        if not np.isfinite(velocity_delta).all():
            raise ValueError("mjwarp interval body velocity perturbation contains NaN or Inf")

        active_rows = np.flatnonzero(np.any(velocity_delta[:, 0, :] != 0.0, axis=1)).astype(
            np.intp,
            copy=False,
        )
        if active_rows.size == 0:
            return

        # Kick the live device rows directly through the stable Torch view.
        # The delta add and the forward replay are stream-ordered after any
        # in-flight physics (the same ordering the step_tensor control upload
        # relies on), so no device-wide synchronize or host state round-trip is
        # needed; host readers publish the refreshed state lazily.
        import torch

        qvel_columns = np.asarray(qvel_ids[:3], dtype=np.intp)
        deltas = velocity_delta[active_rows, 0, :].astype(np.float32)
        qvel_view = self._stable_tensor_field_view("qvel")
        rows_tensor = torch.as_tensor(active_rows, dtype=torch.long, device=qvel_view.device)
        columns_tensor = torch.as_tensor(qvel_columns, dtype=torch.long, device=qvel_view.device)
        qvel_view[rows_tensor[:, None], columns_tensor[None, :]] += torch.as_tensor(
            deltas, device=qvel_view.device
        )
        self._execute_device_forward()
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._host_cache_stale = True

    def _apply_body_angular_velocity_delta(
        self,
        body_ids: np.ndarray,
        velocity_delta: np.ndarray,
    ) -> None:
        """Apply a world-frame angular kick in the free root's body frame."""
        resolved = self._interval_root_velocity_qvel_ids
        if resolved is None:
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation requires base_name to identify "
                "a body with exactly one free joint"
            )
        qvel_ids, quat_qpos_ids = resolved
        raw_body_ids = np.asarray(body_ids)
        if (
            raw_body_ids.ndim != 1
            or not np.issubdtype(raw_body_ids.dtype, np.integer)
            or np.issubdtype(raw_body_ids.dtype, np.bool_)
        ):
            raise TypeError("mjwarp interval angular velocity body_ids must be 1-D integers")
        if not np.array_equal(
            np.asarray(raw_body_ids, dtype=np.int32),
            np.asarray([self._base_body_id], dtype=np.int32),
        ):
            raise NotImplementedError(
                "mjwarp interval body velocity perturbation only supports the configured "
                f"free root body {self._base_name!r} (id={self._base_body_id})"
            )
        if not isinstance(velocity_delta, np.ndarray):
            raise TypeError("mjwarp interval angular velocity perturbation must be an np.ndarray")
        if velocity_delta.shape != (self._num_envs, 1, 3):
            raise ValueError(
                "mjwarp interval angular velocity perturbation must have shape "
                f"{(self._num_envs, 1, 3)}, got {velocity_delta.shape}"
            )
        if not np.issubdtype(velocity_delta.dtype, np.floating):
            raise TypeError("mjwarp interval angular velocity perturbation must be floating")
        if not np.isfinite(velocity_delta).all():
            raise ValueError("mjwarp interval angular velocity perturbation contains NaN or Inf")
        active_rows = np.flatnonzero(np.any(velocity_delta[:, 0, :] != 0.0, axis=1))
        if active_rows.size == 0:
            return

        self._sync_host_cache()
        quat_columns = np.asarray(quat_qpos_ids, dtype=np.intp)
        quat = self._qpos_cache[active_rows[:, None], quat_columns]
        local_delta = np_quat_apply_inverse(quat, velocity_delta[active_rows, 0, :])
        import torch

        qvel = self._stable_tensor_field_view("qvel")
        rows_tensor = torch.as_tensor(active_rows, dtype=torch.int64, device=qvel.device)
        columns = torch.as_tensor(qvel_ids[3:6], dtype=torch.int64, device=qvel.device)
        qvel[rows_tensor[:, None], columns[None, :]] += torch.as_tensor(
            local_delta, dtype=torch.float32, device=qvel.device
        )
        self._execute_device_forward()
        self._kinematics_state_dirty = False
        self._tracked_body_state_dirty = False
        self._host_cache_stale = True

    def materialize(self) -> None:
        self._require_entity_healthy()
        """Resources are fully materialized during the constructor cold path."""

    def get_play_capabilities(self) -> PlayCapabilities:
        return PlayCapabilities(
            supports_physics_state_playback=True,
            supports_debug_overlay=True,
            supports_interactive_debug_overlay=True,
            # ``getattr`` keeps the capability probe safe on instances that
            # have not run the constructor (contract tests use ``__new__``).
            supports_mocap_playback=getattr(self, "_nmocap", 0) > 0,
        )

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: str | PathLike[str] | None,
    ) -> PlayRenderPlan:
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
            raise NotImplementedError(
                "mjwarp playback does not support auto mode; select record or none explicitly."
            )
        if mode == "interactive":
            if play_steps is not None and (isinstance(play_steps, bool) or play_steps <= 0):
                raise ValueError(
                    "mjwarp interactive playback requires positive play_steps or None."
                )
            return PlayRenderPlan(
                mode="interactive",
                headless=False,
                record_video=False,
                num_steps=play_steps,
                output_video=None,
            )
        if isinstance(play_steps, bool) or play_steps is None or int(play_steps) <= 0:
            raise ValueError(
                "mjwarp record playback requires a positive finite training.play_steps value."
            )
        if output_video is None:
            raise ValueError("mjwarp record playback requires an output video path.")
        return PlayRenderPlan(
            mode="record",
            headless=True,
            record_video=True,
            num_steps=int(play_steps),
            output_video=output_video,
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
        return run_mjwarp_playback(
            backend=self,
            env=env,
            initialize=initialize,
            step=step,
            num_steps=num_steps,
            output_video=output_video,
            render_spacing=render_spacing,
            headless=should_run_headless,
            record_video=should_record,
            snapshot_shape=(self._num_envs, self.get_physics_state_layout().state_width),
            frame_state_getter=frame_state_getter,
            camera_kwargs=camera,
            debug_overlay_getter=debug_overlay_getter,
            on_frame=on_frame,
        )

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        """Return the snapshot layout, including the mocap tail when present."""
        return PhysicsStateLayout(nq=self._nq, nv=self._nv, nmocap=self._nmocap)

    def get_physics_state(self) -> np.ndarray:
        self._require_entity_healthy()
        self._sync_host_cache()
        # Layout: [time, qpos, qvel] plus, when the model has mocap bodies,
        # [mocap_pos(nmocap*3), mocap_quat(nmocap*4)] so offline playback can
        # replay mocap-driven geometry (e.g. a mocap palm) at its recorded
        # pose instead of the model defaults.
        nstate = 1 + self._nq + self._nv + 7 * self._nmocap
        state = np.empty((self._num_envs, nstate), dtype=np.float32)
        state[:, 0] = self._time_cache
        state[:, 1 : 1 + self._nq] = self._qpos_cache
        state[:, 1 + self._nq : 1 + self._nq + self._nv] = self._qvel_cache
        if self._nmocap:
            base = 1 + self._nq + self._nv
            state[:, base : base + 3 * self._nmocap] = self._mocap_pos.reshape(self._num_envs, -1)
            state[:, base + 3 * self._nmocap :] = self._mocap_quat.reshape(self._num_envs, -1)
        return state

    def get_playback_mocap_state(self, env_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Return copied mocap pose arrays for detached visual playback."""
        self._require_entity_healthy()
        self._sync_host_cache()
        if env_index < 0 or env_index >= self._num_envs:
            raise IndexError("mjwarp playback environment index is out of range")
        return self._mocap_pos[env_index].copy(), self._mocap_quat[env_index].copy()

    def get_playback_model(self, env_index: int | None = None) -> str:
        self._require_entity_healthy()
        if self._fixed_variant_realization is not None:
            if env_index is None:
                raise ValueError("fixed-variant playback requires an explicit env_index")
            else:
                if isinstance(env_index, bool) or not isinstance(env_index, int):
                    raise TypeError("env_index must be an integer or None")
                if env_index < 0 or env_index >= self._num_envs:
                    raise IndexError(f"env_index must be in [0, {self._num_envs - 1}]")
                index = env_index
            assert self._fixed_variant_plan is not None
            variant_index = int(self._fixed_variant_plan.assignment[index])
            playback_row = int(
                self._fixed_variant_realization.executor_rows(np.asarray([variant_index]))[0]
            )
            return self._fixed_variant_realization.playback_model_files[playback_row]
        if env_index is not None:
            idx = int(env_index)
            if idx < 0 or idx >= self._num_envs:
                raise IndexError(f"env_index must be in [0, {self._num_envs - 1}], got {idx}")
        if not self._playback_model_validated:
            self.scene_visual_model_file = validate_mjwarp_visual_model(
                mujoco=self._mujoco,
                physics_model=self._cpu_model,
                model_file=self.scene_visual_model_file,
            )
            self._playback_model_validated = True
        return self.scene_visual_model_file

    # ------------------------------------------------------------------ #
    # Host getters: cache views only, never direct Warp transfers         #
    # ------------------------------------------------------------------ #

    def _require_free_root(self, operation: str) -> None:
        self._require_entity_healthy()
        if self._root_qpos_dim != 7 or self._root_qvel_dim != 6:
            raise NotImplementedError(
                f"{operation} requires a first free joint; mjwarp host_numpy profile is "
                "currently validated only for floating-base G1 layouts."
            )

    def _host_get_base_pos(self) -> np.ndarray:
        self._sync_host_cache()
        self._require_free_root("get_base_pos")
        return self._qpos_cache[:, 0:3]

    def _host_get_base_quat(self) -> np.ndarray:
        self._sync_host_cache()
        self._require_free_root("get_base_quat")
        return self._qpos_cache[:, 3:7]

    def _host_get_base_lin_vel(self) -> np.ndarray:
        self._sync_host_cache()
        self._require_free_root("get_base_lin_vel")
        return self._qvel_cache[:, 0:3]

    def _host_get_base_ang_vel(self) -> np.ndarray:
        self._sync_host_cache()
        self._require_free_root("get_base_ang_vel")
        return self._qvel_cache[:, 3:6]

    def _unsupported_body_kinematics(self, operation: str) -> NoReturn:
        self._require_entity_healthy()
        raise NotImplementedError(
            f"mjwarp host_numpy profile does not expose {operation}; the G1 host adapter "
            "supports base, dof, and configured sensor cache reads, plus tracked body "
            "kinematics when constructed with body_state_required/add_body_sensors."
        )

    def _host_get_body_pos_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._sync_tracked_body_state()
        mapped = self._mapped_tracked_ids("world-frame body positions", body_ids)
        return self._tracked_pos_w_all[:, mapped, :]

    def _host_get_body_quat_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._sync_tracked_body_state()
        mapped = self._mapped_tracked_ids("world-frame body orientations", body_ids)
        return self._tracked_quat_w_all[:, mapped, :]

    def _host_get_body_pose_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self._sync_tracked_body_state()
        """Gather world-frame body pose for selected environments only."""
        rows = np.asarray(env_ids, dtype=np.intp)
        mapped = self._mapped_tracked_ids("world-frame body poses", body_ids)
        return self._tracked_pos_w_all[rows[:, None], mapped], self._tracked_quat_w_all[
            rows[:, None], mapped
        ]

    def _host_get_body_lin_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._sync_tracked_body_state()
        mapped = self._mapped_tracked_ids("world-frame body linear velocities", body_ids)
        return self._tracked_linvel_w_all[:, mapped, :]

    def _host_get_body_ang_vel_w(self, body_ids: np.ndarray) -> np.ndarray:
        self._sync_tracked_body_state()
        mapped = self._mapped_tracked_ids("world-frame body angular velocities", body_ids)
        return self._tracked_angvel_w_all[:, mapped, :]

    def _host_get_body_lin_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        self._sync_tracked_body_state()
        """Gather world-frame body linear velocity for selected rows."""
        rows = np.asarray(env_ids, dtype=np.intp)
        mapped = self._mapped_tracked_ids("world-frame body linear velocities", body_ids)
        return self._tracked_linvel_w_all[rows[:, None], mapped]

    def _host_get_body_ang_vel_w_rows(
        self, env_ids: np.ndarray, body_ids: np.ndarray
    ) -> np.ndarray:
        self._sync_tracked_body_state()
        """Gather world-frame body angular velocity for selected rows."""
        rows = np.asarray(env_ids, dtype=np.intp)
        mapped = self._mapped_tracked_ids("world-frame body angular velocities", body_ids)
        return self._tracked_angvel_w_all[rows[:, None], mapped]

    def _host_copy_body_state_w(
        self,
        body_ids: np.ndarray,
        out_pos: np.ndarray,
        out_quat: np.ndarray,
        out_lin_vel: np.ndarray,
        out_ang_vel: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._sync_tracked_body_state()
        mapped = self._mapped_tracked_ids("world-frame body state", body_ids)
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

    def _host_read_sensor(self, name: str) -> np.ndarray:
        self._require_entity_healthy()
        virtual = getattr(self, "_tracked_sensor_virtual_slots", {}).get(name)
        if virtual is not None:
            self._sync_tracked_body_state()
            field, slot, _width, _category = virtual
            buffer = {
                "pos_w": self._tracked_pos_w_all,
                "quat_w": self._tracked_quat_w_all,
                "lin_vel_w": self._tracked_linvel_w_all,
                "ang_vel_w": self._tracked_angvel_w_all,
            }[field]
            return buffer[:, slot, :]
        self._sync_host_cache()
        try:
            address, dimension = self._sensor_slots[name]
        except KeyError as exc:
            available = ", ".join(self.get_sensor_names())
            raise ValueError(f"Sensor {name!r} not found; available: {available}") from exc
        return self._sensor_cache[:, address : address + dimension]

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Callable[[], np.ndarray]:
        """Capture numeric host-cache slots for a zero-metadata hot-path view."""
        virtual_slots = getattr(self, "_tracked_sensor_virtual_slots", {})
        from unisim.backend.deformable import parse_derived_deformable_sensor

        if any(parse_derived_deformable_sensor(name) is not None for name in names):
            # Derived deformable sensors live on device; bind them through the
            # tensor reader rather than the host sensor slots.
            import torch

            def read_derived() -> np.ndarray:
                values = [self.get_sensor_view(name) for name in names]
                return torch.cat(values, dim=-1).cpu().numpy()

            return read_derived
        specs: list[tuple[str, Any]] = []
        has_virtual = False
        has_authored = False
        for name in names:
            virtual = virtual_slots.get(name)
            if virtual is not None:
                field, slot, _width, _category = virtual
                specs.append(("virtual", (field, slot)))
                has_virtual = True
            else:
                specs.append(("authored", self._sensor_slots[name]))
                has_authored = True

        def read() -> np.ndarray:
            self._require_entity_healthy()
            if has_virtual:
                self._sync_tracked_body_state()
            elif has_authored:
                self._sync_host_cache()
            host_tables = {
                "pos_w": self._tracked_pos_w_all,
                "quat_w": self._tracked_quat_w_all,
                "lin_vel_w": self._tracked_linvel_w_all,
                "ang_vel_w": self._tracked_angvel_w_all,
            }
            values = [
                host_tables[payload[0]][:, payload[1], :]
                if kind == "virtual"
                else self._sensor_cache[:, payload[0] : payload[0] + payload[1]]
                for kind, payload in specs
            ]
            return np.concatenate(values, axis=1)

        return read
