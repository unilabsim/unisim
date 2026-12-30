"""In-process CUDA-resident MotrixSim backend for single-articulation training.

This adapter is the Motrix counterpart of the MJWarp device-resident lifecycle:
``motrixsim.gpu`` builds a Warp ``SceneModel`` and a batched ``SceneData`` whose
``dof_pos``/``dof_vel``/``actuator_ctrls`` arrays are exposed as zero-copy Torch
views, physics steps on the GPU, and selected reset writes directly into the
device state.  Portable scene fragments are composed through the public MSD
world API before the GPU model is built.  Selected resets also publish link
kinematics, tracked-body views and the kinematics-dependent sensors, and the
device-resident packed reset transaction scatters per-world actuator, link,
joint, gravity and collision parameters in place. Portable entities, fixed
variants and terrain remain unsupported.
"""

from __future__ import annotations

import gc
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from unisim.dr.interval import IntervalTermOp, require_op_body_ids
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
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
    RESET_TERM_KD,
    RESET_TERM_KP,
    DomainRandomizationCapabilities,
    TensorIntervalPayload,
    TensorResetRandomizationPayload,
    _validate_reset_term,
    validate_tensor_reset_payload,
)
from unisim.scene import (
    SceneCfg,
    require_scene_composition_support,
    resolve_scene_fragment_path,
)

from ..base import (
    CameraCfg,
    PhysicsStateLayout,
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
    TrackedBodyStateViews,
    normalize_play_render_mode,
    unsupported_debug_overlay_error,
)
from ..graph_capture import (
    DeviceVerdicts,
    ExternalGraphCapture,
    GraphCaptureError,
    capture_scope_active,
    closing_capture,
    release_parked,
    warp_stream_from_torch,
)
from ..motrix.playback import run_motrix_playback
from ..motrix.reset_writes import contact_columns, valid_contact_rows
from .dependencies import load_motrix_gpu_dependencies
from .playback import MotrixGpuPlaybackRenderer

_SUPPORTED_STATE_FIELDS = frozenset(
    {"qpos", "qvel", "ctrl", "time", "xpos", "xquat", "lin_vel_w", "ang_vel_w"}
)


@contextmanager
def _suspend_gc() -> Iterator[None]:
    """Pause cyclic GC across CUDA graph capture so no finalizer runs mid-capture."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


# Link and collider term support depends on the materialized scene.
_BASE_SUPPORTED_RESET_TERMS = frozenset({RESET_TERM_KP, RESET_TERM_KD})
_DOF_TERMS = (RESET_TERM_DOF_ARMATURE, RESET_TERM_DOF_DAMPING, RESET_TERM_DOF_FRICTIONLOSS)
_CONTACT_TERMS = (RESET_TERM_GEOM_SOLREF, RESET_TERM_GEOM_SOLIMP)
_RBI_STRIDE = 13  # mass + h (vec3) + inertia (mat33), matching the engine layout.
_SPATIAL_INERTIA_STRIDE = 36  # 6x6 row-major float matrix.
# Mirror the CPU adapter's reviewed solver budget.
_DEFAULT_MAX_ITERATIONS = 3
# Public tracked-body sensor contract shared with the other device-resident
# adapters: ``track_<field>_w_<body>`` names published from one stable block per
# field.  MotrixSim stores link quaternions as xyzw, so the public ``quat_w``
# block is permuted to the MuJoCo-derived ``wxyz`` layout.
_TRACKED_SENSOR_LAYOUT: tuple[tuple[str, str, int, bool], ...] = (
    ("track_pos_w_", "pos_w", 3, False),
    ("track_quat_w_", "quat_w", 4, True),
    ("track_linvel_w_", "lin_vel_w", 3, False),
    ("track_angvel_w_", "ang_vel_w", 3, False),
)
_TRACKED_GETTERS: dict[str, str] = {
    "pos_w": "get_position",
    "quat_w": "get_rotation",
    "lin_vel_w": "get_linear_velocity",
    "ang_vel_w": "get_angular_velocity",
}


def _collect_sensor_declarations(
    model_file: str,
    fragment_files: Sequence[str] = (),
) -> tuple[tuple[str, ...], dict[str, tuple[str, str]], tuple[str, ...]]:
    """Collect named ``<sensor>`` declarations from the composed scene.

    The GPU model exposes no sensor-name list, so the adapter rebuilds it from
    the source files (following ``<include>`` and portable fragments) on the
    cold path.  The result is validated against the runtime's addressable name
    table before use.  Geom-pair ``<contact data="found">`` declarations are
    returned separately because the runtime exposes them through the row-local
    contact query rather than ``get_sensor_value``.
    """
    names: list[str] = []
    declared_names: set[str] = set()
    contacts: dict[str, tuple[str, str]] = {}
    frame_quats: list[str] = []
    visited: set[Path] = set()

    def walk(path: Path, element: ET.Element) -> None:
        for child in element:
            if child.tag == "include":
                target = (path.parent / str(child.get("file"))).resolve()
                if target in visited:
                    raise ValueError(f"cyclic MJCF include in sensor scan: {target}")
                visited.add(target)
                walk(target, ET.parse(target).getroot())
            elif child.tag == "sensor":
                for declaration in child:
                    name = declaration.get("name")
                    if not name:
                        continue
                    if name in declared_names:
                        raise ValueError(
                            f"composed Motrix scene contains duplicate sensor name {name!r}"
                        )
                    declared_names.add(name)
                    names.append(name)
                    if declaration.tag == "framequat":
                        frame_quats.append(name)
                    if declaration.tag == "contact" and declaration.get("data") == "found":
                        geom1 = declaration.get("geom1")
                        geom2 = declaration.get("geom2")
                        if geom1 and geom2:
                            contacts[name] = (geom1, geom2)
            else:
                walk(path, child)

    root = Path(model_file).resolve()
    visited.add(root)
    walk(root, ET.parse(root).getroot())
    for fragment_file in fragment_files:
        fragment = resolve_scene_fragment_path(fragment_file, root)
        if fragment in visited:
            continue
        visited.add(fragment)
        walk(fragment, ET.parse(fragment).getroot())
    return tuple(names), contacts, tuple(frame_quats)


def _interval_value_to_numpy(value: Any) -> np.ndarray:
    """Convert a torch-first interval payload value to a host NumPy array."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").numpy()
    if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
        return np.asarray(value)
    raise NotImplementedError(
        f"motrix_gpu interval handlers require a Torch tensor payload; got {type(value).__name__}"
    )


class MotrixGpuBackend(SimBackend):
    """CUDA-resident MotrixSim backend with a narrow device tensor lifecycle."""

    backend_type = "motrix_gpu"

    def __init__(
        self,
        scene: SceneCfg,
        num_envs: int = 1,
        sim_dt: float = 0.01,
        *,
        base_name: str | None = None,
        max_iterations: int | None = None,
        max_contacts: int | None = None,
        max_contact_constraints: int | None = None,
        max_convexhull_pairs: int | None = None,
        device: str | None = None,
    ) -> None:
        if not isinstance(scene, SceneCfg):
            raise TypeError("motrix_gpu requires a SceneCfg")
        require_scene_composition_support(scene, self.backend_type)
        if not scene.model_file:
            raise ValueError("motrix_gpu requires SceneCfg(model_file=...)")
        if scene.entity_assets or scene.fixed_variant_plan is not None or scene.terrain is not None:
            raise NotImplementedError(
                "motrix_gpu does not yet support portable entities, fixed variants, or terrain"
            )
        if isinstance(num_envs, bool) or int(num_envs) < 1:
            raise ValueError("num_envs must be a positive integer")
        if not float(sim_dt) > 0.0:
            raise ValueError("sim_dt must be positive")
        if max_iterations is not None and (
            isinstance(max_iterations, bool) or int(max_iterations) <= 0
        ):
            raise ValueError(
                f"max_iterations must be a positive integer or None, got {max_iterations!r}"
            )
        if max_convexhull_pairs is not None and (
            isinstance(max_convexhull_pairs, bool)
            or not isinstance(max_convexhull_pairs, int)
            or max_convexhull_pairs < 0
        ):
            raise ValueError(
                "max_convexhull_pairs must be a non-negative integer or None, "
                f"got {max_convexhull_pairs!r}"
            )

        self._num_envs = int(num_envs)
        self._sim_dt = float(sim_dt)
        self._closed = False
        self._state_torch_views: dict[str, Any] = {}
        self._struct_flat_views: dict[str, Any] = {}
        self._pre_step_control_fn = None
        self._pre_step_control_active = False
        self._qpos_public: Any = None
        self._renderer: MotrixGpuPlaybackRenderer | None = None
        self._external_capture: ExternalGraphCapture | None = None
        self._supported_reset_terms: set[str] = set(_BASE_SUPPORTED_RESET_TERMS)
        self._interval_handler_cache: dict[str, Callable[[IntervalTermOp], None]] | None = None

        options = {}
        for name, value in (
            ("max_contacts", max_contacts),
            ("max_contact_constraints", max_contact_constraints),
        ):
            if value is not None:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{name} must be a positive integer or None, got {value!r}")
                options[name] = value

        self._deps = load_motrix_gpu_dependencies()
        import torch

        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise RuntimeError("motrix_gpu requires NVIDIA CUDA and a CUDA-enabled PyTorch build")
        selected = torch.device("cuda" if device is None else device)
        if selected.type != "cuda":
            raise ValueError(f"motrix_gpu requires a CUDA device, got {selected}")
        if selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        self._device = selected
        self._warp_device = self._deps.warp.get_device(str(selected))
        self._warp_stream = self._deps.warp.Stream(self._warp_device)
        self._torch_stream = torch.cuda.ExternalStream(self._warp_stream.cuda_stream, selected)
        self._caller_ready = torch.cuda.Event()
        self._engine_ready = torch.cuda.Event()
        with torch.cuda.device(selected), self._warp_execution():
            self._time = torch.zeros(self._num_envs, dtype=torch.float32, device=selected)
            self._initialize(scene, base_name, max_iterations, max_convexhull_pairs, options)

    def _initialize(
        self,
        scene: SceneCfg,
        base_name: str | None,
        max_iterations: int | None,
        max_convexhull_pairs: int | None,
        options: dict[str, int],
    ) -> None:
        import torch

        self._scene_world: Any = None
        if scene.fragment_files:
            from ..motrix.scene import materialize_scene_with_full_sensor_inventory

            cmodel, _, self._scene_world = materialize_scene_with_full_sensor_inventory(
                model_file=scene.model_file,
                fragment_files=scene.fragment_files,
            )
            self._model: Any = self._deps.mgpu.SceneModel.from_cmodel(cmodel, **options)
        else:
            self._model = self._deps.mgpu.load_model(scene.model_file, **options)
        if max_convexhull_pairs is not None:
            self._model.options.max_convexhull_pairs = max_convexhull_pairs
        self._nq = int(self._model.num_dof_pos)
        self._nv = int(self._model.num_dof_vel)
        self._nu = int(self._model.num_actuators)
        # Match the MJWarp adapter: the public ``sim_dt`` is authoritative and
        # overrides the MJCF ``<option timestep>`` (Warp reads ``options.timestep``).
        self._model.options.timestep = self._sim_dt
        self._model.options.max_iterations = int(
            _DEFAULT_MAX_ITERATIONS if max_iterations is None else max_iterations
        )
        self._data: Any = self._deps.mgpu.SceneData(self._model, batch=self._num_envs)
        # Publish the compiled default kinematics so cold-path tracked-body
        # reads report the default pose instead of an all-zero buffer.  Named
        # sensors are produced by the physics step and stay zero until the
        # first ``step_tensor`` call.
        self._refresh_high_level()
        self._ctrl_range = self._read_ctrl_range()
        self._gravity = np.asarray(self._model.options.gravity, dtype=np.float64).reshape(3)
        self._scene_model_file = scene.model_file
        # The GPU engine reports unnamed entities as ``None``; the backend-neutral
        # namespace uses the empty string (matching the CPU ``motrix`` adapter).
        self._link_names = tuple(
            "" if name is None else str(name) for name in getattr(self._model, "link_names", ())
        )
        self._geom_names = tuple(
            "" if name is None else str(name) for name in self._model.geom_names
        )
        # The shared Manager contract always passes the scene entity's root body
        # name. MotrixSim GPU derives its root layout from the leading free
        # joint, so the value is validated as an entity-contract sanity check
        # and otherwise unused.
        if base_name is not None and base_name not in self._link_names:
            raise KeyError(f"motrix_gpu base_name {base_name!r} is not a link in the scene")
        self._base_name = base_name
        self._actuator_names = tuple(
            "" if name is None else str(name) for name in self._model.actuator_names
        )
        joint_pos_nums = np.asarray(
            getattr(self._model, "joint_dof_pos_nums", ()), dtype=np.intp
        ).reshape(-1)
        joint_vel_nums = np.asarray(
            getattr(self._model, "joint_dof_vel_nums", ()), dtype=np.intp
        ).reshape(-1)
        self._joint_qpos_offset = self._nq - int(joint_pos_nums.sum())
        self._joint_qvel_offset = self._nv - int(joint_vel_nums.sum())
        (
            self._sensor_names,
            contact_declarations,
            frame_quat_sensor_names,
        ) = _collect_sensor_declarations(scene.model_file, scene.fragment_files)
        self._frame_quat_sensor_names = frozenset(frame_quat_sensor_names)
        self._frame_quat_raw_views: dict[str, Any] = {}
        self._frame_quat_public_views: dict[str, Any] = {}
        self._frame_quat_permutations: dict[Any, Any] = {}
        self._contact_sensor_names = tuple(contact_declarations)
        self._contact_sensor_slots = {
            name: slot for slot, name in enumerate(self._contact_sensor_names)
        }
        self._contact_pairs_np = self._resolve_contact_pairs(contact_declarations)
        self._contact_pairs: Any = None
        self._contact_results: Any = None
        self._sensor_torch_views: dict[str, Any] = {}
        self._tracked_body_names = self._link_names
        self._tracked_body_slots = {
            name: index for index, name in enumerate(self._tracked_body_names) if name
        }
        self._tracked_sensor_slots = {
            f"{prefix}{name}": (field, int(width), index)
            for prefix, field, width, _wxyz in _TRACKED_SENSOR_LAYOUT
            for index, name in enumerate(self._tracked_body_names)
            if name
        }
        self._tracked_sensor_names = tuple(self._tracked_sensor_slots)
        self._published_sensor_names = self._sensor_names + self._tracked_sensor_names
        self._tracked_buffers: dict[str, Any] = {}
        self._tracked_subset_buffers: dict[tuple[str, ...], tuple[Any, TrackedBodyStateViews]] = {}
        self._tracked_field_views: dict[str, dict[int, Any]] = {}
        # Batched tracked-sensor republish caches (resolved on first use).
        self._tracked_packed: dict[str, Any] | None = None
        self._tracked_column_indices: Any = None
        self._tracked_quat_stage: Any = None
        self._tracked_wxyz_perm: Any = None
        self._public_column_index: Any = None
        self._public_source_index: Any = None
        self._engine_source_index: Any = None
        # Hot-path caches: the engine's addressable sensor-name table and the
        # inventory verification are immutable after model build, and
        # tracked-body column tensors are requested with a fixed name set per
        # read plan. Rebuilding any of these per ``get_sensor_view`` call
        # dominated the collector's host time (py-spy: ~30% of samples).
        self._native_sensor_name_cache: frozenset[str] | None = None
        self._reset_verdicts = DeviceVerdicts()
        self._reset_verdicts.ensure(
            "state", device=self._device, message="motrix_gpu reset state must be finite"
        )
        self._link_inertia_indices: tuple[Any, ...] | None = None
        self._eye3: Any = None
        self._sensor_inventory_verified = False
        self._tracked_body_column_cache: dict[tuple[str, ...], Any] = {}
        self._joint_actuator_slots = self._read_joint_actuator_slots()
        self._initialize_gain_views()
        (
            self._quat_columns,
            self._quat_public_sources,
            self._quat_engine_sources,
        ) = self._read_root_quaternion_slices()
        self._capture_import_report()
        self._initialize_override_support()
        self._initialize_reset_tables()
        self._link_wrenches: Any = self._deps.warp.to_torch(self._data.link_wrenches)
        self._step_result: Any = self._deps.warp.to_torch(self._data.step_result)
        self._step_errors: Any = torch.zeros_like(self._step_result)
        for name in ("step", "wrench"):
            self._reset_verdicts.ensure(name, device=self._device, message=name)
        qpos_device = self._field_view("qpos").device
        for term in sorted(self._supported_reset_terms):
            self._reset_verdicts.ensure(
                term,
                device=qpos_device,
                message=f"motrix_gpu device reset term {term!r} must be finite",
            )
        if RESET_TERM_BODY_IPOS in self._supported_reset_terms:
            self._prepare_link_inertia_indices(qpos_device, torch)
        self._publish_public_qpos()
        self._refresh_tracked_sensors()
        self._refresh_contact_sensors()

    # ------------------------------------------------------------------ #
    # Cold metadata                                                       #
    # ------------------------------------------------------------------ #

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> Any:
        """Return the backend-owned Warp model, never a CPU adapter model."""
        return self._model

    @property
    def num_actuators(self) -> int:
        return self._nu

    @property
    def num_dof_vel(self) -> int:
        return self._nv

    def get_actuator_ctrl_range(self) -> np.ndarray:
        return self._ctrl_range.copy()

    def get_init_qvel(self) -> np.ndarray:
        return np.zeros((self._nv,), dtype=np.float32)

    def get_keyframe_qpos(self, name: str) -> np.ndarray:
        keyframe = self._find_keyframe(name)
        qpos = np.array(np.asarray(keyframe.dof_pos, dtype=np.float32), copy=True)
        permutation = self._root_quaternion_permutation()
        if permutation is not None:
            columns, public_sources, _ = permutation
            qpos[list(columns)] = qpos[list(public_sources)]
        return qpos

    def get_body_ids(self, names: Sequence[str]) -> np.ndarray:
        ids = []
        for name in names:
            # MotrixSim's ``body`` space holds only the articulation root; the
            # backend-neutral body/link namespace is the link space, matching
            # the CPU ``motrix`` adapter.
            index = self._model.get_link_index(name)
            if index is None or int(index) < 0:
                raise ValueError(f"Body {name!r} not found in motrix_gpu model")
            ids.append(int(index))
        return np.asarray(ids, dtype=np.intp)

    def get_body_root_ids(self) -> np.ndarray:
        """Return kinematic tree root link ID per link (single articulation root 0).

        Unlike MuJoCo/MJWarp, ``motrix_gpu`` exposes world-frame link-origin
        velocities directly via ``get_state_views(("lin_vel_w", "ang_vel_w"))``
        rather than COM-relative spatial ``cvel`` + ``subtree_com``, so callers
        do not need a ``subtree_com[root_id]`` velocity shift.
        """
        return np.zeros((self._num_links,), dtype=np.int32)

    def get_joint_range(self, *, names: Sequence[str] | None = None) -> np.ndarray | None:
        """Return ``(num_dof, 2)`` joint position limits in joint order.

        MotrixSim stores the limits as ``(2, num_joints)`` ``[low, high]`` rows
        and excludes the floating base from its joint list, which is exactly the
        backend-neutral contract. Single-DoF joints keep one row per joint, so
        the joint index and the joint-section DoF index agree.
        """
        self._require_open()
        limits = np.asarray(self._model.joint_limits, dtype=np.float32)
        if limits.ndim != 2 or limits.shape[0] != 2:
            raise RuntimeError(
                f"motrix_gpu joint limits must be a (2, num_joints) table, got shape {limits.shape}"
            )
        pairs = np.stack((limits[0], limits[1]), axis=1)
        if names is None:
            return pairs
        indices = [int(self._resolve_single_dof_joint(name).index) for name in names]
        return pairs[indices]

    def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
        """Advertise the reset families and interval kicks this engine can realize."""
        return DomainRandomizationCapabilities(
            # unisim >= 2.8 declares term support independent of payload device;
            # this adapter realizes every declared term with device-resident
            # payload tensors (host payloads, if unilab hands them over, are
            # converted at the payload boundary in _resolve_reset_randomization).
            supported_reset_terms=frozenset(self._supported_reset_terms),
            supported_interval_terms=frozenset(self._interval_term_handlers()),
        )

    def get_reset_term_default(self, term: str) -> np.ndarray:
        """Return a detached baseline including any committed per-world overrides."""
        _validate_reset_term(term)
        if term not in self._supported_reset_terms:
            raise NotImplementedError(
                f"MotrixGpuBackend does not support reset term {term!r}: the installed "
                "motrixsim.gpu build does not expose its per-world override buffer"
            )
        self._require_open()
        if term in (RESET_TERM_KP, RESET_TERM_KD):
            values = np.zeros((self._num_envs, self._nu), dtype=np.float32)
            if self._gain_columns_np.size:
                values[:, self._gain_columns_np] = (
                    self._gain_views[term]
                    .detach()
                    .cpu()
                    .numpy()[:, self._joint_actuator_slots[self._gain_columns_np]]
                )
        elif term == RESET_TERM_BODY_MASS:
            values = self._override_views["apparent_link_mass"].detach().cpu().numpy()
        elif term == RESET_TERM_BODY_IPOS:
            values = self._override_views["apparent_link_com"].detach().cpu().numpy()
        elif term == RESET_TERM_GEOM_FRICTION:
            values = self._override_views["geom_friction"].detach().cpu().numpy()
        elif term in self._reset_tables:
            values = self._reset_tables[term].detach().cpu().numpy()
        else:
            raise NotImplementedError(f"MotrixGpuBackend does not expose reset term {term!r}")
        if np.array_equal(values, np.broadcast_to(values[0], values.shape)):
            values = values[0]
        result = np.array(values, dtype=np.float32, copy=True)
        result.setflags(write=False)
        return result

    def _read_joint_actuator_slots(self) -> np.ndarray:
        """Map every control index to its joint-actuator override column.

        MotrixSim stores the flat ``kp``/``kd`` overrides per joint actuator, so
        tendon- and body-targeted actuators have no column (sentinel ``-1``).
        """
        slots = np.full((self._nu,), -1, dtype=np.intp)
        # MotrixSim 1.1 maps each control to a list of override columns.
        # A single public gain cannot represent independent gains on multiple slots.
        for index, columns in self._model.low.actuator_model.joint_slots_by_ctrl_index.items():
            if len(columns) > 1:
                raise NotImplementedError(
                    f"motrix_gpu actuator {index} has multiple joint gain slots"
                )
            if columns:
                slots[index] = columns[0]
        return slots

    def _initialize_gain_views(self) -> None:
        import torch

        slots = self._joint_actuator_slots
        self._gain_columns_np = np.flatnonzero(slots >= 0)
        self._gain_columns = torch.as_tensor(self._gain_columns_np, device=self._device)
        self._gain_slots = torch.as_tensor(slots[self._gain_columns_np], device=self._device)
        self._non_joint_columns = torch.as_tensor(np.flatnonzero(slots < 0), device=self._device)
        to_torch = self._deps.warp.to_torch
        self._gain_views = {
            RESET_TERM_KP: to_torch(self._data.actuator_kp_overrides),
            RESET_TERM_KD: to_torch(self._data.actuator_damping_overrides),
        }
        self._override_views: dict[str, Any] = {}

    def _initialize_override_support(self) -> None:
        """Detect the engine's per-world override buffers and seed defaults.

        The adapter must not infer support from the Python API alone: the
        per-world buffers are what make selected-row writes possible.  Each
        family therefore stays fail-closed unless its materialized buffer and
        engine write path are both present in the installed build.
        """
        overrides = self._low_overrides()
        self._links = list(self._model.links)
        self._geoms = list(self._model.geoms)
        self._num_links = len(self._links)
        self._num_geoms = len(self._geoms)

        mass_buffer = getattr(overrides, "apparent_link_mass", None)
        com_buffer = getattr(overrides, "apparent_link_com", None)
        rbi_buffer = getattr(overrides, "link_rbi", None)
        spatial_buffer = getattr(overrides, "link_spatial_inertia", None)
        supports_link_inertia = bool(
            self._num_links
            and mass_buffer is not None
            and com_buffer is not None
            and rbi_buffer is not None
            and (spatial_buffer is not None or not overrides.needs_link_spatial_inertia)
            and callable(getattr(self._links[0], "set_mass_override", None))
            and callable(getattr(self._links[0], "set_center_of_mass_override", None))
        )
        friction_buffer = overrides.geom_contact.friction
        supports_geom_friction = bool(
            self._num_geoms
            and friction_buffer is not None
            and tuple(friction_buffer.shape) == (self._num_envs, self._num_geoms, 3)
            and callable(getattr(self._geoms[0], "set_friction_override", None))
        )
        if supports_link_inertia:
            self._supported_reset_terms.update({RESET_TERM_BODY_MASS, RESET_TERM_BODY_IPOS})
        if supports_geom_friction:
            self._supported_reset_terms.add(RESET_TERM_GEOM_FRICTION)

        for name, buffer in (
            ("apparent_link_mass", mass_buffer),
            ("apparent_link_com", com_buffer),
            ("geom_friction", friction_buffer),
        ):
            if buffer is not None:
                self._override_views[name] = self._deps.warp.to_torch(buffer)

        self._link_low_indices = np.full((self._num_links,), -1, dtype=np.intp)
        self._link_low_rotations = np.broadcast_to(
            np.eye(3, dtype=np.float32), (self._num_links, 3, 3)
        ).copy()
        self._link_low_translations = np.zeros((self._num_links, 3), dtype=np.float32)
        for link_index in range(self._num_links):
            low_index = self._model._low_link_index_for_high_link(link_index)
            if low_index is None:
                continue
            self._link_low_indices[link_index] = int(low_index)
            rotation, translation = self._model._apparent_to_low_transform(link_index)
            self._link_low_rotations[link_index] = np.asarray(rotation, dtype=np.float32)
            self._link_low_translations[link_index] = np.asarray(translation, dtype=np.float32)

        # A single leading free joint is the only root layout this narrow
        # backend supports.  Interval velocity terms are advertised only when
        # that root can be resolved to a body id and its qvel slice.
        self._root_qpos_start: int | None = None
        self._root_qvel_start: int | None = None
        self._root_body_id: int | None = None
        if self._joint_qpos_offset == 7 and self._joint_qvel_offset == 6 and self._num_links:
            root_name = self._base_name
            if root_name is None or root_name not in self._link_names:
                root_name = next((name for name in self._link_names if name), None)
            if root_name is not None:
                self._root_qpos_start = self._joint_qpos_offset - 7
                self._root_qvel_start = self._joint_qvel_offset - 6
                self._root_body_id = self._link_names.index(root_name)

    def _initialize_reset_tables(self) -> None:
        """Bind the SDK's public, persistent world-major arrays once before graph capture."""
        import motrixsim as mtx
        import torch

        self._reset_tables: dict[str, Any] = {}
        terms = [RESET_TERM_GRAVITY]
        if self._nv:
            terms.extend(_DOF_TERMS)
        geoms = tuple(self._model.core_model.geoms)
        if len(geoms) != self._num_geoms:
            raise ValueError("Motrix GPU and core geom counts differ")
        widths = [
            1
            if isinstance(geom, mtx.GeomSphere)
            else 2
            if isinstance(geom, (mtx.GeomCapsule, mtx.GeomCylinder))
            else 3
            if isinstance(geom, mtx.GeomCuboid)
            else 0
            for geom in geoms
        ]
        if any(widths):
            terms.append(RESET_TERM_GEOM_SIZE)
            counts = torch.tensor(widths, device=self._device)
            self._size_axes = torch.arange(3, device=self._device) < counts[:, None]
        contacts = contact_columns(geoms)
        if contacts:
            terms.extend(_CONTACT_TERMS)
            self._contact_columns = torch.zeros(
                self._num_geoms, device=self._device, dtype=torch.bool
            )
            self._contact_columns[list(contacts)] = True
        for term in terms:
            array = getattr(self._data, f"{term}_overrides")
            self._reset_tables[term] = self._deps.warp.to_torch(array)
        self._supported_reset_terms.update(self._reset_tables)
        if RESET_TERM_GEOM_SIZE in self._reset_tables:
            self._size_reference = self._reset_tables[RESET_TERM_GEOM_SIZE][0].clone()
        self._contact_reference = {
            term: self._reset_tables[term][0].clone()
            for term in _CONTACT_TERMS
            if term in self._reset_tables
        }

    def _low_overrides(self) -> Any:
        """Return override buffers across legacy and domain-owned LowData APIs."""
        overrides = getattr(self._data.low, "overrides", None)
        if overrides is not None:
            return overrides
        from motrixsim.gpu.overrides.data import OverridesData

        return self._data.low.domains.require("overrides", OverridesData)

    def _flat_torch_view(self, name: str, array: Any, numel: int, torch: Any) -> Any:
        """Reinterpret a struct-typed Warp array as a flat float32 Torch tensor.

        DLPack cannot describe Warp user structs, so the adapter mirrors the
        engine's own ``_flat_float_view``: a zero-copy ``wp.array`` aliases the
        original pointer and is kept alive in ``_struct_flat_views``.
        """
        flat = self._struct_flat_views.get(name)
        if flat is None:
            warp = self._deps.warp
            flat = warp.array(
                ptr=array.ptr,
                shape=(numel,),
                dtype=warp.float32,
                device=array.device,
            )
            flat._ref = array  # noqa: SLF001 - same parent-ref trick wp.array.view() uses
            self._struct_flat_views[name] = flat
        return torch.from_dlpack(flat)  # pyright: ignore[reportPrivateImportUsage]

    def _read_root_quaternion_slices(
        self,
    ) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None]:
        """Resolve the public/engine root-quaternion column permutation.

        MotrixSim stores a floating base's orientation as ``[x, y, z, w]``
        (``FloatingBase.set_rotation`` documents ``[i, j, k, w]``), while the
        public MuJoCo-derived state layout used by every other adapter is
        ``[w, x, y, z]``.  Only those four columns differ; the remaining root
        coordinates are identical, so the adapter keeps a stable public device
        mirror and permutes in place at the two state boundaries.
        """
        bases = list(getattr(self._model, "floating_bases", ()))
        if not bases:
            return None, None, None
        start = int(bases[0].dof_pos_start)
        return (
            (start + 3, start + 4, start + 5, start + 6),
            (start + 6, start + 3, start + 4, start + 5),
            (start + 4, start + 5, start + 6, start + 3),
        )

    def _root_quaternion_permutation(
        self,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
        """Return the coupled root-quaternion tables, or ``None`` without a root."""
        columns = self._quat_columns
        if columns is None:
            return None
        public_sources = self._quat_public_sources
        engine_sources = self._quat_engine_sources
        assert public_sources is not None and engine_sources is not None
        return columns, public_sources, engine_sources

    def _public_qpos_view(self) -> Any:
        """Return the stable public (``wxyz`` root) qpos device mirror."""
        import torch

        if self._qpos_public is None:
            self._qpos_public = torch.empty_like(  # pyright: ignore[reportPrivateImportUsage]
                self._field_view("qpos")
            )
        return self._qpos_public

    def _publish_public_qpos(self) -> None:
        """Refresh the public qpos mirror from the engine's current state."""
        mirror = self._public_qpos_view()
        engine = self._field_view("qpos")
        mirror.copy_(engine)
        permutation = self._root_quaternion_permutation()
        if permutation is not None:
            self._prepare_qpos_indices(mirror.device)
            mirror.index_copy_(
                1,
                self._public_column_index,
                engine.index_select(1, self._public_source_index),
            )

    def _prepare_qpos_indices(self, device: Any) -> None:
        import torch

        permutation = self._root_quaternion_permutation()
        if permutation is None or (
            self._public_column_index is not None and self._public_column_index.device == device
        ):
            return
        columns, public_sources, engine_sources = permutation
        self._public_column_index = torch.as_tensor(columns, dtype=torch.long, device=device)
        self._public_source_index = torch.as_tensor(public_sources, dtype=torch.long, device=device)
        self._engine_source_index = torch.as_tensor(engine_sources, dtype=torch.long, device=device)

    def _engine_qpos_from_public(self, values: Any) -> Any:
        """Return engine-order (``xyzw`` root) qpos for a public-order input."""
        self._prepare_qpos_indices(values.device)
        if self._engine_source_index is None:
            return values
        staged = values.clone()
        staged.index_copy_(
            1, self._public_column_index, values.index_select(1, self._engine_source_index)
        )
        return staged

    def _public_qpos(self) -> np.ndarray:
        """Copy the current public qpos to host NumPy order."""
        engine = np.array(self._data.dof_pos.numpy(), dtype=np.float32, copy=True)
        permutation = self._root_quaternion_permutation()
        if permutation is not None:
            columns, public_sources, _ = permutation
            engine[:, list(columns)] = engine[:, list(public_sources)]
        return engine

    def _read_ctrl_range(self) -> np.ndarray:
        limits = getattr(self._model, "actuator_ctrl_limits", None)
        if limits is None:
            return np.tile(np.asarray([[-np.inf], [np.inf]], dtype=np.float32), (1, self._nu))
        # The engine stores the bounds as a ``(2, num_actuators)``
        # ``[low, high]`` table; the public contract is ``(num_actuators, 2)``.
        array = np.asarray(limits, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] != 2 or array.shape[1] != self._nu:
            raise RuntimeError(
                "motrix_gpu actuator control limits must be a (2, num_actuators) table, "
                f"got shape {array.shape}"
            )
        return np.ascontiguousarray(array.T)

    def _capture_import_report(self) -> None:
        """Record the cold-path effective configuration (dt/gravity readback)."""
        from unisim.capabilities.inspection import (
            REPORT_FIELDS,
            ConfigurationField,
            ConfigurationProvenance,
            ImportReport,
        )

        readback = ConfigurationProvenance(
            kind="engine_readback", source="motrixsim.gpu Warp SceneModel"
        )
        fields = [
            ConfigurationField(
                field="dt",
                # The engine stores the timestep as float32; compare in that
                # representation so the adapter-setting vs readback is exact.
                requested=float(np.float32(self._sim_dt)),
                effective=float(self._model.timestep),
                difference="exact",
                provenance=(readback,),
                unit="s",
            ),
            ConfigurationField(
                field="gravity",
                requested=tuple(self._gravity.tolist()),
                effective=tuple(self._gravity.tolist()),
                difference="exact",
                provenance=(readback,),
                unit="m/s^2",
                frame="world",
            ),
            *(
                ConfigurationField(
                    field=name,
                    reason="Adapter has not provided this effective configuration.",
                )
                for name in REPORT_FIELDS
                if name not in {"dt", "gravity"}
            ),
        ]
        self._import_report = ImportReport(backend=self.backend_type, fields=tuple(fields))

    def _find_keyframe(self, name: str) -> Any:
        finder = getattr(self._model, "find_keyframe", None)
        if finder is None:
            raise NotImplementedError("motrix_gpu model does not expose keyframes")
        keyframe = finder(name)
        if keyframe is None:
            raise ValueError(f"Keyframe {name!r} not found")
        return keyframe

    def get_scene_model_file(self) -> str | None:
        return self._scene_model_file

    def get_geom_names(self) -> tuple[str, ...]:
        return self._geom_names

    def get_gravity(self) -> np.ndarray:
        return self._gravity.copy()

    def get_actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    def get_actuator_joint_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for actuator_name in self._actuator_names:
            actuator = self._model.get_actuator(actuator_name)
            target = getattr(actuator, "target_name", None)
            if not target:
                raise NotImplementedError(
                    f"motrix_gpu actuator {actuator_name!r} has no named joint target"
                )
            names.append(str(target))
        return tuple(names)

    def get_actuator_gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-actuator ``(kp, kd)`` read from the model/override tables."""
        kp = np.empty((self._nu,), dtype=np.float32)
        kd = np.empty((self._nu,), dtype=np.float32)
        for index, actuator_name in enumerate(self._actuator_names):
            actuator = self._model.get_actuator(actuator_name)
            # Implicit drive gains only exist for position actuators; torque
            # `motor` actuators have none and report zero gain.
            try:
                kp[index] = float(np.asarray(actuator.get_kp_override(self._data))[0])
                kd[index] = float(np.asarray(actuator.get_damping_override(self._data))[0])
            except (AttributeError, ValueError):
                kp[index] = 0.0
                kd[index] = 0.0
        return kp, kd

    def get_joint_state_qpos_indices(self, names: Sequence[str]) -> np.ndarray:
        # MotrixSim's ``dof_pos_index`` already addresses the full qpos vector
        # (a free root occupies the leading columns), so no offset is applied.
        indices = [int(self._resolve_single_dof_joint(name).dof_pos_index) for name in names]
        return np.asarray(indices, dtype=np.intp)

    def get_joint_state_qvel_indices(self, names: Sequence[str]) -> np.ndarray:
        indices = [int(self._resolve_single_dof_joint(name).dof_vel_index) for name in names]
        return np.asarray(indices, dtype=np.intp)

    def get_joint_dof_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve joint names to their qvel columns."""
        indices = [int(self._resolve_single_dof_joint(name).dof_vel_index) for name in names]
        return np.asarray(indices, dtype=np.int32)

    def get_joint_dof_pos_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve joint names to joint-section qpos offsets (free root excluded)."""
        indices = [
            int(self._resolve_single_dof_joint(name).dof_pos_index) - self._joint_qpos_offset
            for name in names
        ]
        return np.asarray(indices, dtype=np.int32)

    def get_joint_dof_vel_indices(self, names: Sequence[str]) -> np.ndarray:
        """Resolve joint names to joint-section qvel offsets (free root excluded)."""
        indices = [
            int(self._resolve_single_dof_joint(name).dof_vel_index) - self._joint_qvel_offset
            for name in names
        ]
        return np.asarray(indices, dtype=np.int32)

    def _resolve_single_dof_joint(self, name: str) -> Any:
        joint = self._model.get_joint(name)
        if joint is None:
            raise KeyError(f"unknown motrix_gpu joint: {name!r}")
        if int(joint.num_dof_pos) != 1 or int(joint.num_dof_vel) != 1:
            raise ValueError(f"motrix_gpu joint {name!r} is not a single-DoF joint")
        return joint

    def get_site_ids(self, names: Sequence[str]) -> np.ndarray:
        ids = []
        for name in names:
            index = self._model.get_site_index(name)
            if index is None or int(index) < 0:
                raise KeyError(f"unknown motrix_gpu site: {name!r}")
            ids.append(int(index))
        return np.asarray(ids, dtype=np.int32)

    def get_motion_body_ids(self, names: Sequence[str]) -> np.ndarray:
        """Resolve motion-dataset body ids (MuJoCo order, ``worldbody`` is 0)."""
        ids = []
        for name in names:
            index = self._model.get_link_index(name)
            if index is None or int(index) < 0:
                raise KeyError(f"Motion body {name!r} not found in motrix_gpu model")
            ids.append(int(index) + 1)
        return np.asarray(ids, dtype=np.int32)

    def get_default_qpos(self) -> np.ndarray:
        """Return the model's initial qpos in the public ``wxyz`` root order."""
        self._require_open()
        qpos = np.array(np.asarray(self._model.compute_init_dof_pos(), dtype=np.float32), copy=True)
        permutation = self._root_quaternion_permutation()
        if permutation is not None:
            columns, public_sources, _ = permutation
            qpos[list(columns)] = qpos[list(public_sources)]
        return qpos

    def get_default_dof_pos(self) -> np.ndarray:
        """Return default joint positions in canonical non-root qpos order."""
        return np.asarray(self.get_default_qpos()[self._joint_qpos_offset :], dtype=np.float32)

    def get_root_state_layout(self, root_body_name: str) -> RootStateLayout:
        if self._joint_qpos_offset != 7 or self._joint_qvel_offset != 6:
            raise NotImplementedError("motrix_gpu root state layout requires a leading free root")
        if root_body_name not in self._link_names:
            raise KeyError(f"unknown motrix_gpu root body: {root_body_name!r}")
        return RootStateLayout(qpos_indices=tuple(range(7)), qvel_indices=tuple(range(6)))

    def get_physics_state_layout(self) -> PhysicsStateLayout:
        return PhysicsStateLayout(nq=self._nq, nv=self._nv)

    def get_physics_state(self) -> np.ndarray:
        """Assemble a contract ``[time, qpos, qvel]`` snapshot (host copy)."""
        self._require_open()
        layout = self.get_physics_state_layout()
        out = np.empty((self._num_envs, layout.state_width), dtype=np.float32)
        out[:, 0] = self._time.cpu().numpy()
        out[:, 1 : 1 + layout.nq] = self._public_qpos()
        out[:, 1 + layout.nq :] = np.asarray(self._data.dof_vel.numpy(), dtype=np.float32)
        return out

    def get_playback_model(self, env_index: int | None = None) -> Any:
        """Return the MJCF construction source of this single-source scene."""
        del env_index  # one canonical source serves every environment
        return self._scene_model_file

    def get_play_capabilities(self) -> Any:
        # Playback mirrors the GPU link poses into MotrixSim's native renderer,
        # so the interactive viewer and the headless video-capture path share
        # one pose source while physics stays on the device.
        return PlayCapabilities(
            supports_native_interactive_renderer=True,
            supports_physics_state_playback=True,
            supports_native_video_capture=True,
        )

    def _playback_renderer(self) -> MotrixGpuPlaybackRenderer:
        self._require_open()
        if self._renderer is None:
            self._renderer = MotrixGpuPlaybackRenderer(
                model_file=str(self._scene_model_file),
                scene_world=self._scene_world,
                num_envs=self._num_envs,
                link_names=self._tracked_body_names,
                root_link_index=self._tracked_body_slots.get(str(self._base_name), 0),
                pose_getter=self._playback_link_poses,
            )
        return self._renderer

    def _playback_link_poses(self) -> np.ndarray:
        """Return ``(num_envs, num_links, 7)`` engine-order link poses.

        The renderer synchronizes ``[x, y, z, qx, qy, qz, qw]`` rows, which is
        exactly the engine's own link pose convention.
        """
        self._require_open()
        import torch

        position = self._tracked_buffers["pos_w"]
        rotation = self._tracked_buffers["quat_w"][..., [1, 2, 3, 0]]
        return torch.cat((position, rotation), dim=-1).detach().cpu().numpy()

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
        """Initialize the native renderer, optionally arming video capture."""
        self._playback_renderer().init(
            spacing=spacing,
            offset_mode=offset_mode,
            headless=headless,
            capture=capture,
            width=width,
            height=height,
            camera_kwargs=camera_kwargs,
        )

    def render(self) -> None:
        """Render the current state in the interactive viewer."""
        self._playback_renderer().render()

    def capture_video_frame(self) -> np.ndarray:
        """Capture one RGB frame of the mirrored GPU state."""
        return self._playback_renderer().capture_frame()

    def resolve_play_render_plan(
        self,
        *,
        play_render_mode: str | None,
        play_steps: int | None,
        output_video: Any | None,
    ) -> PlayRenderPlan:
        mode = normalize_play_render_mode(play_render_mode)
        effective_mode = "interactive" if mode == "auto" else mode
        renderer = "motrixsim.gpu pose-mirror renderer"
        if effective_mode == "none":
            return PlayRenderPlan(
                mode=effective_mode,
                headless=True,
                record_video=False,
                num_steps=None,
                output_video=None,
                renderer=renderer,
            )
        if effective_mode == "interactive":
            return PlayRenderPlan(
                mode=effective_mode,
                headless=False,
                record_video=False,
                num_steps=None,
                output_video=None,
                renderer=renderer,
            )
        assert effective_mode == "record"
        if play_steps is None:
            raise ValueError(
                "motrix_gpu record playback requires a finite training.play_steps value."
            )
        if output_video is None:
            raise ValueError("motrix_gpu record playback requires an output video path.")
        return PlayRenderPlan(
            mode=effective_mode,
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
        output_video: Any | None = None,
        render_spacing: float | None = None,
        render_offset_mode: str | None = None,
        headless: bool | None = None,
        record_video: bool | None = None,
        frame_state_getter: Any | None = None,
        camera_kwargs: CameraCfg | Mapping[str, Any] | None = None,
        debug_overlay_getter: Any | None = None,
        on_frame: Any | None = None,
    ) -> str | None:
        del frame_state_getter
        if debug_overlay_getter is not None:
            raise unsupported_debug_overlay_error(self.__class__.__name__)
        if on_frame is not None:
            raise NotImplementedError(
                f"{self.__class__.__name__} renders through a native renderer and "
                "does not support on_frame callbacks"
            )
        return run_motrix_playback(
            backend=self,
            env=env,
            initialize=initialize,
            step=step,
            num_steps=num_steps,
            output_video=output_video,
            render_spacing=render_spacing,
            render_offset_mode=render_offset_mode,
            headless=bool(headless),
            record_video=bool(record_video),
            camera_kwargs=camera_kwargs,
        )

    # ------------------------------------------------------------------ #
    # Named sensors and tracked bodies                                    #
    # ------------------------------------------------------------------ #

    def get_sensor_names(self) -> tuple[str, ...]:
        self._require_sensor_inventory()
        return self._published_sensor_names

    def get_sensor_inventory(self) -> tuple[SensorDescriptor, ...]:
        self._require_sensor_inventory()
        scene_entries = [
            SensorDescriptor(name=name, width=self._sensor_width(name))
            for name in self._sensor_names
        ]
        tracked_entries = [
            SensorDescriptor(name=name, width=self._tracked_sensor_slots[name][1])
            for name in self._tracked_sensor_names
        ]
        return tuple(scene_entries + tracked_entries)

    def _public_native_sensor_view(self, name: str, view: Any) -> Any:
        """Return the persistent public ``wxyz`` view for a MotrixSim ``framequat`` sensor.

        The ``xyzw -> wxyz`` permutation is performed in place on first bind and
        subsequently by :meth:`_refresh_frame_quat_sensors` at step/reset/publish
        boundaries so static cold-bound tensor pointers stay fresh without
        re-calling :meth:`get_sensor_view`.
        """
        if name not in self._frame_quat_sensor_names:
            return view
        import torch

        if tuple(view.shape)[-1:] != (4,):
            raise NotImplementedError(
                f"motrix_gpu FrameQuat sensor {name!r} has trailing width "
                f"{tuple(view.shape)[-1:]}, expected 4"
            )
        public = self._frame_quat_public_views.get(name)
        if (
            public is not None
            and public.shape == view.shape
            and public.device == view.device
            and public.dtype == view.dtype
            and self._frame_quat_raw_views.get(name) is view
        ):
            return public
        public = torch.empty_like(view)
        self._frame_quat_raw_views[name] = view
        self._frame_quat_public_views[name] = public
        permutation = self._frame_quat_permutations.get(view.device)
        if permutation is None:
            permutation = torch.tensor((3, 0, 1, 2), dtype=torch.long, device=view.device)
            self._frame_quat_permutations[view.device] = permutation
        torch.index_select(view, -1, permutation, out=public)
        return public

    def _refresh_frame_quat_sensors(self) -> None:
        """Republish all bound FrameQuat public ``wxyz`` views in place."""
        if not self._frame_quat_public_views:
            return
        import torch

        for name, public in self._frame_quat_public_views.items():
            raw = self._frame_quat_raw_views[name]
            permutation = self._frame_quat_permutations[raw.device]
            torch.index_select(raw, -1, permutation, out=public)

    def get_sensor_view(self, name: str, device: Any | None = None) -> Any:
        """Return one named sensor block.

        Sensor values are produced by the physics step, so they report the last
        completed ``step_tensor`` call (a selected reset does not re-run the
        sensor stage).
        """
        import torch

        self._require_open()
        self._require_sensor_inventory()
        tracked = self._tracked_sensor_slots.get(name)
        if tracked is not None:
            field, _width, body_slot = tracked
            view = self._tracked_buffers[field][:, body_slot, :]
            if device is not None:
                target = torch.device(device)
                if target.type != view.device.type or target.index not in (
                    None,
                    view.device.index,
                ):
                    raise ValueError(
                        f"motrix_gpu sensor {name!r} must live on {view.device}, requested {target}"
                    )
            return view
        slot = self._contact_sensor_slots.get(name)
        if slot is not None:
            view = self._contact_results[:, slot : slot + 1]
            if device is not None:
                target = torch.device(device)
                if target.type != view.device.type or target.index not in (
                    None,
                    view.device.index,
                ):
                    raise ValueError(
                        f"motrix_gpu sensor {name!r} must live on {view.device}, requested {target}"
                    )
            return view
        if name not in self._native_sensor_names:
            available = ", ".join(self._sensor_names)
            raise ValueError(f"Sensor {name!r} not found; available: {available}")
        view = self._sensor_torch_views.get(name)
        if view is None:
            view = torch.from_dlpack(  # pyright: ignore[reportPrivateImportUsage]
                self._model.get_sensor_value(name, self._data)
            )
            self._sensor_torch_views[name] = view
        if device is not None:
            target = torch.device(device)
            if target.type != view.device.type or target.index not in (
                None,
                view.device.index,
            ):
                raise ValueError(
                    f"motrix_gpu sensor {name!r} must live on {view.device}, requested {target}"
                )
        return self._public_native_sensor_view(name, view)

    def _bind_sensor_data_reader(self, names: tuple[str, ...]) -> Callable[[], np.ndarray]:
        """Return a host NumPy reader over named device sensor views.

        The shared cold-path binding probes this reader for the public width
        before any tensor read plan exists; device-resident callers read the
        device views directly through ``get_sensor_view``.
        """

        def read() -> np.ndarray:
            self._require_open()
            self._require_sensor_inventory()
            columns = [
                np.asarray(view.detach().cpu(), dtype=np.float32).reshape(self._num_envs, -1)
                for view in (self.get_sensor_view(name) for name in names)
            ]
            return columns[0] if len(columns) == 1 else np.concatenate(columns, axis=1)

        return read

    def get_tracked_body_views(
        self, body_names: Sequence[str] | None = None, device: Any | None = None
    ) -> TrackedBodyStateViews:
        """Return persistent fixed-address tracked-body views.

        Full identity order aliases the backend's stable tracked buffers
        directly with zero copy; subset/reordered requests bind persistent
        buffers updated in place by :meth:`_refresh_tracked_sensors` and
        :meth:`publish_tensor_views`.
        """
        import torch

        self._require_open()
        names = tuple(self._tracked_body_slots) if body_names is None else tuple(body_names)
        if not names:
            raise ValueError("motrix_gpu tracked-body views require at least one body")
        if len(set(names)) != len(names):
            raise ValueError(f"tracked-body view names must be unique: {names}")
        missing = [name for name in names if name not in self._tracked_body_slots]
        if missing:
            raise ValueError(
                "motrix_gpu tracked-body views requested unknown links "
                f"{missing}; available={list(self._tracked_body_slots)}"
            )

        reference = self._tracked_buffers["pos_w"]
        if device is not None:
            target = torch.device(device)
            if target.type != reference.device.type or target.index not in (
                None,
                reference.device.index,
            ):
                raise ValueError(
                    f"motrix_gpu tracked-body views must live on {reference.device}, "
                    f"requested {target}"
                )

        if names == self._tracked_body_names:
            return TrackedBodyStateViews(
                body_names=names,
                pos_w=self._tracked_buffers["pos_w"],
                quat_w=self._tracked_buffers["quat_w"],
                lin_vel_w=self._tracked_buffers["lin_vel_w"],
                ang_vel_w=self._tracked_buffers["ang_vel_w"],
            )

        cached = self._tracked_subset_buffers.get(names)
        if cached is not None and cached[0].device == reference.device:
            return cached[1]

        columns = self._tracked_body_column_cache.get(names)
        if columns is None or columns.device != reference.device:
            columns = torch.as_tensor(
                [self._tracked_body_slots[name] for name in names],
                dtype=torch.int64,
                device=reference.device,
            )
            self._tracked_body_column_cache[names] = columns

        count = len(names)
        views = TrackedBodyStateViews(
            body_names=names,
            pos_w=torch.empty(
                (self._num_envs, count, 3), dtype=torch.float32, device=reference.device
            ),
            quat_w=torch.empty(
                (self._num_envs, count, 4), dtype=torch.float32, device=reference.device
            ),
            lin_vel_w=torch.empty(
                (self._num_envs, count, 3), dtype=torch.float32, device=reference.device
            ),
            ang_vel_w=torch.empty(
                (self._num_envs, count, 3), dtype=torch.float32, device=reference.device
            ),
        )
        torch.index_select(self._tracked_buffers["pos_w"], 1, columns, out=views.pos_w)
        torch.index_select(self._tracked_buffers["quat_w"], 1, columns, out=views.quat_w)
        torch.index_select(self._tracked_buffers["lin_vel_w"], 1, columns, out=views.lin_vel_w)
        torch.index_select(self._tracked_buffers["ang_vel_w"], 1, columns, out=views.ang_vel_w)
        self._tracked_subset_buffers[names] = (columns, views)
        return views

    def _refresh_tracked_subset_buffers(self) -> None:
        """Refresh all cached subset/reordered tracked-body buffers in place."""
        if not self._tracked_subset_buffers:
            return
        import torch

        pos_all = self._tracked_buffers["pos_w"]
        quat_all = self._tracked_buffers["quat_w"]
        lin_all = self._tracked_buffers["lin_vel_w"]
        ang_all = self._tracked_buffers["ang_vel_w"]
        for columns, views in self._tracked_subset_buffers.values():
            torch.index_select(pos_all, 1, columns, out=views.pos_w)
            torch.index_select(quat_all, 1, columns, out=views.quat_w)
            torch.index_select(lin_all, 1, columns, out=views.lin_vel_w)
            torch.index_select(ang_all, 1, columns, out=views.ang_vel_w)

    def _require_sensor_inventory(self) -> None:
        if self._sensor_inventory_verified:
            return
        if len(self._sensor_names) != int(self._model.num_sensors):
            raise NotImplementedError(
                "motrix_gpu could not rebuild the sensor namespace from the source MJCF: "
                f"parsed {len(self._sensor_names)} names but the engine reports "
                f"{int(self._model.num_sensors)} sensors; sensor views fail closed"
            )
        native = self._native_sensor_names
        unresolved = [
            name
            for name in self._sensor_names
            if name not in self._contact_sensor_slots and name not in native
        ]
        if unresolved:
            raise NotImplementedError(
                "motrix_gpu cannot resolve sensor(s) "
                f"{unresolved} on the MotrixSim GPU runtime: only native "
                "frame/site/subtree/joint sensors and geom-pair <contact data='found'> "
                "sensors are addressable; other sensor forms fail closed"
            )
        self._sensor_inventory_verified = True

    def _sensor_width(self, name: str) -> int:
        if name in self._contact_sensor_slots:
            return 1
        value = self._model.get_sensor_value(name, self._data)
        return int(np.asarray(value.shape)[-1])

    def _resolve_contact_pairs(self, declarations: dict[str, tuple[str, str]]) -> np.ndarray:
        """Resolve declared contact-sensor geom names to runtime geom ids."""
        pairs: list[list[int]] = []
        for geom1, geom2 in declarations.values():
            resolved = [self._model.get_geom_index(name) for name in (geom1, geom2)]
            if resolved[0] is None or resolved[1] is None:
                raise NotImplementedError(
                    f"motrix_gpu contact sensor references unknown geoms {geom1!r}/{geom2!r}"
                )
            pairs.append([int(resolved[0]), int(resolved[1])])
        return np.asarray(pairs, dtype=np.int32).reshape(len(pairs), 2)

    @property
    def _native_sensor_names(self) -> frozenset[str]:
        """Names the GPU runtime's ``get_sensor_value`` can address directly.

        The engine's name table is immutable after model build, so the
        frozenset is resolved once and cached; rebuilding it per
        ``get_sensor_view`` call was a top collector-side hotspot.
        """
        cached = self._native_sensor_name_cache
        if cached is None:
            table = getattr(self._model.low.sensors, "sensor_name_to_value_range", {})
            cached = frozenset(str(name) for name in table)
            self._native_sensor_name_cache = cached
        return cached

    def _refresh_contact_sensors(self) -> None:
        """Publish geom-pair ``found`` contact sensors from the row-local query."""
        if not self._contact_sensor_names:
            return
        import torch

        if self._contact_pairs is None:
            self._contact_pairs = self._deps.warp.array(
                self._contact_pairs_np,
                dtype=self._deps.warp.int32,
                device=self._deps.warp.get_device(),
            )
        query = self._model.get_contact_query(self._data)
        results = torch.from_dlpack(  # pyright: ignore[reportPrivateImportUsage]
            query.is_colliding(self._contact_pairs)
        )
        if self._contact_results is None:
            self._contact_results = torch.empty(
                (self._num_envs, len(self._contact_sensor_names)),
                dtype=torch.float32,
                device=results.device,
            )
        self._contact_results.copy_(results)

    def _refresh_tracked_sensors(self) -> None:
        """Publish one stable ``(num_envs, nbody, width)`` block per field.

        The blocks feed both ``get_tracked_body_views()`` and the public
        ``track_<field>_w_<body>`` sensor names that device-resident Manager
        read plans request. The republish batches over the engine's packed
        per-link blocks (``high_level_poses`` and the per-link velocity
        storages): one ``index_select`` per field (plus one component reorder
        for the quaternion) instead of one small copy per tracked body. When
        the packed blocks or link indices are unavailable, the per-body
        getter path is kept as the fallback.
        """
        import torch

        packed = self._tracked_packed_views()
        indices = self._tracked_link_indices()
        if packed is not None and indices is not None:
            poses = packed["poses"]
            lin_vels = packed["lin_vels"]
            ang_vels = packed["ang_vels"]
            pos_buffer = self._tracked_buffer("pos_w", 3)
            quat_buffer = self._tracked_buffer("quat_w", 4)
            lin_buffer = self._tracked_buffer("lin_vel_w", 3)
            ang_buffer = self._tracked_buffer("ang_vel_w", 3)
            if (
                self._tracked_wxyz_perm is None
                or self._tracked_wxyz_perm.device != pos_buffer.device
            ):
                # The engine stores link quaternions as xyzw.
                self._tracked_wxyz_perm = torch.tensor(
                    (3, 0, 1, 2), dtype=torch.long, device=pos_buffer.device
                )
            if (
                self._tracked_quat_stage is None
                or self._tracked_quat_stage.shape != quat_buffer.shape
                or self._tracked_quat_stage.device != quat_buffer.device
            ):
                self._tracked_quat_stage = torch.empty_like(quat_buffer)
            torch.index_select(poses[..., 0:3], 1, indices, out=pos_buffer)
            torch.index_select(poses[..., 3:7], 1, indices, out=self._tracked_quat_stage)
            torch.index_select(
                self._tracked_quat_stage, 2, self._tracked_wxyz_perm, out=quat_buffer
            )
            torch.index_select(lin_vels, 1, indices, out=lin_buffer)
            torch.index_select(ang_vels, 1, indices, out=ang_buffer)
            self._refresh_tracked_subset_buffers()
            return

        for _prefix, field, width, wxyz in _TRACKED_SENSOR_LAYOUT:
            buffer = self._tracked_buffer(field, width)
            cache = self._tracked_field_views.setdefault(field, {})
            for index, name in enumerate(self._tracked_body_names):
                value = cache.get(index)
                if value is None:
                    # The engine returns a slice of a persistent device buffer,
                    # so the DLPack wrap is resolved once and reused.
                    link = self._model.get_link(name)
                    value = torch.from_dlpack(  # pyright: ignore[reportPrivateImportUsage]
                        getattr(link, _TRACKED_GETTERS[field])(self._data)
                    ).reshape(self._num_envs, width)
                    cache[index] = value
                if wxyz:
                    # The engine stores link quaternions as xyzw.
                    value = value[:, [3, 0, 1, 2]]
                buffer[:, index, :] = value
        self._refresh_tracked_subset_buffers()

    def _tracked_buffer(self, field: str, width: int) -> Any:
        """Return the stable ``(num_envs, nbody, width)`` block for one field."""
        import torch

        buffer = self._tracked_buffers.get(field)
        if buffer is None:
            buffer = torch.empty(
                (self._num_envs, len(self._tracked_body_names), width),
                dtype=torch.float32,
                device=self._field_view("qpos").device,
            )
            self._tracked_buffers[field] = buffer
        return buffer

    def _tracked_packed_views(self) -> dict[str, Any] | None:
        """Wrap the engine's packed per-link state blocks as Torch views.

        The per-link getters are column slices of these persistent blocks, so
        one DLPack wrap per block is enough to batch every tracked-body field
        into a single gather. Returns ``None`` when an engine build without
        the packed blocks is in use.
        """
        import torch

        if self._tracked_packed is not None:
            return self._tracked_packed
        poses = getattr(self._data, "high_level_poses", None)
        lin_vels = getattr(self._data, "_high_link_linear_vels", None)
        ang_vels = getattr(self._data, "_high_link_angular_vels", None)
        if poses is None or lin_vels is None or ang_vels is None:
            return None
        try:
            packed = {
                "poses": torch.from_dlpack(poses),  # pyright: ignore[reportPrivateImportUsage]
                "lin_vels": torch.from_dlpack(lin_vels),  # pyright: ignore[reportPrivateImportUsage]
                "ang_vels": torch.from_dlpack(ang_vels),  # pyright: ignore[reportPrivateImportUsage]
            }
        except (TypeError, ValueError, RuntimeError):
            return None
        if packed["poses"].ndim != 3 or packed["poses"].shape[0] != self._num_envs:
            return None
        self._tracked_packed = packed
        return packed

    def _tracked_link_indices(self) -> Any:
        """Resolve tracked bodies' columns in the packed per-link blocks."""
        import torch

        if self._tracked_column_indices is not None:
            return self._tracked_column_indices
        columns: list[int] = []
        for name in self._tracked_body_names:
            if not name:
                return None
            link = self._model.get_link(name)
            inner = getattr(link, "_inner", None)
            if inner is None:
                base = getattr(link, "base_link", None)
                inner = getattr(base, "_inner", None) if base is not None else None
            index = getattr(inner, "index", None)
            if not isinstance(index, int) or isinstance(index, bool):
                return None
            columns.append(index)
        packed = self._tracked_packed_views()
        if packed is None:
            return None
        link_count = int(packed["poses"].shape[1])
        if not columns or max(columns) >= link_count:
            return None
        self._tracked_column_indices = torch.tensor(
            columns, dtype=torch.long, device=packed["poses"].device
        )
        return self._tracked_column_indices

    # ------------------------------------------------------------------ #
    # Tensor lifecycle                                                    #
    # ------------------------------------------------------------------ #

    def get_tensor_execution(self) -> TensorExecution:
        return TensorExecution.DEVICE_RESIDENT

    def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
        # A selected reset republishes link kinematics, the high-level link
        # poses/velocities and the kinematics-dependent sensors (site pose/vel,
        # subtree, joint pos/vel) before returning, so every published view is
        # authoritative immediately.  Acceleration-only sensor rows still read
        # the last solved step, matching MJWarp's ``sensor_pos``/``sensor_vel``
        # refresh boundary.
        return TensorLifecycleCapabilities(
            execution=TensorExecution.DEVICE_RESIDENT,
            state_views=True,
            state_fields=_SUPPORTED_STATE_FIELDS,
            sensor_views=True,
            stepping=True,
            selected_reset=True,
            reset_randomization=True,
            device_reset_randomization=True,
            packed_reset=True,
            packed_reset_fields=frozenset(self._supported_reset_terms),
            process_topology=TensorProcessTopology.IN_PROCESS,
            data_plane=TensorDataPlane.DIRECT,
            stream_event_ownership="The caller's Torch stream orders step, reset and publication",
            torch_devices=("cuda",),
            selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
            tracked_body_views=True,
            mask_selected_reset=True,
            mask_selected_reset_full_refresh=True,
            external_graph_capture=True,
            direct_kinematics_views=True,
            explicit_view_publication=True,
        )

    def publish_tensor_views(self) -> None:
        """Publish all cold-bound state, tracked-body, and FrameQuat views in place."""
        self._require_open()
        self._publish_public_qpos()
        self._refresh_tracked_sensors()
        self._refresh_frame_quat_sensors()

    def bind_packed_reset(self, *, device: Any | None = None) -> Any:
        """Begin a device-resident packed reset with a single scatter commit."""
        from ..packed_reset import PackedResetTransaction

        return PackedResetTransaction(self, device=device)

    def get_public_state_widths(self) -> PublicStateWidths:
        return PublicStateWidths(nq=self._nq, nv=self._nv)

    def get_state_views(
        self, fields: tuple[str, ...] | str | None = None, device: Any | None = None
    ) -> Mapping[str, Any]:
        """Return live device views for requested state and direct-kinematics fields.

        ``motrix_gpu`` advertises ``direct_kinematics_views=True`` with native
        world-frame link views ``xpos``, ``xquat``, ``lin_vel_w``, and
        ``ang_vel_w`` (rather than MuJoCo's ``cvel`` + ``subtree_com`` pair),
        plus ``qpos``, ``qvel``, ``ctrl``, and ``time``.
        """
        import torch

        self._require_open()
        names = (
            ("qpos", "qvel")
            if fields is None
            else ((fields,) if isinstance(fields, str) else tuple(fields))
        )
        unknown = set(names) - _SUPPORTED_STATE_FIELDS
        if unknown:
            raise KeyError(f"unknown motrix_gpu state field(s): {sorted(unknown)}")
        views: dict[str, Any] = {}
        for name in names:
            if name == "qpos":
                views[name] = self._public_qpos_view()
            elif name == "time":
                views[name] = self._time
            elif name == "xpos":
                views[name] = self._tracked_buffers["pos_w"]
            elif name == "xquat":
                views[name] = self._tracked_buffers["quat_w"]
            elif name in ("lin_vel_w", "ang_vel_w"):
                views[name] = self._tracked_buffers[name]
            else:
                views[name] = self._field_view(name)
        if device is not None and views:
            target = torch.device(device)
            reference = next(iter(views.values()))
            if target.type != reference.device.type or (
                target.index is not None and target.index != reference.device.index
            ):
                raise ValueError(
                    "motrix_gpu state views are device-resident on "
                    f"{reference.device}; requested {target}"
                )
        return views

    def step_tensor(self, ctrl: Any, nsteps: int = 1) -> dict | None:
        import torch

        self._require_open()
        if self._pre_step_control_fn is not None:
            raise NotImplementedError(
                "motrix_gpu tensor stepping does not support host pre-step control callbacks"
            )
        if type(nsteps) is not int or nsteps < 1:
            raise ValueError("nsteps must be a positive integer")
        ctrl_tensor = self._validate_ctrl(ctrl, torch)

        ctrl_view = self._field_view("ctrl")
        if ctrl_tensor.device != ctrl_view.device:
            raise ValueError(
                f"motrix_gpu ctrl must live on {ctrl_view.device}, got {ctrl_tensor.device}"
            )

        t0 = time.perf_counter()
        ctrl_view.copy_(ctrl_tensor, non_blocking=True)
        control_upload_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        with self._warp_execution() as stream:
            self._advance_physics(nsteps, stream)
            # SDK loads persist. UniSim consumes them once per control step.
            self._link_wrenches.zero_()
            self._reset_verdicts.record(
                "step",
                self._step_errors.eq(0).all(),
                "motrix_gpu step failed (see step_result and motrixsim.gpu.StepError)",
            )
            self._refresh_contact_sensors()
        # The engine advanced ``dof_pos``; republish the public root-quaternion
        # mirror so the state views stay authoritative after the step.
        self._publish_public_qpos()
        self._refresh_tracked_sensors()
        self._refresh_frame_quat_sensors()
        self._time.add_(nsteps * self._sim_dt)
        physics_ms = (time.perf_counter() - t0) * 1000.0
        return {
            # Borrowed per-world bitmask, overwritten by the next control step.
            "step_result": self._step_errors,
            "timing": {
                "control_upload_ms": control_upload_ms,
                "physics_ms": physics_ms,
                "host_cache_refresh_ms": 0.0,
            },
        }

    def _advance_physics(self, nsteps: int, stream: Any) -> None:
        """Preserve StepError bits across SDK calls, each of which clears step_result."""
        if self._external_capture is None:
            self._model.step_n(self._data, nsteps, stream=stream)
            self._step_errors.copy_(self._step_result)
            return

        # Torch owns capture, so no nested SDK CUDA graph may be launched.
        for substep in range(nsteps):
            self._model.step_no_capture(self._data)
            if substep:
                self._step_errors.bitwise_or_(self._step_result)
            else:
                self._step_errors.copy_(self._step_result)

    @contextmanager
    def _warp_execution(self) -> Iterator[Any]:
        """Order eager engine work by events and record directly on an external stream."""
        import torch

        if self._external_capture is not None:
            yield self._external_capture.backend_stream
            return
        caller = torch.cuda.current_stream(self._device)
        with self._deps.warp.ScopedStream(self._warp_stream, sync_enter=False, sync_exit=False):
            if caller.cuda_stream == self._torch_stream.cuda_stream:
                yield self._warp_stream
                return
            self._caller_ready.record(caller)
            self._torch_stream.wait_event(self._caller_ready)
            try:
                with torch.cuda.stream(self._torch_stream):
                    yield self._warp_stream
            finally:
                self._engine_ready.record(self._torch_stream)
                caller.wait_event(self._engine_ready)

    def set_state_tensor(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: TensorResetRandomizationPayload | None = None,
    ) -> dict | None:
        import torch

        self._require_open()
        if self._external_capture is not None:
            raise GraphCaptureError("motrix_gpu external capture requires a fixed-width reset mask")
        rows = self._validate_rows(env_indices, torch)
        qpos_tensor = self._validate_state("qpos", qpos, rows.shape[0], self._nq, torch)
        qvel_tensor = self._validate_state("qvel", qvel, rows.shape[0], self._nv, torch)
        pos_view = self._field_view("qpos")
        vel_view = self._field_view("qvel")
        device = pos_view.device
        if qpos_tensor.device != device or qvel_tensor.device != device or rows.device != device:
            raise ValueError("motrix_gpu reset tensors must live on the backend device")
        if not bool(torch.isfinite(qpos_tensor).all() & torch.isfinite(qvel_tensor).all()):
            raise ValueError("motrix_gpu reset state must be finite")
        payload = self._resolve_reset_randomization(randomization, rows.numel(), torch)

        started = time.perf_counter()
        if rows.shape[0]:
            pos_view[rows] = self._engine_qpos_from_public(qpos_tensor)
            vel_view[rows] = qvel_tensor
            self._time.index_fill_(0, rows, 0)
            self._link_wrenches.index_fill_(0, rows, 0.0)
            if self._contact_results is not None:
                self._contact_results.index_fill_(0, rows, 0.0)
        mask_ms = (time.perf_counter() - started) * 1000.0

        model_update_ms = 0.0
        if payload is not None:
            update_started = time.perf_counter()
            self._apply_tensor_reset_randomization(rows, payload, torch)
            model_update_ms = (time.perf_counter() - update_started) * 1000.0

        forward_ms = 0.0
        if rows.shape[0] or payload is not None:
            forward_started = time.perf_counter()
            # Republish link kinematics, link poses/velocities and the
            # kinematics-dependent sensors for every published view.
            self._refresh_high_level()
            self._publish_public_qpos()
            self._refresh_tracked_sensors()
            self._refresh_frame_quat_sensors()
            forward_ms = (time.perf_counter() - forward_started) * 1000.0

        return {
            "timing": {
                "set_state_tensor_mask_ms": mask_ms,
                "set_state_tensor_commit_forward_ms": forward_ms,
                "set_state_tensor_host_cache_refresh_ms": 0.0,
                "set_state_tensor_model_update_ms": model_update_ms,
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
        """Commit full-width state selected by a fixed-width bool mask.

        Only true rows move; every false row keeps its authoritative value.
        Model-field randomization is device-resident only, matching the mask
        boundary's explicit device contract.

        The state commit uses full-width ``torch.where`` masked writes instead
        of ``nonzero()`` + row indexing: the write shape is fixed regardless
        of how many rows reset, no host reads the mask, and the operation is
        CUDA-graph capturable (required by ``autoreset_cuda_graph``). The
        per-row cost of writing the full width is negligible compared to the
        forward-kinematics refresh that follows.
        """
        import torch

        self._require_open()
        mask = self._validate_mask(reset_mask, torch)
        qpos_tensor = self._validate_state("qpos", qpos, self._num_envs, self._nq, torch)
        qvel_tensor = self._validate_state("qvel", qvel, self._num_envs, self._nv, torch)
        pos_view = self._field_view("qpos")
        vel_view = self._field_view("qvel")
        device = pos_view.device
        if qpos_tensor.device != device or qvel_tensor.device != device or mask.device != device:
            raise ValueError("motrix_gpu mask reset tensors must live on the backend device")
        payload = self._resolve_reset_randomization(randomization, self._num_envs, torch)

        in_capture = self._external_capture is not None
        started = time.perf_counter()
        finite_rows = torch.isfinite(qpos_tensor).all(dim=1) & torch.isfinite(qvel_tensor).all(
            dim=1
        )
        if in_capture:
            self._reset_verdicts.record(
                "state", finite_rows.all(), "motrix_gpu reset state must be finite"
            )
            mask = mask & finite_rows
        elif not bool(finite_rows.all()):
            raise ValueError("motrix_gpu reset state must be finite")
        rows = None if in_capture else mask.nonzero(as_tuple=False).reshape(-1)

        if in_capture:
            # Graph-capture mode: zero-allocation in-place masked writes.
            mask_col = mask.unsqueeze(-1)
            engine_qpos = self._engine_qpos_from_public(qpos_tensor)
            torch.where(mask_col, engine_qpos, pos_view, out=pos_view)
            torch.where(mask_col, qvel_tensor, vel_view, out=vel_view)
            self._time.masked_fill_(mask, 0)
            self._link_wrenches.masked_fill_(mask[:, None, None], 0.0)
            if self._contact_results is not None:
                self._contact_results.masked_fill_(mask_col, 0.0)
        elif rows is not None and rows.numel():
            # Eager mode: sparse row-based writes (only the reset rows move;
            # with ~13 resets per 4096-env step this is far cheaper than a
            # full-width torch.where pass).
            pos_view[rows] = self._engine_qpos_from_public(qpos_tensor.index_select(0, rows))
            vel_view[rows] = qvel_tensor.index_select(0, rows)
            self._time.index_fill_(0, rows, 0)
            self._link_wrenches.index_fill_(0, rows, 0.0)
            if self._contact_results is not None:
                self._contact_results.index_fill_(0, rows, 0.0)
        mask_ms = (time.perf_counter() - started) * 1000.0

        model_update_ms = 0.0
        if payload is not None:
            update_started = time.perf_counter()
            if in_capture:
                self._apply_tensor_reset_randomization(mask, payload, torch)
            elif rows is not None and rows.numel():
                self._apply_tensor_reset_randomization(
                    rows, self._select_payload_rows(payload, rows), torch
                )
            model_update_ms = (time.perf_counter() - update_started) * 1000.0

        forward_ms = 0.0
        if in_capture or full_refresh or (rows is not None and rows.numel()):
            forward_started = time.perf_counter()
            self._refresh_high_level()
            self._publish_public_qpos()
            self._refresh_tracked_sensors()
            self._refresh_frame_quat_sensors()
            forward_ms = (time.perf_counter() - forward_started) * 1000.0

        return {
            "timing": {
                "set_state_tensor_mask_ms": mask_ms,
                "set_state_tensor_commit_forward_ms": forward_ms,
                "set_state_tensor_host_cache_refresh_ms": 0.0,
                "set_state_tensor_model_update_ms": model_update_ms,
            }
        }

    def _select_payload_rows(
        self, payload: TensorResetRandomizationPayload, rows: Any
    ) -> TensorResetRandomizationPayload:
        return TensorResetRandomizationPayload(
            **{
                term: getattr(payload, term).index_select(0, rows)
                for term in payload.requested_terms()
            }
        )

    def _reset_term_shape(self, term: str, num_rows: int) -> tuple[int, ...]:
        """Return the canonical selected-row payload shape for one reset term."""
        if term in (RESET_TERM_KP, RESET_TERM_KD):
            return (num_rows, self._nu)
        if term == RESET_TERM_BODY_MASS:
            return (num_rows, self._num_links)
        if term == RESET_TERM_BODY_IPOS:
            return (num_rows, self._num_links, 3)
        if term == RESET_TERM_GEOM_FRICTION:
            return (num_rows, self._num_geoms, 3)
        if term in self._reset_tables:
            return (num_rows, *self._reset_tables[term].shape[1:])
        raise KeyError(f"unknown motrix_gpu reset term {term!r}")

    def _valid_override_rows(self, term: str, value: Any, torch: Any) -> Any:
        """Validate each world independently, without reading a device scalar."""
        valid = torch.isfinite(value)
        if term in _DOF_TERMS:
            valid &= value >= 0
        elif term == RESET_TERM_GEOM_SIZE:
            valid &= torch.where(self._size_axes, value > 0, value == self._size_reference)
        elif term in _CONTACT_TERMS:
            supported = valid_contact_rows(term, value)
            unchanged = (value == self._contact_reference[term]).all(dim=-1)
            valid &= (unchanged | (self._contact_columns & supported)).unsqueeze(-1)
        return valid.flatten(1).all(dim=1)

    def _resolve_reset_randomization(
        self, randomization: TensorResetRandomizationPayload | None, num_rows: int, torch: Any
    ) -> TensorResetRandomizationPayload | None:
        """Validate all terms before committing state or overrides."""
        if randomization is None:
            return None
        validate_tensor_reset_payload(
            randomization,
            device=self._device,
            allowed_terms=self._supported_reset_terms,
        )
        requested = randomization.requested_terms()
        if not requested:
            return None
        for term in sorted(requested):
            value = getattr(randomization, term)
            expected = self._reset_term_shape(term, num_rows)
            if value.dtype != torch.float32 or tuple(value.shape) != expected:
                raise ValueError(
                    f"motrix_gpu reset term {term!r} requires float32 and shape {expected}, "
                    f"got {value.dtype} and {tuple(value.shape)}"
                )
            valid = self._valid_override_rows(term, value, torch).all()
            message = f"motrix_gpu reset term {term!r} must be finite and in the supported domain"
            if term in self._gain_views and self._non_joint_columns.numel():
                valid = valid & (value.index_select(1, self._non_joint_columns) == 0).all()
                message += " with zero values for non-joint actuators"
            if self._external_capture is not None:
                self._reset_verdicts.record(term, valid, message)
            elif not bool(valid):
                raise ValueError(message)
        return randomization

    def _apply_tensor_reset_randomization(
        self, rows: Any, payload: TensorResetRandomizationPayload, torch: Any
    ) -> None:
        """Scatter through either sparse row indices or a graph-safe full-width mask."""
        for term, buffer in self._gain_views.items():
            values = getattr(payload, term)
            if values is None or not self._gain_slots.numel():
                continue
            values = values.index_select(1, self._gain_columns)
            if rows.dtype == torch.bool:
                current = buffer.index_select(1, self._gain_slots)
                values = torch.where(rows[:, None] & torch.isfinite(values), values, current)
                buffer.index_copy_(1, self._gain_slots, values)
            else:
                buffer[rows[:, None], self._gain_slots[None, :]] = values

        for term, table in self._reset_tables.items():
            value = getattr(payload, term)
            if value is None:
                continue
            if rows.dtype == torch.bool:
                selected = rows & self._valid_override_rows(term, value, torch)
                mask = selected.view(-1, *([1] * (table.ndim - 1)))
                table.copy_(torch.where(mask, value, table))
            else:
                table.index_copy_(0, rows, value)
        if payload.geom_friction is not None:
            self._apply_geom_friction_override(rows, payload.geom_friction, torch)
        if payload.body_mass is not None or payload.body_ipos is not None:
            self._apply_link_inertia_override(rows, payload.body_mass, payload.body_ipos, torch)

    def tensor_validation_verdicts(self) -> DeviceVerdicts | None:
        return self._reset_verdicts if len(self._reset_verdicts) else None

    def _apply_geom_friction_override(self, rows: Any, values: Any, torch: Any) -> None:
        """Update the 1.1 per-geom table shared by all colliders of each geom."""
        buffer = self._override_views["geom_friction"]
        # The SDK leaves the full slide/spin/roll triple unchanged for a negative axis.
        valid = (values >= 0.0).all(dim=-1, keepdim=True)
        if rows.dtype == torch.bool:
            buffer.copy_(torch.where(rows[:, None, None] & valid, values, buffer))
        else:
            buffer[rows] = torch.where(valid, values, buffer.index_select(0, rows))

    def _prepare_link_inertia_indices(self, device: Any, torch: Any) -> None:
        if self._link_inertia_indices is not None:
            return
        physical = np.flatnonzero(self._link_low_indices >= 0)
        low = self._link_low_indices[physical]
        unique_low, first_link = np.unique(low, return_index=True)
        self._eye3 = torch.eye(3, dtype=torch.float32, device=device)
        self._link_inertia_indices = (
            torch.as_tensor(physical, dtype=torch.int64, device=device),
            torch.as_tensor(low, dtype=torch.int64, device=device),
            torch.as_tensor(unique_low, dtype=torch.int64, device=device),
            torch.as_tensor(first_link, dtype=torch.int64, device=device),
            torch.as_tensor(self._link_low_rotations[physical], device=device),
            torch.as_tensor(self._link_low_translations[physical], device=device),
            torch.arange(self._num_envs, dtype=torch.int64, device=device),
        )

    def _apply_link_inertia_override(
        self, rows: Any, mass_values: Any, com_values: Any, torch: Any
    ) -> None:
        """Apply link mass / CoM for index rows or a fixed-width mask.

        MotrixSim keys the simulated inertia by low-level body while the public
        override is keyed by apparent link.  This mirrors the engine's
        ``ApparentLink::override_mass_properties``: store the link's own final
        values and scatter the difference of the corresponding spatial inertias
        into the shared low-level body, so welded children compose exactly like
        the CPU engine.
        """
        if int(rows.numel()) == 0:
            return
        overrides = self._low_overrides()
        mass_buffer = self._override_views["apparent_link_mass"]
        com_buffer = self._override_views["apparent_link_com"]
        device = mass_buffer.device
        self._prepare_link_inertia_indices(device, torch)
        assert self._link_inertia_indices is not None
        physical_columns, low_indices, unique_low, first_link, rotation, translation, all_rows = (
            self._link_inertia_indices
        )
        if not physical_columns.numel():
            return
        mask = rows if rows.dtype == torch.bool else None
        if mask is not None:
            rows = all_rows
        old_mass = mass_buffer.index_select(0, rows).index_select(1, physical_columns)
        old_com = com_buffer.index_select(0, rows).index_select(1, physical_columns)
        new_mass = old_mass.clone()
        new_com = old_com.clone()
        if mass_values is not None:
            candidate = mass_values.index_select(1, physical_columns)
            new_mass = torch.where(
                torch.isfinite(candidate) & (candidate > 0.0), candidate, new_mass
            )
        if com_values is not None:
            candidate = com_values.index_select(1, physical_columns)
            new_com = torch.where(
                torch.isfinite(candidate).all(dim=-1, keepdim=True), candidate, new_com
            )

        if mask is not None:
            new_mass = torch.where(mask[:, None], new_mass, old_mass)
            new_com = torch.where(mask[:, None, None], new_com, old_com)

        delta_mass = new_mass - old_mass
        delta_h = new_mass.unsqueeze(-1) * new_com - old_mass.unsqueeze(-1) * old_com

        def skew(vector: Any) -> Any:
            zero = torch.zeros_like(vector[..., 0])
            return torch.stack(
                (
                    torch.stack((zero, -vector[..., 2], vector[..., 1]), dim=-1),
                    torch.stack((vector[..., 2], zero, -vector[..., 0]), dim=-1),
                    torch.stack((-vector[..., 1], vector[..., 0], zero), dim=-1),
                ),
                dim=-2,
            )

        eye3 = self._eye3
        assert eye3 is not None

        def parallel_axis(center: Any) -> Any:
            squared = (center * center).sum(dim=-1).unsqueeze(-1).unsqueeze(-1)
            return squared * eye3 - center.unsqueeze(-1) * center.unsqueeze(-2)

        delta_inertia = new_mass.unsqueeze(-1).unsqueeze(-1) * parallel_axis(
            new_com
        ) - old_mass.unsqueeze(-1).unsqueeze(-1) * parallel_axis(old_com)

        h_minus_mr = delta_h - delta_mass.unsqueeze(-1) * translation
        skew_translation = skew(translation).unsqueeze(0)
        inner = (
            delta_inertia + skew_translation @ skew(delta_h) + skew(h_minus_mr) @ skew_translation
        )
        low_delta_h = torch.einsum("hij,rhj->rhi", rotation, h_minus_mr)
        low_delta_inertia = rotation.unsqueeze(0) @ inner @ rotation.transpose(-1, -2).unsqueeze(0)
        delta = torch.cat(
            (
                delta_mass.unsqueeze(-1),
                low_delta_h,
                low_delta_inertia.reshape(delta_mass.shape[0], physical_columns.numel(), 9),
            ),
            dim=-1,
        )

        num_low_links = int(overrides.link_rbi.shape[1])
        rbi = self._flat_torch_view(
            "link_rbi",
            overrides.link_rbi,
            self._num_envs * num_low_links * _RBI_STRIDE,
            torch,
        ).view(self._num_envs * num_low_links, _RBI_STRIDE)
        flat_indices = rows.unsqueeze(1) * num_low_links + low_indices.unsqueeze(0)
        rbi.index_add_(0, flat_indices.reshape(-1), delta.reshape(-1, _RBI_STRIDE))

        mass_buffer[rows.unsqueeze(1), physical_columns.unsqueeze(0)] = new_mass
        com_buffer[rows.unsqueeze(1), physical_columns.unsqueeze(0)] = new_com

        # Some 1.1 solver paths consume the rigid-body inertia directly.
        if overrides.link_spatial_inertia is None:
            return

        updated = rbi.index_select(0, flat_indices.reshape(-1)).view(
            int(rows.shape[0]), physical_columns.numel(), _RBI_STRIDE
        )
        mass = updated[..., 0]
        first_moment = updated[..., 1:4]
        inertia = updated[..., 4:13].view(int(rows.shape[0]), physical_columns.numel(), 3, 3)
        matrices = torch.zeros(
            (int(rows.shape[0]), physical_columns.numel(), 6, 6),
            dtype=updated.dtype,
            device=device,
        )
        matrices[..., :3, :3] = inertia
        matrices[..., :3, 3:] = skew(first_moment)
        matrices[..., 3:, :3] = skew(first_moment).transpose(-1, -2)
        matrices[..., 3:, 3:] = mass.unsqueeze(-1).unsqueeze(-1) * eye3

        spatial = self._flat_torch_view(
            "link_spatial_inertia",
            overrides.link_spatial_inertia,
            self._num_envs * num_low_links * _SPATIAL_INERTIA_STRIDE,
            torch,
        ).view(self._num_envs * num_low_links, _SPATIAL_INERTIA_STRIDE)
        chosen = matrices.index_select(1, first_link).flatten(start_dim=2)
        spatial_indices = rows.unsqueeze(1) * num_low_links + unique_low.unsqueeze(0)
        if mask is not None:
            chosen = torch.where(mask[:, None, None], chosen, spatial[spatial_indices])
        spatial[spatial_indices.reshape(-1)] = chosen.reshape(-1, _SPATIAL_INERTIA_STRIDE)

    def _interval_term_handlers(self) -> dict[str, Callable[[IntervalTermOp], None]]:
        """Return the interval terms this adapter can apply without a reset."""
        if self._interval_handler_cache is None:
            handlers: dict[str, Callable[[IntervalTermOp], None]] = {
                INTERVAL_TERM_BODY_FORCE: self._apply_interval_wrench,
                INTERVAL_TERM_BODY_TORQUE: self._apply_interval_wrench,
            }
            if self._root_body_id is not None and self._root_qvel_start is not None:
                handlers.update(
                    {
                        INTERVAL_TERM_PUSH: self._apply_interval_wrench,
                        INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA: (
                            self._apply_root_linear_velocity_delta
                        ),
                        INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA: (
                            self._apply_root_angular_velocity_delta
                        ),
                    }
                )
            self._interval_handler_cache = handlers
        return self._interval_handler_cache

    def apply_body_force(
        self, body_ids: np.ndarray, force: np.ndarray, torque: np.ndarray | None = None
    ) -> None:
        """Accumulate world-frame loads about each link COM for the next control step."""
        import torch

        self._require_open()
        if self._external_capture is not None:
            raise ValueError("use device interval payloads during motrix_gpu graph capture")
        ids = torch.as_tensor(body_ids, device=self._device)
        values = torch.as_tensor(force, device=self._device, dtype=torch.float32)
        if torque is not None:
            moments = torch.as_tensor(torque, device=self._device, dtype=torch.float32)
            if moments.shape != values.shape or values.shape[-1:] != (3,):
                raise ValueError("body force and torque must have matching xyz shapes")
            values = torch.cat((values, moments), dim=-1)
        self._add_wrench(ids, values, 0, 6 if torque is not None else 3)

    def _apply_interval_wrench(self, op: IntervalTermOp) -> None:
        import torch

        if op.term == INTERVAL_TERM_PUSH:
            force = (
                op.payload.push_force
                if isinstance(op.payload, TensorIntervalPayload)
                else op.payload
            )
            if force is None or not isinstance(force, torch.Tensor) or force.ndim != 2:
                raise ValueError("motrix_gpu push requires a force tensor of shape (num_envs, 3)")
            self._add_wrench(None, force[:, None, :], 0, 3)
        else:
            start = 3 if op.term == INTERVAL_TERM_BODY_TORQUE else 0
            self._add_wrench(require_op_body_ids(op), op.payload, start, start + 3)

    def _add_wrench(self, ids: Any, values: Any, start: int, stop: int) -> None:
        import torch

        loads = self._link_wrenches[..., start:stop]
        if ids is not None:
            if (
                not isinstance(ids, torch.Tensor)
                or ids.ndim != 1
                or ids.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("motrix_gpu body_ids must be a 1-D integer tensor")
            if self._external_capture is not None and ids.device != loads.device:
                raise ValueError("motrix_gpu captured body_ids must be on the backend device")
            ids = ids.to(device=loads.device, dtype=torch.long)
        expected = (self._num_envs, 1 if ids is None else ids.numel(), stop - start)
        if (
            not isinstance(values, torch.Tensor)
            or not values.is_floating_point()
            or tuple(values.shape) != expected
        ):
            raise ValueError(f"motrix_gpu wrench requires floating data of shape {expected}")
        if self._external_capture is not None and values.device != loads.device:
            raise ValueError("motrix_gpu captured loads must be on the backend device")
        values = values.to(device=loads.device, dtype=loads.dtype)
        valid = torch.isfinite(values).all()
        if ids is not None:
            valid = valid & ((ids >= 0) & (ids < self._num_links)).all()
        message = "motrix_gpu wrench requires finite loads and in-range body_ids"
        if self._external_capture is not None:
            self._reset_verdicts.record("wrench", valid, message)
            values = torch.where(valid, values, 0.0)
            if ids is not None:
                ids = ids.clamp(0, self._num_links - 1)
        elif not bool(valid):
            raise ValueError(message)
        if ids is None:
            assert self._root_body_id is not None
            loads[:, self._root_body_id].add_(values[:, 0])
        else:
            loads.index_add_(1, ids, values)

    def _validate_root_velocity_op(self, op: IntervalTermOp) -> np.ndarray:
        """Validate a root velocity-delta op and return its ``(W, 3)`` payload."""
        if self._root_body_id is None:
            raise NotImplementedError(
                "motrix_gpu interval velocity perturbation requires a leading free root"
            )
        body_ids = _interval_value_to_numpy(require_op_body_ids(op))
        if (
            body_ids.ndim != 1
            or not np.issubdtype(body_ids.dtype, np.integer)
            or np.issubdtype(body_ids.dtype, np.bool_)
        ):
            raise TypeError(
                "motrix_gpu interval velocity body_ids must be a 1-D integer array, "
                f"got shape={body_ids.shape}, dtype={body_ids.dtype}"
            )
        if body_ids.size != 1 or int(body_ids[0]) != self._root_body_id:
            raise NotImplementedError(
                "motrix_gpu interval velocity perturbation only supports the configured "
                f"root body (id={self._root_body_id}); received body_ids="
                f"{body_ids.tolist()}"
            )
        payload = _interval_value_to_numpy(op.payload)
        expected = (self._num_envs, 1, 3)
        if payload.shape != expected:
            raise ValueError(
                f"motrix_gpu interval velocity payload must have shape {expected}, "
                f"got {payload.shape}"
            )
        if not np.issubdtype(payload.dtype, np.floating) or not np.isfinite(payload).all():
            raise ValueError("motrix_gpu interval velocity payload must be finite floating data")
        return payload[:, 0, :]

    def _resolve_root_velocity_delta(self, op: IntervalTermOp, torch: Any) -> Any:
        """Validate a root velocity-delta op and return a ``(W, 3)`` device tensor.

        Device-resident Torch payloads stay entirely on the CUDA device with
        zero host synchronization (CUDA-graph capturable); CPU/NumPy payloads
        are validated on host and uploaded once.
        """
        if self._root_body_id is None:
            raise NotImplementedError(
                "motrix_gpu interval velocity perturbation requires a leading free root"
            )
        raw_ids = require_op_body_ids(op)
        raw_payload = op.payload
        qvel = self._field_view("qvel")
        if isinstance(raw_payload, torch.Tensor) and raw_payload.device.type != "cpu":
            if raw_payload.device != qvel.device:
                raise ValueError(
                    f"motrix_gpu interval velocity payload must live on {qvel.device}, "
                    f"got {raw_payload.device}"
                )
            if tuple(raw_payload.shape) != (self._num_envs, 1, 3):
                raise ValueError(
                    f"motrix_gpu interval velocity payload must have shape "
                    f"{(self._num_envs, 1, 3)}, got {tuple(raw_payload.shape)}"
                )
            if not raw_payload.is_floating_point():
                raise ValueError(
                    "motrix_gpu interval velocity payload must be finite floating data"
                )
            if isinstance(raw_ids, torch.Tensor) and raw_ids.device.type != "cpu":
                if raw_ids.ndim != 1 or raw_ids.dtype not in (torch.int32, torch.int64):
                    raise TypeError(
                        "motrix_gpu interval velocity body_ids must be a 1-D integer tensor"
                    )
                if int(raw_ids.numel()) != 1:
                    raise NotImplementedError(
                        "motrix_gpu interval velocity perturbation only supports the configured "
                        f"root body (id={self._root_body_id})"
                    )
                id_ok = (raw_ids == self._root_body_id).all()
                if self._external_capture is not None:
                    self._reset_verdicts.record(
                        "interval_root_body_id",
                        id_ok,
                        "motrix_gpu interval velocity perturbation only supports "
                        f"root body {self._root_body_id}",
                    )
                elif not bool(id_ok):
                    raise NotImplementedError(
                        "motrix_gpu interval velocity perturbation only supports the configured "
                        f"root body (id={self._root_body_id})"
                    )
            else:
                body_ids = _interval_value_to_numpy(raw_ids)
                if (
                    body_ids.ndim != 1
                    or not np.issubdtype(body_ids.dtype, np.integer)
                    or np.issubdtype(body_ids.dtype, np.bool_)
                ):
                    raise TypeError(
                        "motrix_gpu interval velocity body_ids must be a 1-D integer array, "
                        f"got shape={body_ids.shape}, dtype={body_ids.dtype}"
                    )
                if body_ids.size != 1 or int(body_ids[0]) != self._root_body_id:
                    raise NotImplementedError(
                        "motrix_gpu interval velocity perturbation only supports the configured "
                        f"root body (id={self._root_body_id}); received body_ids="
                        f"{body_ids.tolist()}"
                    )
            finite = torch.isfinite(raw_payload).all()
            if self._external_capture is not None:
                self._reset_verdicts.record(
                    "interval_velocity_delta",
                    finite,
                    "motrix_gpu interval velocity payload must be finite floating data",
                )
            elif not bool(finite):
                raise ValueError(
                    "motrix_gpu interval velocity payload must be finite floating data"
                )
            return raw_payload[:, 0, :].to(dtype=qvel.dtype)
        payload = self._validate_root_velocity_op(op)
        return torch.as_tensor(payload, dtype=qvel.dtype, device=qvel.device)

    def _apply_root_linear_velocity_delta(self, op: IntervalTermOp) -> None:
        """Add a world-frame linear velocity delta to the root qvel slice."""
        import torch

        delta = self._resolve_root_velocity_delta(op, torch)
        assert self._root_qvel_start is not None
        qvel = self._field_view("qvel")
        qvel[:, self._root_qvel_start : self._root_qvel_start + 3] += delta
        self._refresh_after_interval_velocity_write()

    def _apply_root_angular_velocity_delta(self, op: IntervalTermOp) -> None:
        """Rotate a world-frame angular delta into the root's local qvel frame."""
        import torch

        world_delta = self._resolve_root_velocity_delta(op, torch)
        assert self._root_qvel_start is not None and self._root_qpos_start is not None
        qpos = self._field_view("qpos")
        qvel = self._field_view("qvel")
        quaternion = qpos[:, self._root_qpos_start + 3 : self._root_qpos_start + 7]
        vector_part = quaternion[:, :3]
        scalar_part = quaternion[:, 3]
        # MuJoCo free-joint angular velocity is local-frame; the inverse rotation
        # is v - w * (2 q_v x v) + q_v x (2 q_v x v).
        cross = 2.0 * torch.linalg.cross(vector_part, world_delta)
        local_delta = (
            world_delta - scalar_part.unsqueeze(-1) * cross + torch.linalg.cross(vector_part, cross)
        )
        qvel[:, self._root_qvel_start + 3 : self._root_qvel_start + 6] += local_delta
        self._refresh_after_interval_velocity_write()

    def _refresh_after_interval_velocity_write(self) -> None:
        """Order the Torch qvel write before Warp kinematics and republish views."""
        self._refresh_high_level()
        self._refresh_tracked_sensors()
        self._refresh_frame_quat_sensors()

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def materialize(self) -> None:
        self._require_open()

    def close(self) -> None:
        if self._closed:
            return
        import torch

        torch.cuda.synchronize(self._device)
        self._data.close()
        self._closed = True
        self._state_torch_views.clear()
        self._struct_flat_views.clear()
        self._interval_handler_cache = None
        self._tracked_field_views.clear()
        self._tracked_buffers.clear()
        self._tracked_subset_buffers.clear()
        self._sensor_torch_views.clear()
        self._frame_quat_raw_views.clear()
        self._frame_quat_public_views.clear()
        self._gain_views.clear()
        self._override_views.clear()
        self._reset_tables.clear()
        self._link_wrenches = None
        self._step_result = None
        self._step_errors = None
        self._contact_reference.clear()
        self._tracked_packed = None
        self._tracked_column_indices = None
        self._tracked_quat_stage = None
        self._tracked_wxyz_perm = None
        self._public_column_index = None
        self._public_source_index = None
        self._engine_source_index = None
        self._link_inertia_indices = None
        self._eye3 = None
        self._qpos_public = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._data = None
        self._model = None

    # ------------------------------------------------------------------ #
    # Internals                                                           #
    # ------------------------------------------------------------------ #

    def _require_open(self) -> None:
        release_parked()
        if self._closed:
            raise RuntimeError("motrix_gpu backend is closed")

    @contextmanager
    def torch_graph_capture_scope(
        self,
        torch_stream: Any | None = None,
        *,
        capture_error_mode: str = "global",
    ) -> Iterator[ExternalGraphCapture]:
        """Record motrix_gpu tensor stepping and mask reset into a Torch CUDA graph.

        The active Torch capture stream is bridged to Warp via
        ``wp.stream_from_torch``, made current with ``wp.ScopedStream``, and
        registered as an *external* capture so the engine's temporary
        allocations become graph memory nodes. The engine's internal step
        graph is bypassed during external capture so its Warp kernels are
        recorded directly into the owner's graph.
        """
        import torch

        wp = self._deps.warp
        modes = {
            "global": wp.CaptureMode.GLOBAL,
            "thread_local": wp.CaptureMode.THREAD_LOCAL,
            "relaxed": wp.CaptureMode.RELAXED,
        }
        if capture_error_mode not in modes:
            raise ValueError(
                f"capture_error_mode must be one of {tuple(modes)}, got {capture_error_mode!r}"
            )
        self._require_open()
        if self._external_capture is not None:
            raise GraphCaptureError("motrix_gpu already has an active external capture")
        device = self._field_view("qpos").device
        stream = torch.cuda.current_stream(device) if torch_stream is None else torch_stream
        if not isinstance(stream, torch.cuda.Stream) or stream.device != device:
            raise ValueError(f"motrix_gpu capture stream must be a torch.cuda.Stream on {device}")
        warp_stream = warp_stream_from_torch(wp, stream)
        if not warp_stream.is_capturing:
            raise GraphCaptureError(
                "motrix_gpu torch_graph_capture_scope must run inside an active "
                "Torch CUDA graph capture on its stream"
            )
        capture = ExternalGraphCapture(torch_stream=stream, backend_stream=warp_stream)
        warp_capture = wp.ScopedCapture(
            stream=warp_stream,
            external=True,
            capture_mode=modes[capture_error_mode],
        )
        self._external_capture = capture
        with _suspend_gc(), capture_scope_active():
            try:
                with (
                    closing_capture(capture),
                    wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False),
                    warp_capture,
                ):
                    yield capture
                capture.backend_graph = warp_capture.graph
            finally:
                self._external_capture = None

    def _refresh_high_level(self) -> None:
        """Publish link kinematics and kinematics sensors without stepping dynamics."""
        with self._warp_execution():
            self._model.forward_kinematic(self._data)

    def _device_arrays(self) -> dict[str, Any]:
        return {
            "qpos": self._data.dof_pos,
            "qvel": self._data.dof_vel,
            "ctrl": self._data.actuator_ctrls,
        }

    def _field_view(self, name: str) -> Any:
        import torch

        view = self._state_torch_views.get(name)
        if view is None:
            try:
                view = torch.from_dlpack(self._device_arrays()[name])  # pyright: ignore[reportPrivateImportUsage]
            except Exception as exc:  # pragma: no cover - CUDA Torch is required
                raise RuntimeError(
                    "motrix_gpu device views require a CUDA Torch build that can wrap "
                    "the MotrixSim GPU arrays through DLPack"
                ) from exc
            self._state_torch_views[name] = view
        return view

    def _validate_ctrl(self, ctrl: Any, torch: Any) -> Any:
        if not isinstance(ctrl, torch.Tensor):
            raise TypeError("motrix_gpu tensor ctrl must be a torch.Tensor")
        if ctrl.dtype != torch.float32:
            raise TypeError(f"motrix_gpu tensor ctrl must be float32, got {ctrl.dtype}")
        if tuple(ctrl.shape) != (self._num_envs, self._nu):
            raise ValueError(
                f"motrix_gpu tensor ctrl must have shape {(self._num_envs, self._nu)}, "
                f"got {tuple(ctrl.shape)}"
            )
        if not ctrl.is_contiguous():
            raise ValueError("motrix_gpu tensor ctrl must be contiguous")
        return ctrl

    def _validate_rows(self, rows: Any, torch: Any) -> Any:
        if not isinstance(rows, torch.Tensor):
            raise TypeError("motrix_gpu env_indices must be a torch.Tensor")
        if rows.dtype != torch.int64 or rows.ndim != 1 or not rows.is_contiguous():
            raise TypeError("motrix_gpu env_indices must be a contiguous 1-D int64 tensor")
        if rows.numel():
            values = rows.detach().cpu()
            if int(values.min()) < 0 or int(values.max()) >= self._num_envs:
                raise ValueError("motrix_gpu env_indices must be in [0, num_envs)")
            if int(torch.unique(values).numel()) != int(values.numel()):
                raise ValueError("motrix_gpu env_indices must be unique")
        return rows

    def _validate_mask(self, mask: Any, torch: Any) -> Any:
        if not isinstance(mask, torch.Tensor):
            raise TypeError("motrix_gpu reset_mask must be a torch.Tensor")
        if mask.dtype != torch.bool or mask.ndim != 1 or not mask.is_contiguous():
            raise TypeError("motrix_gpu reset_mask must be a contiguous 1-D bool tensor")
        if int(mask.shape[0]) != self._num_envs:
            raise ValueError(
                f"motrix_gpu reset_mask must have shape {(self._num_envs,)}, "
                f"got {tuple(mask.shape)}"
            )
        return mask

    def _validate_state(self, name: str, value: Any, rows: int, width: int, torch: Any) -> Any:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"motrix_gpu {name} must be a torch.Tensor")
        if value.dtype != torch.float32:
            raise TypeError(f"motrix_gpu {name} must be float32, got {value.dtype}")
        if tuple(value.shape) != (rows, width):
            raise ValueError(
                f"motrix_gpu {name} must have shape {(rows, width)}, got {tuple(value.shape)}"
            )
        if not value.is_contiguous():
            raise ValueError(f"motrix_gpu {name} must be contiguous")
        return value


__all__ = ["MotrixGpuBackend"]
