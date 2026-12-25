"""Lazy factories for the optional engine adapters and the plugin contracts.

Every plugin contract declares its plugin identities in a manifest, fixes the
output shape before anything is imported, resolves an available identity to a
separately distributed package, and fails closed when that package or its
entry point is missing. The ray-caster and batch-renderer manifests and
factories both run on the declarations in :mod:`unisim.manifest` and on the
dispatch defined here.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import entry_points
from typing import Any, Generic, TypeVar, cast, overload

import numpy as np

from .backend.base import SimBackend
from .backend.deformable import DeformableBackend
from .capabilities.deformables import get_deformable_capabilities
from .capabilities.validation import (
    SemanticRequirements,
    SemanticValidationError,
    validate_semantic_requirements,
)
from .errors import BackendError, OptionalDependencyError
from .manifest import (
    DEFORMABLE_BACKEND_SPECS,
    PERCEPTION_CONTRACT_VERSION,
    PERCEPTION_CONTRACT_VERSION_ATTRIBUTE,
    REFERENCE_PLUGIN,
    PluginSpec,
    adapter_spec,
    plugin_blocker,
)
from .perception.batch_render import BatchRenderer, batch_renderer_spec
from .perception.fake_ray import FakeRayCaster
from .perception.fake_render import FakeBatchRenderer
from .perception.ray_query import RayCaster, ray_caster_spec
from .perception.tactile import TactileSensor
from .scene import DeformableSceneCfg, SceneCfg, require_scene_composition_support


def create_deformable_backend(
    backend_type: str,
    scene: DeformableSceneCfg,
    num_envs: int = 1,
    sim_dt: float = 0.01,
    *,
    semantic_requirements: SemanticRequirements | None = None,
    **kwargs: Any,
) -> DeformableBackend:
    """Create a native finite-element simulation without loading unrelated SDKs."""
    spec = next((spec for spec in DEFORMABLE_BACKEND_SPECS if spec.name == backend_type), None)
    if spec is None:
        raise ValueError(f"unknown UniSim deformable backend: {backend_type!r}")
    if spec.status != "available":
        raise BackendError(f"deformable backend {backend_type!r} is not currently available")
    if semantic_requirements is not None:
        validate_semantic_requirements(
            get_deformable_capabilities(backend_type), semantic_requirements
        )
        if semantic_requirements.configuration:
            raise SemanticValidationError(
                f"{backend_type}/deformable: no materialized configuration report is available"
            )
    if backend_type == "newton":
        from .backend.newton.deformable import NewtonDeformableBackend

        return NewtonDeformableBackend(scene, num_envs, sim_dt, **kwargs)
    if backend_type == "isaacsim":
        from .backend.isaacsim.deformable import IsaacSimDeformableBackend

        return IsaacSimDeformableBackend(scene, num_envs, sim_dt, **kwargs)
    if backend_type == "libuipc":
        from .backend.libuipc.deformable import LibuipcDeformableBackend

        return LibuipcDeformableBackend(scene, num_envs, sim_dt, **kwargs)
    if backend_type == "superdex":
        from .backend.superdex.deformable import SuperdexDeformableBackend

        return SuperdexDeformableBackend(scene, num_envs, sim_dt, **kwargs)
    raise BackendError(f"deformable backend {backend_type!r} has no adapter implementation")


@overload
def create_backend(
    backend_type: str,
    scene: DeformableSceneCfg,
    num_envs: int = 1,
    sim_dt: float | None = None,
    *,
    semantic_requirements: SemanticRequirements | None = None,
    **kwargs: Any,
) -> DeformableBackend: ...


@overload
def create_backend(
    backend_type: str,
    scene: SceneCfg | None = None,
    num_envs: int = 1,
    sim_dt: float | None = None,
    *,
    semantic_requirements: SemanticRequirements | None = None,
    **kwargs: Any,
) -> SimBackend: ...


def create_backend(
    backend_type: str,
    scene: SceneCfg | DeformableSceneCfg | None = None,
    num_envs: int = 1,
    sim_dt: float | None = None,
    *,
    semantic_requirements: SemanticRequirements | None = None,
    **kwargs: Any,
) -> SimBackend | DeformableBackend:
    """Construct a backend, optionally requiring declared and materialized semantics.

    A DeformableSceneCfg selects the finite-element adapter contract. An omitted
    sim_dt uses the adapter configuration or defaults to 0.01 seconds.

    Strict requirements are checked on the cold path only. Existing adapter
    audits remain authoritative when requirements are omitted. A failed
    post-construction check releases scene assets and any worker resources.
    """
    if isinstance(scene, DeformableSceneCfg):
        return create_deformable_backend(
            backend_type,
            scene,
            num_envs,
            0.01 if sim_dt is None else sim_dt,
            semantic_requirements=semantic_requirements,
            **kwargs,
        )
    if semantic_requirements is None:
        return _create_backend(backend_type, scene, num_envs, sim_dt, **kwargs)
    if not isinstance(semantic_requirements, SemanticRequirements):
        raise TypeError("semantic_requirements must be SemanticRequirements or None")
    from .capabilities import CapabilityReport, CapabilityScope, get_adapter_capabilities

    if backend_type == "fake":
        declaration = CapabilityReport(CapabilityScope("fake", semantic_requirements.profile))
    else:
        declaration = get_adapter_capabilities(backend_type, profile=semantic_requirements.profile)
    if isinstance(scene, SceneCfg) and scene.deformable_meshes:
        coupled = get_deformable_capabilities(backend_type, profile="coupled")
        declaration = replace(
            declaration, declarations=(*declaration.declarations, *coupled.declarations)
        )
    # These keys are aggregated from the existing instance capabilities, never
    # duplicated in the static inventory. Check them as soon as the instance exists.
    static_features = tuple(
        name
        for name in semantic_requirements.features
        if not name.startswith(("dr.", "play.", "variant."))
    )
    preflight = replace(
        semantic_requirements,
        features=static_features,
        settings=(),
        approximations=tuple(
            name for name in semantic_requirements.approximations if name in static_features
        ),
        require_runtime_verified=False,
    )
    validate_semantic_requirements(declaration, preflight)
    backend = _create_backend(backend_type, scene, num_envs, sim_dt, **kwargs)
    try:
        # Strict binding completes the cold lifecycle before inspecting settings
        # or authoritative instance declarations. In particular, subprocess
        # reports cannot exist before the worker's handshake.
        backend.materialize()
        report = backend.get_import_report()
        validate_semantic_requirements(
            backend.get_capabilities(profile=semantic_requirements.profile),
            semantic_requirements,
            report,
        )
    except BaseException as error:
        try:
            try:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            finally:
                backend.cleanup_scene_assets()
        except BaseException as cleanup_error:
            raise error from cleanup_error
        finally:
            close = None
            del backend
        raise
    return backend


def _create_backend(
    backend_type: str,
    scene: SceneCfg | None,
    num_envs: int,
    sim_dt: float | None,
    **kwargs: Any,
) -> SimBackend:
    """Dispatch to the selected adapter without importing unrelated SDKs."""
    require_scene_composition_support(scene, backend_type)
    if isinstance(scene, SceneCfg):
        scene.validate_composition(num_envs)
    body_state_required = kwargs.pop("body_state_required", False)
    if not isinstance(body_state_required, bool):
        raise TypeError("body_state_required must be bool")
    tracked_body_names = kwargs.pop("tracked_body_names", None)
    if tracked_body_names is not None:
        if isinstance(tracked_body_names, (str, bytes)) or not isinstance(
            tracked_body_names, Sequence
        ):
            raise TypeError("tracked_body_names must be a sequence of body names or None")
        if not tracked_body_names or any(
            not isinstance(name, str) or not name for name in tracked_body_names
        ):
            raise ValueError("tracked_body_names must contain non-empty body names")
        if len(set(tracked_body_names)) != len(tracked_body_names):
            raise ValueError(f"tracked_body_names must be unique: {tuple(tracked_body_names)}")
    if tracked_body_names is not None and backend_type not in {"mujoco", "mjwarp", "enjade"}:
        raise TypeError("tracked_body_names requires mujoco, mjwarp or enjade")
    if tracked_body_names is not None and not body_state_required:
        raise ValueError("tracked_body_names requires body_state_required=True")
    refresh_pre_step_body_state = kwargs.pop("refresh_pre_step_body_state", None)
    if refresh_pre_step_body_state is not None and not isinstance(
        refresh_pre_step_body_state, bool
    ):
        raise TypeError("refresh_pre_step_body_state must be bool")
    if backend_type != "mujoco" and refresh_pre_step_body_state is not None:
        raise TypeError("refresh_pre_step_body_state is only supported by the mujoco backend")
    drake_physics = kwargs.pop("drake_physics", None)
    if drake_physics is not None and backend_type != "drake":
        raise TypeError("drake_physics is only supported by the drake backend")
    if backend_type == "fake":
        from .backend.fake import FakeBackend

        return FakeBackend(num_envs=num_envs, **kwargs)
    try:
        spec = adapter_spec(backend_type)
    except KeyError:
        raise ValueError(f"unknown UniSim backend: {backend_type!r}") from None
    if spec.status != "available":
        raise BackendError(f"backend '{backend_type}' is not currently available")
    if scene is None and backend_type not in {"isaacgym", "isaacsim"}:
        raise ValueError(f"backend '{backend_type}' requires a SceneCfg")
    # The ``cast(SceneCfg, scene)`` at each lazy constructor call site below
    # encodes this guard for the type checker; the IsaacSim adapter declares
    # its scene parameter as Any and needs no cast.
    fixed_variant_plan = getattr(scene, "fixed_variant_plan", None)
    if fixed_variant_plan is not None:
        fixed_variant_plan.validate(num_envs)

    requested_dt = sim_dt
    if sim_dt is None:
        sim_dt = 0.01
    position_actuator_gains = kwargs.pop("position_actuator_gains", None)
    motrix_max_iterations = kwargs.pop("motrix_max_iterations", None)
    post_step_forward_sensor = kwargs.pop("post_step_forward_sensor", None)
    iterations = kwargs.pop("iterations", None)
    chunk_size = kwargs.pop("chunk_size", None)
    adaptive_chunk_size = kwargs.pop("adaptive_chunk_size", False)
    cpu_ids = kwargs.pop("cpu_ids", None)
    bench_nsteps = kwargs.pop("bench_nsteps", 1)
    mjwarp_nconmax = kwargs.pop("mjwarp_nconmax", None)
    mjwarp_njmax = kwargs.pop("mjwarp_njmax", None)
    mjwarp_overflow_check_interval = kwargs.pop("mjwarp_overflow_check_interval", None)
    if mjwarp_overflow_check_interval is not None:
        if isinstance(mjwarp_overflow_check_interval, (bool, np.bool_)) or not isinstance(
            mjwarp_overflow_check_interval, (int, np.integer)
        ):
            raise TypeError("mjwarp_overflow_check_interval must be an integer or None")
        if mjwarp_overflow_check_interval < 0:
            raise ValueError("mjwarp_overflow_check_interval must be non-negative")
    mjwarp_validate_tensor_finite = kwargs.pop("mjwarp_validate_tensor_finite", None)
    if mjwarp_validate_tensor_finite is not None and not isinstance(
        mjwarp_validate_tensor_finite, bool
    ):
        raise TypeError("mjwarp_validate_tensor_finite must be bool or None")
    mjwarp_defer_tensor_validation = kwargs.pop("mjwarp_defer_tensor_validation", None)
    if mjwarp_defer_tensor_validation is not None and not isinstance(
        mjwarp_defer_tensor_validation, bool
    ):
        raise TypeError("mjwarp_defer_tensor_validation must be bool or None")
    mjwarp_skip_intermediate_sensors = kwargs.pop("mjwarp_skip_intermediate_sensors", None)
    if mjwarp_skip_intermediate_sensors is not None and not isinstance(
        mjwarp_skip_intermediate_sensors, bool
    ):
        raise TypeError("mjwarp_skip_intermediate_sensors must be bool or None")
    mjwarp_expanded_model_fields = kwargs.pop("mjwarp_expanded_model_fields", None)
    if mjwarp_expanded_model_fields is not None and (
        isinstance(mjwarp_expanded_model_fields, (str, bytes))
        or not isinstance(mjwarp_expanded_model_fields, Sequence)
    ):
        raise TypeError(
            "mjwarp_expanded_model_fields must be a sequence of field names or None"
        )
    mjwarp_enable_internal_cuda_graphs = kwargs.pop("mjwarp_enable_internal_cuda_graphs", None)
    if mjwarp_enable_internal_cuda_graphs is not None and not isinstance(
        mjwarp_enable_internal_cuda_graphs, bool
    ):
        raise TypeError("mjwarp_enable_internal_cuda_graphs must be bool or None")
    active_sensor_names = kwargs.pop("active_sensor_names", None)
    if active_sensor_names is not None:
        if isinstance(active_sensor_names, (str, bytes)) or not isinstance(
            active_sensor_names, Sequence
        ):
            raise TypeError("active_sensor_names must be a sequence of sensor names or None")
        if any(not isinstance(name, str) or not name for name in active_sensor_names):
            raise ValueError("active_sensor_names must contain non-empty sensor names")
        if len(set(active_sensor_names)) != len(active_sensor_names):
            raise ValueError(f"active_sensor_names must be unique: {tuple(active_sensor_names)}")
        if backend_type not in {"mujoco", "mjwarp"}:
            raise TypeError(
                "active_sensor_names is only supported by the mujoco and mjwarp backends"
            )
    newton_device = kwargs.pop("newton_device", None)
    newton_nconmax = kwargs.pop("newton_nconmax", None)
    newton_njmax = kwargs.pop("newton_njmax", None)
    newton_capacity_check_steps = kwargs.pop("newton_capacity_check_steps", 1)
    newton_use_cuda_graph = kwargs.pop("newton_use_cuda_graph", False)
    newton_deferred_contact_publication = kwargs.pop("newton_deferred_contact_publication", False)
    libuipc_device_id = kwargs.pop("libuipc_device_id", None)
    libuipc_device_io = kwargs.pop("libuipc_device_io", False)
    superdex_num_workers = kwargs.pop("superdex_num_workers", 0)
    superdex_execution_mode = kwargs.pop("superdex_execution_mode", "batch")
    superdex_effort_limits = kwargs.pop("superdex_effort_limits", None)
    superdex_allow_contact_approximation = kwargs.pop("superdex_allow_contact_approximation", False)
    drake_backend_mode = kwargs.pop("drake_backend_mode", "batch")
    drake_nthread = kwargs.pop("drake_nthread", None)
    isaacgym_device_id = kwargs.pop("isaacgym_device_id", None)
    isaacgym_worker_timeout_s = kwargs.pop("isaacgym_worker_timeout_s", None)
    isaacgym_env_spacing = kwargs.pop("isaacgym_env_spacing", None)
    genesis_integrator = kwargs.pop("genesis_integrator", None)
    genesis_constraint_solver = kwargs.pop("genesis_constraint_solver", None)
    genesis_friction_cone = kwargs.pop("genesis_friction_cone", None)
    genesis_solver_iterations = kwargs.pop("genesis_solver_iterations", None)
    genesis_device_id = kwargs.pop("genesis_device_id", None)
    isaacsim_device_id = kwargs.pop("isaacsim_device_id", None)
    isaacsim_worker_timeout_s = kwargs.pop("isaacsim_worker_timeout_s", None)
    isaacsim_tensor_cuda_ipc = kwargs.pop("isaacsim_tensor_cuda_ipc", False)
    isaacsim_env_spacing = kwargs.pop("isaacsim_env_spacing", None)
    if not isinstance(isaacsim_tensor_cuda_ipc, bool):
        value_repr = repr(isaacsim_tensor_cuda_ipc)
        raise TypeError(f"isaacsim_tensor_cuda_ipc must be a boolean, got {value_repr}")
    isaacsim_render_mode = kwargs.pop("isaacsim_render_mode", None)
    isaacsim_render_width = kwargs.pop("isaacsim_render_width", 1280)
    isaacsim_render_height = kwargs.pop("isaacsim_render_height", 720)
    isaacsim_solver_position_iteration_count = kwargs.pop(
        "isaacsim_solver_position_iteration_count", None
    )
    isaacsim_solver_velocity_iteration_count = kwargs.pop(
        "isaacsim_solver_velocity_iteration_count", None
    )
    isaacsim_bounce_threshold_velocity = kwargs.pop("isaacsim_bounce_threshold_velocity", None)
    isaacsim_contact_offset = kwargs.pop("isaacsim_contact_offset", None)
    isaacsim_rest_offset = kwargs.pop("isaacsim_rest_offset", None)
    isaacsim_max_depenetration_velocity = kwargs.pop("isaacsim_max_depenetration_velocity", None)
    isaacsim_gpu_max_rigid_contact_count = kwargs.pop("isaacsim_gpu_max_rigid_contact_count", None)
    isaacsim_gpu_max_rigid_patch_count = kwargs.pop("isaacsim_gpu_max_rigid_patch_count", None)

    if backend_type == "mujoco":
        from .backend.mujoco.backend import MuJoCoBackend

        if refresh_pre_step_body_state is None:
            refresh_pre_step_body_state = True
        if body_state_required:
            kwargs["add_body_sensors"] = True
            if tracked_body_names is not None:
                kwargs["tracked_body_names"] = tracked_body_names
        if active_sensor_names is not None:
            kwargs["active_sensor_names"] = tuple(active_sensor_names)
        kwargs["refresh_pre_step_body_state"] = refresh_pre_step_body_state
        if position_actuator_gains is not None:
            kwargs["position_actuator_gains"] = position_actuator_gains
        ignored = {}
        if post_step_forward_sensor is not None:
            ignored["post_step_forward_sensor"] = post_step_forward_sensor
        if chunk_size is not None:
            ignored["chunk_size"] = chunk_size
        if adaptive_chunk_size:
            ignored["adaptive_chunk_size"] = adaptive_chunk_size
        if bench_nsteps != 1:
            ignored["bench_nsteps"] = bench_nsteps
        if ignored:
            warnings.warn(
                "mujoco ignores removed executor options: "
                + ", ".join(f"{key}={value!r}" for key, value in ignored.items())
                + " (post_step_forward_sensor was removed: the mjbatch executor serves "
                "final-substep sensordata semantics; chunk_size/adaptive_chunk_size/"
                "bench_nsteps belonged to the removed chunk tuner)",
                DeprecationWarning,
                stacklevel=2,
            )
        kwargs["iterations"] = iterations
        kwargs["cpu_ids"] = cpu_ids
        return MuJoCoBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "motrix":
        from .backend.motrix.backend import MOTRIX_AVAILABLE, MotrixBackend

        if not MOTRIX_AVAILABLE:
            raise ImportError("MotrixSim not available, install motrixsim package")
        if body_state_required:
            kwargs["add_body_sensors"] = True
        if motrix_max_iterations is not None:
            kwargs["max_iterations"] = motrix_max_iterations
        # An explicit ``cpu_ids`` block initializes MotrixSim's shared worker
        # pool with deterministic core pinning before the first model load;
        # ``None`` keeps MotrixSim's default one-worker-per-CPU policy.
        if cpu_ids is not None:
            kwargs["cpu_ids"] = cpu_ids
        return MotrixBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "motrix_gpu":
        from .backend.motrix_gpu.backend import MotrixGpuBackend

        kwargs.pop("add_body_sensors", None)
        if motrix_max_iterations is not None:
            kwargs["max_iterations"] = motrix_max_iterations
        if position_actuator_gains is not None:
            raise ValueError(
                "motrix_gpu imports the MJCF position-actuator gains directly; "
                "position_actuator_gains has no MotrixSim GPU equivalent."
            )
        _warn_ignored_mujoco_options(
            "motrix_gpu",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        return MotrixGpuBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type in {"drake", "enjade"}:
        kwargs.pop("add_body_sensors", None)
        _warn_ignored_mujoco_options(
            backend_type,
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
    if backend_type == "enjade":
        from .backend.enjade.backend import EnJadeBackend

        if body_state_required:
            kwargs["body_state_required"] = True
        if tracked_body_names is not None:
            kwargs["tracked_body_names"] = tracked_body_names
        return EnJadeBackend(cast(SceneCfg, scene), num_envs, requested_dt, **kwargs)
    if backend_type == "drake":
        from .backend.drake.backend import DrakeBackend

        kwargs["drake_backend_mode"] = drake_backend_mode
        if drake_nthread is not None:
            kwargs["nthread"] = drake_nthread
        if drake_physics is not None:
            kwargs["physics"] = drake_physics
        return DrakeBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "mjwarp":
        from .backend.mjwarp.backend import MjwarpBackend

        if body_state_required:
            kwargs["add_body_sensors"] = True
            if tracked_body_names is not None:
                kwargs["tracked_body_names"] = tracked_body_names
        if position_actuator_gains is not None:
            raise ValueError(
                "mjwarp does not accept position_actuator_gains in the host compatibility "
                "profile; configure the model on the cold path instead."
            )
        _warn_ignored_mujoco_options(
            "mjwarp",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        kwargs["nconmax"] = mjwarp_nconmax
        kwargs["njmax"] = mjwarp_njmax
        if mjwarp_overflow_check_interval is not None:
            kwargs["overflow_check_interval"] = mjwarp_overflow_check_interval
        # ``None`` keeps the adapter default (blocking hot-path finite checks).
        if mjwarp_validate_tensor_finite is not None:
            kwargs["validate_tensor_finite"] = mjwarp_validate_tensor_finite
        if mjwarp_defer_tensor_validation is not None:
            kwargs["defer_tensor_validation"] = mjwarp_defer_tensor_validation
        if mjwarp_skip_intermediate_sensors is not None:
            kwargs["skip_intermediate_sensors"] = mjwarp_skip_intermediate_sensors
        if mjwarp_expanded_model_fields is not None:
            kwargs["expanded_model_fields"] = mjwarp_expanded_model_fields
        if mjwarp_enable_internal_cuda_graphs is not None:
            kwargs["enable_internal_cuda_graphs"] = mjwarp_enable_internal_cuda_graphs
        if active_sensor_names is not None:
            kwargs["active_sensor_names"] = tuple(active_sensor_names)
        return MjwarpBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "newton":
        from .backend.newton.backend import NewtonBackend

        if body_state_required:
            raise NotImplementedError(
                "newton does not support body-state sensor injection; define MJCF sensors"
            )
        if position_actuator_gains is not None:
            raise ValueError(
                "newton uses direct MJCF actuators; position_actuator_gains has no equivalent"
            )
        _warn_ignored_mujoco_options(
            "newton",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        kwargs["device"] = newton_device
        kwargs["nconmax"] = newton_nconmax
        kwargs["njmax"] = newton_njmax
        kwargs["capacity_check_steps"] = newton_capacity_check_steps
        kwargs["use_cuda_graph"] = newton_use_cuda_graph
        kwargs["deferred_contact_publication"] = newton_deferred_contact_publication
        return NewtonBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "libuipc":
        from .backend.libuipc.backend import LibuipcBackend

        if body_state_required:
            raise NotImplementedError("libuipc does not support injected MJCF body sensors")
        if position_actuator_gains is not None:
            raise ValueError("libuipc reads position actuator gains from the authored MJCF")
        _warn_ignored_mujoco_options(
            "libuipc",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        if libuipc_device_id is not None:
            kwargs["device_id"] = libuipc_device_id
        kwargs["device_io"] = libuipc_device_io
        return LibuipcBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "superdex":
        from .backend.superdex import SuperDexBackend

        if position_actuator_gains is not None:
            raise ValueError(
                "superdex requires authored actuator gains or the pre-step control hook"
            )
        kwargs.pop("add_body_sensors", None)
        kwargs["num_workers"] = superdex_num_workers
        kwargs["execution_mode"] = superdex_execution_mode
        kwargs["effort_limits"] = superdex_effort_limits
        kwargs["allow_contact_approximation"] = superdex_allow_contact_approximation
        return SuperDexBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "genesis":
        from .backend.genesis.backend import GenesisBackend

        kwargs.pop("add_body_sensors", None)
        if position_actuator_gains is not None:
            raise ValueError(
                "genesis imports the MJCF position-actuator gains directly; "
                "position_actuator_gains has no Genesis equivalent."
            )
        _warn_ignored_mujoco_options(
            "genesis",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        kwargs["integrator"] = genesis_integrator
        kwargs["constraint_solver"] = genesis_constraint_solver
        kwargs["friction_cone"] = genesis_friction_cone
        kwargs["solver_iterations"] = genesis_solver_iterations
        kwargs["device_id"] = genesis_device_id
        return GenesisBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "isaacgym":
        if scene is None and "runtime" not in kwargs and "worker_command" not in kwargs:
            from .backend.isaacgym.dependencies import IsaacGymDependencyError

            raise IsaacGymDependencyError(
                "IsaacGym backend requires a SceneCfg plus a configured external worker."
            )
        from .backend.isaacgym.backend import IsaacGymBackend

        kwargs.pop("add_body_sensors", None)
        if position_actuator_gains is not None:
            raise ValueError(
                "isaacgym runs torque-mode dofs only; position_actuator_gains has no "
                "IsaacGym equivalent in the subprocess profile."
            )
        _warn_ignored_mujoco_options(
            "isaacgym",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        if isaacgym_device_id is not None:
            kwargs["device_id"] = isaacgym_device_id
        if isaacgym_worker_timeout_s is not None:
            kwargs["worker_timeout_s"] = isaacgym_worker_timeout_s
        if isaacgym_env_spacing is not None:
            kwargs["env_spacing"] = isaacgym_env_spacing
        return IsaacGymBackend(cast(SceneCfg, scene), num_envs, sim_dt, **kwargs)
    if backend_type == "isaacsim":
        if scene is None and "runtime" not in kwargs and "worker_command" not in kwargs:
            from .backend.isaacsim.dependencies import IsaacSimDependencyError

            raise IsaacSimDependencyError(
                "IsaacSim backend requires a SceneCfg plus a configured external worker."
            )
        from .backend.isaacsim.backend import IsaacSimBackend

        direct_render_width = kwargs.pop("render_width", None)
        direct_render_height = kwargs.pop("render_height", None)
        kwargs.pop("add_body_sensors", None)
        if position_actuator_gains is not None:
            raise ValueError(
                "isaacsim uses IsaacLab implicit position actuators; configure gains in the "
                "scene/owner contract rather than position_actuator_gains."
            )
        _warn_ignored_mujoco_options(
            "isaacsim",
            post_step_forward_sensor=post_step_forward_sensor,
            iterations=iterations,
            chunk_size=chunk_size,
            adaptive_chunk_size=adaptive_chunk_size,
            cpu_ids=cpu_ids,
            bench_nsteps=bench_nsteps,
        )
        if isaacsim_device_id is not None:
            kwargs["device_id"] = isaacsim_device_id
        if isaacsim_worker_timeout_s is not None:
            kwargs["worker_timeout_s"] = isaacsim_worker_timeout_s
        if isaacsim_tensor_cuda_ipc:
            kwargs["tensor_cuda_ipc"] = True
        if isaacsim_env_spacing is not None:
            kwargs["env_spacing"] = isaacsim_env_spacing
        if isaacsim_render_mode is not None:
            kwargs["render_mode"] = isaacsim_render_mode
        kwargs["render_width"] = (
            isaacsim_render_width if direct_render_width is None else direct_render_width
        )
        kwargs["render_height"] = (
            isaacsim_render_height if direct_render_height is None else direct_render_height
        )
        if isaacsim_solver_position_iteration_count is not None:
            kwargs["solver_position_iteration_count"] = isaacsim_solver_position_iteration_count
        if isaacsim_solver_velocity_iteration_count is not None:
            kwargs["solver_velocity_iteration_count"] = isaacsim_solver_velocity_iteration_count
        if isaacsim_bounce_threshold_velocity is not None:
            kwargs["bounce_threshold_velocity"] = isaacsim_bounce_threshold_velocity
        if isaacsim_contact_offset is not None:
            kwargs["contact_offset"] = isaacsim_contact_offset
        if isaacsim_rest_offset is not None:
            kwargs["rest_offset"] = isaacsim_rest_offset
        if isaacsim_max_depenetration_velocity is not None:
            kwargs["max_depenetration_velocity"] = isaacsim_max_depenetration_velocity
        if isaacsim_gpu_max_rigid_contact_count is not None:
            kwargs["gpu_max_rigid_contact_count"] = isaacsim_gpu_max_rigid_contact_count
        if isaacsim_gpu_max_rigid_patch_count is not None:
            kwargs["gpu_max_rigid_patch_count"] = isaacsim_gpu_max_rigid_patch_count
        return IsaacSimBackend(scene, num_envs, sim_dt, **kwargs)
    # Every backend in the manifest has a concrete public adapter.  Optional
    # SDK/worker availability is diagnosed by that adapter at construction;
    # this branch is retained only as a guard for future manifest mistakes.
    raise ValueError(f"unknown UniSim backend: {backend_type!r}")


T = TypeVar("T")


@dataclass(frozen=True)
class PluginFamily(Generic[T]):
    """What one plugin contract needs from the shared dispatch.

    ``kind`` is the noun used in diagnostics, such as ``"ray caster"``.
    ``lookup`` resolves a declared identity and raises ``KeyError`` for an
    unknown one. ``base_type`` is the abstract contract every plugin of the
    family satisfies; it is only used for the type check and the diagnostics.
    ``fixed_shape`` names the keyword arguments that fix the output shape;
    each is validated before any plugin import and together they spell the
    plugin signature. ``echoed`` names the attributes a built plugin must
    report equal to its request.
    """

    kind: str
    lookup: Callable[[str], PluginSpec]
    base_type: type[Any]
    entry_point: str
    reference: Callable[..., T]
    fixed_shape: tuple[str, ...]
    echoed: tuple[str, ...] = ()


def plugin_signature(family: PluginFamily[Any]) -> str:
    """Spell the keyword signature every plugin of ``family`` has to expose."""
    return f"{', '.join(f'{name}=...' for name in family.fixed_shape)}, **kwargs"


def _check_perception_contract(module: Any, spec: PluginSpec, kind: str) -> None:
    """Fail closed on a plugin built against another perception contract version.

    A plugin package that declares no version is accepted with a
    ``DeprecationWarning``; UniSim 3.0 requires the declaration.
    """
    declared = getattr(module, PERCEPTION_CONTRACT_VERSION_ATTRIBUTE, None)
    if declared is None:
        warnings.warn(
            f"{kind} package '{spec.package}' does not declare "
            f"{PERCEPTION_CONTRACT_VERSION_ATTRIBUTE}; UniSim 3.0 will require it to declare "
            "the perception contract version it was built against",
            DeprecationWarning,
            stacklevel=4,
        )
        return
    if type(declared) is not int or declared != PERCEPTION_CONTRACT_VERSION:
        raise BackendError(
            f"{kind} package '{spec.package}' declares {PERCEPTION_CONTRACT_VERSION_ATTRIBUTE} "
            f"= {declared!r}, but this UniSim serves perception contract version "
            f"{PERCEPTION_CONTRACT_VERSION}; install matching versions of the plugin and "
            "unisim-core"
        )


def create_plugin(
    family: PluginFamily[T], plugin_type: str, shape: dict[str, Any], kwargs: dict[str, Any]
) -> T:
    """Construct one plugin of ``family`` without importing unrelated SDKs.

    ``"fake"`` selects the in-package NumPy reference implementation. Every
    other declared identity is a separately distributed plugin package that is
    imported lazily.
    """
    for name in family.fixed_shape:
        value = shape[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if plugin_type == REFERENCE_PLUGIN:
        return family.reference(**shape, **kwargs)
    try:
        spec = family.lookup(plugin_type)
    except KeyError:
        raise ValueError(f"unknown UniSim {family.kind}: {plugin_type!r}") from None
    blocker = plugin_blocker(spec, kind=family.kind)
    if blocker is not None:
        error_type = BackendError if spec.status != "available" else OptionalDependencyError
        raise error_type(blocker)
    try:
        module = importlib.import_module(spec.package)
    except ImportError as error:
        raise OptionalDependencyError(
            f"{family.kind} '{plugin_type}' requires the optional package "
            f"'{spec.package}', which is not installed; install it to use this {family.kind}"
        ) from error
    _check_perception_contract(module, spec, family.kind)
    plugin_factory: Callable[..., T] | None = getattr(module, family.entry_point, None)
    if not callable(plugin_factory):
        raise OptionalDependencyError(
            f"{family.kind} package '{spec.package}' does not expose a callable "
            f"{family.entry_point} entry point; the plugin contract requires "
            f"{family.entry_point}({plugin_signature(family)}) -> {family.base_type.__name__}"
        )
    plugin = plugin_factory(**shape, **kwargs)
    if not isinstance(plugin, family.base_type):
        raise BackendError(
            f"{family.kind} '{plugin_type}' factory returned {type(plugin).__name__}, "
            f"which is not a unisim.{family.base_type.__name__}"
        )
    requested = {name: shape[name] for name in family.echoed}
    actual = {name: getattr(plugin, name) for name in family.echoed}
    if actual != requested:
        raise BackendError(
            f"{family.kind} '{plugin_type}' factory returned a plugin with "
            f"{actual}, which does not match the requested {requested}"
        )
    return plugin


# Both plugin families are dispatched by one implementation: the manifest
# lookup, the shape validation ahead of any import, the lazy package import,
# and the fail-closed diagnostics are shared and only the declared family
# differs. A batch renderer must also report the shape it was asked for.
_RAY_CASTER_FAMILY: PluginFamily[RayCaster] = PluginFamily(
    kind="ray caster",
    lookup=ray_caster_spec,
    base_type=RayCaster,
    entry_point="create_ray_caster",
    reference=FakeRayCaster,
    fixed_shape=("num_envs", "num_rays"),
)
_BATCH_RENDERER_FAMILY: PluginFamily[BatchRenderer] = PluginFamily(
    kind="batch renderer",
    lookup=batch_renderer_spec,
    base_type=BatchRenderer,
    entry_point="create_batch_renderer",
    reference=FakeBatchRenderer,
    fixed_shape=("num_envs", "num_cameras", "width", "height"),
    echoed=("num_envs", "num_cameras", "width", "height"),
)


def create_ray_caster(
    caster_type: str,
    *,
    num_envs: int = 1,
    num_rays: int = 1,
    **kwargs: Any,
) -> RayCaster:
    """Construct a ray caster plugin without importing unrelated SDKs.

    ``"fake"`` selects the in-package NumPy reference implementation. Every
    other declared caster is a separately distributed plugin package (see
    ``RAY_CASTER_SPECS``) exposing
    ``create_ray_caster(num_envs=..., num_rays=..., **kwargs) -> RayCaster``;
    it is imported lazily and a missing package or entry point fails closed
    with an actionable :class:`OptionalDependencyError`. The fixed batch shape
    ``(num_envs, num_rays)`` is validated before any plugin import.
    """
    return create_plugin(
        _RAY_CASTER_FAMILY,
        caster_type,
        {"num_envs": num_envs, "num_rays": num_rays},
        kwargs,
    )


def create_batch_renderer(
    renderer_type: str,
    *,
    num_envs: int = 1,
    num_cameras: int = 1,
    width: int = 64,
    height: int = 64,
    **kwargs: Any,
) -> BatchRenderer:
    """Construct a batch renderer plugin without importing unrelated SDKs.

    ``"fake"`` selects the in-package NumPy reference implementation. Every
    other declared renderer is a separately distributed plugin package (see
    ``BATCH_RENDERER_SPECS``) exposing ``create_batch_renderer(num_envs=...,
    num_cameras=..., width=..., height=..., **kwargs) -> BatchRenderer``. A
    declared renderer whose manifest status is not yet ``available`` fails
    closed with :class:`BackendError` before any import. An available one is
    imported lazily and a missing package or entry point fails closed with an
    actionable :class:`OptionalDependencyError`. The fixed output shape
    ``(num_envs, num_cameras, height, width, 4)`` is validated before any
    plugin import, and a plugin that returns a renderer with another shape
    fails closed as well.
    """
    return create_plugin(
        _BATCH_RENDERER_FAMILY,
        renderer_type,
        {"num_envs": num_envs, "num_cameras": num_cameras, "width": width, "height": height},
        kwargs,
    )


def create_tactile_sensor(
    tactile_type: str,
    *,
    num_envs: int = 1,
    num_sensors: int | None = None,
    config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> TactileSensor:
    """Construct a registered tactile plugin without importing it eagerly.

    ``tactile_type`` selects one provider registered in the
    ``unisim.tactile_sensors`` entry-point group. The selected provider is
    loaded only when requested; UniSim and non-tactile tasks do not import a
    sensor package. ``config`` remains opaque to this contract.
    """
    if not isinstance(tactile_type, str) or not tactile_type:
        raise ValueError("tactile_type must be a non-empty string")
    if isinstance(num_envs, bool) or not isinstance(num_envs, int):
        raise TypeError("num_envs must be an integer")
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")
    if num_sensors is not None and (
        isinstance(num_sensors, bool) or not isinstance(num_sensors, int)
    ):
        raise TypeError("num_sensors must be an integer or None")
    if num_sensors is not None and num_sensors <= 0:
        raise ValueError("num_sensors must be positive")
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or None")
    providers = tuple(entry_points(group="unisim.tactile_sensors"))
    matches = tuple(provider for provider in providers if provider.name == tactile_type)
    if not matches and not providers:
        raise OptionalDependencyError(
            f"tactile type '{tactile_type}' requires a provider registered in "
            "'unisim.tactile_sensors'; install the optional tactile plugin package"
        )
    if not matches:
        available = ", ".join(sorted(provider.name for provider in providers))
        raise ValueError(
            f"unknown UniSim tactile type: {tactile_type!r}; available providers: {available}"
        )
    if len(matches) != 1:
        raise RuntimeError(f"multiple tactile plugins are registered as {tactile_type!r}")
    try:
        provider = matches[0].load()()
    except ImportError as error:
        raise OptionalDependencyError(
            f"tactile plugin '{tactile_type}' could not load its optional dependencies"
        ) from error
    tactile_factory = getattr(provider, "create_sensor", None)
    if not callable(tactile_factory):
        raise OptionalDependencyError(
            f"tactile plugin '{tactile_type}' must provide a callable create_sensor"
        )
    options = dict(kwargs)
    if num_sensors is not None:
        options["num_sensors"] = num_sensors
    sensor = tactile_factory(
        num_envs=num_envs,
        config={} if config is None else config,
        **options,
    )
    if not isinstance(sensor, TactileSensor):
        raise BackendError(
            f"tactile plugin '{tactile_type}' returned "
            f"{type(sensor).__name__}, which is not a unisim.TactileSensor"
        )
    return sensor


def _warn_ignored_mujoco_options(
    backend_type: str,
    *,
    post_step_forward_sensor: Any,
    iterations: Any,
    chunk_size: Any,
    adaptive_chunk_size: Any,
    cpu_ids: Any,
    bench_nsteps: Any,
) -> None:
    values = {
        key: value
        for key, value, default in (
            ("post_step_forward_sensor", post_step_forward_sensor, None),
            ("iterations", iterations, None),
            ("chunk_size", chunk_size, None),
            ("adaptive_chunk_size", adaptive_chunk_size, False),
            ("cpu_ids", cpu_ids, None),
            ("bench_nsteps", bench_nsteps, 1),
        )
        if value != default
    }
    if not values:
        return
    rendered = ", ".join(f"{key}={value!r}" for key, value in values.items())
    warnings.warn(
        f"{backend_type} ignores non-default MuJoCo-only backend options: {rendered}",
        UserWarning,
        stacklevel=3,
    )
