"""SDK-free, source-reviewed semantic inventory for the declared adapters.

This module does not discover runtimes or confer runtime verification. DR, play,
body-wrench and fixed-variant support are resolved by their existing instance APIs.
It is the data behind :mod:`unisim.capabilities.declarations`: the inventory reads
the declaration types and the tensor-lifecycle enums, and nothing under
:mod:`unisim.backend` imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from unisim.backend.base import (
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
)
from unisim.capabilities.declarations import (
    CapabilityCondition,
    CapabilityDeclaration,
    CapabilityEvidence,
    CapabilityReport,
    CapabilityScope,
    SupportLevel,
)
from unisim.manifest import ADAPTER_SPECS, adapter_spec

# Pin source evidence to the implementation reviewed for the current inventory.
SOURCE_REVISION = "729f6af3ee7991b3970f7019f15de5ca30c95e64"
FEATURES = (
    "asset.mjcf",
    "asset.urdf",
    "entity.single_articulation",
    "entity.multiple",
    "entity.gravity_disable",
    "entity.joint_velocity_limit",
    "root.free",
    "root.fixed",
    "joint.hinge",
    "joint.slide",
    "joint.ball",
    "actuator.motor",
    "actuator.position",
    "collision.rigid",
    "collision.self",
    "collision.exclude",
    "contact.query",
    "terrain.heightfield",
    "sensor.imu",
    "sensor.gyro",
    "reset.state",
    "dr.interval.body_force",
    "state.final_refresh",
    "state.sensor_refresh",
    "state.callback_refresh",
    "variant.same_layout",
    "tensor.execution",
    "tensor.state_views",
    "tensor.state_fields",
    "tensor.sensor_views",
    "tensor.stepping",
    "tensor.generalized_force_injection",
    "tensor.floating_root_servo",
    "tensor.actuator_gain_scaling",
    "tensor.selected_reset",
    "tensor.selected_reset_publication",
    "tensor.reset_randomization",
    "tensor.device_reset_randomization",
    "tensor.packed_reset",
    "tensor.packed_reset_mocap",
    "tensor.fixed_variants",
    "tensor.host_pre_step_control",
    "tensor.packed_host_bridge",
    "tensor.process_topology",
    "tensor.data_plane",
    "tensor.stream_event_ownership",
    "tensor.torch_devices",
    "tensor.tracked_body_views",
    "tensor.batched_body_pair_contacts",
    "perception.ray_scene",
    "perception.ray_collision",
    "perception.ray_collision.mesh",
    "perception.ray_collision.heightfield",
    "perception.ray_geometry_state",
    "perception.ray_site_frames",
    "perception.render_scene",
    "perception.render_cameras",
    "perception.body_pose",
    "perception.body_pose.static_bodies",
    "perception.body_pose.transfer",
)

# The ``perception.*`` features of ``unisim.perception.providers`` spelled in
# inventory form; a test keeps the two lists in sync.
_PERCEPTION_FEATURES = (
    "ray_scene",
    "ray_collision",
    "ray_collision.mesh",
    "ray_collision.heightfield",
    "ray_geometry_state",
    "ray_site_frames",
    "render_scene",
    "render_cameras",
    "body_pose",
    "body_pose.static_bodies",
    "body_pose.transfer",
)

#: Reviewed class-level perception support per adapter. A scene narrows it:
#: ``SimBackend.get_perception_capabilities()`` is authoritative for a
#: constructed backend and this table only says what the adapter implements.
_PERCEPTION_SERVED: dict[str, tuple[str, ...]] = {
    "enjade": ("body_pose", "body_pose.transfer"),
    "mujoco": _PERCEPTION_FEATURES,
    "mjwarp": _PERCEPTION_FEATURES,
    "motrix": (
        "ray_scene",
        "ray_collision",
        "ray_collision.heightfield",
        "body_pose",
        "body_pose.static_bodies",
        "body_pose.transfer",
    ),
}
_PERCEPTION_REASONS: dict[str, str] = {
    "ray_scene": "Collision primitives projected through the MuJoCo-family ray projection",
    "ray_collision": (
        "Collision geometry, identity, tags, and mesh topology projected through the "
        "MuJoCo-family ray projection"
    ),
    "ray_collision.mesh": "Collision mesh assets carry their triangle topology",
    "ray_collision.heightfield": "Heightfields are triangulated as closed solids",
    "ray_geometry_state": "Per-row geometry served by get_ray_geometry_state()",
    "ray_site_frames": "Site-to-body frames served by get_ray_site_frames()",
    "render_scene": "Canonical visual scene served by get_render_scene_description()",
    "render_cameras": "Fixed cameras served by get_render_cameras()",
    "body_pose": "Pose-only plane served by bind_body_pose()",
    "body_pose.static_bodies": "Bodies physics cannot move are constant rows of the pose plane",
    "body_pose.transfer": "The pose transfer is declared and counted by the pose source",
}
_PERCEPTION_GAPS: dict[tuple[str, str], str] = {
    ("motrix", "ray_collision.mesh"): (
        "motrixsim exposes no mesh vertex or face introspection, so a collision mesh fails closed"
    ),
    ("motrix", "ray_geometry_state"): "motrix does not implement get_ray_geometry_state()",
    ("motrix", "ray_site_frames"): "motrix does not implement get_ray_site_frames()",
    ("motrix", "render_scene"): "motrix has no visual-scene projection",
    ("motrix", "render_cameras"): "motrix has no camera projection",
}


@dataclass(frozen=True)
class TensorPlatformProfile:
    """SDK-free platform view of the reviewed default tensor lifecycle."""

    adapter: str
    execution: TensorExecution
    process_topology: TensorProcessTopology
    data_plane: TensorDataPlane
    torch_devices: tuple[str, ...]
    cuda_runtime: str
    linux_cuda: str
    macos_tensor_profile: str
    rocm_tensor_profile: str
    worker_requirement: str
    reset_randomization: SupportLevel
    fixed_variants: SupportLevel
    host_pre_step_control: SupportLevel
    packed_host_bridge: SupportLevel


@dataclass(frozen=True)
class _TensorPlatformBoundary:
    execution: TensorExecution
    process_topology: TensorProcessTopology
    data_plane: TensorDataPlane
    torch_devices: tuple[str, ...]


_TENSOR_PLATFORM_BOUNDARIES: dict[str, _TensorPlatformBoundary] = {
    "mujoco": _TensorPlatformBoundary(
        TensorExecution.HOST_BRIDGE,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.HOST_BRIDGE,
        ("cpu", "cuda"),
    ),
    "motrix": _TensorPlatformBoundary(
        TensorExecution.HOST_BRIDGE,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.HOST_BRIDGE,
        ("cpu", "cuda"),
    ),
    "drake": _TensorPlatformBoundary(
        TensorExecution.HOST_BRIDGE,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.HOST_BRIDGE,
        ("cpu", "cuda"),
    ),
    "superdex": _TensorPlatformBoundary(
        TensorExecution.HOST_BRIDGE,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.HOST_BRIDGE,
        ("cpu", "cuda"),
    ),
    "libuipc": _TensorPlatformBoundary(
        TensorExecution.HOST_BRIDGE,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.HOST_BRIDGE,
        ("cuda",),
    ),
    "enjade": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.DIRECT,
        ("cuda",),
    ),
    "mjwarp": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.DIRECT,
        ("cuda",),
    ),
    "motrix_gpu": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.DIRECT,
        ("cuda",),
    ),
    "newton": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.DIRECT,
        ("cuda",),
    ),
    "genesis": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.IN_PROCESS,
        TensorDataPlane.DIRECT,
        ("cuda",),
    ),
    "isaacgym": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.EXTERNAL_WORKER,
        TensorDataPlane.CUDA_IPC,
        ("cuda",),
    ),
    "isaacsim": _TensorPlatformBoundary(
        TensorExecution.DEVICE_RESIDENT,
        TensorProcessTopology.EXTERNAL_WORKER,
        TensorDataPlane.CUDA_IPC,
        ("cuda",),
    ),
}


_TENSOR_WORKER_REQUIREMENTS = {
    "mujoco": "In-process; no external Python worker",
    "motrix": "In-process; no external Python worker",
    "motrix_gpu": "In-process; no external Python worker",
    "drake": "In-process; no external Python worker",
    "mjwarp": "In-process; no external Python worker",
    "newton": "In-process; no external Python worker",
    "libuipc": "In-process CUDA pyuipc; no external Python worker",
    "enjade": "In-process; no external Python worker",
    "superdex": "In-process; no external Python worker",
    "genesis": "In-process; no external Python worker",
    "isaacgym": "Dedicated external Python 3.8 worker; host Python paths are not inherited",
    "isaacsim": "Dedicated external Python 3.11 worker; host Python paths are not inherited",
}


def get_adapter_capabilities(name: str, profile: str = "default") -> CapabilityReport:
    """Read the audited static inventory without loading or discovering an SDK.

    ``exact`` describes only the named semantic subset, never arbitrary importer
    parity. Unknown profiles have unknown declarations. Evidence is source-only;
    installed distribution metadata is not proof of native runtime availability.
    """
    return _adapter_capabilities(name, profile)


def _adapter_capabilities(
    name: str,
    profile: str,
    *,
    lifecycle: TensorLifecycleCapabilities | None = None,
    has_meshes: bool | None = None,
) -> CapabilityReport:
    adapter_spec(name)
    try:
        installed_version = version("unisim-core")
    except PackageNotFoundError:
        installed_version = None
    scope = CapabilityScope(
        adapter=name,
        profile=profile,
        unisim_version=installed_version,
        adapter_version="enjade-articulation-v3" if name == "enjade" else SOURCE_REVISION,
    )
    source_path = f"src/unisim/backend/{name}/backend.py"
    if name in {"isaacgym", "isaacsim"}:
        source_path = f"src/unisim/backend/{name}/worker.py"
    evidence = CapabilityEvidence(
        kind="source",
        source=(
            source_path
            if name == "enjade"
            else f"https://github.com/unilabsim/unisim/blob/{SOURCE_REVISION}/{source_path}"
        ),
        scope=scope,
    )
    values: dict[str, tuple[SupportLevel, str, tuple[CapabilityCondition, ...]]] = {}

    def declare(
        feature: str,
        level: SupportLevel,
        reason: str,
        conditions: tuple[CapabilityCondition, ...] = (),
    ) -> None:
        values[feature] = (level, reason, conditions)

    exact, approximate, unsupported = (
        SupportLevel.EXACT,
        SupportLevel.APPROXIMATE,
        SupportLevel.UNSUPPORTED,
    )
    tensor_features = tuple(feature for feature in FEATURES if feature.startswith("tensor."))
    with_meshes = has_meshes if has_meshes is not None else profile == "coupled"
    coupled = (
        with_meshes
        and name in {"enjade", "newton", "libuipc", "isaacsim"}
        and (lifecycle is None or lifecycle.execution is not TensorExecution.UNSUPPORTED)
    )
    known_profile = profile == "default" or (profile == "coupled" and coupled)
    if known_profile:
        served = _PERCEPTION_SERVED.get(name, ())
        for feature in _PERCEPTION_FEATURES:
            if feature in served:
                declare("perception." + feature, exact, _PERCEPTION_REASONS[feature])
            else:
                gap = _PERCEPTION_GAPS.get((name, "perception." + feature))
                declare(
                    "perception." + feature,
                    unsupported,
                    gap or f"{name} does not implement the perception.{feature} projection",
                )
    if not known_profile:
        pass
    elif name == "mjwarp":
        declare("tensor.execution", exact, "DEVICE_RESIDENT, in-process direct storage")
        declare("tensor.state_views", exact, "MJWarp public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, ctrl, sensordata, and time")
        declare("tensor.sensor_views", exact, "MJWarp public tensor sensor views")
        declare("tensor.stepping", exact, "MJWarp tensor stepping")
        declare(
            "tensor.generalized_force_injection",
            exact,
            "Persistent per-substep joint_f/body_f injection through set_generalized_force_tensor",
        )
        declare(
            "tensor.floating_root_servo",
            exact,
            "Fixed-address per-substep floating-root SE(3) servo with tensor targets and readback",
        )
        declare(
            "tensor.actuator_gain_scaling",
            exact,
            "Persistent authored-default position/velocity gain scaling for selected "
            "public actuator pairs and environments",
        )
        declare("tensor.selected_reset", exact, "MJWarp selected-row tensor reset")
        declare(
            "tensor.selected_reset_publication",
            exact,
            "AUTHORITATIVE_VIEWS immediately after set_state_tensor returns",
        )
        declare(
            "tensor.tracked_body_views",
            exact,
            "Four ordered world-frame tracked-body blocks in one public backend read",
        )
        declare(
            "tensor.batched_body_pair_contacts",
            exact,
            "Persistent caller-ordered ordered-body-pair aggregate slot blocks",
        )
        declare(
            "tensor.reset_randomization",
            unsupported,
            "Minimal tensor reset has no randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident TensorResetRandomizationPayload scatter (geom_size excluded: "
            "derived bounds remain host-computed)",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Device-resident staged packed reset transaction with committed baselines",
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Device-resident mocap pose writes remain a fail-closed follow-up",
        )
        declare("tensor.fixed_variants", unsupported, "Minimal tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "MJWarp is not a host bridge")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "direct")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Backend completes step and refresh; caller owns the Torch stream",
        )
        declare("tensor.torch_devices", exact, "CUDA")
    elif name == "mujoco":
        declare(
            "tensor.execution",
            exact,
            "HOST_BRIDGE, in-process packed accelerator/host boundaries",
        )
        declare("tensor.state_views", exact, "MuJoCo public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, and ctrl")
        declare("tensor.sensor_views", exact, "MuJoCo public tensor sensor views")
        declare("tensor.stepping", exact, "MuJoCo tensor stepping")
        declare(
            "tensor.generalized_force_injection",
            exact,
            "Persistent per-substep joint_f injection through set_generalized_force_tensor; "
            "body_f remains unsupported",
        )
        declare(
            "tensor.floating_root_servo",
            exact,
            "Worker-native per-substep floating-root SE(3) servo with persistent targets "
            "and reset gains",
        )
        declare("tensor.selected_reset", exact, "MuJoCo selected-row tensor reset")
        declare(
            "tensor.selected_reset_publication",
            exact,
            "AUTHORITATIVE_VIEWS immediately after set_state_tensor returns",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "TensorResetRandomizationPayload is materialized inside the explicit "
            "tensor-to-host reset boundary",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Host-bridge staged packed reset transaction with committed baselines",
        )
        declare(
            "tensor.packed_reset_mocap",
            exact,
            "Selected kinematic entity-root poses cross the explicit host bridge at commit",
        )
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", exact, "Persistent packed host-bridge plan")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "host_bridge")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Caller Torch stream with per-packed-boundary synchronization",
        )
        declare("tensor.torch_devices", exact, "CPU and CUDA")
    elif name == "superdex":
        declare(
            "tensor.execution",
            exact,
            "HOST_BRIDGE, in-process packed accelerator/host boundaries",
        )
        declare("tensor.state_views", exact, "SuperDex public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, and ctrl")
        declare("tensor.sensor_views", exact, "SuperDex public named/tracked tensor sensor views")
        declare("tensor.stepping", exact, "SuperDex tensor stepping")
        declare(
            "tensor.generalized_force_injection",
            exact,
            "Persistent public-qvel joint_f with per-substep free-root frame conversion; "
            "portable scenes support multiple free roots and whole-MJCF retains the "
            "engine's single-free-root limit",
        )
        declare("tensor.selected_reset", exact, "SuperDex selected-row tensor reset")
        declare(
            "tensor.reset_randomization",
            unsupported,
            "Packed tensor reset has no randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            unsupported,
            "Packed host-bridge reset applies host-plane (torch.cpu) payload terms only",
        )
        declare("tensor.fixed_variants", unsupported, "Packed tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", exact, "Persistent packed host-bridge plan")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "host_bridge")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Caller Torch stream with per-packed-boundary synchronization",
        )
        declare("tensor.torch_devices", exact, "CPU and CUDA")
    elif name == "motrix":
        declare(
            "tensor.execution",
            exact,
            "HOST_BRIDGE, in-process packed accelerator/host boundaries",
        )
        declare("tensor.state_views", exact, "MotrixSim public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, and ctrl")
        declare(
            "tensor.sensor_views",
            exact,
            "MotrixSim public named/tracked tensor sensor views over the named-sensor "
            "namespace; native actuatorfrc sensors and jointactuatorfrc gear-weighted "
            "multi-actuator sums classify as force sensors in the public inventory",
        )
        declare("tensor.stepping", exact, "MotrixSim tensor stepping")
        declare(
            "tensor.generalized_force_injection",
            SupportLevel.UNKNOWN,
            "Runtime-negotiated from model free roots and Link external force/torque APIs; "
            "query the backend instance for persistent free-root joint_f support",
        )
        declare("tensor.selected_reset", exact, "MotrixSim selected-row tensor reset")
        declare(
            "tensor.selected_reset_publication",
            exact,
            "AUTHORITATIVE_VIEWS immediately after set_state_tensor returns",
        )
        declare(
            "tensor.reset_randomization",
            SupportLevel.UNKNOWN,
            "Runtime-negotiated MotrixSim reset-randomization terms",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "TensorResetRandomizationPayload is materialized inside the explicit "
            "tensor-to-host reset boundary",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Host-bridge staged packed reset transaction with committed baselines",
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Motrix kinematic mocap writes remain a fail-closed follow-up",
        )
        declare(
            "tensor.fixed_variants",
            SupportLevel.UNKNOWN,
            "Runtime-negotiated portable fixed variants; query the backend instance",
        )
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", exact, "Persistent packed host-bridge plan")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "host_bridge")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Caller Torch stream with per-packed-boundary synchronization",
        )
        declare("tensor.torch_devices", exact, "CPU and CUDA")
    elif name == "motrix_gpu":
        declare("asset.mjcf", exact, "A whole MJCF model with optional task fragments")
        declare(
            "entity.single_articulation",
            exact,
            "One MJCF articulation with a fixed or free root",
        )
        declare("entity.multiple", unsupported, "Portable entity assets are unsupported")
        declare("tensor.execution", exact, "DEVICE_RESIDENT, in-process direct storage")
        declare("tensor.state_views", exact, "MotrixSim GPU public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, and ctrl")
        declare("tensor.sensor_views", exact, "MotrixSim GPU named sensor views")
        declare("tensor.tracked_body_views", exact, "Caller-ordered world-frame link state")
        declare("tensor.stepping", exact, "MotrixSim GPU tensor stepping")
        declare("tensor.selected_reset", exact, "MotrixSim GPU selected-row device state writes")
        declare(
            "tensor.selected_reset_publication",
            exact,
            "AUTHORITATIVE_VIEWS immediately after set_state_tensor returns: link kinematics, "
            "tracked bodies and kinematics-dependent sensors are republished (acceleration-only "
            "sensor rows still read the last solved step)",
        )
        declare(
            "tensor.reset_randomization",
            exact,
            "Per-world actuator gains plus link mass/CoM and geom friction when the installed "
            "engine exposes the matching override buffers; other terms fail closed",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident final-value scatter into the flat per-world override buffers",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Device-resident staged packed reset with committed per-world baselines",
        )
        declare("tensor.packed_reset_mocap", unsupported, "Device mocap writes remain a follow-up")
        declare(
            "tensor.fixed_variants",
            unsupported,
            "Minimal device profile has no fixed variants",
        )
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "MotrixSim GPU is not a host bridge")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "direct")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Eager Warp work is ordered by CUDA events on the caller's Torch stream, "
            "and external graph work records directly on that stream",
        )
        declare("tensor.torch_devices", exact, "CUDA")
    elif name == "drake":
        declare(
            "tensor.execution",
            exact,
            "HOST_BRIDGE, in-process packed accelerator/host boundaries",
        )
        declare("tensor.state_views", exact, "Drake public tensor state views")
        declare("tensor.state_fields", exact, "qpos, qvel, and ctrl")
        declare("tensor.sensor_views", exact, "Drake public named/tracked tensor sensor views")
        declare("tensor.stepping", exact, "Drake tensor stepping")
        declare(
            "tensor.generalized_force_injection",
            exact,
            "Persistent public-qvel joint_f with per-substep conversion to Drake's "
            "angular-world/linear-world floating-joint order; drake-uni 0.2.0 fails "
            "closed because its step has no generalized-force argument",
            (CapabilityCondition("runtime.drake_uni.step", "fourth_generalized_force"),),
        )
        declare("tensor.selected_reset", exact, "Drake selected-row tensor reset")
        declare(
            "tensor.reset_randomization",
            unsupported,
            "Packed tensor reset has no randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            unsupported,
            "Packed host-bridge reset applies host-plane (torch.cpu) payload terms only",
        )
        declare("tensor.fixed_variants", unsupported, "Packed tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", exact, "Persistent packed host-bridge plan")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "host_bridge")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Caller Torch stream with per-packed-boundary synchronization",
        )
        declare("tensor.torch_devices", exact, "CPU and CUDA")
    elif name == "newton":
        newton_tensor: tuple[CapabilityCondition, ...] = ()
        declare(
            "tensor.execution",
            exact,
            "DEVICE_RESIDENT, in-process direct storage for single-articulation and "
            "portable multi-entity scenes",
            newton_tensor,
        )
        declare(
            "tensor.state_views",
            exact,
            "Newton public qpos/qvel tensor state views",
            newton_tensor,
        )
        declare(
            "tensor.state_fields",
            exact,
            "qpos, qvel, and ctrl",
            newton_tensor,
        )
        declare(
            "tensor.sensor_views",
            exact,
            "Negotiated Newton scalar and tracked-body tensor sensor views",
            newton_tensor,
        )
        declare(
            "tensor.tracked_body_views",
            exact,
            "Persistent ordered world-frame body pose and velocity views for "
            "single-articulation and portable multi-entity scenes",
            newton_tensor,
        )
        declare(
            "tensor.batched_body_pair_contacts",
            exact,
            "Persistent caller-ordered ordered-body-pair aggregate slot blocks",
            newton_tensor,
        )
        declare(
            "tensor.stepping",
            exact,
            "Newton tensor stepping with eager or reviewed CUDA-graph execution",
            newton_tensor,
        )
        declare(
            "tensor.generalized_force_injection",
            exact,
            "Persistent per-substep joint_f/body_f injection through "
            "set_generalized_force_tensor for single-articulation and portable "
            "multi-entity scenes",
            newton_tensor,
        )
        declare(
            "tensor.actuator_gain_scaling",
            exact,
            "Persistent authored-default position/velocity gain scaling for selected "
            "public actuators and environments on single-articulation and portable scenes",
            newton_tensor,
        )
        declare(
            "tensor.selected_reset",
            exact,
            "Selected-row tensor reset for single-articulation and portable multi-entity scenes",
            newton_tensor,
        )
        declare(
            "tensor.reset_randomization",
            exact,
            "Selected-row kp/kd reset randomization on single-articulation and portable scenes",
            newton_tensor,
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident kp/kd scatter into MuJoCo-family actuator arrays on both profiles",
            newton_tensor,
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Packed reset transaction with qpos/qvel and selected-row kp/kd on both profiles",
            newton_tensor,
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Newton tensor reset has no packed mocap writes",
        )
        declare("tensor.fixed_variants", unsupported, "Newton tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "Newton is not a host bridge")
        declare(
            "tensor.process_topology",
            exact,
            "in_process",
            newton_tensor,
        )
        declare(
            "tensor.data_plane",
            exact,
            "direct",
            newton_tensor,
        )
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Newton synchronizes its device stream before return; caller owns subsequent "
            "Torch ordering",
            newton_tensor,
        )
        declare(
            "tensor.torch_devices",
            exact,
            "CUDA",
            newton_tensor,
        )
    elif name == "genesis":
        genesis_tensor: tuple[CapabilityCondition, ...] = ()
        declare(
            "tensor.execution",
            exact,
            "DEVICE_RESIDENT, in-process direct storage for whole-MJCF and portable entity scenes",
            genesis_tensor,
        )
        declare(
            "tensor.state_views",
            exact,
            "Genesis public qpos/qvel tensor state views",
            genesis_tensor,
        )
        declare(
            "tensor.state_fields",
            exact,
            "qpos and qvel",
            genesis_tensor,
        )
        declare(
            "tensor.sensor_views",
            exact,
            "Negotiated Genesis scalar and tracked-body tensor sensor views",
            genesis_tensor,
        )
        declare(
            "tensor.stepping",
            exact,
            "Genesis tensor stepping on the exact gs.cuda or gs.amdgpu zero-copy lane",
            genesis_tensor,
        )
        declare(
            "tensor.selected_reset",
            exact,
            "Whole-MJCF and portable multi-entity selected-row tensor reset",
            genesis_tensor,
        )
        declare(
            "tensor.reset_randomization",
            exact,
            "Device-plane-only selected-row body_mass/kp/kd reset randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident body_mass/kp/kd scatter through public Genesis setters on "
            "the exact CUDA/AMDGPU lanes",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Device-only packed reset transaction with qpos/qvel and selected-row "
            "body_mass/kp/kd for both scene layouts",
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Genesis tensor reset has no packed mocap writes",
        )
        declare("tensor.fixed_variants", unsupported, "Genesis tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "Genesis is not a host bridge")
        declare(
            "tensor.process_topology",
            exact,
            "in_process",
            genesis_tensor,
        )
        declare(
            "tensor.data_plane",
            exact,
            "direct",
            genesis_tensor,
        )
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Genesis completes control stepping and state publication; caller owns "
            "subsequent Torch ordering",
            genesis_tensor,
        )
        declare(
            "tensor.torch_devices",
            exact,
            "CUDA",
            genesis_tensor,
        )
    elif name == "isaacsim":
        isaacsim_tensor: tuple[CapabilityCondition, ...] = ()
        declare(
            "tensor.execution",
            exact,
            "DEVICE_RESIDENT, external-worker CUDA IPC for opt-in mapped entity scenes",
            isaacsim_tensor,
        )
        declare(
            "tensor.state_views",
            exact,
            "IsaacSim public qpos/qvel tensor state views",
            isaacsim_tensor,
        )
        declare(
            "tensor.state_fields",
            exact,
            "qpos and qvel",
            isaacsim_tensor,
        )
        declare(
            "tensor.sensor_views",
            exact,
            "Negotiated IsaacSim scalar and tracked-body tensor sensor views",
            isaacsim_tensor,
        )
        declare(
            "tensor.stepping",
            exact,
            "IsaacSim tensor stepping through metadata-only worker commands and CUDA IPC",
            isaacsim_tensor,
        )
        declare(
            "tensor.selected_reset",
            exact,
            "Mapped-scene selected-row tensor reset that publishes authoritative views",
            isaacsim_tensor,
        )
        declare(
            "tensor.selected_reset_publication",
            exact,
            "AUTHORITATIVE_VIEWS immediately after set_state_tensor returns",
            isaacsim_tensor,
        )
        declare(
            "tensor.reset_randomization",
            exact,
            "Selected-row kp/kd reset randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident kp/kd arena followed by an explicit reset-only PhysX property bridge",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Packed reset transaction with qpos/qvel and selected-row kp/kd",
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Mapped tensor reset has no packed mocap writes",
        )
        declare("tensor.fixed_variants", unsupported, "Mapped tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "IsaacSim is not a host bridge")
        declare(
            "tensor.process_topology",
            exact,
            "external_worker",
            isaacsim_tensor,
        )
        declare(
            "tensor.data_plane",
            exact,
            "cuda_ipc",
            isaacsim_tensor,
        )
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Host records control/reset readiness; worker records state readiness; host "
            "consumer waits on the state event",
            isaacsim_tensor,
        )
        declare(
            "tensor.torch_devices",
            exact,
            "CUDA",
            isaacsim_tensor,
        )
        declare(
            "tensor.tracked_body_views",
            exact,
            "Four ordered world-frame tracked-body blocks for every mapped entity body",
            isaacsim_tensor,
        )
    elif name == "isaacgym":
        # The static inventory describes only the reviewed GPU-pipeline profile;
        # runtime construction and `get_tensor_capabilities()` remain fail-closed.
        isaacgym_tensor: tuple[CapabilityCondition, ...] = ()
        declare(
            "tensor.execution",
            exact,
            "DEVICE_RESIDENT, external-worker CUDA IPC for the reviewed GPU-pipeline profile",
            isaacgym_tensor,
        )
        declare(
            "tensor.state_views",
            exact,
            "IsaacGym public qpos/qvel tensor state views",
            isaacgym_tensor,
        )
        declare("tensor.state_fields", exact, "qpos and qvel", isaacgym_tensor)
        declare(
            "tensor.sensor_views",
            exact,
            "Negotiated IsaacGym scalar and tracked-body views",
            isaacgym_tensor,
        )
        declare(
            "tensor.stepping",
            exact,
            "Callback-free IsaacGym tensor stepping through metadata-only worker commands",
            isaacgym_tensor,
        )
        declare(
            "tensor.selected_reset",
            exact,
            "Selected-row tensor reset that re-submits the authoritative IsaacGym actor "
            "union and publishes qpos/qvel, tracked bodies, and sensors",
            isaacgym_tensor,
        )
        declare(
            "tensor.selected_reset_publication",
            exact,
            "authoritative_views",
            isaacgym_tensor,
        )
        declare(
            "tensor.reset_randomization",
            exact,
            "Selected-row kp/kd reset randomization",
        )
        declare(
            "tensor.device_reset_randomization",
            exact,
            "Device-resident kp/kd arena followed by an explicit reset-only actor property bridge",
        )
        declare(
            "tensor.packed_reset",
            exact,
            "Packed reset transaction with qpos/qvel and selected-row kp/kd",
        )
        declare(
            "tensor.packed_reset_mocap",
            unsupported,
            "Raw tensor reset has no packed mocap writes",
        )
        declare("tensor.fixed_variants", unsupported, "CUDA IPC tensor reset has no fixed variants")
        declare("tensor.host_pre_step_control", unsupported, "Host callbacks remain NumPy-only")
        declare("tensor.packed_host_bridge", unsupported, "IsaacGym is not a host bridge")
        declare(
            "tensor.process_topology",
            exact,
            "external_worker",
            isaacgym_tensor,
        )
        declare("tensor.data_plane", exact, "cuda_ipc", isaacgym_tensor)
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Host records control/reset readiness; worker records state readiness; host "
            "consumer waits on the state event",
            isaacgym_tensor,
        )
        declare("tensor.torch_devices", exact, "CUDA", isaacgym_tensor)
    else:
        for feature in tensor_features:
            declare(
                feature,
                unsupported,
                "Public SimBackend tensor lifecycle is not declared; fail closed.",
            )
    if known_profile and name == "enjade":
        for feature in FEATURES:
            if feature not in values or feature in tensor_features:
                declare(feature, unsupported, "Outside the EnJade articulation profile")
        for feature in (
            "entity.single_articulation",
            "joint.hinge",
            "joint.slide",
            "collision.rigid",
        ):
            declare(feature, exact, "Single scalar-joint articulation")
        declare("asset.urdf", exact, "Single URDF without mimic or transmission")
        declare("asset.mjcf", exact, "Fixed or rail-mounted scalar MJCF articulation subset")
        declare(
            "entity.multiple",
            exact,
            "One mounted articulation with optional fixed MJCF scenery",
            (
                CapabilityCondition("entity.asset_format", "mjcf"),
                CapabilityCondition("entity.variant", "none"),
                CapabilityCondition("entity.topology", "mounted_articulation"),
            ),
        )
        declare(
            "collision.self",
            exact,
            "Native articulation self-collision enabled for the requested robot",
            (
                CapabilityCondition("entity.self_collision", "true"),
                CapabilityCondition("scene.profile", "mapped_entities"),
            ),
        )
        for feature, fixed in (("root.fixed", "true"), ("root.free", "false")):
            declare(
                feature,
                exact,
                "Fixed MJCF or URDF root; floating roots require URDF",
                (CapabilityCondition("enjade_fixed_base", fixed),),
            )
        declare(
            "actuator.motor",
            exact,
            "Explicit effort mode, no effort saturation",
            (CapabilityCondition("actuator_mapping", "effort"),),
        )
        declare(
            "actuator.position",
            exact,
            "Explicit position mode with scalar PD gains",
            (CapabilityCondition("actuator_mapping", "position"),),
        )
        declare("tensor.execution", exact, "DEVICE_RESIDENT, in-process direct storage")
        declare("tensor.state_views", exact, "Stable CUDA joint and control views")
        declare("tensor.state_fields", exact, "qpos, qvel, ctrl")
        declare("tensor.stepping", exact, "Captured EnJade device run")
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "direct")
        declare("tensor.stream_event_ownership", exact, "Synchronous Torch and EnJade boundary")
        declare("tensor.torch_devices", exact, "CUDA")
        for feature in (
            "reset.state",
            "tensor.selected_reset",
            "tensor.selected_reset_publication",
            "tensor.reset_randomization",
            "tensor.device_reset_randomization",
        ):
            declare(feature, exact, "Hybrid CUDA joint buffers with in-place articulated resets")
        declare("tensor.sensor_views", exact, "Link pose and twist, MJCF site framepos")
        declare(
            "tensor.tracked_body_views", exact, "World link origins including merged fixed links"
        )
        declare(
            "contact.query", exact, "World wrenches per rigid cluster for mesh and plane contacts"
        )
    elif known_profile and name == "libuipc":
        for feature in FEATURES:
            if feature not in values or feature in tensor_features:
                declare(feature, unsupported, "Outside the fixed-base libuipc ABD/FEM profile")
        for feature in (
            "asset.mjcf",
            "entity.single_articulation",
            "root.fixed",
            "joint.hinge",
            "joint.slide",
            "actuator.position",
            "collision.rigid",
            "reset.state",
        ):
            declare(feature, exact, "Validated fixed-base scalar MJCF ABD articulation subset")
        declare(
            "entity.multiple",
            exact,
            "Fixed-base MJCF entities in replicated native subscenes",
            (
                CapabilityCondition("entity.asset_format", "mjcf"),
                CapabilityCondition("entity.variant", "none"),
                CapabilityCondition("entity.kinematic", "none"),
            ),
        )
        declare(
            "tensor.execution",
            exact,
            "HOST_BRIDGE: CUDA solver with explicit host effort and reset ingress",
        )
        declare("tensor.process_topology", exact, "in_process")
        declare("tensor.data_plane", exact, "host_bridge")
        declare("tensor.torch_devices", exact, "CUDA")
        declare(
            "tensor.stream_event_ownership",
            exact,
            "Synchronous native D2D state and measured host ingress",
        )
        for feature in (
            "tensor.state_views",
            "tensor.state_fields",
            "tensor.sensor_views",
            "tensor.stepping",
            "tensor.selected_reset",
            "tensor.selected_reset_publication",
            "tensor.reset_randomization",
            "tensor.device_reset_randomization",
            "tensor.packed_reset",
            "tensor.packed_host_bridge",
        ):
            declare(
                feature,
                exact,
                "Stable CUDA state carriers and host-mediated selected native commits",
            )
        declare(
            "state.final_refresh",
            exact,
            "Public joint and nodal state republished after native step",
        )
    elif known_profile:
        declare("asset.mjcf", exact, "MJCF entry point exists; importer-specific subsets apply.")
        declare("entity.single_articulation", exact, "One primary articulation is supported.")
        declare(
            "reset.state",
            exact,
            "Tensor selected reset exists; generalized-state layout is adapter-owned.",
        )
        for feature in (
            "root.free",
            "root.fixed",
            "joint.hinge",
            "joint.slide",
            "actuator.motor",
            "collision.rigid",
        ):
            declare(feature, exact, "Implemented for the adapter's accepted MJCF subset.")
        if name in {"mujoco", "mjwarp"}:
            if name in {"mujoco", "mjwarp"}:
                declare(
                    "entity.multiple",
                    exact,
                    "MJCF entity composition with one same-layout fixed variant consumer; "
                    "unsupported source/compiler/global-option combinations fail closed.",
                    (CapabilityCondition("entity.asset_format", "mjcf"),),
                )
            declare("actuator.position", exact, "Native compiled position actuators are retained.")
            declare("joint.ball", exact, "Native MuJoCo joint layout is preserved.")
            declare(
                "collision.self",
                exact,
                "Compiled geom masks and exclusions are retained exactly as authored; "
                "the per-entity self_collision toggle cannot be applied and fails closed.",
                (CapabilityCondition("entity.self_collision", "authored"),),
            )
            declare(
                "collision.exclude",
                exact,
                "Scene-level entity-qualified contact_excludes pairs are compiled into "
                "the expanded MJCF as mj_exclude rows and honored by native collision "
                "filtering; unknown body references fail closed at composition.",
                (CapabilityCondition("scene.contact_excludes", "explicit"),),
            )
            declare(
                "entity.gravity_disable",
                unsupported,
                "MJCF compilation applies scene gravity to every body; per-entity "
                "gravity_disabled requests fail closed at composition negotiation.",
                (CapabilityCondition("entity.gravity_disabled", "explicit"),),
            )
            declare(
                "entity.joint_velocity_limit",
                unsupported,
                "MJCF has no joint-velocity-limit concept and the compiled model "
                "applies none; per-entity joint_velocity_limits requests fail "
                "closed at composition negotiation.",
                (CapabilityCondition("entity.joint_velocity_limits", "explicit"),),
            )
            declare(
                "contact.query",
                exact,
                "Named MJCF contact sensordata only; no general contact-pair query API.",
            )
            declare("sensor.imu", exact, "Named native gyro and accelerometer sensors are exposed.")
            declare("terrain.heightfield", exact, "MJCF heightfield collision is supported.")
            declare(
                "state.final_refresh",
                exact,
                "Tracked body pose/velocity is final-state fresh on body and named-sensor "
                "reads; other authored position/velocity sensors and force/contact stay "
                "substep-solved.",
                (CapabilityCondition("add_body_sensors", "true"),) if name == "mujoco" else (),
            )
            declare(
                "state.sensor_refresh",
                exact,
                "Explicit selected-row complete forward refreshes every derived sensor, "
                "including contact/force, without advancing time or changing qpos/qvel/ctrl; "
                "unselected sensor and warmstart rows remain unchanged.",
            )
            declare(
                "state.callback_refresh",
                exact,
                "Tracked body state is refreshed at the beginning of each callback substep.",
                (
                    CapabilityCondition("refresh_pre_step_body_state", "true"),
                    CapabilityCondition("add_body_sensors", "true"),
                )
                if name == "mujoco"
                else (),
            )
        elif name == "drake":
            declare(
                "entity.multiple",
                exact,
                "No-variant scenes use one common expanded portable MJCF model; assigned "
                "same-layout fixed variants use one DrakeUni runtime per used variant with "
                "explicit public-row scatter/gather and native property identity audit. "
                "Fixed/floating physical entities and passive joints are supported, while "
                "kinematic mirrors fail closed. Native support is bounded to this "
                "reviewed profile.",
                (
                    CapabilityCondition("entity.asset_format", "mjcf"),
                    CapabilityCondition("entity.kinematic", "none"),
                ),
            )
            declare(
                "actuator.motor",
                SupportLevel.UNKNOWN,
                "External importer motor mapping has not been reviewed for this profile.",
            )
        elif name == "motrix":
            declare(
                "state.final_refresh",
                unsupported,
                "Motrix body-state sensors have no final qpos/qvel-boundary refresh.",
            )
            declare(
                "state.sensor_refresh",
                exact,
                "Selected rows run the native constraint/sensor step and then restore "
                "qpos/qvel/ctrl; simulation time and unselected rows stay unchanged, "
                "and pending external wrenches are preserved.",
            )
            declare(
                "root.free",
                exact,
                "The single-MJCF profile publishes every floating root at its native "
                "MJCF qpos/qvel indices; whole-model fixed variants keep their separate "
                "configured-base layout, and portable composition publishes every entity root.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "root.fixed",
                exact,
                "Fixed-base single-MJCF scenes publish only real native coordinates, "
                "with packed reset and device reset randomization; portable fixed roots "
                "and static rigid entities retain fixed roots.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "entity.multiple",
                exact,
                "Common expanded portable MJCF models support fixed/floating "
                "physical entities, passive scalar joints, immutable "
                "same-layout fixed variants and collision-disabled kinematic "
                "mirrors. Native link/root/joint/actuator "
                "names, state addresses and variant identity are audited "
                "against the frozen public layout; selected entity resets "
                "preserve unrelated state and controls, while selected control "
                "restoration and full default reset use cold-captured native "
                "construction/default-keyframe controls and selected keyframe "
                "qpos/qvel. World-frame body-force and portable body-torque "
                "submissions map through audited public body IDs, accumulate "
                "for the upcoming native step, and reset cancellation is "
                "scoped to impacted entity bodies. Mirror roots bind public "
                "native mocap objects, selected-row pose writes use public "
                "Mocap.set_pose, imported mirror collision masks are audited "
                "as disabled, and fixed variants retain mirror identity. "
                "Generated body-frame position/quaternion tracking sensors are "
                "materialized for every public body and gathered by immutable "
                "variant assignment, and world-referenced authored body "
                "FramePos/FrameQuat sensors are cold-audited against native "
                "identity. Scene-level fragment world-referenced qualified-body "
                "FramePos/FrameQuat/FrameLinVel/FrameAngVel sensors audit native "
                "type/body/world-reference identity and dimensions; motion rows "
                "gather by assignment, with FrameLinVel reporting world velocity "
                "at the inertial body-frame origin and FrameAngVel reporting "
                "world angular velocity. Scene-level fragment "
                "world-referenced qualified-site FrameLinVel/FrameAngVel sensors "
                "audit native type/site/world-reference identity, dimensions and "
                "the complete parent/local-pose site identity; their rows gather "
                "by assignment, with site FrameLinVel reporting world-frame "
                "site-point velocity and site FrameAngVel reporting world angular "
                "velocity. Scene-level geom-pair "
                "netforce and found contact fragments are likewise audited "
                "against native geom-pair/reduction/report identity and read "
                "from native sensor storage. Qualified named-site world Jacobians "
                "along with entity-owned and scene-level fragment "
                "world-referenced site pose sensors are gathered from native "
                "variant contexts by assignment. Entity-owned site "
                "velocimeter/gyro sensors require native local-frame motion "
                "identity and gather through the same audited variant contexts. "
                "Portable selected-row reset randomization supports "
                "body_mass/base_mass_delta, body_ipos/base_com_offset and "
                "scalar-joint dof_armature/dof_frictionloss by prevalidating "
                "public columns and applying public Link mass/COM and Joint "
                "armature/friction-loss overrides through owning variant data "
                "slices; free-root DOF columns remain defaults and reject "
                "mutation. MotrixSim 1.0.0 has no public runtime joint-damping "
                "or free-root override, so dof_damping and free-root DOF mutation "
                "fail closed. Portable interval push and configured-root linear/"
                "angular velocity deltas use the owning native runtimes. "
                "Non-uniform public control parameters, absent native wrench "
                "APIs, actuator activation state, physical kinematic entities, entity-owned "
                "frame motion, other source sensors, other site-sensor forms, "
                "terrain and other reset randomization fail closed.",
                (
                    CapabilityCondition("entity.asset_format", "mjcf"),
                    CapabilityCondition("entity.kinematic", "none"),
                ),
            )
            declare(
                "actuator.motor",
                SupportLevel.UNKNOWN,
                "Motor mapping has not been reviewed for this profile.",
            )
            declare(
                "actuator.position",
                exact,
                "Native position actuators expose joint target gains. Exact general-form "
                "position semantics are restored on imported MSD actuator objects before "
                "build, keeping the kp/kd reset-randomization surface without rewriting XML; "
                "other general forms keep their authored semantics and fail closed on "
                "gain overrides.",
            )
            declare(
                "contact.query",
                exact,
                "Authored named contact sensors import natively for geom-pair, "
                "body-pair and subtree-pair filters (body/subtree pairs map to the "
                "native link/subtree matches); site-filtered or mixed body/geom "
                "sensors do not survive the importer and fail closed at "
                "materialization with the dropped sensor names. There is no general "
                "contact-pair query API.",
            )
            declare(
                "terrain.heightfield",
                exact,
                "Scene materializer attaches the configured heightfield on the cold path.",
            )
        elif name == "newton":
            declare(
                "entity.multiple",
                exact,
                "Portable MJCF entity scenes with independent Newton articulation "
                "views, assigned same-layout variants and selected state reset; "
                "selected controls clear while unrelated controls persist. Named "
                "contact found sensors attribute only to their own world. Restore-default "
                "controls, mixed shape-type variants and unsupported profiles fail closed.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "collision.exclude",
                exact,
                "Composed mj_exclude rows are imported into Newton shape collision "
                "filter pairs by the pinned MJCF importer and consumed by the "
                "SolverMuJoCo collision graph; unknown body references fail closed "
                "at composition.",
                (CapabilityCondition("scene.contact_excludes", "explicit"),),
            )
            declare(
                "root.fixed",
                exact,
                "Portable MJCF fixed-root articulations and static rigid entities are "
                "retained as fixed Newton articulations.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "joint.ball",
                exact,
                "Single-scene and portable multi-entity MJCF ball joints materialize "
                "as native Newton ball joints; public state keeps the MJCF layout "
                "(wxyz quaternion, body-frame angular velocity) on the host state "
                "paths. Ball joints must be named and cannot be actuator targets; "
                "multi-entity portable scenes keep the device-resident tensor "
                "lifecycle gated independently of ball joints.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "contact.query",
                exact,
                "Named geom-pair found and ordered body-pair found/force/pos sensors "
                "with num=1 are mapped; body-pair aggregation requires reduce='none'.",
            )
            declare(
                "sensor.imu",
                approximate,
                "Site sensor signals are reconstructed from public Newton state arrays.",
            )
        elif name == "genesis":
            declare("actuator.motor", unsupported, "Materializer requires position actuators.")
            declare("actuator.position", exact, "Joint position targets use native PD control.")
            declare(
                "root.fixed",
                exact,
                "Portable MJCF fixed-root articulations and static rigid entities are "
                "retained as independent Genesis entities.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "entity.multiple",
                exact,
                "Portable MJCF entity scenes use independent Genesis entities, public-layout "
                "name binding, selected state reset, and heterogeneous single-link rigid "
                "variants only when the assignment exactly equals Genesis' balanced mapping. "
                "Collision-disabled mirror declarations following a physical source "
                "materialize as public Genesis Kinematic entities: topology and fixed-variant "
                "visual identity remain audited, mirrors expose zero qpos/DoFs and collision "
                "masks, selected world-root pose writes use public set_pos/set_quat, and "
                "full reset restores the independent mirror default. "
                "Construction supports selected scalar hinge/slide default-keyframe qpos/qvel "
                "and actuator controls through public per-entity APIs; absent keys retain "
                "normalized scalar qpos and zero qvel/controls, raw keyframe root pose/"
                "velocity are ignored, and declared portable root placement with zero root "
                "velocity is retained. Selected entity resets clear selected controls when "
                "restore_default_controls is false or restore assignment-aware selected "
                "rows from the default control table when true, while unrelated rows and "
                "entities persist; no persistent public control-target getter is claimed. "
                "Portable geometry exposes audited names, IDs, body ownership, uniform "
                "Genesis-native sphere/box sizes, contact masks, friction coefficients, "
                "and solver parameters for complete uniform collision identity. "
                "Portable DOF damping, friction loss and armature expose "
                "cold-captured native values through audited public qvel addresses "
                "and require uniform active-row/fixed-variant values. "
                "Entity-owned unreferenced site FramePos/FrameQuat/Gyro/"
                "Velocimeter/Accelerometer sensors and scene-level fragment "
                "world-referenced qualified-site FramePos/FrameQuat/FrameLinVel/"
                "FrameAngVel sensors are computed from audited public link/site "
                "identity and require identical complete sensor identity across "
                "fixed variants; site FrameLinVel is world-frame site-point "
                "velocity, site FrameAngVel is world angular velocity, site "
                "quaternions remain public wxyz, while accelerometers use clean "
                "public native IMUs and require identity site orientation. "
                "Scene-level fragment world-referenced qualified-body "
                "FramePos/FrameQuat/FrameLinVel/FrameAngVel sensors compose "
                "audited public native link-origin pose/velocity and assignment-"
                "selected source inertial identity; body FrameLinVel adds the "
                "world-angular cross product with the source body_ipos offset, "
                "while body FrameAngVel returns public native world angular "
                "velocity. "
                "Scene-level cross-entity geom-pair found and netforce fragments "
                "bind exact native collision identities by name, owner and active "
                "rows, gather Genesis' public contact geom IDs/valid mask by "
                "assignment, and expose completed-step flags or three-vector "
                "forces on authored geom1; netforce values sum force_a/force_b "
                "over exact valid slots, and selected reset rows stay cleared "
                "until the next step. "
                "On the exact CUDA/AMDGPU zero-copy lifecycle, portable selected-row "
                "reset randomization supports body_mass and actuator kp/kd through "
                "device-resident owning-entity scatters with no host detour. "
                "Portable world-frame body-force and body-torque submissions map "
                "audited public owned-body IDs to Genesis solver links through the "
                "public solver API at each link COM; device operands accumulate "
                "independently for the upcoming native step, a later interval plan "
                "replaces prior pending staging, "
                "and selected state/entity resets cancel matching rows while "
                "unrelated pending wrenches persist. CPU/host-plane reset and "
                "interval payloads, callback-time staging, and portable host-only "
                "setters without that device lifecycle are not runtime DR and fail "
                "closed. "
                "Non-uniform variant sizes/masks/friction/solver parameters, physical "
                "kinematic entities, mirror mass/inertia/DR mutation, mirror contact "
                "fragments, source contact sensors, same-entity pairs, other contact forms, "
                "source body sensors, inertial orientation mismatches, other body "
                "fragment forms, referenced forms, other site fragment forms, "
                "other reset randomization, activation state, arbitrary keyframe "
                "semantics and arbitrary force application points fail closed.",
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            declare(
                "contact.query",
                approximate,
                "World/robot contact found is approximated by robot-link net force threshold.",
                (CapabilityCondition("contact.kind", "world_link_found"),),
            )
            declare(
                "sensor.imu",
                approximate,
                "Site signals use native IMU/rigid state; rotated accelerometers are rejected.",
            )
        elif name == "superdex":
            declare(
                "entity.multiple",
                exact,
                "Portable MJCF entity scenes map each physical entity to one audited "
                "native actor slot. Scenes without physical kinematic roots use "
                "SceneBatchExecutorV2; physical roots use SceneBatchExecutorV3 ABI 3 "
                "selective boundary-condition writes. The reviewed profile supports "
                "fixed/floating physical entities, scalar joints, immutable same-layout "
                "fixed variants with assignment-selected native realizations, and "
                "one-body collision-disabled mirrors. Physical kinematic roots retain "
                "source-declared collision on a hidden six-DoF free-root carrier with no "
                "public state/control, gravity, or body-wrench ownership. Mirrors likewise "
                "use a hidden carrier with no collision or physical ownership. Both support "
                "row-local world-pose writes and independent full-reset defaults, and "
                "mirror contact sensors, physical-root contact sensors, and world-body "
                "portable contact sensors remain fail-closed; selected entity/reset-"
                "impacted control semantics are "
                "preserved.",
                (
                    CapabilityCondition("entity.asset_format", "mjcf"),
                    CapabilityCondition("entity.kinematic", "none_or_physical"),
                ),
            )
            declare("joint.ball", unsupported, "Only free, hinge and slide MJCF joints are mapped.")
            declare("terrain.heightfield", unsupported, "MJCF nhfield is rejected by materializer.")
            declare(
                "sensor.imu",
                approximate,
                "Named site gyro/accelerometer signals are reconstructed from native state.",
            )
            declare(
                "contact.query",
                approximate,
                "Named plane/link found sensors use geometric distance, not solver contacts.",
                (CapabilityCondition("contact.kind", "plane_link_found"),),
            )
            declare(
                "collision.rigid",
                approximate,
                "Sliding-only Coulomb contact omits authored torsional/rolling friction.",
                (CapabilityCondition("superdex_allow_contact_approximation", "true"),),
            )
        elif name in {"isaacgym", "isaacsim"}:
            multiple_reason = (
                "Mapped MJCF scalar-joint entity scenes; worker audits native layout, "
                "inertials and identity. Variants use immutable construction-time "
                "assignments; IsaacSim materializes each unique assignment as a K-prototype "
                "catalog. Unsupported source/root/geometry profiles fail closed."
            )
            if name == "isaacsim":
                multiple_reason += (
                    " Per-environment reset domain randomization covers geometry friction, "
                    "body mass/COM/inertia, drive kp/kd and joint damping/armature/friction; "
                    "per-variant drive gains are written at spawn and audited per environment."
                )
            declare(
                "entity.multiple",
                exact,
                multiple_reason,
                (CapabilityCondition("entity.asset_format", "mjcf"),),
            )
            if name == "isaacgym":
                declare(
                    "root.fixed",
                    exact,
                    "Mapped and model-file workers import fixed-base MJCF roots with "
                    "fix_base_link and audit native layout, inertials and identity; "
                    "fixed-root reset writes fail closed by contract.",
                    (CapabilityCondition("entity.asset_format", "mjcf"),),
                )
            elif name == "isaacsim":
                declare(
                    "root.fixed",
                    exact,
                    "Fixed roots use the root-prim articulation convention with fixed-anchor "
                    "world-pose rebinding; the worker audits is_fixed_base and rejects "
                    "fixed-root state/velocity writes.",
                    (CapabilityCondition("scene.profile", "mapped_entities"),),
                )
            else:
                declare(
                    "root.fixed",
                    SupportLevel.UNKNOWN,
                    "Current worker/host public root layout is only established for free roots.",
                )
            declare("actuator.motor", unsupported, "Worker control accepts position targets only.")
            declare(
                "actuator.position", exact, "MJCF position actuators map to worker joint drives."
            )
            declare("asset.urdf", unsupported, "The current worker path imports MJCF only.")
            if name == "isaacsim":
                declare(
                    "collision.self",
                    exact,
                    "Mapped entity scenes apply each collision-enabled articulation's "
                    "self_collision request through the MJCF converter, re-author the "
                    "imported PhysX articulation flag when fixed roots move the "
                    "articulation API to the root prim, audit the flag on every spawned "
                    "instance and report it per entity. Source <contact><exclude> pairs "
                    "stay excluded as USD filtered pairs; rigid entities and mirrors "
                    "cannot request self-collision. Model-file scenes keep "
                    "self-collision disabled.",
                    (
                        CapabilityCondition("entity.self_collision", "true"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            elif name == "isaacgym":
                declare(
                    "collision.self",
                    exact,
                    "Mapped entity scenes honor each collision-enabled articulation's "
                    "self_collision request through PhysX filter authoring: the actor "
                    "receives a zero collision filter and every collision-shaped body "
                    "a distinct per-shape filter bit (verified by native shape-property "
                    "readback), so intra-actor body pairs collide while other physical "
                    "entities keep the per-entity bit scheme and collision-disabled "
                    "entities carry every allocated bit and stay excluded. Authored "
                    "<contact><exclude> pairs on a self-collision entity cannot be "
                    "expressed without per-pair bit coloring and fail closed, as do "
                    "scenes whose entity plus body bits exceed the 30-bit filter "
                    "budget; rigid entities and mirrors cannot request self-collision. "
                    "Model-file scenes keep self-collision disabled.",
                    (
                        CapabilityCondition("entity.self_collision", "true"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            else:
                declare("collision.self", unsupported, "Worker explicitly disables self-collision.")
            if name == "isaacsim":
                declare(
                    "entity.gravity_disable",
                    exact,
                    "Mapped entity scenes honor each entity's explicit gravity_disabled "
                    "request exactly: role baking authors physxRigidBody:disableGravity "
                    "from the resolved value, every baked or cached role re-validates "
                    "it, and the worker reports the resolved flag per entity for strict "
                    "host comparison. gravity_disabled=None keeps the implicit default "
                    "(kinematic entities and fixed rigid bodies feel no gravity). "
                    "Model-file scenes keep their authored gravity behavior.",
                    (
                        CapabilityCondition("entity.gravity_disabled", "explicit"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            else:
                declare(
                    "entity.gravity_disable",
                    exact,
                    "Mapped entity scenes honor each entity's explicit gravity_disabled "
                    "request exactly through per-entity AssetOptions.disable_gravity; "
                    "IsaacGym exposes no per-actor gravity readback, so honoring is "
                    "enforced at asset authoring and the resolved flag is reported per "
                    "entity for strict host comparison. gravity_disabled=None keeps "
                    "gravity enabled on every entity asset. Model-file scenes "
                    "keep their authored gravity behavior.",
                    (
                        CapabilityCondition("entity.gravity_disabled", "explicit"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            if name == "isaacsim":
                declare(
                    "entity.joint_velocity_limit",
                    exact,
                    "Mapped entity scenes honor each articulation's explicit "
                    "joint_velocity_limits table exactly: the host resolves the "
                    "declaration against the compiled variant joint names "
                    "fail-closed, the worker authors it through IsaacLab's "
                    "ImplicitActuatorCfg velocity_limit_sim (PhysX brakes joints "
                    "at the cap), verifies the PhysX view readback at INIT, and "
                    "reports the per-entity table for strict host comparison. "
                    "joint_velocity_limits=None keeps the uncapped default. "
                    "Model-file scenes keep their uncapped behavior.",
                    (
                        CapabilityCondition("entity.joint_velocity_limits", "explicit"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            else:
                declare(
                    "entity.joint_velocity_limit",
                    unsupported,
                    "IsaacGym mapped scenes do not author per-joint velocity "
                    "limits; explicit joint_velocity_limits requests fail closed "
                    "at composition negotiation.",
                    (
                        CapabilityCondition("entity.joint_velocity_limits", "explicit"),
                        CapabilityCondition("scene.profile", "mapped_entities"),
                    ),
                )
            declare(
                "sensor.imu",
                unsupported,
                "Accelerometers are rejected; use the narrower gyro declaration.",
            )
            declare(
                "sensor.gyro",
                approximate,
                "Host maps worker rigid-body angular velocity into the local sensor frame.",
            )
            if name == "isaacsim":
                declare(
                    "contact.query",
                    approximate,
                    "Mapped explicit geom-pair declarations are approximated as "
                    "ordered rigid-body pair reporters: IsaacSim returns the "
                    "world-frame net force on geom1's source rigid body, "
                    "aggregated across collision shapes and patches between that "
                    "body and geom2's target body. Duplicate declarations that "
                    "collapse to one ordered body pair fail closed. Mapped scenes "
                    "also report per-body net normal force (geom2 omitted, any "
                    "contact object) and body-net found flags through one batched "
                    "per-entity PhysX contact view. Model-file scenes reject all "
                    "contact declarations.",
                    (CapabilityCondition("scene.profile", "mapped_entities"),),
                )
                declare(
                    "state.callback_refresh",
                    exact,
                    "Mapped host control splits one public step into worker substeps and "
                    "refreshes shared state before every owner callback.",
                    (CapabilityCondition("scene.profile", "mapped_entities"),),
                )
            else:
                declare(
                    "contact.query",
                    approximate,
                    "Body-net found and wildcard (geom2-omitted) netforce queries "
                    "read the per-body net contact force tensor rather than geom "
                    "pairs; geom-pair force queries fail closed.",
                    (CapabilityCondition("contact.kind", "body_net_force"),),
                )
    if with_meshes:
        volume = coupled
        surface = coupled
        packed = coupled and (lifecycle is None or lifecycle.packed_scene_reset)
        writable = coupled and name != "enjade"
        alias = coupled and name == "newton"
        force = coupled and name in {"newton", "libuipc"}
        ingress = name == "libuipc" and (
            lifecycle is None or lifecycle.execution is TensorExecution.HOST_BRIDGE
        )
        volume_feedback = coupled and name in {"newton", "libuipc", "isaacsim"}
        surface_feedback = coupled and name == "newton"
        for feature, support, reason in (
            (
                "deformable.articulation",
                exact if coupled else unsupported,
                "Native rigid/deformable contact" if coupled else "No coupled articulation adapter",
            ),
            (
                "deformable.articulation.volume_feedback",
                exact if volume_feedback else SupportLevel.UNKNOWN if volume else unsupported,
                "Volume contact feedback verified on articulated body"
                if volume_feedback
                else "No portable volume feedback acceptance for this profile",
            ),
            (
                "deformable.articulation.surface_feedback",
                exact if surface_feedback else SupportLevel.UNKNOWN if coupled else unsupported,
                "Shell contact feedback on articulated body"
                if surface_feedback
                else "PhysX beta surface contact had no reciprocal plate impulse"
                if name == "isaacsim"
                else "No portable surface feedback acceptance"
                if coupled
                else "No coupled solver",
            ),
            (
                "deformable.scene",
                exact if coupled else unsupported,
                "Portable SceneCfg meshes" if coupled else "Portable coupled meshes unavailable",
            ),
            (
                "deformable.volume",
                exact if volume else unsupported,
                "Tetrahedral simulation mesh"
                if volume
                else "No native density-based tetrahedral mesh construction",
            ),
            (
                "deformable.surface",
                exact if surface else unsupported,
                "Triangle shell simulation mesh"
                if surface
                else "No supported coupled shell solver",
            ),
            (
                "deformable.state.tensor",
                exact if coupled else unsupported,
                "Stable live device-resident nodal views" if coupled else "No coupled device state",
            ),
            (
                "deformable.state.alias",
                exact if alias else unsupported,
                "Alias of native solver state"
                if alias
                else "No guaranteed native solver-state alias",
            ),
            (
                "deformable.state.write_tensor",
                exact if writable else unsupported,
                "Selected Torch nodal-state commits through explicit host ingress"
                if ingress
                else "Selected device nodal-state commits"
                if writable
                else "No selected device nodal writes",
            ),
            (
                "deformable.force.tensor",
                exact if force else unsupported,
                "Persistent native nodal forces"
                if force and not ingress
                else "Tensor controls with explicit host effort ingress"
                if ingress
                else "No native device nodal force channel",
            ),
            (
                "deformable.reset.independent",
                exact if writable else unsupported,
                "Selected mesh reset without changing rigid state"
                if writable
                else "No independent mesh reset",
            ),
            (
                "deformable.reset.packed",
                exact if packed else unsupported,
                "Joint and nodal defaults in one packed transaction"
                if packed
                else "No packed nodal reset",
            ),
            (
                "deformable.reset.selected",
                exact if coupled else unsupported,
                "Selected nodal reset in the rigid lifecycle"
                if coupled
                else "No coupled nodal reset",
            ),
        ):
            declare(feature, support, reason)
        if profile == "coupled" and name in {"enjade", "libuipc"}:
            declare("variant.fixed", unsupported, "Coupled meshes require one source model")
    declarations = []
    for feature in dict.fromkeys((*FEATURES, *values)):
        entry = values.get(feature)
        if entry is None:
            reason = "No reviewed declaration for this feature/profile; fail closed."
            if feature in {"dr.interval.body_force", "variant.same_layout"}:
                reason = "Query the instance's authoritative DR/fixed-variant capabilities."
            declarations.append(
                CapabilityDeclaration(
                    feature=feature,
                    support=SupportLevel.UNKNOWN,
                    reason=reason,
                )
            )
        else:
            level, reason, conditions = entry
            feature_evidence = evidence
            if (
                name in {"mujoco", "mjwarp", "isaacgym", "isaacsim", "drake", "motrix"}
                and feature == "entity.multiple"
            ):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source=(
                        "https://github.com/unilabsim/unisim/issues/122"
                        if name == "drake"
                        else "https://github.com/unilabsim/unisim/issues/121"
                        if name == "motrix"
                        else "https://github.com/unilabsim/unisim/issues/108"
                    ),
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version=(
                            "drake-portable-entities-v2"
                            if name == "drake"
                            else "motrix-portable-entities-v1"
                            if name == "motrix"
                            else "m2-entity-composition"
                        ),
                    ),
                )
            elif name == "newton" and feature in {"entity.multiple", "root.fixed"}:
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/unilabsim/unisim/issues/123",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="newton-portable-entities-v1",
                    ),
                )
            elif name in {"mujoco", "mjwarp", "newton"} and feature == "collision.exclude":
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/unilabsim/unisim/issues/434",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="scene-contact-excludes-v1",
                    ),
                )
            elif name == "genesis" and feature == "entity.multiple":
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/unilabsim/unisim/issues/120",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="genesis-portable-entities-v1",
                    ),
                )
            elif name == "genesis" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/2520",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="genesis-unified-dr-lifecycle-v1",
                    ),
                )
            elif name == "motrix" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/1680",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="m9-packed-host-bridge-v1",
                    ),
                )
            elif name == "drake" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/1679",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="m9-packed-host-bridge-v1",
                    ),
                )
            elif name == "newton" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/1677",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="m9-direct-device-v1",
                    ),
                )
            elif name == "genesis" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/1676",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="m9-direct-device-v1",
                    ),
                )
            elif name == "isaacsim" and feature.startswith("tensor."):
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source="https://github.com/Motphys/UniLab/issues/1675",
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version="m9-external-cuda-ipc-v1",
                    ),
                )
            elif name == "superdex" and feature in {"entity.multiple", *tensor_features}:
                tensor_evidence = feature.startswith("tensor.")
                feature_evidence = CapabilityEvidence(
                    kind="source",
                    source=(
                        "https://github.com/Motphys/UniLab/issues/1678"
                        if tensor_evidence
                        else "https://github.com/unilabsim/unisim/issues/124"
                    ),
                    scope=CapabilityScope(
                        adapter=name,
                        profile=profile,
                        unisim_version=installed_version,
                        adapter_version=(
                            "m9-packed-host-bridge-v1"
                            if tensor_evidence
                            else "superdex-portable-entities-v4"
                        ),
                    ),
                )
            declarations.append(
                CapabilityDeclaration(
                    feature=feature,
                    support=level,
                    reason=reason,
                    conditions=conditions,
                    evidence=(feature_evidence,),
                )
            )
    return CapabilityReport(scope=scope, declarations=tuple(declarations))


def _tensor_platform_profile(name: str) -> TensorPlatformProfile:
    report = get_adapter_capabilities(name)

    def reviewed_reason(feature: str) -> str:
        declaration = report.get(feature)
        if declaration.support is not SupportLevel.EXACT or declaration.conditions:
            raise ValueError(
                f"{name} {feature} must be an unconditional exact declaration "
                "in the reviewed default profile"
            )
        return declaration.reason

    for feature in (
        "tensor.execution",
        "tensor.process_topology",
        "tensor.data_plane",
        "tensor.torch_devices",
    ):
        reviewed_reason(feature)
    boundary = _TENSOR_PLATFORM_BOUNDARIES[name]
    execution = boundary.execution
    topology = boundary.process_topology
    data_plane = boundary.data_plane
    torch_devices = boundary.torch_devices

    def support(feature: str) -> SupportLevel:
        return report.get(feature).support

    if execution is TensorExecution.DEVICE_RESIDENT:
        cuda_runtime = "Required for the entire tensor lifecycle"
        linux_cuda = (
            "Supported: Linux x86-64 CUDA only"
            if name == "motrix_gpu"
            else "Supported: Linux CUDA only"
        )
        other_platform = "Unsupported; no CPU, MPS, or ROCm fallback"
        macos_tensor_profile = other_platform
        rocm_tensor_profile = other_platform
        if name == "genesis":
            macos_tensor_profile = (
                "Unsupported UniSim tensor profile; Genesis engine natively supports Metal, "
                "with no CPU or substitute-backend fallback"
            )
            rocm_tensor_profile = (
                "Supported: Linux ROCm with HIP Torch and exact gs.amdgpu (cuda); "
                "no CPU or substitute-backend fallback"
            )
    elif name == "libuipc":
        cuda_runtime = "Required for the native CUDA solver and Torch state/control buffers"
        linux_cuda = "Supported: Linux CUDA physics and explicit host-mediated effort/reset ingress"
        macos_tensor_profile = "Unsupported; native CUDA runtime required"
        rocm_tensor_profile = "Unsupported; native CUDA runtime required"
    else:
        cuda_runtime = "Required only when the learner requests CUDA state/control buffers"
        linux_cuda = "Supported: CPU-authoritative physics with optional CUDA Torch buffers"
        macos_tensor_profile = "CPU-authoritative host bridge only; no CUDA physics claim"
        rocm_tensor_profile = "CPU-authoritative host bridge only; no ROCm CUDA-only fallback"

    return TensorPlatformProfile(
        adapter=name,
        execution=execution,
        process_topology=topology,
        data_plane=data_plane,
        torch_devices=torch_devices,
        cuda_runtime=cuda_runtime,
        linux_cuda=linux_cuda,
        macos_tensor_profile=macos_tensor_profile,
        rocm_tensor_profile=rocm_tensor_profile,
        worker_requirement=_TENSOR_WORKER_REQUIREMENTS[name],
        reset_randomization=support("tensor.reset_randomization"),
        fixed_variants=support("tensor.fixed_variants"),
        host_pre_step_control=support("tensor.host_pre_step_control"),
        packed_host_bridge=support("tensor.packed_host_bridge"),
    )


def _assert_tensor_platform_capabilities(
    name: str, capabilities: TensorLifecycleCapabilities
) -> None:
    boundary = _TENSOR_PLATFORM_BOUNDARIES[name]
    assert capabilities.execution is boundary.execution
    assert capabilities.process_topology is boundary.process_topology
    assert capabilities.data_plane is boundary.data_plane
    assert capabilities.torch_devices == boundary.torch_devices


def get_tensor_platform_profiles() -> dict[str, TensorPlatformProfile]:
    """Return the reviewed default platform matrix without SDK discovery.

    The execution/process/data-plane/capability fields are derived from
    ``get_adapter_capabilities``. Platform and worker fields are explicit
    source-reviewed boundaries; they never imply that an optional SDK is
    installed or that every task owner is supported. An ``unknown`` lifecycle
    field remains fail-closed and must be resolved by a backend instance; it is
    never promoted to support.
    """

    return {spec.name: _tensor_platform_profile(spec.name) for spec in ADAPTER_SPECS}


__all__ = [
    "FEATURES",
    "SOURCE_REVISION",
    "TensorPlatformProfile",
    "get_adapter_capabilities",
    "get_tensor_platform_profiles",
]
