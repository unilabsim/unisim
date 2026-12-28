# EnJade CUDA backend

[English](enjade.md) | [中文](../zh/enjade.md)

Set `enjade_affine_stiffness` to specify the positive affine body stiffness at import. For MJCF, `enjade_analytic_static_boxes` controls static box representation separately from robot colliders. Omitting it preserves the robot setting. Both representations preserve the finite dimensions.

## Install

Use Linux with an NVIDIA GPU, CUDA Torch and a build of EnJade for the visible GPU architecture. The adapter targets EnJade 0.1.0 (artifact ABI 5) with batched joint I/O, masked resets and contact wrench kernels. Build the native artifacts from the same checkout as the Python package. Install EnJade with its robot dependencies following its build guide. Building requires Python 3.13, CUDA Toolkit 13+, Clang 22+, CMake and Ninja. The empty `enjade` extra identifies this externally built runtime. It installs neither the SDK nor Torch.

From the UniSim checkout, with CUDA Torch installed in the active environment and the EnJade checkout alongside UniSim, run

```bash
python -m pip install -e '.[enjade]' '../enjade[robot]'
python scripts/diagnostics/check_support.py --runtime enjade
```

## Import MJCF

Use a fixed-base MJCF articulation or a robot on a prismatic mount. The native MJCF loader reads the mount pose and joint keyframe. Position control maps one unit-gear position servo per joint, using the MJCF gains and control ranges. Explicit `enjade_kp` and `enjade_kd` override those gains. MJCF force limits are not enforced by the native joint controller. Named sites and world-frame site `framepos` sensors expose link positions. A position sensor sharing a site name must refer to that same site.

The MJCF path accepts one triangle shell. Static planes and boxes outside the robot retain their world transforms. Boxes remain finite. With no declared ground, no floor is added. Use `enjade_planes` for additional native planes. For MJCF and URDF, optional boolean arguments `enjade_analytic` and `enjade_self_collision` select primitive collision and robot self-collision. Omitting them uses the native loader defaults. Robot self-filtering does not disable contact with the floor or soft body.

## Run a batch

The adapter supports headless rollouts. Playback modes `auto` and `none` resolve to a no-render plan so a client can evaluate a policy directly. Interactive rendering and video recording are unavailable.

The example uses the test arm, a floor and a free cloth. Omit both mappings for a robot alone. Use `CUDA_VISIBLE_DEVICES` to select the GPU before starting Python. EnJade uses logical device `cuda:0`.

```python
import enjade
import torch
from unisim import create_backend
from unisim.scene import SceneCfg

backend = create_backend(
    "enjade",
    SceneCfg(model_file="tests/contract/fixtures/enjade_arm.urdf"),
    num_envs=2,
    sim_dt=1 / 120,
    enjade_sweeps=5,
    enjade_solver_inner=10,
    enjade_cloth={"sheet": enjade.ClothCfg(position=(0.3, 0, 0.15))},
    enjade_planes={"floor": enjade.PlaneCfg()},
)
try:
    state = backend.get_state_views()
    sheet = backend.get_deformable_views("sheet")
    ctrl = torch.tensor([[-0.3], [0.3]], dtype=torch.float32, device="cuda:0")
    backend.step_tensor(ctrl, nsteps=4)
    print(state["qpos"], sheet["positions"].shape)
    backend.reset_default(mask=torch.tensor([True, False], device="cuda:0"))
finally:
    backend.close()
```

## Native EnJade inputs

```python
import enjade
from unisim import create_backend

scene = enjade.SceneCfg(robot=enjade.URDFCfg(
    path="tests/contract/fixtures/enjade_slider.urdf",
    fixed_base=False, self_collision=False, position=(0, 0, 0.6),
))
cfg = enjade.SimulationCfg(dt=1 / 240, sweeps=5)
backend = create_backend("enjade", scene, num_envs=16, enjade_simulation_cfg=cfg)
backend.close()

model = scene.to_model()  # or enjade.Model.load("g1.npz")
backend = create_backend("enjade", model, num_envs=16, enjade_simulation_cfg=cfg,
                         enjade_kp=20, enjade_kd=1)
backend.close()
```

The public factory annotates `scene` with UniSim’s `SceneCfg` only. Static checkers may flag native objects passed directly to the factory. Use `unisim.EnJadeBackend(model, num_envs=16, enjade_simulation_cfg=cfg)` for native type hints.

Pass either native object in the same slot as UniSim’s `SceneCfg`. Set the base pose, cloth and planes on the native input. The adapter rejects duplicate scene options or a conflicting `enjade_fixed_base`. Explicit `sim_dt`, `enjade_sweeps` and `enjade_solver_inner` override the supplied simulation settings without changing the caller’s configuration. Without a simulation configuration, the default time step is 0.01 s.

A compiled model retains collision exclusions and per-joint position gains, including zeros, unless you override the gains. It has no source path. Use one named articulation in metres with revolute or prismatic joints, 6D rigid bodies and no MPM particles. Missing link transforms trigger a warning and affected bodies use their COM frames. Analytic collisions support stepping but lack contact wrench queries.

To retain a file path, pass `SceneCfg(model_file="robot.npz")` with a native file produced by `enjade.Model.save`. The model supplies its initial pose, planes and per-joint gains. An in-memory model has no source path.

## Independent failures and native commands

By default a failed step raises `BackendError`. With `enjade_recover_world_errors=True`, a numerical rejection (nonfinite state 2, local PCG 16, DAT 32 or combinations) resets only rejected worlds before publishing state. A single world is supported. Multi-world recovery requires independent clocks. Capacity errors, unknown codes, shared-clock failures and failed resets remain fatal.

On recovery `step_tensor` and `step_joint_commands` return `simulation_error` and `failed_frame` as CUDA int32 vectors of length `num_envs`. Zero denotes unaffected rows. Terminate those episodes whose error is nonzero, discard their reward and reset task history. A successful step returns `None`.

Compiled fixed-base models with `enjade_joint_io=False` also support affine bodies. The optional `enjade_model_variant(index, model)` callback edits each private clone before capture and must preserve state layout. `enjade_cache_capacity` sets the search cache capacity. In position mode `step_joint_commands` accepts contiguous CUDA float32 commands shaped [worlds, joints, 5] in native position, velocity, feedforward, kp, kd order. Pass a host boolean sequence as `active` to park unselected worlds. `get_native_state()` snapshots position_data, body_pose and joint_state on CUDA.

Pass an EnJade device controller via `enjade_controller` with a positive `enjade_record_frames` in position mode with `enjade_joint_io=False`. The controller owns command generation. Use `step_trajectory(nsteps, active=...)` to advance and `get_trajectory_records()` to borrow the native records. Only frames through each world's last completed frame are valid. Copy them before reset or close. The same failure policy applies as for tensor stepping. With a controller bound, `get_tensor_capabilities().stepping` is `False` and `step_tensor` rejects external commands.

## Control and state

- Each moving URDF joint supplies one control in `get_actuator_joint_names()` order. Pass contiguous finite float32 CUDA controls shaped `[num_envs, num_actuators]`. One command is held across all substeps.
- `enjade_control_mode="position"` uses radians or metres and scalar gains `enjade_kp=20`, `enjade_kd=1`. Choose `"effort"` for torque or force with PD disabled. Strict actuator requirements use the matching `actuator_mapping` condition.
- Treat `qpos`, `qvel` and `ctrl` as read-only live views. Velocity is EnJade's committed coordinate difference divided by the step size. Cloth `positions` and `velocities` have shape `[num_envs, vertices, 3]`. Clone views to keep snapshots.
- By default, EnJade reads actions and publishes contiguous joint buffers directly in its solver kernels. Torch shares these buffers via DLPack. The adapter still copies incoming controls and gathers cloth views. Calls synchronize before returning. The caller orders work across Torch streams. Rebuild EnJade’s native kernels after updating the SDK. Set `enjade_joint_io=False` to use the previous per-world transfers with an older build.
- The default root is fixed. Set `enjade_fixed_base=False` for a floating root. Set the initial pose with `enjade_base_position` and `enjade_base_quaternion` (unit wxyz). Floating qpos starts with world root link xyz and wxyz. Floating qvel starts with world linear velocity and root-local angular velocity. Floating states and link views are packed on the GPU. Fixed-base joint states directly share native buffers.

## Selected resets and observations

Reuse the imports above. Pass unique CUDA int64 indices and corresponding rows to `set_state_tensor`, or full batches to the mask API. Both require contiguous finite CUDA float32 states. Selected cloth, controls and contact history reset too. Omitted randomization terms keep their current values. Use `reset_default([0])` to restore construction defaults.

```python
from unisim.dr.types import TensorResetRandomizationPayload

backend = create_backend(
    "enjade",
    SceneCfg(model_file="tests/contract/fixtures/enjade_slider.urdf"),
    num_envs=2,
    sim_dt=1 / 240,
    enjade_fixed_base=False,
    enjade_base_position=(0, 0, 0.08),
    enjade_planes={"floor": enjade.PlaneCfg()},
)
try:
    state = backend.get_state_views()
    links = backend.get_tracked_body_views(("base", "tip"))
    contacts = backend.get_contact_wrench_views()
    mask = torch.tensor([True, False], device="cuda")
    payload = TensorResetRandomizationPayload(
        gravity=torch.tensor([[0.0, 0.0, -8.0], [0.0, 0.0, -9.81]], device="cuda")
    )
    backend.set_state_tensor_mask(mask, state["qpos"].clone(), state["qvel"].clone(), payload)
    backend.step_tensor(torch.zeros_like(state["ctrl"]), 40)
    print(links.pos_w, contacts.wrench_w, contacts.count)
finally:
    backend.close()
```

Reset terms include gravity, absolute body mass and, in position mode, kp and kd with optional gain column masks. Tracked poses and velocities use world coordinates at each link origin. Fixed links can share a body ID. Contact results aggregate each merged rigid body and report world force, torque about the destination link origin, count and mean contact midpoint. The first query may assign one destination ID per body, with -1 for exclusion.

Body views use the committed maximal coordinates directly. The adapter converts between COM and link frames and packs tensors. For joint resets EnJade shares the trajectory driver’s joint transforms to populate rigid state. Contact queries use CuTe DSL to reduce native contact slots on the GPU. Rebuild EnJade after upgrading.

Construction, first binding, stepping and resets can alternate between normal Torch execution and `torch.inference_mode()`. The first `get_contact_wrench_views(geom_body)` call stores an independent assignment. Later calls may omit it or pass equal integer IDs. Different values raise an error, including when the original array was edited in place. Editing the caller's array leaves the bound mapping unchanged.

## Named sensors and packed resets

With joint I/O enabled, pass `enjade_sensors` to `create_backend`. Each name maps to a `kind`, a rigid `link` or deformable `object` and the options for that kind. The `track_` prefix is reserved for built-in link views.

| Kind | Output and options |
| --- | --- |
| `position`, `quaternion` | World position or wxyz orientation. Position accepts a link-local `offset` in metres. |
| `gyro`, `upvector` | Local angular velocity in rad/s with optional per-axis `cutoff`, or local +Z in world coordinates. |
| `velocimeter` | Local velocity in m/s at a link-local `offset`, including rotation about the link origin. |
| `plane_contact` | A scalar flag from the native active slot of a sphere on a fully analytic body. Set the zero-based `primitive` index on the body and optional `plane` index (default 0). |
| `deformable` | Four world-space xyz triples in metres and metres per second. Returns mean vertex position, mean velocity, coordinate minima and maxima. Use the cloth name or the model name for the single tetrahedral block of a solid without named shells. |
| `vertex_position` | Live xyz view of a zero-based `vertex` within the same `object`. |

For example, `enjade_sensors={"imu": {"kind": "gyro", "link": "base"}}` binds a gyroscope. Read `backend.get_sensor_view("imu")` for a live CUDA tensor. `bind_sensor_data` provides explicit host snapshots. Plane flags do not provide contact forces.

Use `bind_packed_reset(device="cuda:0")` for selected state and model-field writes. Query `get_tensor_capabilities().packed_reset_fields` for the available fields. Joint DoF indices are relative to the joint section. Full state indices include the floating root's seven position and six velocity columns.

## Limits

One articulation with moving joints per world. Contact queries cover uncompressed meshes and planes. Legacy `enjade_joint_io=False` supports fixed-base stepping and default resets only. The loader rejects mimic joints and transmissions. Joint limits and effort saturation are not enforced. MJCF, arbitrary cloth writes, interval randomization and external Torch graph capture are unsupported.
