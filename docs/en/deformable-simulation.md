# FEM deformable simulation

[English](deformable-simulation.md) | [中文](../zh/deformable-simulation.md)

Use `get_adapter_capabilities(name, profile="coupled")` to inspect `deformable.scene`, the mesh type and `variant.fixed` before loading an engine.

For a rigid source with FEM meshes, both the default request and explicit `profile="coupled"` select the coupled profile. It includes the adapter's standard tensor capabilities. The materialized import report identifies the same profile.

Attach `SceneCfg.deformable_meshes` to a supported `model_file` or `entity_assets` source. Mesh declarations without a scene source raise `NotImplementedError`. SuperDex supports rigid scenes only.

Isaac Sim uses the mapped worker and CUDA IPC. Version 4 carries rigid state. Version 5 adds nodal slots.

MuJoCo and MJWarp reject portable FEM meshes. EnJade supports shells and tetrahedra. These adapters do not synthesize nodal masses. Native models retain their authored masses. Check `packed_scene_reset` on the tensor lifecycle before restoring a complete mapped scene with a masked packed reset.

For `root_mode="prismatic"`, declare `root_axis` in the mount frame, `root_range` in metres and `root_drive` as a `PrismaticDrive` from `unisim.scene.entities`. It supplies the joint name, position and velocity gains and force limit. Specify mount mass and principal inertia together when needed.

## Construct and step a scene

Use `SemanticRequirements(features=("tensor.stepping", "deformable.volume"))` to check stepping and mesh support at construction. Replace `robot.xml` below with a supported articulated model.

```python
import numpy as np
import torch
from unisim import DeformableMesh, create_backend
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)

scene = SceneCfg(
    entity_assets=(SceneEntitySpec(
        "robot", ModelSourceDescriptor("robot.xml"), root_mode="fixed"
    ),),
    deformable_meshes=(solid,),
)
sim = create_backend("newton", scene, 32, 0.002, newton_device="cuda:0")
nodes = sim.get_deformable_views("solid")
rigid = sim.get_state_views()
forces = torch.zeros_like(nodes["positions"]).contiguous()
forces[0, :, 2] = 0.1
sim.set_deformable_force_tensor("solid", forces)
ctrl = torch.zeros((sim.num_envs, sim.num_actuators), device=forces.device)
sim.step_tensor(ctrl)
sim.set_deformable_force_tensor("solid", torch.zeros_like(forces))
rows = torch.tensor([0], device=forces.device)
sim.set_state_tensor(rows, rigid["qpos"][rows], rigid["qvel"][rows])
sim.close()
```

`get_deformable_names()` returns declared mesh names, and `get_deformable_views(name)` returns stable, logically read-only `positions` and `velocities` Torch views with shape `(num_envs, num_vertices, 3)`, in environment-local world coordinates. Addresses remain stable through stepping and reset. `set_deformable_state_tensor(name, env_indices, positions, velocities)` accepts selected rows in selector order. `reset_deformables_tensor(env_indices)` restores rest positions and zero velocities without changing the rigid positions and velocities. Normal selected rigid state commits, including packed mask resets, reset the corresponding deformable rows in the same lifecycle. `set_deformable_force_tensor(name, forces)` supplies persistent world-frame nodal forces in newtons, applied at every substep until overwritten, including after resets.

| Coupled runtime | Rigid/deformable contact | Device state | Device nodal force |
|---|---|---|---|
| Newton 1.5.1 | Native experimental lagged-impulse proxy between SolverMuJoCo and SolverVBD; volume impulse and sustained shell load feedback tested | Torch alias of the native coupled parent-model arrays | Supported |
| Isaac Sim 5.1 | Mapped entity scene with PhysX beta; volume feedback and surface contact tested. Reciprocal shell response was not observed in the plate fixture | Stable CUDA IPC tensors, published by device-to-device copies from PhysX | Unavailable in the installed deformable tensor API |
| libuipc 1.0.1 | Native fixed-base affine-body hinge/slide joints coupled to FEM in isolated subscenes | Stable D2D body/mesh snapshots projected to Torch state | CUDA tensor inputs with explicit host ingress by default, or direct native D2D ingress with extended SDK |
| EnJade | One MJCF shell or solid, multiple named meshes with URDF | Live CUDA graph-published views | Unavailable; the native tensor I/O is read-only for deformables |

Newton uses the same rigid importer, actuator controls, packed resets and rigid state views as its existing adapter. The proxy solver uses native lagged feedback and separate subsolver state internally; transient impacts and thin shells can require smaller timesteps or appropriate contact parameters. Coupled Newton accepts `deformable_iterations`, `deformable_contact_radius`, and `deformable_contact_margin`. Isaac requires `entity_assets` and `isaacsim_tensor_cuda_ipc=True` when using the factory, with the 5.1 worker runtime. `get_adapter_capabilities(engine, profile="coupled")` declares the portable profile and `sim.get_capabilities()` reports the instance. Negotiate `deformable.state.alias`, `deformable.force.tensor`, and the separate `deformable.articulation.volume_feedback` / `deformable.articulation.surface_feedback` keys when required by a task.

Physics snapshots cannot restore Newton coupled scenes or Isaac Sim CUDA IPC scenes. Isaac Sim still supports native video recording.

### Genesis declared-topology FEM

The Genesis 1.3.3 public importer remeshes the input and cannot guarantee the declared node order and connectivity. UniSim reports both shells and tetrahedra as unsupported.

### EnJade portable shells and tetrahedra

EnJade accepts one mesh through MJCF and multiple shells and solids through URDF. Tetrahedra require an EnJade build with `SolidMaterial`, `SolidCfg` and rebuilt native kernels. EnJade computes the mass of each cell from rest volume and density and distributes it equally to its four nodes. Nonzero armature requires explicit approval of approximate dynamics via `enjade_ignore_armature=True`.

### libuipc coupled articulation

Use `create_backend("libuipc", scene, num_envs, sim_dt, libuipc_device_id=0)` for fixed-base MJCF scalar slide and limited hinge joints, fixed links and primitive collision geometry. The articulated body and FEM constraints share one CUDA IPC world with collision-isolated subscenes. Public scalar joint coordinates are projected from the native affine transforms, and body and joint constraint stiffness are approximation parameters. Position actuator targets are translated into native joint efforts by CUDA Torch PD control. The official pyuipc 1.0.1 runtime uses measured host effort and state-reset ingress; public state is published by D2D copies. The optional `libuipc_device_io=True` profile requires the extended SDK device-state and device-effort features. It sends joint efforts, nodal forces and selected state payloads directly between CUDA allocations; selected reset row indices still cross the host for native range selection. `get_tensor_transfer_stats()` exposes measured D2H, H2D and D2D counts and bytes. Neither profile exposes a direct alias of solver state.

In the default host bridge profile, `get_state_views()` returns CPU snapshots and an explicit CUDA device selects snapshots on that device. Use a packed plan from `bind_host_bridge_io` for repeated live reads. The direct device profile returns live device views. Both profiles check finiteness before publishing controls and read back one validation byte per control batch across all physics substeps.

The extended SDK requires `AffineBodyDeviceStateFeature`, `FiniteElementDeviceStateFeature`, `FiniteElementForceDeviceFeature`, `PrismaticJointEffortDeviceFeature` and `RevoluteJointEffortDeviceFeature` in its Python binding. The local validation used a rebuilt CUDA backend plus a CPython 3.12 validation binding; the standard wheel remains usable with the default host-ingress profile. The native coupled profile rejects movable roots, unsupported joints, contact exclusions, sensors other than supported site framepos and fixed variants.

## Runtime profiles

| Runtime | Setup | Simulation and data plane |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`; explicit `device="cuda:0"` or process binding | SolverMuJoCo and VBD with native device views |
| Isaac Sim 5.1 | Dedicated Python 3.11 Isaac Sim/IsaacLab runtime discovered by `UNISIM_ISAACSIM_PYTHON` or `UNISIM_ISAACSIM_HOME` | Mapped PhysX entities with CUDA IPC |
| libuipc | Install the CUDA-enabled `pyuipc` Python distribution (import `uipc`) in the host environment; `libuipc` is an empty UniSim extra | Native stable Neo-Hookean tetrahedra, Neo-Hookean shells and discrete shell bending; one CUDA world with native collision-isolated subscenes, finite-element state accessor |

Newton accepts `deformable_iterations`, `deformable_contact_radius` and `deformable_contact_margin` for both shell and volume scenes. The radius defaults to the shared `flex_radius` or 0.001 m. With an authored `flex_radius`, the default search margin is six times the effective radius. Otherwise it is 0.05 m. Choose a margin large enough for expected displacement per step and at least twice the radius. The native stiffness and damping defaults govern contact response. libuipc accepts `device_id` and `workspace`; it creates an owned working directory below the supplied workspace or `~/.cache/unisim/libuipc` and removes it at close. Isaac Sim accepts `device_id` and `worker_timeout_s`.

### Derived deformable named sensors

Every coupled adapter that implements `get_deformable_views` serves the same derived named-sensor namespace through `get_sensor_view`, so downstream named-sensor consumers read deformable state without a backend-private sensor kind. `deformable:<mesh>` publishes a fixed-address `(num_envs, 12)` summary in EnJade `deformable` order: centroid, mean velocity, element-wise `amin` and `amax`. `vertex:<mesh>:<i>` publishes one node position as a `(num_envs, 3)` alias of the nodal buffer. `get_sensor_names()` and `get_sensor_inventory()` include both families. Summaries republish in place on the first read after a step or a state commit, so a step boundary that only marks stale still serves current values, and the summary keeps its address across refreshes. EnJade's own CUDA-graph `deformable` and `vertex_position` sensor kinds keep their graph-published path; their names reserve the `deformable:` and `vertex:` prefixes so a private sensor cannot shadow the derived namespace.

## Verification

`assert_deformable_backend_conformance(backend)` checks retained device views, sensor publication and reset isolation for the negotiated capabilities.

The Newton and Isaac Sim tests in `tests/adapters/<engine>/test_coupled_deformables.py` cover articulated contact. The libuipc tests in `tests/adapters/libuipc/test_coupled_backend.py` exercise control and selected resets.

The companion UniLab `soft_gripper_lift` training owners were also exercised locally on the RTX 4090 with Torch 2.14.0 and the same engine versions. Newton completed a PPO learning iteration with 32 environments and 256 environment steps, and Isaac Sim completed one with 8 environments and 64 environment steps. Both saved checkpoints. The task uses a three-slide-joint gripper and a tetrahedral object, exercising scene construction, packed episode reset, device observations, actuator policies and learner updates.

The libuipc UniLab owner also completed one eight-environment PPO iteration (64 environment steps) with the official SDK and with the rebuilt direct device SDK. Both modes passed the two-environment Manager reset-isolation and stable-device-view assertions; the direct mode additionally verified D2D effort/force transfer and no D2H payload transfer during the control step.
