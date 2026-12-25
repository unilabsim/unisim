# FEM deformable simulation

[English](deformable-simulation.md) | [中文](../zh/deformable-simulation.md)

UniSim provides a finite-element scene contract for meshes simulated by Newton VBD, Isaac Sim PhysX, libuipc, Genesis FEM, SuperDex or EnJade. Use `create_deformable_backend()` for a standalone deformable scene, or pass `DeformableSceneCfg` to the standard `create_backend()` factory. Both return the `DeformableBackend` contract. Use `SceneCfg.deformable_meshes` and the existing `SimBackend` lifecycle to simulate meshes together with articulated robots in supported coupled profiles.

MuJoCo 4.2 and MJWarp use the same UniLab scene interaction path as rigid tasks. `SceneCfg.deformable_meshes` is injected into the `MjSpec` after the MJCF scene fragments are composed: each vertex becomes a free-joint body and the mesh becomes a native flex object with Neo-Hookean volume or shell elasticity. This keeps the task's `model_file`, `entity_assets`, `entities`, site sensors, actions and Manager reset logic unchanged; the adapter owns only the flex translation and external nodal-force lifecycle.

## Construct and step a scene

```python
import numpy as np
from unisim import DeformableMesh, DeformableSceneCfg, create_deformable_backend

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)
scene = DeformableSceneCfg(meshes=(solid,), gravity=-9.81, ground=True)
with create_deformable_backend("newton", scene, num_envs=2, sim_dt=0.01, device="cuda:0") as sim:
    sim.step(2)
    state = sim.get_deformable_state("solid")
    sim.reset([1])
```

Each mesh declares immutable vertices in metres, integer triangle or tetrahedron connectivity, Young's modulus in pascals, Poisson's ratio in `[0, 0.5)`, and mass density in kg/m³. Triangle shells additionally require full material `thickness` in metres. All tetrahedra must have positive signed volume. The declared vertex ordering is the public nodal ordering. Gravity acts along the Z axis, and the optional ground plane is at Z=0.

`get_deformable_state(name)` returns independent, float32 NumPy positions and velocities, both shaped `(num_envs, num_vertices, 3)`. State is measured in environment-local world coordinates (metres and metres/second). There are no clone offsets in the public state.

`set_deformable_state({name: DeformableState(positions, velocities)}, env_ids)` writes selected rows in the supplied selector order. Omit `env_ids` for all environments. Multiple object writes are validated in full before native submission. A failure during the native submission faults the backend. `reset(env_ids)` restores all declared meshes to their rest positions with zero nodal velocities. Readback after a successful reset is authoritative without an extra physics step.

## Coupled training scenes

Declare the rigid source as usual, with a fixed or floating articulation in `entity_assets`, and add named meshes to the scene. The example below reuses the `solid` mesh declared above.

```python
import torch
from unisim import create_backend
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec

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
| Genesis 1.3.3 | Declared-topology tetrahedra and triangle shells in the same scene as the MJCF articulation; native FEM/rigid coupling | Persistent device caches republished from the solver frame after every step; selected commits stage the full frame | Unavailable; the solver exposes only a uniform body force |
| EnJade | Triangle shells authored into the native `SceneCfg`; tetrahedra need a native `.npz` model | Live CUDA graph-published views | Unavailable; the native tensor I/O is read-only for deformables |

Newton uses the same rigid importer, actuator controls, packed resets and rigid state views as its existing adapter. The proxy solver uses native lagged feedback and separate subsolver state internally; transient impacts and thin shells can require smaller timesteps or appropriate contact parameters. Coupled Newton accepts `deformable_iterations`, `deformable_contact_radius`, and `deformable_contact_margin`. Isaac requires `entity_assets` and `isaacsim_tensor_cuda_ipc=True` when using the factory, with the 5.1 worker runtime. `get_deformable_capabilities(engine, profile="coupled")` declares the portable profile and `sim.get_deformable_capabilities()` reports the instance. Negotiate `deformable.state.alias`, `deformable.force.tensor`, and the separate `deformable.articulation.volume_feedback` / `deformable.articulation.surface_feedback` keys when required by a task.

### Genesis declared-topology FEM

Genesis 1.3.3 builds every native `FEMEntity` by tetrahedralizing its morph with TetGen and splitting surface tets, so the simulated vertices never match a caller-declared mesh. The UniSim adapter registers declared-topology entities instead: `sample()` calls `instantiate` with the declared vertices and elements and skins one visual geom from the declared boundary, so vertex order, element connectivity and the published `(num_envs, V, 3)` nodal frame follow the `DeformableMesh` exactly. A Genesis release without that entity surface fails closed with `DeclaredTopologyUnsupportedError`. Genesis exposes no nodal velocity query other than the per-frame `get_frame`, which the adapter copies into persistent device caches after every step; nodal views are published snapshots, not aliases. Selected state commits stage the current frame, scatter the requested rows and write the full frame back through the native per-vertex kernels.

### EnJade portable shells

EnJade accepts portable triangle shells in `SceneCfg.deformable_meshes` alongside a URDF and maps them onto native `ClothCfg` entries with the declared SI material; they merge with the articulation through the native `SceneCfg` compile path. Tetrahedral meshes are refused with a pointer to native `.npz` models because the EnJade `SceneCfg` compile path only authors shells. Supplying both a `.npz` model and `deformable_meshes` is an error rather than a silent duplicate.

### SuperDex standalone FEM

`create_deformable_backend("superdex", scene, num_envs, sim_dt)` simulates tetrahedral meshes on one CPU `Scene` per environment. SuperDex's `SceneBatchExecutor` rejects scenes holding a soft actor, so this profile does not share the rigid adapter's batch executor and does not couple with articulated robots. SuperDex exposes no nodal velocity query; published velocities are a backward finite difference over the last advance and are declared `APPROXIMATE`. Nodal forces are refused because `set_external_forces_on_dofs` rejects volumetric soft actors. Shells are unavailable because the 1.3.0 wheel publishes no shell actor binding. `material_model` selects `neo_hookean` (default) or `st_venant_kirchhoff`.

### libuipc coupled articulation

Use `create_backend("libuipc", scene, num_envs, sim_dt, libuipc_device_id=0)` for fixed-base MJCF scalar slide and limited hinge joints, fixed links and primitive collision geometry. The articulated body and FEM constraints share one CUDA IPC world with collision-isolated subscenes. Public scalar joint coordinates are projected from the native affine transforms, and body and joint constraint stiffness are approximation parameters. Position actuator targets are translated into native joint efforts by CUDA Torch PD control. The official pyuipc 1.0.1 runtime uses measured host effort and state-reset ingress; public state is published by D2D copies. The optional `libuipc_device_io=True` profile requires the extended SDK device-state and device-effort features. It sends joint efforts, nodal forces and selected state payloads directly between CUDA allocations; selected reset row indices still cross the host for native range selection. `get_tensor_transfer_stats()` exposes measured D2H, H2D and D2D counts and bytes. Neither profile exposes a direct alias of solver state.

The extended SDK requires `AffineBodyDeviceStateFeature`, `FiniteElementDeviceStateFeature`, `FiniteElementForceDeviceFeature`, `PrismaticJointEffortDeviceFeature` and `RevoluteJointEffortDeviceFeature` in its Python binding. The local validation used a rebuilt CUDA backend plus a CPython 3.12 validation binding; the standard wheel remains usable with the default host-ingress profile. The native coupled profile rejects movable roots, unsupported joints, contact exclusions, authored sensors and fixed variants.

## Runtime profiles

| Runtime | Setup | Simulation and data plane |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`; explicit `device="cuda:0"` or process binding | One VBD model with native world grouping; explicit Warp-to-host nodal snapshots |
| Isaac Sim 5.1 | Dedicated Python 3.11 Isaac Sim/IsaacLab runtime discovered by `UNISIM_ISAACSIM_PYTHON` or `UNISIM_ISAACSIM_HOME` | Experimental PhysX beta volume and surface deformables; one external Kit worker, packed host shared-memory state |
| libuipc | Install the CUDA-enabled `pyuipc` Python distribution (import `uipc`) in the host environment; `libuipc` is an empty UniSim extra | Native stable Neo-Hookean tetrahedra, Neo-Hookean shells and discrete shell bending; one CUDA world with native collision-isolated subscenes, finite-element state accessor |
| Genesis 1.3.3 | `uv sync --extra genesis`; the exact CUDA or AMDGPU zero-copy profile of the rigid adapter | Declared-topology FEM entities stepped with the MJCF articulation; persistent device nodal caches republished from the solver frame |
| SuperDex 1.3.0 | `uv sync --extra superdex` (CPython 3.12 or 3.13, `superdex-uni` wheels) | One CPU `Scene` per environment with native Neo-Hookean or StVK tetrahedra; host NumPy state |

Newton accepts `iterations`, `contact_radius` and `contact_margin` on its deformable factory path. The contact radius defaults to 0.001 m and the collision search margin defaults to 0.05 m. Choose a margin large enough for expected displacement per step and at least twice the radius. The native stiffness and damping defaults govern contact response. libuipc accepts `device_id` and `workspace`; it creates an owned working directory below the supplied workspace or `~/.cache/unisim/libuipc` and removes it at close. Isaac Sim accepts `device_id`, `python` and `worker_timeout_s`.

### Derived deformable named sensors

Every coupled adapter that implements `get_deformable_views` serves the same derived named-sensor namespace through `get_sensor_view`, so downstream named-sensor consumers read deformable state without a backend-private sensor kind. `deformable:<mesh>` publishes a fixed-address `(num_envs, 12)` summary in EnJade `deformable` order: centroid, mean velocity, element-wise `amin` and `amax`. `vertex:<mesh>:<i>` publishes one node position as a `(num_envs, 3)` alias of the nodal buffer. `get_sensor_names()` and `get_sensor_inventory()` include both families. Summaries republish in place on the first read after a step or a state commit, so a step boundary that only marks stale still serves current values, and the summary keeps its address across refreshes. EnJade's own CUDA-graph `deformable` and `vertex_position` sensor kinds keep their graph-published path; their names reserve the `deformable:` and `vertex:` prefixes so a private sensor cannot shadow the derived namespace.

`DEFORMABLE_BACKEND_SPECS` lists the SDK-free identities. `get_deformable_capabilities(name)` returns feature declarations for volume, shell, host state, selected reset and the native material model. Pass `SemanticRequirements(profile="deformable", features=(...))` to either factory for SDK-free feature preflight. Different constitutive laws, solver tolerances and contact models produce different trajectories even for the same material parameters. The material declaration is approximate. The standalone libuipc CUDA FEM accessor additionally provides `get_deformable_state_tensor(name)` device-to-device snapshots and `set_deformable_nodal_force(name, forces, env_ids)` persistent host force writes. These are separate capabilities from coupled live tensor views and device force control. Portable deformable render projections remain unavailable.

## Verification

`assert_deformable_backend_conformance(backend)` exercises named mesh ordering, state shapes, selected state writes, independent host snapshots, and reset isolation. The runtime-gated test `tests/adapters/test_deformable_backends.py` also exercises falling, deformation from nonuniform vertex velocity, and ground contact with the real solvers. Run that test in each optional runtime environment; the base suite exercises SDK-free contract validation and does not install engine SDKs. The Isaac Sim source integration and worker IPC are covered independently of the SDK. The real-solver test passed locally on an NVIDIA RTX 4090 with Newton 1.5.1, Isaac Sim 5.1.0 / IsaacLab 2.3.0, and pyuipc 1.0.1, including the Isaac clone-overlap isolation check.

The runtime tests `tests/adapters/newton/test_coupled_deformables.py` and `tests/adapters/isaacsim/test_coupled_deformables.py` exercise a fixed-base articulated sliding plate against authored tetrahedral and triangle meshes in two environments, verify device publication addresses, selected nodal writes and combined resets, and measure articulated contact feedback. The Newton test covers eager stepping and native CUDA graph capture, persistent device nodal forces and sustained shell contact. The Isaac fixture verifies volume feedback and shell collision; the standalone libuipc test `tests/adapters/libuipc/test_deformable_runtime.py` verifies native CUDA snapshots, host force writes and two-way native affine/FEM contact.

The companion UniLab `soft_gripper_lift` training owners were also exercised locally on the RTX 4090 with Torch 2.14.0 and the same engine versions. Newton completed a PPO learning iteration with 32 environments and 256 environment steps, and Isaac Sim completed one with 8 environments and 64 environment steps. Both saved checkpoints. The task uses a three-slide-joint gripper and a tetrahedral object, exercising scene construction, packed episode reset, device observations, actuator policies and learner updates.

The libuipc UniLab owner also completed one eight-environment PPO iteration (64 environment steps) with the official SDK and with the rebuilt direct device SDK. Both modes passed the two-environment Manager reset-isolation and stable-device-view assertions; the direct mode additionally verified D2D effort/force transfer and no D2H payload transfer during the control step.
