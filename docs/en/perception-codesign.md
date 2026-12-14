# Perception Co-Design: One Pose Plane for Render and Ray

[English](perception-codesign.md) | [中文](../zh/perception-codesign.md)

UniSim owns the conversion from physics-engine state to the two perception plugin contracts, the ray caster and the batch renderer. UniRay and UniRaster consume those contracts and stay engine-agnostic. This page is the user guide of that boundary; the decisions and their reasons are in the [perception co-design ADR](adr-perception-codesign.md).

## Ask what a backend serves

Every backend reports the perception projections it serves as `perception.*` capability features. A declaration is derived from the methods the backend class implements and from the limits of the constructed instance, so it cannot drift from the code behind it.

```python
import unisim

backend = unisim.create_backend("mjwarp", scene, num_envs=64, body_state_required=True)
report = backend.get_perception_capabilities()
report.get("perception.body_pose").support        # SupportLevel.EXACT
report.get("perception.body_pose.transfer").reason  # how the pose plane is published

unisim.require_perception_support(
    report, "body_pose", "ray_collision", "render_scene"
)  # raises UnsupportedCapabilityError naming every missing feature
```

The same features ride on `backend.get_capabilities()` and on the SDK-free inventory `unisim.get_adapter_capabilities(name)`, so a launcher can refuse a backend before it constructs anything.

## Bind the body-pose plane once

`bind_body_pose()` returns a `BodyPoseSource`: one persistent, pose-only read of the public bodies a consumer names. Every `pose_view()` returns the same stable float32 tensors, `(num_envs, num_bodies, 3)` positions and unit `wxyz` `(num_envs, num_bodies, 4)` quaternions, authoritative for the latest completed step or reset.

```python
source = backend.bind_body_pose(("base", "world", "table"), device="cuda")
view = source.pose_view()
view.body_names                 # ('base', 'world', 'table')
view.select(("base",))          # zero-copy prefix; any other run fails closed
source.transfer                 # PoseTransfer.ALIASED on MJWarp, PACKED_PACKET on MuJoCo and Motrix
source.transfer_stats           # publication, h2d/d2h, and synchronization counters
```

The body axis holds the bodies physics cannot move as constant rows: the world is the identity and a static body keeps its authored pose. An unknown body raises `KeyError` at bind time, and a body physics poses but the backend does not track fails closed with the fix instead of publishing zeros.

The two transfer kinds stay distinct and counted. A `DEVICE_RESIDENT` backend aliases its own tensors and a read transfers nothing. A `HOST_BRIDGE` backend publishes the pose block inside one packed packet; a source that owns its packet performs one public packed read per `pose_view()`, and a source bound over a collector's packet (`bind_body_pose(..., packet=plan)`) never transfers on its own.

## Bind plugins with the reference consumer

`PerceptionStack` is the frozen reference consumer: one backend, one pose plane, and the plugins that read it. It negotiates the capabilities, projects the descriptors, hands each one to the factory that builds its plugin, binds the pose plane on the shared body axis, and after every physics boundary publishes one view to both.

```python
from unisim.perception import PerceptionStack

stack = PerceptionStack(
    backend,
    ray_caster=lambda collision: unisim.create_ray_caster(
        "uniray", num_envs=64, num_rays=32, collision=collision
    ),
    renderer=lambda scene: unisim.create_batch_renderer(
        "uniraster", num_envs=64, num_cameras=1, width=128, height=128
    ),
    device="cuda",
)
(camera,) = backend.get_render_cameras(("top",), width=128, height=128)
stack.renderer.bind_cameras((camera,))
for ctrl in policy:
    backend.step_tensor(ctrl)
    stack.publish()  # one read feeds the caster and the renderer
    hits = stack.ray_caster.trace_tensor(origins, directions, 10.0)
    image = stack.renderer.render_tensor()
stack.close()
```

The render movers come first on the axis, so the renderer's layout is a zero-copy prefix of the view and the ray scene is projected on the same axis. The stack owns the plugins it built and the pose source it bound; the backend stays the caller's. The code contains no engine branch: the same lines drive MuJoCo, MJWarp, Motrix, and the reference backend.

## Check a producer or a plugin against the contract

The canonical scene of `unisim.perception.contract_scene` is small, asymmetric, and analytic: an infinite floor, a static body turned a quarter turn, and one dynamic body that slides and yaws with an off-axis collision cube. `FakeBackend(perception=True)` serves it without an engine and `CONTRACT_SCENE_XML` serves it to every MuJoCo-family engine; a test pins the two projections field by field.

```python
from unisim.conformance import assert_body_pose_provider_conformance, assert_perception_stack_conformance

assert_body_pose_provider_conformance(backend)
assert_perception_stack_conformance(
    backend,
    set_qpos,
    reset,
    ray_caster=lambda collision: unisim.create_ray_caster("uniray", num_envs=4, num_rays=9, collision=collision),
)
```

The frozen vectors cover body order, the quaternion convention, static and dynamic rows, selected rows, reset, rebuild, the device declaration, and close. UniRay and UniRaster run the same functions in their own test suites, which is what makes a plugin conformant with UniSim.

## Plugin registration and versions

`uniray` and `uniraster` are declared `available` and dispatched lazily by `create_ray_caster()` and `create_batch_renderer()`. A plugin package declares the perception contract version it was built against as `UNISIM_PERCEPTION_CONTRACT_VERSION`; the factory refuses another version and accepts a package that declares none with a `DeprecationWarning`. `unisim.describe_plugin(spec, kind=...)` reports the status, the installed version, and the error a creation would raise, without importing the package.

## Public support matrix

| Feature | fake | mujoco | mjwarp | motrix |
| --- | --- | --- | --- | --- |
| `ray_collision` | contract scene | exact | exact | exact, compiled model |
| `ray_collision.mesh` | none in scene | exact | exact | unsupported |
| `ray_collision.heightfield` | none in scene | exact | exact | exact |
| `ray_scene` | contract scene | exact | exact | primitives; fails closed with a heightfield |
| `ray_geometry_state`, `ray_site_frames` | frames only | exact | exact | unsupported |
| `render_scene`, `render_cameras` | contract scene | exact | exact | unsupported |
| `body_pose` | host | `PACKED_PACKET` | `ALIASED` | `PACKED_PACKET` |

A constructed backend narrows the class-level row: query `get_perception_capabilities()` for the instance, for example a scene with a mesh on Motrix or a backend constructed without body-state tracking.

Each engine projects the heightfield its own ray test reads: the closed solid `mj_ray` intersects on MuJoCo and MJWarp, and the double-sided top surface on Motrix, which has no skirt walls and no base.

## Out of scope

UniSim has no Motrix render projection, no mesh vertex streaming, and no per-environment scenes. The UniLab read-plan and observation consumer belong to #614, and the remaining terrain work to #474.

## Related pages

- [Perception co-design ADR](adr-perception-codesign.md) records the decisions, the seven questions they answer, and their consequences.
- [Ray-query plugin contract](ray-query.md) and [batch-render plugin contract](batch-render.md) document the two plugin contracts.
- [Capabilities ADR](adr-capabilities.md) defines the declaration types the `perception.*` features reuse.
