# Tactile sensor plugin contract

[English](tactile-sensors.md) | [中文](../zh/tactile-sensors.md)

UniSim provides a backend-neutral lifecycle for tactile computation. The tactile implementation owns its constitutive model, solver, device buffers, and output layout; UniSim owns only the detached scene, mounted frames, pose inputs, lifecycle, and field metadata. Importing `unisim` does not import Unitac, Torch, CuPy, or a CUDA runtime.

## Scene and geometry

`TactileSceneDescription` reuses the public `RayCollisionDescription` when an output needs collision geometry and `RaySiteFrameDescription` for each sensor's local mount. Contact-only outputs can materialize with `collision=None`. `object_body_names` selects bodies; when collision geometry is present, `object_geom_names` optionally narrows perception to an exact set of collision geoms and defaults to all geoms on those bodies. `pose_body_names` declares the body-axis layout supplied to `update_pose()`. `geometry_state` can carry the aligned per-environment snapshot from `SimBackend.get_ray_geometry_state()`. Use `SimBackend.get_ray_collision_description(body_names=...)`, `SimBackend.get_ray_geometry_state()`, and `SimBackend.get_ray_site_frames(site_names)` on the cold path to build it. Plugins can reject geometry randomization they cannot represent. A geometry change requires a fresh scene and `rebuild()`; a plugin may reject per-environment topology or geometry differences. Names and arrays are detached from the engine. No solver-specific value such as an SDF, FEM matrix, marker lattice, or image calibration belongs in this description.

## Lifecycle

```python
from unisim import TactileSceneDescription
from unisim.factory import create_tactile_sensor

sensor = create_tactile_sensor(
    tactile_type="hydroshear",
    num_envs=64,
    config=tactile_config,
)
sensor.materialize(scene)
sensor.update_pose(body_pos, body_quat)
sensor.advance()
observation = sensor.read()
sensor.reset([0, 3])
sensor.close()
```

UniSim always loads the `unitac` package. `tactile_type="hydroshear"` selects the tactile implementation; UniSim passes `config` through without parsing implementation-specific keys.

| Operation | Semantics |
| --- | --- |
| `materialize(scene)` | Binds the inputs required by the selected outputs and sensor mounts once. Cached body poses start at zero translation with identity `wxyz` rotation; callers must synchronize actual poses with `update_pose()` before the first pose-dependent `advance()`. |
| `update_pose(pos, quat, env_ids=None)` | Replaces cached world poses for the selected rows; accepts `(rows, bodies, 3)` positions and `(rows, bodies, 4)` unit `wxyz` quaternions. It does not advance history. |
| `update_contact_data(contacts, env_ids=None)` | Replaces selected rows of per-site contact input. `TactileContactBatch` carries active/count fields and world-frame count-weighted position and force aggregates. It does not advance history. |
| `advance(env_ids=None)` | Computes outputs for all or selected environments from the latest cached inputs and advances temporal state exactly once for those rows. Repeated calls advance repeatedly, even if inputs did not change. |
| `read()` | Returns the latest observation without changing state. Reading after `materialize()` but before `advance()` or `reset()` is an implementation error; `reset()` makes its cleared values readable before the first `advance()`. |
| `reset(env_ids=None)` | Clears temporal state and observation values for all or selected environments, while retaining the cached poses. |
| `rebuild(scene)` | Rebinds static geometry only when `supports_geometry_rebuild` is declared. A successful rebuild clears history, invalidates prior output views, and requires a new pose update before `advance()`. |
| `close()` | Releases resources; it is idempotent. Other operations after close fail. |

The implementation declares accepted pose/contact input profiles, output profiles, selected-environment input and advance support, geometry rebuild support, and CUDA stream ownership through `TactileSensorCapabilities`. `TactileFieldSpec.inputs` lists the inputs required for each output, so callers can avoid unrelated input reads and computation. Unsupported profiles fail closed.

## Observations

`sensor.read()` returns a mapping from field name to its array or tensor. `sensor.output_specs` describes every field with its full shape (including environment rows), dtype, units, coordinate frame, dimension names, buffer owner, and reuse lifetime. A dimension may be `None` when its size varies. Plugins choose their own output structures; the contract does not require a regular marker grid or any fixed channel set.

## Ordered body-pair contact batches

`SimBackend.bind_body_pair_contact_views(names)` binds stable `BodyPairContactBatch` views in the requested sensor order. `refresh_body_pair_contact_views(names)` publishes the latest completed contact solve. Each slot exposes `active`, `count`, `position_w`, and `force_w` with shapes `(environment, slot)`, `(environment, slot)`, `(environment, slot, 3)`, and `(environment, slot, 3)`. Positions are arithmetic means of first-body surface witness points; forces are complete second-on-first pair resultants, including tangential components. Inactive rows contain zeros.

MuJoCo and Motrix bindings require native `found`, `force`, `dist`, `pos`, `normal`, and `tangent` records with no backend reduction. Their configurable native record capacity is checked against the reported match count; overflow or inconsistent counts raise instead of publishing a partial aggregate. MJWarp retains its existing implementation and capacity behavior.

## UniTac boundary

`create_tactile_sensor(tactile_type=..., num_envs=..., num_sensors=..., config=..., **kwargs)` resolves one provider from the `unisim.tactile_sensors` Python entry-point group and loads it only when selected. The provider receives the opaque config and returns a `TactileSensor`; the factory does not import or depend on UniLab.

The base package remains NumPy-only. A selected provider loads its optional compute libraries when its sensor is created or materialized; projects without tactile sensors do not need the provider package.
