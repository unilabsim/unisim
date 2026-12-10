# Tactile sensor plugin contract

[English](tactile-sensors.md) | [中文](../zh/tactile-sensors.md)

UniSim provides a backend-neutral lifecycle for tactile computation. The tactile implementation owns its constitutive model, solver, device buffers, and output layout; UniSim owns only the detached scene, mounted frames, pose inputs, lifecycle, and field metadata. Importing `unisim` does not import Unitac, Torch, CuPy, or a CUDA runtime.

## Scene and geometry

`TactileSceneDescription` reuses the public `RayCollisionDescription` for collision geometry and `RaySiteFrameDescription` for each sensor's local mount. `object_body_names` selects bodies; `object_geom_names` optionally narrows perception to an exact set of collision geoms and defaults to all geoms on those bodies. `geometry_state` can carry the aligned per-environment snapshot from `SimBackend.get_ray_geometry_state()`. Use `SimBackend.get_ray_collision_description(body_names=...)`, `SimBackend.get_ray_geometry_state()`, and `SimBackend.get_ray_site_frames(site_names)` on the cold path to build it. Plugins can reject geometry randomization they cannot represent. A geometry change requires a fresh scene and `rebuild()`; a plugin may reject per-environment topology or geometry differences. Names and arrays are detached from the engine. No solver-specific value such as an SDF, FEM matrix, marker lattice, or image calibration belongs in this description.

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
| `materialize(scene)` | Binds collision geometry and sensor mounts once. Cached body poses start at zero translation with identity `wxyz` rotation; callers must synchronize actual poses with `update_pose()` before the first `advance()`. |
| `update_pose(pos, quat, env_ids=None)` | Replaces cached world poses for the selected rows; accepts `(rows, bodies, 3)` positions and `(rows, bodies, 4)` unit `wxyz` quaternions. It does not advance history. |
| `advance()` | Computes one observation from the latest cached poses and advances temporal state exactly once. Repeated calls advance repeatedly, even if poses did not change. |
| `read()` | Returns the latest observation without changing state. Reading after `materialize()` but before `advance()` or `reset()` is an implementation error; `reset()` makes its cleared values readable before the first `advance()`. |
| `reset(env_ids=None)` | Clears temporal state and observation values for all or selected environments, while retaining the cached poses. |
| `rebuild(scene)` | Rebinds static geometry only when `supports_geometry_rebuild` is declared. A successful rebuild clears history, invalidates prior output views, and requires a new pose update before `advance()`. |
| `close()` | Releases resources; it is idempotent. Other operations after close fail. |

The implementation declares accepted NumPy/Torch/CuPy input profiles, output profiles, selected-environment support, geometry rebuild support, and CUDA stream ownership through `TactileSensorCapabilities`. Unsupported profiles fail closed.

## Observations

`sensor.read()` returns a mapping from field name to its array or tensor. `sensor.output_specs` describes every field with its full shape (including environment rows), dtype, units, coordinate frame, dimension names, buffer owner, and reuse lifetime. A dimension may be `None` when its size varies. Plugins choose their own output structures; the contract does not require a regular marker grid or any fixed channel set.

## Ordered body-pair contact batches

`SimBackend.bind_body_pair_contact_views(names)` binds stable `BodyPairContactBatch` views in the requested sensor order. `refresh_body_pair_contact_views(names)` publishes the latest completed contact solve. Each slot exposes `active`, `count`, `position_w`, and `force_w` with shapes `(environment, slot)`, `(environment, slot)`, `(environment, slot, 3)`, and `(environment, slot, 3)`. Positions are arithmetic means of first-body surface witness points; forces are complete second-on-first pair resultants, including tangential components. Inactive rows contain zeros.

MuJoCo and Motrix bindings require native `found`, `force`, `dist`, `pos`, `normal`, and `tangent` records with no backend reduction. Their configurable native record capacity is checked against the reported match count; overflow or inconsistent counts raise instead of publishing a partial aggregate. MJWarp retains its existing implementation and capacity behavior.

## UniTac boundary

`create_tactile_sensor(tactile_type=..., num_envs=..., config=..., **kwargs)` lazily imports `unitac` and forwards `tactile_type` and the opaque config. Unitac exposes `create_tactile_sensor(tactile_type=..., num_envs=..., config=..., **kwargs) -> TactileSensor`.

The base package remains NumPy-only. Unitac loads its optional compute libraries when the selected tactile type is created or materialized.
