# MJWarp per-body contact wrenches

[English](mjwarp-contact-wrench.md) | [中文](../zh/mjwarp-contact-wrench.md)

`MjwarpBackend.get_contact_wrench_views()` exposes one device-resident aggregate over all native contacts, without requiring contact-sensor declarations or a task-side `index_add_` reduction. It uses the force and torque from the latest completed MuJoCo-Warp solve.

## Binding and returned views

The first call supplies an integer `geom_body` table with one entry per model geom. Entry `b >= 0` assigns that geom to body `b`; entry `-1` excludes the geom. Assign fixed child-body geoms to a parent link when the reward or observation is defined for that parent. The backend copies the table on this cold path. Later calls can omit the table; passing it again is supported only through the original object, and a different assignment is rejected rather than silently changing a live view.

```python
# The task owns its compiled CPU MuJoCo model and fixed-child assignment.
geom_body = task_geom_to_link.astype(np.int32)  # shape: (model.ngeom,)
views = backend.get_contact_wrench_views(geom_body)  # cold binding; do before capture

# After every outer step, the same storage describes the final native substep.
result = backend.step_tensor(ctrl)
result["completion"].wait_before_read()  # required before a host read
views = backend.get_contact_wrench_views()
```

The returned `ContactWrenchViews` contains stable, logically read-only Torch tensors:

| Field | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `wrench_w` | `(num_envs, nbody, 6)` | float32 | World-frame force in columns `0:3`, then world-frame torque in columns `3:6` about each assigned body's **link origin** (`xpos`), not its COM |
| `count` | `(num_envs, nbody)` | int32 | Number of native contacts assigned to the body; a contact between two geoms assigned to the same body is counted once |
| `position_w` | `(num_envs, nbody, 3)` | float32 | Arithmetic mean of the native world-frame contact midpoints, or zero when `count == 0` |

For each native contact, geom1 receives the negative force/torque and geom2 the positive force/torque. Torque includes both the native contact-frame torque transformed to the world frame (including condim 4–6 torsional/rolling terms) and `cross(contact.pos - xpos[body], force)`. `position_w` is an unweighted mean, not a force-weighted center of pressure.

The body axis uses compiled MuJoCo body-ID order. Excluded geoms do not contribute force, torque, count, or position. If neither geom of a contact is assigned, the contact is ignored.

## Step, graph, and reset lifecycle

The first binding allocates fixed-capacity contact-force and output storage and captures the backend-owned extraction graph together with the existing step/reset/final-state graph family. Bind before entering an external Torch CUDA capture. Each outer tensor step launches one extraction graph after its final native substep; an external capture or disabled backend graphs launch the same `contact_force`, clear, reduction, and normalization kernels eagerly. There is no per-step host contact readback or mapping upload.

Selected-row and full-width-mask resets immediately clear all three fields on reset rows and preserve completed values on every other row. Reset rows stay zero through the first read and are not repopulated from stale native contact records; the next physics step (or an explicit complete sensor refresh) solves and publishes them again. This also holds for mask reset with `full_refresh=True`.

Only the exact backend CUDA device is accepted. As with other device-resident views, retain the dataclass and its tensor addresses; do not treat the values as a history or as a detached snapshot.
