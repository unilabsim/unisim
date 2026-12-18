# Mocap Poses and Geometry Reset Randomization

[English](mocap-reset-contract.md) | [中文](../zh/mocap-reset-contract.md)

Status: accepted. This decision extends the existing backend boundary; it introduces no second environment lifecycle, tensor protocol, or engine implementation.

## Decision

`SimBackend.bind_mocap_pose(body_name)` resolves one fixed mocap body on the cold path and returns `MocapPoseBinding` from `unisim.backend.base`. The immutable binding contains `backend_type`, `body_name`, `num_envs`, a detached read-only `default_pose` with shape `(7,)`, and backend-owned callbacks. Its public methods are:

- `read() -> np.ndarray`: detached `(num_envs, 7)` world poses.
- `write(env_ids, poses) -> None`: unique integer environment IDs and floating `(len(env_ids), 7)` poses. The layout is world xyz followed by a unit wxyz quaternion. An empty selection is a validated no-op.

The adapter applies pose writes, forwards physics to refresh derived state, and refreshes its sensor and state caches before returning. Generalized positions and velocities and unselected mocap poses are preserved. Consumers must not retain native model/data handles or resolve names in reset or step code. Unknown names, non-mocap bodies, invalid shapes, dtypes, or IDs, non-finite values, and non-unit quaternions fail explicitly. The default implementation on other backends raises `NotImplementedError` at binding; no capability is inferred from a class name or private method.

`set_state_tensor` and `set_state_tensor_mask` retain the selected-reset semantics: selected environments reset their mocap poses to model defaults, and unselected environments retain their current poses. MJWarp uses the same canonical defaults as its host reset for both the selected-row and full-width mask paths. Its post-reset forward publishes the corresponding body state, and tensor-to-host publication refreshes the mocap mirrors as well as generalized state and sensors.

A consumer that changes generalized state and mocap pose commits the state reset first and then the bound mocap pose writes. These are ordered operations, not an atomic multi-backend transaction. A packed reset follows the same order: it applies every staged public mocap write after the state reset, including writes staged for rows outside that reset. Existing bindings remain valid across reset and stepping. On MJWarp, a host binding write after a device reset refreshes the mocap mirrors before uploading the full arrays, so it cannot restore stale poses for other rows or bodies. The environment owner remains responsible for ordering and prevalidating a composed reset.

## Reset randomization tables

`TensorResetRandomizationPayload` carries these dense tables for `R` selected rows:

| Field or capability term | Shape | Meaning |
| --- | --- | --- |
| `geom_size` | `(R, ngeom, 3)` | MuJoCo primitive dimensions |
| `geom_solref` | `(R, ngeom, 2)` | Contact reference parameters |
| `geom_solimp` | `(R, ngeom, 5)` | Contact impedance parameters |
| `dof_damping` | `(R, nv)` | Non-negative joint damping |
| `dof_frictionloss` | `(R, nv)` | Non-negative joint friction loss |

The constants in `unisim.dr.types` are `RESET_TERM_GEOM_SIZE`, `RESET_TERM_GEOM_SOLREF`, `RESET_TERM_GEOM_SOLIMP`, `RESET_TERM_DOF_DAMPING`, and `RESET_TERM_DOF_FRICTIONLOSS`. `get_default_geom_sizes`, `get_geom_solref`, `get_geom_solimp`, `get_dof_damping`, and `get_dof_frictionloss` expose detached default tables for cold-path consumer binding; they are not per-world current model views. Model randomization persists across state-only resets.

MJWarp validates the new tables before changing state or uploading model data. Solref accepts either two positive time-constant/damping-ratio values or two non-positive direct-format values. Solimp requires impedance endpoints in `[0,1]`, positive width, midpoint in `(0,1)`, and power at least one. Geometry size writes require positive primitive radii or extents; unused components may be zero. All table values must be representable as finite float32 values.

Sphere, capsule, ellipsoid, cylinder, and box resizing is supported. The adapter classifies geometry once, derives `geom_rbound` and `geom_aabb` from the new dimensions using cached index groups, and uploads all three fields in place before forwarding. Consumers cannot independently provide inconsistent bounds. Dense payloads may include unchanged mesh, plane, hfield, or SDF columns; attempting to resize these unsupported types fails. Geometry resizing does not implicitly change mass or inertia; consumers request those fields explicitly when desired. Fixed-address per-world expansion precedes CUDA graph capture, so later writes preserve captured pointers.

## Evidence and limits

`tests/contract/test_reset_capabilities.py` covers strict binding, default-backend behavior, and fail-closed unsupported-term rejection. `tests/adapters/mjwarp/test_required_capabilities.py` covers selected-world mocap translation and rotation plus reset, geometry and contact effects, contact-parameter force changes, damping and friction motion effects, invalid requests, and primitive bounds against official MuJoCo compilation. `tests/adapters/mjwarp/test_mocap_tensor_reset.py` covers selected-row and masked defaults, unselected-row preservation, post-reset forward and host mirrors, subsequent host binding writes, and packed commits over 16 mocap bodies. Numerical tests require the MJWarp extra and CUDA; a skipped runtime test is not numerical evidence for a support claim.

This change does not add camera or raycast terrain, post-substep sensor hooks, arbitrary scene variants, torque perturbation, or mesh resizing. Existing native named-sensor bindings remain the mechanism for contact, actuator-force, and site-velocity reads.
