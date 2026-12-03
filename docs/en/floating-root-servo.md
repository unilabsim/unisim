# Declarative floating-root SE(3) servo

[English](floating-root-servo.md) | [中文](../zh/floating-root-servo.md)

`SimBackend.configure_floating_root_servo()` declares a fixed spring-damper program for a free-joint root or a canonical three-slide-plus-ball root. MuJoCo CPU and MJWarp implement it; other adapters reject declaration with `NotImplementedError`. `TensorLifecycleCapabilities.floating_root_servo` and the aggregated `tensor.floating_root_servo` declaration expose support without probing an SDK.

## Declaration and persistent inputs

```python
import numpy as np
from unisim import FloatingRootServoConfig, FloatingRootServoGainRandomization

backend.configure_floating_root_servo(
    FloatingRootServoConfig(
        "hand/mount_x",  # use the free body name for a native free joint
        kp_t=120.0,      # N/m, isotropic
        kd_t=22.0,       # N*s/m, isotropic
        kp_r=8.0,        # N*m/rad, isotropic
        kd_r=1.2,        # N*m*s/rad, isotropic
        max_force=100.0, # optional Euclidean force-norm limit in N
        max_torque=20.0, # optional Euclidean torque-norm limit in N*m
        reset_randomization=FloatingRootServoGainRandomization(
            kp_t=(100.0, 140.0),
            kd_t=(18.0, 24.0),
            kp_r=(6.0, 10.0),
            kd_r=(1.0, 1.4),
            seed=582,
        ),
    )
)

# xyz in the world frame plus a wxyz quaternion for the root body frame.
backend.set_floating_root_servo_target(
    "hand/mount_x",
    np.array([0.2, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]),
)
backend.set_floating_root_servo_gains(
    "hand/mount_x", kp_t=np.array([110.0, 130.0]), env_ids=np.array([0, 1])
)
```

A target is seven values `(x, y, z, qw, qx, qy, qz)`. A single pose broadcasts to selected rows; a two-dimensional pose has one row per selected environment. Nonzero target quaternions are normalized on write. Targets persist until overwritten, including across resets. The declaration-time target is each environment's current root pose.

All four gains accept a scalar, one value per selected row, or the equivalent MJWarp device tensor. Omitted gain arguments remain unchanged. Gains must be finite and nonnegative. Reset ranges independently sample a uniform value per environment and gain; `low == high` is deterministic. Selected host, tensor, mask, and entity resets randomize only their selected rows. Gains without a range remain unchanged. External Torch CUDA graph capture rejects reset randomization until the owner graph can pre-register the servo's generator state; eager execution and backend-owned graph paths remain available.

For a composite base, name the chain's root body (the body owning the first slide joint). UniSim maps the public seven/six root columns to the three slides and terminal ball, and applies the wrench to the terminal ball body. This gives the same public semantics as a native free joint without treating the slide positions or ball quaternion differently.

## Per-substep control law

At each physics substep, with root origin position `p`, normalized current wxyz quaternion `q`, world-frame origin linear velocity `v`, and body-frame angular velocity `ω`, the adapter computes

```text
F = kp_t * (p_target - p) - kd_t * v       world frame, at the body origin
e = Log(q^-1 * q_target)                   body-frame rotation vector
τ = kp_r * e - kd_r * ω                    body frame
```

The relative quaternion is sign-canonicalized, so the rotation is the shortest path and `q_target` and `-q_target` are equivalent. At exactly 180 degrees, the axis is the relative quaternion's imaginary direction. For deterministic sign equivalence at that singular point, UniSim canonicalizes an exactly zero scalar part using the first nonzero imaginary component's sign. This rule is identical on host and device.

The force and optional force limit act at the root body origin, not at its center of mass. The torque and torque limit use the body frame. To compose through MuJoCo's COM-based external-wrench channel, the adapter computes the equivalent world torque as

```text
τ_world = R(q) * τ + (p_origin - p_com) × F
```

The COM offset uses the current root orientation and each environment's effective `body_ipos`, including reset randomization. Consequently, an off-center COM produces the physically required translation/rotation coupling.

Servo output adds to actuator `ctrl`, `joint_f`, persistent `body_f`, pre-step callback wrenches, and interval wrenches. It never overwrites those channels. `nsteps=k` evaluates the servo at every internal substep and is equivalent to `k` consecutive single-substep calls. MuJoCo CPU evaluates the servo natively in the mjbatch workers before every substep (`mjbatch-uni` 0.3.4 `floating_root_servo()`), so `nsteps=k` remains one batch dispatch with no Python callback and no integrator restriction; the adapter's NumPy implementation remains the reference control law, mirrored into the native gain/target views on every write and compared substep by substep in the adapter suite. MJWarp evaluates entirely in fixed-address device kernels, including internal CUDA graph replay; no per-substep host readback or upload is required. Undeclared servos leave the previous execution path unchanged.

MuJoCo CPU runs the servo natively since `mjbatch-uni==0.3.4` (#587, unilabsim/mjbatch_uni#51): the batch workers evaluate the fixed-form program before every substep, so no Python callback runs and `nsteps=k` costs one batch dispatch. The NumPy implementation remains the normative reference; `tensor.floating_root_servo=exact` describes both the semantics and this native execution.

The shared `FloatingRootServo.evaluate()` also has a true compiled implementation (#599). The `mujoco` extra installs Numba, and evaluation lazily JIT-compiles a scalar-loop kernel on its first call for each input layout and dtype; later calls pass NumPy arrays without a Torch conversion. `evaluate_numpy()` preserves the original vectorized implementation as the normative reference, while `evaluate_compiled()` requires Numba and raises `OptionalDependencyError` if it is unavailable. Automatic `evaluate()` emits one `RuntimeWarning` per servo and then uses the identical NumPy law if Numba is missing; `use_compiled=False` selects NumPy explicitly. Compilation failures other than the missing optional import propagate rather than triggering a silent fallback. This does not replace the faster native mjbatch worker path above, and MJWarp's device implementation is unchanged. The base wheel remains NumPy-only and does not import Numba during package import.

On MuJoCo CPU, a declared servo reads only `qpos` and `qvel`; by itself it never requests split-substep tracked-body sensor copyout. Body sensors can therefore remain enabled with the default `refresh_pre_step_body_state=True` under Euler, `implicitfast`, `implicit`, and RK4. The refresh option applies only when a host `set_pre_step_control()` callback is registered. That callback path still requires Euler when tracked-body copyout is enabled; other integrators reject callback registration (with a first-step guard for deferred sensor setup) with a diagnostic directing generalized-state-only callbacks to `refresh_pre_step_body_state=False`.

## Applied-wrench readback and tensor writes

```python
wrench = backend.get_floating_root_servo_wrench("hand/mount_x")
force = wrench.force    # (num_envs, 3), world force at the root origin
torque = wrench.torque  # (num_envs, 3), body-frame torque
```

The readback is the clipped servo output from the last completed physics substep, not the total force from all control channels. Reset does not invent a new completed-substep value.

Both backends provide the same NumPy declaration, target, gain, and readback methods. MJWarp additionally provides device-resident fixed-address methods:

- `set_floating_root_servo_target_tensor(body_name, pose, env_indices=None)` with full `(num_envs, 7)` or selected `(len(env_indices), 7)` float32 tensors;
- `set_floating_root_servo_gains_tensor(body_name, gains, env_indices=None)` with full or selected `(..., 4)` tensors ordered `(kp_t, kd_t, kp_r, kd_r)`;
- `get_floating_root_servo_wrench_tensor(body_name)`, returning stable live Torch views of the last-substep force and torque.

Unsupported tensor methods on other adapters fail closed rather than silently falling back to host transfers.

## Conformance

`assert_floating_root_servo_conformance(backend, body_name)` checks capability-gated declaration, persistent target/gain writes, zero-output stepping, wrench readback, and selected-row reset randomization. Run it on a dedicated fixture because it declares a servo and mutates state. Compiled-law tests compare `evaluate()` with `evaluate_numpy()` in float32 and float64, with noncontiguous root indices, per-environment writes, exact 180-degree sign-equivalent targets, both clipping modes, COM conversion, and readback, and verify real JIT dispatch plus missing-compiler behavior. Adapter acceptance suites additionally compare an independent host pre-step baseline at every recorded substep, single versus batched substeps, free and composite roots, shortest-path and 180-degree cases, COM coupling, additive control channels, and MJWarp eager/CUDA-graph execution. The MuJoCo suite checks single-dispatch, no-Python-callback, no-sensor-split execution for declared servos, covers tracked body sensors under non-Euler integrators and Euler `nsteps` 1/2/4 against an analytic reference, and exercises the distinct host-callback split-copyout path and diagnostic.
