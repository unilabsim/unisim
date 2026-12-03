"""MuJoCo floating-root servo acceptance tests (#582)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unisim import (
    FloatingRootServoConfig,
    FloatingRootServoGainRandomization,
    PreStepControlOutput,
    assert_floating_root_servo_conformance,
    create_backend,
)
from unisim.entities import ModelSourceDescriptor, SceneEntitySpec
from unisim.floating_root_servo import FloatingRootServo, clip_vector_norm
from unisim.scene import SceneCfg
from unisim.utils.math import (
    np_quat_apply,
    np_quat_conjugate,
    np_quat_from_angle_axis,
    np_quat_mul,
    np_quat_to_axis_angle,
)

mujoco = pytest.importorskip("mujoco")
mjbatch = pytest.importorskip("mjbatch")

_DT = 0.001
_FREE_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="root">
      <freejoint name="root_free"/>
      <inertial mass="1" pos="0.2 0 0.1" diaginertia="0.01 0.02 0.03"/>
      <geom type="sphere" size="0.05" mass="0"/>
      <body name="finger" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial mass="0.1" pos="0 0 0" diaginertia="0.001 0.001 0.001"/>
        <geom type="sphere" size="0.01" mass="0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="finger_motor" joint="hinge"/></actuator>
</mujoco>
"""
_TRANSLATION_XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0" integrator="{integrator}"/>
  <worldbody>
    <body name="root">
      <freejoint name="root_free"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
_COMPOSITE_XML = _FREE_XML.replace(
    '<body name="root">\n      <freejoint name="root_free"/>',
    '<body name="mount_x"><joint name="px" type="slide" axis="1 0 0"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="mount_y"><joint name="py" type="slide" axis="0 1 0"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="mount_z"><joint name="pz" type="slide" axis="0 0 1"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="root"><joint name="root_ball" type="ball"/>',
).replace(
    "</body>\n  </worldbody>",
    "</body></body></body></body>\n  </worldbody>",
)


def _backend(
    tmp_path: Path,
    xml: str = _FREE_XML,
    name: str = "model.xml",
    num_envs: int = 2,
    np_dtype=np.float64,
    **options,
):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml)
    backend = create_backend(
        "mujoco",
        SceneCfg(model_file=str(path)),
        num_envs=num_envs,
        sim_dt=_DT,
        np_dtype=np_dtype,
        **options,
    )
    backend.materialize()
    return backend


def _configure(backend, body_name="root", **kwargs) -> None:
    values = {"kp_t": 12.0, "kd_t": 3.0, "kp_r": 2.0, "kd_r": 0.4, **kwargs}
    backend.configure_floating_root_servo(FloatingRootServoConfig(body_name, **values))


def _target(angle=0.0) -> np.ndarray:
    axis = np.array([1.0, -2.0, 0.5])
    axis /= np.linalg.norm(axis)
    quaternion = np_quat_from_angle_axis(angle, axis)
    return np.concatenate((np.array([0.1, -0.05, 0.08]), quaternion))


def _host_baseline(
    backend,
    targets: np.ndarray,
    gains: np.ndarray,
    *,
    max_force: float | None = None,
    max_torque: float | None = None,
    observed: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    body_id = backend.get_body_id("root")
    qpos_ids = tuple(range(7))
    qvel_ids = tuple(range(6))
    body_ipos = np.asarray(backend._pool.expand("body_ipos"))[:, body_id].copy()

    def control(owner, ctrl):
        pose = owner._qpos_view[:, qpos_ids]
        velocity = owner._qvel_view[:, qvel_ids]
        quaternion = pose[:, 3:7] / np.linalg.norm(pose[:, 3:7], axis=-1, keepdims=True)
        force = gains[:, 0:1] * (targets[:, :3] - pose[:, :3]) - gains[:, 1:2] * velocity[:, :3]
        relative = np_quat_mul(np_quat_conjugate(quaternion), targets[:, 3:7])
        flip = relative[:, 0] < 0.0
        antipodal = relative[:, 0] == 0.0
        for component in range(1, 4):
            nonzero = relative[:, component] != 0.0
            flip |= antipodal & nonzero & (relative[:, component] < 0.0)
            antipodal &= ~nonzero
        relative *= np.where(flip[:, None], -1.0, 1.0)
        error = np_quat_to_axis_angle(relative)
        torque = gains[:, 2:3] * error - gains[:, 3:4] * velocity[:, 3:6]
        force = clip_vector_norm(force, max_force)
        torque = clip_vector_norm(torque, max_torque)
        if observed is not None:
            observed.append((force.copy(), torque.copy()))
        torque_world = np_quat_apply(quaternion, torque)
        com_offset = np_quat_apply(quaternion, body_ipos)
        torque_world += np.cross(-com_offset, force)
        return PreStepControlOutput(
            ctrl=ctrl,
            body_ids=np.array([body_id]),
            force=force[:, None, :],
            torque=torque_world[:, None, :],
        )

    backend.set_pre_step_control(control)


def test_matches_independent_host_pre_step_baseline_over_short_horizon(tmp_path) -> None:
    declared = _backend(tmp_path, name="declared.xml")
    baseline = _backend(tmp_path, name="baseline.xml")
    try:
        gains = np.array([[12.0, 3.0, 2.0, 0.4], [9.0, 2.0, 1.5, 0.3]])
        _configure(declared)
        declared.set_floating_root_servo_gains(
            "root",
            kp_t=gains[:, 0],
            kd_t=gains[:, 1],
            kp_r=gains[:, 2],
            kd_r=gains[:, 3],
        )
        targets = np.stack((_target(1.2), _target(2.5)))
        _host_baseline(baseline, targets, gains)
        declared.set_floating_root_servo_target("root", targets)
        for index in range(6):
            if index == 3:
                targets = np.stack((_target(-2.0), _target(3.0)))
                baseline_targets = targets.copy()
                _host_baseline(baseline, baseline_targets, gains)
                declared.set_floating_root_servo_target("root", targets)
            ctrl = np.full((2, 1), 0.03)
            declared._host_step(ctrl, nsteps=2)
            baseline._host_step(ctrl, nsteps=2)
        np.testing.assert_allclose(declared._qpos_view, baseline._qpos_view, atol=2e-13, rtol=0)
        np.testing.assert_allclose(declared._qvel_view, baseline._qvel_view, atol=2e-13, rtol=0)
    finally:
        declared.close()
        baseline.close()


@pytest.mark.parametrize("use_compiled", (False, True))
def test_native_servo_matches_host_reference_substep_by_substep(
    tmp_path, use_compiled: bool
) -> None:
    # The workers evaluate the declared servo natively (#587). Compare them
    # with both the normative NumPy law and its compiled implementation (#599).
    # Both run from identical states with per-env gains/targets, an off-COM
    # inertial, active force/torque limits, and a mid-run retarget, and must
    # agree after every substep, including last-substep wrench readback.
    if use_compiled:
        pytest.importorskip("numba")
    native = _backend(tmp_path, name="native.xml", num_envs=4)
    reference = _backend(tmp_path, name="reference.xml", num_envs=4)
    try:
        config = FloatingRootServoConfig(
            "root", kp_t=12.0, kd_t=3.0, kp_r=2.0, kd_r=0.4, max_force=1.5, max_torque=0.6
        )
        native.configure_floating_root_servo(config)
        body_id = native.get_body_id("root")
        ref_servo = FloatingRootServo(
            config,
            num_envs=4,
            body_id=body_id,
            qpos_indices=tuple(range(7)),
            qvel_indices=tuple(range(6)),
            initial_pose=reference._qpos_view[:, :7],
            dtype=np.float64,
            use_compiled=use_compiled,
        )
        body_ipos = np.asarray(reference._pool.expand("body_ipos"))

        def write(rows, gains, pose) -> None:
            native.set_floating_root_servo_gains(
                "root",
                kp_t=gains[:, 0],
                kd_t=gains[:, 1],
                kp_r=gains[:, 2],
                kd_r=gains[:, 3],
                env_ids=rows,
            )
            ref_servo.set_gains(
                np.asarray(rows), {name: gains[:, i] for i, name in enumerate(
                    ("kp_t", "kd_t", "kp_r", "kd_r")
                )}
            )
            native.set_floating_root_servo_target("root", pose, env_ids=rows)
            ref_servo.set_target(np.asarray(rows), pose)

        write([0, 1, 2, 3], np.tile([12.0, 3.0, 2.0, 0.4], (4, 1)), np.tile(_target(0.0), (4, 1)))
        write([1, 3], np.array([[9.0, 2.0, 1.5, 0.3], [15.0, 4.0, 2.5, 0.5]]),
              np.stack((_target(1.2), _target(2.5))))
        for step in range(8):
            if step == 4:
                write([0, 2], np.array([[6.0, 1.0, 1.0, 0.2], [18.0, 5.0, 3.0, 0.6]]),
                      np.stack((_target(-2.0), _target(3.0))))
            force, _, _, torque_world = ref_servo.evaluate(
                reference._qpos_view, reference._qvel_view, body_ipos
            )
            reference.apply_body_force(
                np.array([body_id]), force[:, None, :], torque_world[:, None, :]
            )
            reference._host_step(np.zeros((4, 1)), nsteps=1)
            native._host_step(np.zeros((4, 1)), nsteps=1)
            np.testing.assert_allclose(
                native._qpos_view, reference._qpos_view, atol=2e-12, rtol=0
            )
            np.testing.assert_allclose(
                native._qvel_view, reference._qvel_view, atol=2e-12, rtol=0
            )
            wrench = native.get_floating_root_servo_wrench("root")
            np.testing.assert_allclose(wrench.force, ref_servo.applied_force, atol=2e-12, rtol=0)
            np.testing.assert_allclose(wrench.torque, ref_servo.applied_torque, atol=2e-12, rtol=0)
    finally:
        native.close()
        reference.close()


def test_nsteps_equals_repeated_single_steps_and_last_wrench(tmp_path) -> None:
    batch = _backend(tmp_path, name="batch.xml")
    single = _backend(tmp_path, name="single.xml")
    try:
        for backend in (batch, single):
            _configure(backend)
            backend.set_floating_root_servo_target("root", _target(4.5))
        batch._host_step(np.zeros((2, 1)), nsteps=9)
        for _ in range(9):
            single._host_step(np.zeros((2, 1)), nsteps=1)
        np.testing.assert_array_equal(batch._qpos_view, single._qpos_view)
        np.testing.assert_array_equal(batch._qvel_view, single._qvel_view)
        for field in ("force", "torque"):
            np.testing.assert_array_equal(
                getattr(batch.get_floating_root_servo_wrench("root"), field),
                getattr(single.get_floating_root_servo_wrench("root"), field),
            )
    finally:
        batch.close()
        single.close()


@pytest.mark.parametrize("integrator", ("Euler", "implicitfast", "RK4"))
def test_batched_servo_matches_numpy_reference_at_every_substep(
    tmp_path, monkeypatch, integrator: str
) -> None:
    xml = _FREE_XML.replace(
        '<option gravity="0 0 0"/>',
        f'<option gravity="0 0 0" integrator="{integrator}"/>',
    )
    declared = _backend(tmp_path, xml, "declared.xml")
    reference = _backend(tmp_path, xml, "reference.xml")
    try:
        gains = np.array([[12.0, 3.0, 2.0, 0.4], [20.0, 5.0, 4.0, 0.8]])
        max_force, max_torque = 0.9, 0.7
        _configure(declared, max_force=max_force, max_torque=max_torque)
        declared.set_floating_root_servo_gains(
            "root",
            kp_t=gains[:, 0],
            kd_t=gains[:, 1],
            kp_r=gains[:, 2],
            kd_r=gains[:, 3],
        )
        exact_180 = _target(np.pi)
        exact_180[3] = 0.0
        targets = np.stack((exact_180, _target(2.5)))
        observed: list[tuple[np.ndarray, np.ndarray]] = []
        _host_baseline(
            reference,
            targets,
            gains,
            max_force=max_force,
            max_torque=max_torque,
            observed=observed,
        )
        declared.set_floating_root_servo_target("root", targets)

        body_id = declared.get_body_id("root")
        interval_force = np.tile([0.3, -0.2, 0.1], (2, 1, 1))
        interval_torque = np.tile([0.05, 0.0, -0.04], (2, 1, 1))
        for backend in (declared, reference):
            backend._entity_qfrc_view[:, 0] = 0.2
            backend._entity_qfrc_view[:, 3] = -0.1
        declared.apply_body_force(
            np.array([body_id]), interval_force, interval_torque
        )

        nsteps = 4
        history = np.empty((declared.num_envs, nsteps, declared._pool.nstate))
        calls: list[dict] = []
        pool_step = declared._pool.step

        def recording_step(*args, **kwargs):
            calls.append(kwargs.copy())
            kwargs["history"] = history
            return pool_step(*args, **kwargs)

        monkeypatch.setattr(declared._pool, "step", recording_step)
        ctrl = np.full((2, 1), 0.03)
        declared._host_step(ctrl, nsteps=nsteps)

        assert len(calls) == 1
        assert calls[0]["nstep"] == nsteps
        assert calls[0].get("callback") is None
        assert calls[0].get("substep_sensor_copyout") is None
        layout = declared._state_layout
        for index in range(nsteps):
            reference.apply_body_force(
                np.array([body_id]), interval_force, interval_torque
            )
            reference._host_step(ctrl)
            np.testing.assert_allclose(
                history[:, index, layout.qpos], reference._qpos_view, atol=2e-13, rtol=0
            )
            np.testing.assert_allclose(
                history[:, index, layout.qvel], reference._qvel_view, atol=2e-13, rtol=0
            )

        assert len(observed) == nsteps
        np.testing.assert_allclose(np.linalg.norm(observed[0][0], axis=-1), max_force)
        np.testing.assert_allclose(np.linalg.norm(observed[0][1], axis=-1), max_torque)
        wrench = declared.get_floating_root_servo_wrench("root")
        np.testing.assert_allclose(wrench.force, observed[-1][0], atol=2e-13, rtol=0)
        np.testing.assert_allclose(wrench.torque, observed[-1][1], atol=2e-13, rtol=0)
    finally:
        declared.close()
        reference.close()


def test_declared_servo_step_has_no_python_callback(tmp_path, monkeypatch) -> None:
    backend = _backend(tmp_path)
    try:
        _configure(backend)
        backend.set_floating_root_servo_target("root", _target(1.0))
        pool_step = backend._pool.step

        def checked_step(*args, **kwargs):
            if kwargs.get("callback") is not None:
                raise AssertionError("declared servo entered mjbatch's Python callback")
            return pool_step(*args, **kwargs)

        def reject_numpy_evaluate(*args):
            raise AssertionError("native servo path called the NumPy reference")

        monkeypatch.setattr(backend._pool, "step", checked_step)
        monkeypatch.setattr(FloatingRootServo, "evaluate", reject_numpy_evaluate)
        backend._host_step(np.zeros((2, 1)), nsteps=3)
    finally:
        backend.close()


def _translation_backend(tmp_path: Path, integrator: str):
    return _backend(
        tmp_path,
        xml=_TRANSLATION_XML.format(integrator=integrator),
        name=f"{integrator}.xml",
        num_envs=1,
        np_dtype=np.float32,
        base_name="root",
        add_body_sensors=True,
    )


def _configure_translation_servo(backend) -> None:
    backend.configure_floating_root_servo(
        FloatingRootServoConfig("root", kp_t=100.0, kd_t=20.0)
    )
    backend.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])


@pytest.mark.parametrize("nsteps", (1, 2, 4))
def test_body_sensors_preserve_declared_servo_euler_substeps(tmp_path, nsteps) -> None:
    backend = _translation_backend(tmp_path, "Euler")
    try:
        _configure_translation_servo(backend)
        backend._host_step(np.zeros((1, 0), dtype=np.float32), nsteps=nsteps)
        expected_x = expected_v = 0.0
        for _ in range(nsteps):
            expected_v += _DT * (100.0 * (0.1 - expected_x) - 20.0 * expected_v)
            expected_x += _DT * expected_v
        np.testing.assert_allclose(backend._qpos_view[0, 0], expected_x, rtol=2e-6, atol=1e-9)
        np.testing.assert_allclose(backend._qvel_view[0, 0], expected_v, rtol=2e-6, atol=1e-9)
        np.testing.assert_array_equal(
            backend._time_view, np.asarray([_DT * nsteps], dtype=np.float32)
        )
    finally:
        backend.close()


@pytest.mark.parametrize("integrator", ("implicitfast", "implicit", "RK4"))
def test_body_sensors_do_not_split_declared_servo_for_non_euler(
    tmp_path, integrator: str
) -> None:
    backend = _translation_backend(tmp_path, integrator)
    try:
        _configure_translation_servo(backend)
        backend._host_step(np.zeros((1, 0), dtype=np.float32), nsteps=4)
        assert backend._qpos_view[0, 0] > 0.0
        assert np.isfinite(backend._qpos_view).all()
        assert np.isfinite(backend._qvel_view).all()
        np.testing.assert_array_equal(
            backend._time_view, np.asarray([4 * _DT], dtype=np.float32)
        )
    finally:
        backend.close()


def test_translation_rotation_180_limits_and_per_env_gains(tmp_path) -> None:
    backend = _backend(tmp_path)
    try:
        backend.configure_floating_root_servo(
            FloatingRootServoConfig(
                "root", kp_t=10, kp_r=2, max_force=1.5, max_torque=1.0
            )
        )
        backend.set_floating_root_servo_gains("root", kp_t=np.array([10.0, 20.0]), env_ids=[0, 1])
        backend.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])
        backend._host_step(np.zeros((2, 1)))
        wrench = backend.get_floating_root_servo_wrench("root")
        np.testing.assert_allclose(wrench.force[:, 0], [1.0, 1.5])
        np.testing.assert_allclose(
            backend._qpos_view[:, 0], backend._qvel_view[:, 0] * _DT, atol=1e-15
        )
        assert backend._qvel_view[1, 0] > backend._qvel_view[0, 0] > 0.0

        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        quaternion = np_quat_from_angle_axis(np.pi, axis)
        backend.set_floating_root_servo_target("root", np.concatenate((np.zeros(3), quaternion)))
        before = backend._qpos_view.copy()
        backend._host_step(np.zeros((2, 1)))
        wrench = backend.get_floating_root_servo_wrench("root")
        np.testing.assert_allclose(np.linalg.norm(wrench.torque, axis=-1), 1.0, atol=1e-12)
        assert np.all(np.isfinite(backend._qpos_view)) and not np.array_equal(
            before, backend._qpos_view
        )
    finally:
        backend.close()


def test_free_and_composite_roots_share_public_semantics(tmp_path) -> None:
    free = _backend(tmp_path, _FREE_XML, "free.xml")
    composite = _backend(tmp_path, _COMPOSITE_XML, "composite.xml")
    try:
        _configure(free)
        _configure(composite, body_name="mount_x")
        target = _target(2.2)
        free.set_floating_root_servo_target("root", target)
        composite.set_floating_root_servo_target("mount_x", target)
        free._host_step(np.zeros((2, 1)), nsteps=3)
        composite._host_step(np.zeros((2, 1)), nsteps=3)
        free_wrench = free.get_floating_root_servo_wrench("root")
        composite_wrench = composite.get_floating_root_servo_wrench("mount_x")
        np.testing.assert_allclose(free_wrench.force, composite_wrench.force, atol=1e-4)
        np.testing.assert_allclose(free_wrench.torque, composite_wrench.torque, atol=1e-4)
        np.testing.assert_allclose(free._qpos_view[:, :7], composite._qpos_view[:, :7], atol=2e-6)
        np.testing.assert_allclose(free._qvel_view[:, :6], composite._qvel_view[:, :6], atol=2e-4)
    finally:
        free.close()
        composite.close()


def test_ctrl_joint_force_and_interval_wrench_are_additive(tmp_path) -> None:
    servo = _backend(tmp_path, name="servo.xml")
    reference = _backend(tmp_path, name="reference.xml")
    try:
        servo.configure_floating_root_servo(FloatingRootServoConfig("root", kp_t=10))
        servo.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])
        body_id = servo.get_body_id("root")
        for backend in (servo, reference):
            backend._entity_qfrc_view[:, 0] = 0.2
            backend.apply_body_force(
                np.array([body_id]), np.tile([0.3, 0, 0], (2, 1, 1))
            )
        # The reference applies exactly the same one-newton servo force through
        # its ordinary interval channel; all remaining channels are untouched.
        reference.apply_body_force(
            np.array([body_id]),
            np.tile([1.0, 0, 0], (2, 1, 1)),
            np.tile([0, -0.1, 0], (2, 1, 1)),
        )
        servo._host_step(np.full((2, 1), 0.04))
        reference._host_step(np.full((2, 1), 0.04))
        np.testing.assert_allclose(servo._qpos_view, reference._qpos_view, atol=2e-15)
        np.testing.assert_allclose(servo._qvel_view, reference._qvel_view, atol=2e-15)
        np.testing.assert_array_equal(servo._entity_qfrc_view[:, 0], 0.2)
        np.testing.assert_array_equal(servo.get_floating_root_servo_wrench("root").force[:, 0], 1)
    finally:
        servo.close()
        reference.close()


def test_selected_reset_randomizes_only_selected_gains(tmp_path) -> None:
    backend = _backend(tmp_path)
    try:
        randomization = FloatingRootServoGainRandomization(
            kp_t=(8.0, 8.0), kd_t=(2.0, 2.0), kp_r=(4.0, 4.0), kd_r=(1.0, 1.0)
        )
        backend.configure_floating_root_servo(
            FloatingRootServoConfig("root", reset_randomization=randomization)
        )
        backend.set_floating_root_servo_gains("root", kp_t=3.0, kd_t=5.0, kp_r=6.0, kd_r=7.0)
        qpos = backend._qpos_view.copy()
        qvel = backend._qvel_view.copy()
        backend._host_set_state(np.array([1]), qpos[[1]], qvel[[1]])
        gains = backend.get_floating_root_servo_gains("root")
        for field, expected in zip(("kp_t", "kd_t", "kp_r", "kd_r"), (3, 5, 6, 7), strict=True):
            np.testing.assert_array_equal(getattr(gains, field)[0], expected)
        np.testing.assert_array_equal(gains.kp_t[1], 8)
        np.testing.assert_array_equal(gains.kd_t[1], 2)
        np.testing.assert_array_equal(gains.kp_r[1], 4)
        np.testing.assert_array_equal(gains.kd_r[1], 1)
        backend._host_reset(np.array([0]))
        refreshed = backend.get_floating_root_servo_gains("root")
        np.testing.assert_array_equal(refreshed.kp_t, [8, 8])
        assert backend.get_tensor_capabilities().floating_root_servo
        assert backend.get_capabilities().get("tensor.floating_root_servo").support.value == "exact"
    finally:
        backend.close()


def test_public_conformance_helper(tmp_path) -> None:
    backend = _backend(tmp_path)
    try:
        assert_floating_root_servo_conformance(backend, "root")
    finally:
        backend.close()


def _portable_backend(tmp_path: Path, xml: str):
    source = tmp_path / "entity.xml"
    source.write_text(xml)
    backend = create_backend(
        "mujoco",
        SceneCfg(
            entity_assets=(
                SceneEntitySpec("hand", ModelSourceDescriptor(str(source))),
            )
        ),
        num_envs=2,
        sim_dt=_DT,
        np_dtype=np.float64,
    )
    backend.materialize()
    return backend


@pytest.mark.parametrize(
    ("xml", "body_name", "terminal_body"),
    (
        (_FREE_XML, "hand/root", "hand/root"),
        (_COMPOSITE_XML, "hand/mount_x", "hand/root"),
    ),
)
def test_portable_qualified_root_servo_survives_selected_reset(
    tmp_path: Path, xml: str, body_name: str, terminal_body: str
) -> None:
    torch = pytest.importorskip("torch")
    backend = _portable_backend(tmp_path, xml)
    try:
        _configure(backend, body_name)
        backend.set_floating_root_servo_target(body_name, _target(0.0))
        assert backend._floating_root_servos[body_name].body_id == backend.get_body_id(
            terminal_body
        )
        expected_force = np.tile(np.array([1.2, -0.6, 0.96]), (2, 1))
        for _ in range(2):
            backend._host_step(np.zeros((2, 1)))
            np.testing.assert_allclose(
                backend.get_floating_root_servo_wrench(body_name).force,
                expected_force,
                atol=1e-12,
            )
            rows = torch.arange(2, dtype=torch.int64)
            qpos = np.broadcast_to(backend.get_default_qpos(), (2, backend.nq)).copy()
            backend.set_state_tensor(
                rows,
                torch.as_tensor(qpos, dtype=torch.float32),
                torch.zeros((2, backend.nv), dtype=torch.float32),
            )
    finally:
        backend.close()
