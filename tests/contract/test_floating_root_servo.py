"""Backend-neutral floating-root servo contract and control-law tests (#582)."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import (
    FakeBackend,
    FloatingRootServoConfig,
    FloatingRootServoGainRandomization,
    assert_floating_root_servo_conformance,
)
from unisim.backend.floating_root_servo import FloatingRootServo, selected_servo_rows
from unisim.utils.math import np_quat_from_angle_axis


def _servo(**kwargs) -> FloatingRootServo:
    return FloatingRootServo(
        FloatingRootServoConfig("root", **kwargs),
        num_envs=2,
        body_id=1,
        qpos_indices=tuple(range(7)),
        qvel_indices=tuple(range(6)),
        initial_pose=np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1)),
        dtype=np.float64,
    )


def _evaluate(servo: FloatingRootServo, qpos=None, qvel=None, body_ipos=None):
    if qpos is None:
        qpos = np.tile([0, 0, 0, 1, 0, 0, 0], (2, 1))
    if qvel is None:
        qvel = np.zeros((2, 6))
    if body_ipos is None:
        body_ipos = np.zeros((2, 2, 3))
    return servo.evaluate(qpos, qvel, body_ipos)


def test_shortest_path_sign_equivalence_179_and_deterministic_180() -> None:
    servo = _servo(kp_r=2.0)
    axis = np.array([1.0, -2.0, 0.5])
    axis /= np.linalg.norm(axis)
    for degrees in (179.0, 180.0, 270.0):
        quaternion = np_quat_from_angle_axis(np.deg2rad(degrees), axis)
        for sign in (1.0, -1.0):
            servo.set_target(
                selected_servo_rows(None, 2), np.concatenate((np.zeros(3), sign * quaternion))
            )
            _evaluate(servo)
            expected_angle = -np.pi / 2 if degrees == 270 else np.deg2rad(degrees)
            np.testing.assert_allclose(
                servo.applied_torque, np.tile(2.0 * expected_angle * axis, (2, 1)), atol=2e-12
            )


def test_limits_damping_and_origin_to_com_wrench() -> None:
    servo = _servo(kp_t=10, kd_t=1, kp_r=2, kd_r=3, max_force=2.0, max_torque=0.5)
    servo.set_target(selected_servo_rows(None, 2), [1, 0, 0, 0, 1, 0, 0])
    qvel = np.zeros((2, 6))
    qvel[:, 0] = 0.25
    qvel[:, 3] = 0.125
    body_ipos = np.zeros((2, 2, 3))
    body_ipos[:, 1, 2] = 0.5
    _, _, force, torque_world = _evaluate(servo, qvel=qvel, body_ipos=body_ipos)
    np.testing.assert_allclose(servo.applied_force[:, 0], 2.0)
    np.testing.assert_allclose(np.linalg.norm(servo.applied_torque, axis=-1), 0.5)
    np.testing.assert_allclose(force, servo.applied_force)
    # R*(body torque) plus (origin - COM) x F; the +z COM offset creates -y.
    np.testing.assert_allclose(torque_world[:, 1], -1.0)


def test_selected_gain_write_and_reset_randomization_preserve_other_rows() -> None:
    randomization = FloatingRootServoGainRandomization(
        kp_t=(8.0, 8.0), kd_t=(2.0, 2.0), kp_r=(4.0, 4.0), kd_r=(1.0, 1.0), seed=7
    )
    servo = _servo(reset_randomization=randomization)
    rows = selected_servo_rows([1], 2)
    servo.set_gains(rows, {"kp_t": np.array([20.0]), "kd_r": 3.0})
    np.testing.assert_array_equal(servo.gains[0], 0.0)
    np.testing.assert_array_equal(servo.gains[1], [20, 0, 0, 3])
    servo.randomize(rows)
    np.testing.assert_array_equal(servo.gains[0], 0.0)
    np.testing.assert_array_equal(servo.gains[1], [8, 2, 4, 1])


def test_input_validation_is_fail_closed() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        FloatingRootServoConfig("root", kp_t=-1)
    with pytest.raises(ValueError, match="positive"):
        FloatingRootServoConfig("root", max_force=0)
    with pytest.raises(ValueError, match="0 <= low <= high"):
        FloatingRootServoGainRandomization(kp_t=(2, 1))
    servo = _servo()
    with pytest.raises(ValueError, match="non-zero"):
        servo.set_target(selected_servo_rows(None, 2), [0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(servo.target[:, 3:], np.tile([1, 0, 0, 0], (2, 1)))
    with pytest.raises(ValueError, match="unique"):
        selected_servo_rows([0, 0], 2)


def test_unsupported_backend_rejects_declaration_and_reports_no_capability() -> None:
    backend = FakeBackend()
    assert not backend.get_tensor_capabilities().floating_root_servo
    with pytest.raises(NotImplementedError, match="floating-root servos"):
        backend.configure_floating_root_servo(FloatingRootServoConfig("root", kp_t=1))
    declaration = backend.get_capabilities().get("tensor.floating_root_servo")
    assert declaration.support.value == "unsupported"
    assert_floating_root_servo_conformance(backend, "root")
