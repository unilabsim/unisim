"""Compiled floating-root servo law conformance and fallback tests (#599)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import unisim.floating_root_servo as servo_module
from unisim.floating_root_servo import (
    FloatingRootServo,
    FloatingRootServoConfig,
    selected_servo_rows,
)
from unisim.optional import OptionalDependencyError


def _servo(
    num_envs: int,
    dtype: type[np.floating],
    *,
    max_force: float | None = 40.0,
    max_torque: float | None = 8.0,
    use_compiled: bool = True,
) -> FloatingRootServo:
    return FloatingRootServo(
        FloatingRootServoConfig(
            "root",
            kp_t=12.0,
            kd_t=3.0,
            kp_r=2.0,
            kd_r=0.4,
            max_force=max_force,
            max_torque=max_torque,
        ),
        num_envs=num_envs,
        body_id=2,
        qpos_indices=(1, 2, 3, 6, 7, 8, 9),
        qvel_indices=(1, 2, 3, 6, 7, 8),
        initial_pose=np.tile([0, 0, 0, 1, 0, 0, 0], (num_envs, 1)),
        dtype=dtype,
        use_compiled=use_compiled,
    )


def _inputs(num_envs: int, dtype: type[np.floating]):
    rng = np.random.default_rng(599)
    qpos = rng.normal(size=(num_envs, 11)).astype(dtype)
    qpos[:, 6:10] = rng.normal(size=(num_envs, 4))
    qpos[: min(num_envs, 6), 6:10] = [1, 0, 0, 0]
    qvel = rng.normal(scale=0.5, size=(num_envs, 9)).astype(dtype)
    qvel[: min(num_envs, 4)] = 0.0
    body_ipos = rng.normal(scale=0.1, size=(num_envs, 4, 3)).astype(dtype)
    return qpos, qvel, body_ipos


def _write_per_environment_inputs(servo: FloatingRootServo) -> None:
    rng = np.random.default_rng(600)
    count = servo.num_envs
    gains = rng.uniform(0.0, 100.0, size=(count, 4))
    targets = np.zeros((count, 7))
    targets[:, :3] = rng.normal(size=(count, 3))
    targets[:, 3:7] = rng.normal(size=(count, 4))
    targets[0, 3:7] = [0, 1, 0, 0]
    targets[1, 3:7] = [0, -1, 0, 0]
    targets[2, 3:7] = [0, 0, -1, 0]
    targets[3, 3:7] = [0, 0, 0, -1]
    rows = selected_servo_rows(None, count)
    servo.set_gains(
        rows,
        {name: gains[:, index] for index, name in enumerate(("kp_t", "kd_t", "kp_r", "kd_r"))},
    )
    servo.set_target(rows, targets)
    servo.gains[1] = servo.gains[0]


def _assert_same_law(compiled, numpy, dtype: type[np.floating]) -> None:
    assert all(value.dtype == np.dtype(dtype) for value in compiled)
    tolerance = (
        {"rtol": 3e-5, "atol": 3e-5}
        if dtype == np.float32
        else {"rtol": 2e-13, "atol": 2e-12}
    )
    for actual, expected in zip(compiled, numpy, strict=True):
        np.testing.assert_allclose(actual, expected, **tolerance)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("limited", (False, True))
def test_compiled_evaluate_matches_numpy_reference(dtype, limited) -> None:
    pytest.importorskip("numba")
    servo = _servo(
        64,
        dtype,
        max_force=40.0 if limited else None,
        max_torque=8.0 if limited else None,
    )
    _write_per_environment_inputs(servo)
    args = _inputs(64, dtype)
    small_half_angle = np.array(5e-8, dtype=dtype)
    servo.set_target(
        np.array([4, 5]),
        np.array(
            [
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, np.cos(small_half_angle), np.sin(small_half_angle), 0, 0],
            ],
            dtype=dtype,
        ),
    )
    compiled = servo.evaluate(*args)
    applied = (servo.applied_force.copy(), servo.applied_torque.copy())
    numpy = servo.evaluate_numpy(*args)
    _assert_same_law(compiled, numpy, dtype)
    _assert_same_law(applied, (numpy[0], numpy[1]), dtype)
    assert compiled[0] is compiled[2]
    np.testing.assert_allclose(compiled[1][0], compiled[1][1])
    np.testing.assert_allclose(compiled[1][2, 1], np.abs(compiled[1][2, 1]))
    np.testing.assert_allclose(compiled[1][3, 2], np.abs(compiled[1][3, 2]))


def test_evaluate_dispatches_to_the_numba_kernel(monkeypatch) -> None:
    pytest.importorskip("numba")
    servo = _servo(4, np.float64)
    loader = servo_module._load_compiled_control_law
    calls = 0

    def counted_loader():
        nonlocal calls
        calls += 1
        return loader()

    monkeypatch.setattr(servo_module, "_load_compiled_control_law", counted_loader)
    servo.evaluate(*_inputs(4, np.float64))
    assert calls == 1
    assert loader().signatures


def test_missing_compiler_warns_once_and_uses_identical_numpy_law(monkeypatch) -> None:
    servo = _servo(4, np.float64)
    reference = _servo(4, np.float64, use_compiled=False)
    _write_per_environment_inputs(servo)
    _write_per_environment_inputs(reference)
    error = OptionalDependencyError("compiled floating-root servo evaluation requires numba")
    monkeypatch.setattr(
        servo_module, "_load_compiled_control_law", lambda: (_ for _ in ()).throw(error)
    )
    args = _inputs(4, np.float64)
    expected = reference.evaluate_numpy(*args)
    with pytest.warns(RuntimeWarning, match="falling back.*NumPy"):
        actual = servo.evaluate(*args)
    _assert_same_law(actual, expected, np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        servo.evaluate(*args)
    assert not any("falling back" in str(item.message) for item in caught)


def test_explicit_compiled_evaluate_fails_closed_without_compiler(monkeypatch) -> None:
    servo = _servo(2, np.float32)
    error = OptionalDependencyError("compiled floating-root servo evaluation requires numba")
    monkeypatch.setattr(
        servo_module, "_load_compiled_control_law", lambda: (_ for _ in ()).throw(error)
    )
    with pytest.raises(OptionalDependencyError, match="requires numba"):
        servo.evaluate_compiled(*_inputs(2, np.float32))
