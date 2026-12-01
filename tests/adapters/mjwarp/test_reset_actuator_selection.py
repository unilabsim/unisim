from __future__ import annotations

# ruff: noqa: E402
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
warp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from unisim import MjwarpBackend
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

MIXED_MODEL = """<mujoco model='mjwarp-reset-actuator-selection'>
  <option timestep='0.002' gravity='0 0 0'/>
  <worldbody>
    <body name='velocity_body' pos='0 0 0'>
      <joint name='velocity_joint' type='slide' axis='1 0 0'/>
      <geom type='box' size='0.05 0.05 0.05'/>
    </body>
    <body name='position_body_0' pos='0 1 0'>
      <joint name='position_joint_0' type='slide' axis='1 0 0'/>
      <geom type='box' size='0.05 0.05 0.05'/>
    </body>
    <body name='motor_body' pos='0 2 0'>
      <joint name='motor_joint' type='slide' axis='1 0 0'/>
      <geom type='box' size='0.05 0.05 0.05'/>
    </body>
    <body name='position_body_1' pos='0 3 0'>
      <joint name='position_joint_1' type='slide' axis='1 0 0'/>
      <geom type='box' size='0.05 0.05 0.05'/>
    </body>
  </worldbody>
  <actuator>
    <velocity name='base_velocity' joint='velocity_joint' kv='5'/>
    <position name='arm_position_0' joint='position_joint_0' kp='20' kv='2'/>
    <motor name='direct_motor' joint='motor_joint' gear='1'/>
    <position name='arm_position_1' joint='position_joint_1' kp='40' kv='4'/>
  </actuator>
</mujoco>"""

POSITION_MODEL = """<mujoco model='mjwarp-reset-position-actuators'>
  <worldbody>
    <body name='body_0'><joint name='joint_0' type='slide'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
    <body name='body_1' pos='0 1 0'><joint name='joint_1' type='slide'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
  </worldbody>
  <actuator>
    <position name='position_0' joint='joint_0' kp='20' kv='2'/>
    <position name='position_1' joint='joint_1' kp='40' kv='4'/>
  </actuator>
</mujoco>"""


def _make_backend(tmp_path: Path, xml: str = MIXED_MODEL) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp runtime tests require an active CUDA Warp device")
    model_path = tmp_path / "model.xml"
    model_path.write_text(xml)
    return MjwarpBackend(SceneCfg(model_file=str(model_path)), num_envs=2, sim_dt=0.002)


def _reset(backend: MjwarpBackend, plane: str, **fields) -> None:
    device = torch.device("cpu" if plane == "cpu" else "cuda")
    rows = torch.arange(backend.num_envs, dtype=torch.int64, device="cuda")
    qpos = np.broadcast_to(
        backend.get_default_qpos(), (backend.num_envs, backend._nq)
    ).copy()
    qvel = np.zeros((backend.num_envs, backend._nv), dtype=np.float32)
    tensors = {
        name: torch.as_tensor(
            value,
            dtype=torch.bool if name.endswith("_mask") else torch.float32,
            device=device,
        )
        for name, value in fields.items()
    }
    backend.set_state_tensor(
        rows,
        torch.as_tensor(qpos, dtype=torch.float32, device="cuda"),
        torch.as_tensor(qvel, device="cuda"),
        TensorResetRandomizationPayload(**tensors),
    )


def _actuator_tables(backend: MjwarpBackend) -> tuple[np.ndarray, np.ndarray]:
    return (
        backend._device_model.actuator_gainprm.numpy().copy(),
        backend._device_model.actuator_biasprm.numpy().copy(),
    )


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
def test_mixed_model_kp_and_kd_follow_servo_type(tmp_path: Path, plane: str) -> None:
    backend = _make_backend(tmp_path)
    try:
        assert backend.get_dr_capabilities().supports_actuator_gain_masks
        gain_before, bias_before = _actuator_tables(backend)
        kp = np.array([[11.0, 12.0, 13.0, 14.0], [21.0, 22.0, 23.0, 24.0]])
        _reset(backend, plane, kp=kp)
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        positions = np.array([False, True, False, True])
        expected_gain[:, positions, 0] = kp[:, positions]
        expected_bias[:, positions, 1] = -kp[:, positions]
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)

        kd = np.array([[6.0, 7.0, 8.0, 9.0], [10.0, 11.0, 12.0, 13.0]])
        _reset(backend, plane, kd=kd)
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain[:, 0, 0] = kd[:, 0]
        expected_bias[:, positions | np.array([True, False, False, False]), 2] = -kd[
            :, [0, 1, 3]
        ]
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)

        backend._host_step(np.array([[2.0, 0.0, 0.0, 0.0]] * 2), nsteps=1500)
        velocity = backend._host_get_state(("qvel",))["qvel"][0, 0]
        np.testing.assert_allclose(velocity, 2.0, rtol=0.0, atol=1e-5)
    finally:
        backend.close()


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
def test_independent_masks_preserve_unselected_columns_across_resets(
    tmp_path: Path, plane: str
) -> None:
    backend = _make_backend(tmp_path)
    try:
        expected_gain, expected_bias = _actuator_tables(backend)
        kp_mask = np.array([False, True, False, False])
        kd_mask = np.array([True, False, False, True])
        for offset in (0.0, 20.0):
            kp = np.array(
                [[31.0 + offset, 32.0, 33.0, 34.0], [41.0, 42.0 + offset, 43.0, 44.0]]
            )
            kd = np.array(
                [[15.0 + offset, 16.0, 17.0, 18.0], [19.0, 20.0, 21.0 + offset, 22.0]]
            )
            _reset(backend, plane, kp=kp, kp_mask=kp_mask, kd=kd, kd_mask=kd_mask)
            expected_gain[:, 1, 0] = kp[:, 1]
            expected_bias[:, 1, 1] = -kp[:, 1]
            expected_gain[:, 0, 0] = kd[:, 0]
            expected_bias[:, [0, 3], 2] = -kd[:, [0, 3]]
            gain_after, bias_after = _actuator_tables(backend)
            np.testing.assert_array_equal(gain_after, expected_gain)
            np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


@pytest.mark.parametrize("mask_commit", [False, True])
def test_packed_commit_keeps_native_and_baseline_on_same_actuator_columns(
    tmp_path: Path, mask_commit: bool
) -> None:
    backend = _make_backend(tmp_path)
    try:
        device = backend._persistent_joint_f.device
        transaction = backend.bind_packed_reset(device=device)
        transaction.set_state_default(
            torch.as_tensor(backend.get_default_qpos(), dtype=torch.float32, device=device),
            torch.as_tensor(backend.get_init_qvel(), dtype=torch.float32, device=device),
        )
        rows = torch.tensor([0], dtype=torch.int64, device=device)
        reset_mask = torch.tensor([True, False], device=device)
        expected = _actuator_tables(backend)[0][:, :, 0].copy()
        expected[0, [1, 3]] = 60.0
        if mask_commit:
            transaction.write_model_field_mask(
                "kp", reset_mask, torch.full((backend.num_envs, 4), 60.0, device=device)
            )
            transaction.commit_mask(reset_mask)
        else:
            transaction.write_model_field(
                "kp", rows, torch.full((1, 4), 60.0, device=device)
            )
            transaction.commit(rows)

        np.testing.assert_array_equal(transaction.baseline("kp").cpu().numpy(), expected)
        np.testing.assert_array_equal(_actuator_tables(backend)[0][:, :, 0], expected)

        transaction.write_model_field(
            "kp",
            rows,
            torch.tensor([[90.0]], device=device),
            columns=torch.tensor([1], dtype=torch.int64, device=device),
        )
        transaction.commit(rows)
        expected[0, 1] = 90.0
        np.testing.assert_array_equal(transaction.baseline("kp").cpu().numpy(), expected)
        np.testing.assert_array_equal(_actuator_tables(backend)[0][:, :, 0], expected)
    finally:
        backend.close()


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
@pytest.mark.parametrize(("term", "actuator_id"), (("kp", 2), ("kd", 2), ("kp", 0)))
def test_explicit_incompatible_selection_fails_without_writes(
    tmp_path: Path, plane: str, term: str, actuator_id: int
) -> None:
    backend = _make_backend(tmp_path)
    try:
        before = _actuator_tables(backend)
        selection = np.zeros(4, dtype=bool)
        selection[actuator_id] = True
        fields = {term: np.ones((2, 4)), f"{term}_mask": selection}
        with pytest.raises(ValueError, match=term):
            _reset(backend, plane, **fields)
        np.testing.assert_array_equal(_actuator_tables(backend)[0], before[0])
        np.testing.assert_array_equal(_actuator_tables(backend)[1], before[1])
    finally:
        backend.close()


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
def test_position_only_existing_model_writes_every_column_bit_for_bit(
    tmp_path: Path, plane: str
) -> None:
    backend = _make_backend(tmp_path, POSITION_MODEL)
    try:
        gain_before, bias_before = _actuator_tables(backend)
        kp = np.array([[51.0, 52.0], [61.0, 62.0]])
        kd = np.array([[5.0, 6.0], [7.0, 8.0]])
        _reset(backend, plane, kp=kp, kd=kd)
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        expected_gain[:, :, 0] = kp
        expected_bias[:, :, 1] = -kp
        expected_bias[:, :, 2] = -kd
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


ZERO_GAIN_MODEL = """<mujoco model='mjwarp-reset-zero-gain-actuators'>
  <worldbody>
    <body name='direct_body'><joint name='direct_joint' type='slide'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
    <body name='zero_velocity_body' pos='0 1 0'><joint name='zero_velocity_joint' type='slide'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
    <body name='position_body' pos='0 2 0'><joint name='position_joint' type='slide'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
  </worldbody>
  <actuator>
    <general name='zero_direct' joint='direct_joint' gaintype='fixed' biastype='affine'
             gainprm='0' biasprm='0 0 0'/>
    <velocity name='zero_velocity' joint='zero_velocity_joint' kv='0'/>
    <position name='position' joint='position_joint' kp='20' kv='2'/>
  </actuator>
</mujoco>"""


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
def test_zero_gain_actuators_are_not_velocity_servos(tmp_path: Path, plane: str) -> None:
    backend = _make_backend(tmp_path, ZERO_GAIN_MODEL)
    try:
        gain_before, bias_before = _actuator_tables(backend)
        _reset(backend, plane, kd=np.full((2, 3), 7.0, dtype=np.float32))
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        expected_bias[:, 2, 2] = -7.0
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


@pytest.mark.parametrize("plane", ["cpu", "cuda"])
@pytest.mark.parametrize("actuator_id", [0, 1])
def test_zero_gain_actuator_selection_fails_closed(
    tmp_path: Path, plane: str, actuator_id: int
) -> None:
    backend = _make_backend(tmp_path, ZERO_GAIN_MODEL)
    try:
        before = _actuator_tables(backend)
        selection = np.zeros(3, dtype=bool)
        selection[actuator_id] = True
        with pytest.raises(ValueError, match="kd"):
            _reset(
                backend,
                plane,
                kd=np.full((2, 3), 7.0, dtype=np.float32),
                kd_mask=selection,
            )
        np.testing.assert_array_equal(_actuator_tables(backend)[0], before[0])
        np.testing.assert_array_equal(_actuator_tables(backend)[1], before[1])
    finally:
        backend.close()
