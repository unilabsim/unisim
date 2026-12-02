from __future__ import annotations

# ruff: noqa: E402
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mjbatch")
torch = pytest.importorskip("torch")

from unisim import MuJoCoBackend
from unisim.backend.mujoco.backend import _assert_position_actuator_targets
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

MIXED_MODEL = """<mujoco model='reset-actuator-selection'>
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

POSITION_MODEL = """<mujoco model='reset-position-actuators'>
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


def _make_backend(tmp_path: Path, xml: str = MIXED_MODEL) -> MuJoCoBackend:
    model_path = tmp_path / "model.xml"
    model_path.write_text(xml)
    backend = MuJoCoBackend(SceneCfg(model_file=str(model_path)), num_envs=2, sim_dt=0.002)
    backend.materialize()
    return backend


def _reset(backend: MuJoCoBackend, **fields) -> None:
    rows = torch.arange(backend.num_envs, dtype=torch.int64)
    qpos = np.broadcast_to(
        backend.get_default_qpos(), (backend.num_envs, backend.nq)
    ).copy()
    qvel = np.zeros((backend.num_envs, backend.nv), dtype=qpos.dtype)
    tensors = {name: torch.as_tensor(value) for name, value in fields.items()}
    backend.set_state_tensor(
        rows,
        torch.as_tensor(qpos, dtype=torch.float32),
        torch.as_tensor(qvel, dtype=torch.float32),
        TensorResetRandomizationPayload(**tensors),
    )


def _full_state(backend: MuJoCoBackend) -> tuple[torch.Tensor, torch.Tensor]:
    qpos = np.broadcast_to(
        backend.get_default_qpos(), (backend.num_envs, backend.nq)
    ).copy()
    qvel = np.zeros((backend.num_envs, backend.nv), dtype=qpos.dtype)
    return (
        torch.as_tensor(qpos, dtype=torch.float32),
        torch.as_tensor(qvel, dtype=torch.float32),
    )


def _actuator_tables(backend: MuJoCoBackend) -> tuple[np.ndarray, np.ndarray]:
    assert backend._pool is not None
    return (
        backend._pool.expand("actuator_gainprm").copy(),
        backend._pool.expand("actuator_biasprm").copy(),
    )


def test_mixed_model_kp_only_changes_position_servos(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    try:
        assert backend.get_dr_capabilities().supports_actuator_gain_masks
        gain_before, bias_before = _actuator_tables(backend)
        kp = np.array([[11.0, 12.0, 13.0, 14.0], [21.0, 22.0, 23.0, 24.0]])
        _reset(backend, kp=kp)
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        positions = np.array([False, True, False, True])
        expected_gain[:, positions, 0] = kp[:, positions]
        expected_bias[:, positions, 1] = -kp[:, positions]
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


def test_mixed_model_kd_updates_position_and_velocity_without_retargeting(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path)
    try:
        gain_before, bias_before = _actuator_tables(backend)
        kd = np.array([[6.0, 7.0, 8.0, 9.0], [10.0, 11.0, 12.0, 13.0]])
        _reset(backend, kd=kd)
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        servos = np.array([True, True, False, True])
        expected_gain[:, 0, 0] = kd[:, 0]
        expected_bias[:, servos, 2] = -kd[:, servos]
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)

        backend._host_step(np.array([[2.0, 0.0, 0.0, 0.0]]), nsteps=1500)
        velocity = backend._host_get_state(("qvel",))["qvel"][0, 0]
        np.testing.assert_allclose(velocity, 2.0, rtol=0.0, atol=1e-6)
    finally:
        backend.close()


def test_independent_masks_preserve_unselected_columns_across_resets(tmp_path: Path) -> None:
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
            _reset(backend, kp=kp, kp_mask=kp_mask, kd=kd, kd_mask=kd_mask)
            expected_gain[:, 1, 0] = kp[:, 1]
            expected_bias[:, 1, 1] = -kp[:, 1]
            expected_gain[:, 0, 0] = kd[:, 0]
            expected_bias[:, [0, 3], 2] = -kd[:, [0, 3]]
            gain_after, bias_after = _actuator_tables(backend)
            np.testing.assert_array_equal(gain_after, expected_gain)
            np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


def test_mask_reset_preserves_independent_actuator_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _make_backend(tmp_path)
    try:
        expected_gain, expected_bias = _actuator_tables(backend)
        qpos, qvel = _full_state(backend)
        reset_mask = torch.tensor([True, False])
        kp = torch.tensor([[31.0, 32.0, 33.0, 34.0], [41.0, 42.0, 43.0, 44.0]])
        kd = torch.tensor([[15.0, 16.0, 17.0, 18.0], [19.0, 20.0, 21.0, 22.0]])
        kp_mask = torch.tensor([False, True, False, False])
        kd_mask = torch.tensor([True, False, False, True])
        observed = {}
        original = backend._host_set_state

        def capture(rows, positions, velocities, randomization=None):
            observed["payload"] = randomization
            return original(rows, positions, velocities, randomization)

        monkeypatch.setattr(backend, "_host_set_state", capture)
        backend.set_state_tensor_mask(
            reset_mask,
            qpos,
            qvel,
            TensorResetRandomizationPayload(
                kp=kp,
                kp_mask=kp_mask,
                kd=kd,
                kd_mask=kd_mask,
            ),
        )

        selected = observed["payload"]
        assert selected.kp.shape == (1, 4)
        assert selected.kd.shape == (1, 4)
        assert selected.kp_mask is kp_mask
        assert selected.kd_mask is kd_mask
        assert selected.kp_mask.device == reset_mask.device
        assert selected.kd_mask.device == reset_mask.device
        expected_gain[0, 1, 0] = kp[0, 1]
        expected_bias[0, 1, 1] = -kp[0, 1]
        expected_gain[0, 0, 0] = kd[0, 0]
        expected_bias[0, [0, 3], 2] = -kd[0, [0, 3]]
        gain_after, bias_after = _actuator_tables(backend)
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


def test_all_false_reset_mask_preserves_state_and_mixed_servo_gains(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    try:
        qpos, qvel = _full_state(backend)
        state_before = backend._host_get_state(("qpos", "qvel"))
        tables_before = _actuator_tables(backend)
        backend.set_state_tensor_mask(
            torch.zeros(backend.num_envs, dtype=torch.bool),
            qpos + 0.25,
            qvel + 0.5,
            TensorResetRandomizationPayload(
                kp=torch.full((backend.num_envs, 4), 30.0),
                kp_mask=torch.tensor([False, True, False, False]),
                kd=torch.full((backend.num_envs, 4), 3.0),
                kd_mask=torch.tensor([True, False, False, True]),
            ),
        )
        state_after = backend._host_get_state(("qpos", "qvel"))
        np.testing.assert_array_equal(state_after["qpos"], state_before["qpos"])
        np.testing.assert_array_equal(state_after["qvel"], state_before["qvel"])
        tables_after = _actuator_tables(backend)
        np.testing.assert_array_equal(tables_after[0], tables_before[0])
        np.testing.assert_array_equal(tables_after[1], tables_before[1])
    finally:
        backend.close()


@pytest.mark.parametrize("mask_commit", [False, True])
def test_packed_commit_keeps_native_and_baseline_on_same_actuator_columns(
    tmp_path: Path, mask_commit: bool
) -> None:
    backend = _make_backend(tmp_path)
    try:
        transaction = backend.bind_packed_reset(device="cpu")
        transaction.set_state_default(
            torch.as_tensor(backend.get_default_qpos(), dtype=torch.float32),
            torch.as_tensor(backend.get_init_qvel(), dtype=torch.float32),
        )
        rows = torch.tensor([0], dtype=torch.int64)
        reset_mask = torch.tensor([True, False])
        expected = _actuator_tables(backend)[0][:, :, 0].copy()
        expected[0, [1, 3]] = 60.0
        if mask_commit:
            transaction.write_model_field_mask(
                "kp", reset_mask, torch.full((backend.num_envs, 4), 60.0)
            )
            transaction.commit_mask(reset_mask)
        else:
            transaction.write_model_field("kp", rows, torch.full((1, 4), 60.0))
            transaction.commit(rows)

        np.testing.assert_array_equal(transaction.baseline("kp").numpy(), expected)
        np.testing.assert_array_equal(_actuator_tables(backend)[0][:, :, 0], expected)
        np.testing.assert_array_equal(backend.get_reset_term_default("kp"), expected)

        transaction.write_model_field(
            "kp",
            rows,
            torch.tensor([[90.0]]),
            columns=torch.tensor([1], dtype=torch.int64),
        )
        transaction.commit(rows)
        expected[0, 1] = 90.0
        np.testing.assert_array_equal(transaction.baseline("kp").numpy(), expected)
        np.testing.assert_array_equal(_actuator_tables(backend)[0][:, :, 0], expected)
    finally:
        backend.close()


@pytest.mark.parametrize(("term", "actuator_id"), (("kp", 2), ("kd", 2), ("kp", 0)))
def test_explicit_incompatible_selection_fails_without_writes(
    tmp_path: Path, term: str, actuator_id: int
) -> None:
    backend = _make_backend(tmp_path)
    try:
        before = _actuator_tables(backend)
        selection = np.zeros(4, dtype=bool)
        selection[actuator_id] = True
        fields = {term: np.ones((2, 4)), f"{term}_mask": selection}
        with pytest.raises(ValueError, match=f"reset {term}.*unsupported|reset {term}.*not"):
            _reset(backend, **fields)
        np.testing.assert_array_equal(_actuator_tables(backend)[0], before[0])
        np.testing.assert_array_equal(_actuator_tables(backend)[1], before[1])
    finally:
        backend.close()


def test_position_target_assertion_rejects_velocity_and_motor(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    try:
        _assert_position_actuator_targets(backend.model, np.array([1, 3]))
        for actuator_id in (0, 2):
            with pytest.raises(ValueError, match="non-position"):
                _assert_position_actuator_targets(backend.model, np.array([actuator_id]))
        with pytest.raises(ValueError, match="base_velocity"):
            _assert_position_actuator_targets(backend.model)
    finally:
        backend.close()


def test_position_only_existing_model_writes_every_column_bit_for_bit(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, POSITION_MODEL)
    try:
        gain_before, bias_before = _actuator_tables(backend)
        kp = np.array([[51.0, 52.0], [61.0, 62.0]])
        kd = np.array([[5.0, 6.0], [7.0, 8.0]])
        _reset(backend, kp=kp, kd=kd)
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


ZERO_GAIN_MODEL = """<mujoco model='reset-zero-gain-actuators'>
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


def test_zero_gain_actuators_are_not_velocity_servos(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, ZERO_GAIN_MODEL)
    try:
        gain_before, bias_before = _actuator_tables(backend)
        _reset(backend, kd=np.full((2, 3), 7.0, dtype=np.float32))
        gain_after, bias_after = _actuator_tables(backend)
        expected_gain = gain_before.copy()
        expected_bias = bias_before.copy()
        expected_bias[:, 2, 2] = -7.0
        np.testing.assert_array_equal(gain_after, expected_gain)
        np.testing.assert_array_equal(bias_after, expected_bias)
    finally:
        backend.close()


@pytest.mark.parametrize("actuator_id", [0, 1])
def test_zero_gain_actuator_selection_fails_closed(tmp_path: Path, actuator_id: int) -> None:
    backend = _make_backend(tmp_path, ZERO_GAIN_MODEL)
    try:
        before = _actuator_tables(backend)
        selection = np.zeros(3, dtype=bool)
        selection[actuator_id] = True
        with pytest.raises(ValueError, match="kd"):
            _reset(
                backend,
                kd=np.full((2, 3), 7.0, dtype=np.float32),
                kd_mask=selection,
            )
        np.testing.assert_array_equal(_actuator_tables(backend)[0], before[0])
        np.testing.assert_array_equal(_actuator_tables(backend)[1], before[1])
    finally:
        backend.close()
