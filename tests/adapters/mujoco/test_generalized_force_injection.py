"""MuJoCo CPU persistent generalized-force injection tests (#581)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mjbatch")
torch = pytest.importorskip("torch")

# ruff: noqa: E402
import mujoco

from unisim import MuJoCoBackend
from unisim.scene import SceneCfg

_DT = 0.005
_NUM_ENVS = 2
_FREE_BODY_MODEL = """
<mujoco model="unisim-mujoco-free-force">
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="root" pos="0.2 -0.1 0.3"
          quat="0.18257418583505536 0.3651483716701107 0.5477225575051661 0.7302967433402214">
      <freejoint name="root_joint"/>
      <inertial pos="0.03 -0.02 0.04" mass="2" diaginertia="0.02 0.03 0.04"/>
      <geom name="root_geom" type="sphere" size="0.05" mass="0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
_SLIDER_MODEL = f"""
<mujoco model="unisim-mujoco-slider-force">
  <option timestep="{_DT}" gravity="0 0 0"/>
  <worldbody>
    <body name="slider">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="2" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""
_ADDITIVE_MODEL = """
<mujoco model="unisim-mujoco-additive-force">
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="root" quat="0.182574186 0.365148372 0.547722558 0.730296743">
      <freejoint name="root_joint"/>
      <inertial pos="0.03 -0.02 0.04" mass="2" diaginertia="0.02 0.03 0.04"/>
      <geom name="root_geom" type="sphere" size="0.05" mass="0" contype="0" conaffinity="0"/>
      <body name="arm" pos="0.08 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.002 0.003 0.004"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="hinge_motor" joint="hinge" gear="2"/></actuator>
</mujoco>
"""
_MULTI_ROOT_MODEL = """
<mujoco model="unisim-mujoco-multiple-free-force">
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="left" pos="-0.4 0 0">
      <freejoint name="left_root"/>
      <inertial pos="0.02 0 0.01" mass="1" diaginertia="0.01 0.02 0.03"/>
    </body>
    <body name="right" pos="0.4 0 0" quat="0.5 0.5 -0.5 0.5">
      <freejoint name="right_root"/>
      <inertial pos="-0.01 0.03 0.02" mass="1.5" diaginertia="0.02 0.04 0.03"/>
    </body>
    <body name="object" pos="0 0.5 0" quat="0.182574186 0.365148372 0.547722558 0.730296743">
      <freejoint name="object_root"/>
      <inertial pos="0.01 -0.02 0.03" mass="0.8" diaginertia="0.01 0.01 0.02"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write_model(tmp_path: Path, xml: str, name: str = "model.xml") -> str:
    path = tmp_path / name
    path.write_text(xml, encoding="utf-8")
    return str(path)


def _backend(tmp_path: Path, xml: str, *, num_envs: int = _NUM_ENVS) -> MuJoCoBackend:
    backend = MuJoCoBackend(
        SceneCfg(model_file=_write_model(tmp_path, xml)), num_envs=num_envs, sim_dt=_DT
    )
    backend.materialize()
    return backend


def _native_model(tmp_path: Path, xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(_write_model(tmp_path, xml, "native.xml"))


def _ctrl(backend: MuJoCoBackend, value: float = 0.0) -> torch.Tensor:
    return torch.full(
        (backend.num_envs, backend.num_actuators), value, dtype=torch.float32
    )


def _force_table(backend: MuJoCoBackend) -> torch.Tensor:
    return torch.zeros(
        (backend.num_envs, backend.get_public_state_widths().nv), dtype=torch.float32
    )


def _native_data(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    *,
    ctrl: np.ndarray | None = None,
    joint_f: np.ndarray | None = None,
    xfrc: np.ndarray | None = None,
) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    if ctrl is not None:
        data.ctrl[:] = ctrl
    if joint_f is not None:
        data.qfrc_applied[:] = joint_f
    if xfrc is not None:
        data.xfrc_applied[:] = xfrc
    return data


def test_free_root_force_is_dual_to_public_qvel(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _FREE_BODY_MODEL)
    try:
        assert backend.get_tensor_capabilities().generalized_force_injection
        joint_f = _force_table(backend)
        joint_f[:, :6] = torch.tensor(
            [[1.2, -0.7, 0.4, 0.15, -0.1, 0.2], [-0.3, 0.8, 0.5, -0.2, 0.25, 0.1]]
        )
        initial_qpos = backend.get_state_views("qpos")["qpos"].numpy()
        model = _native_model(tmp_path, _FREE_BODY_MODEL)
        expected = []
        for row in range(_NUM_ENVS):
            data = _native_data(
                model, initial_qpos[row], np.zeros(6), joint_f=joint_f[row].numpy()
            )
            mujoco.mj_forward(model, data)
            expected.append(data.qacc.copy() * _DT)
        backend.set_generalized_force_tensor(joint_f=joint_f)
        backend.step_tensor(_ctrl(backend))
        actual = backend.get_state_views("qvel")["qvel"].numpy()
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        np.testing.assert_array_equal(backend._entity_qfrc_view, joint_f.numpy())
    finally:
        backend.close()


def test_injection_persists_overwrites_and_clears(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _SLIDER_MODEL)
    try:
        joint_f = _force_table(backend)
        joint_f[:] = 0.4
        backend.set_generalized_force_tensor(joint_f=joint_f)
        backend.step_tensor(_ctrl(backend), nsteps=3)
        backend.step_tensor(_ctrl(backend), nsteps=2)
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(), 0.005, rtol=2e-5, atol=1e-7
        )

        joint_f = torch.full_like(joint_f, 0.2)
        backend.set_generalized_force_tensor(joint_f=joint_f)
        backend.step_tensor(_ctrl(backend))
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(), 0.0055, rtol=2e-5, atol=1e-7
        )

        backend.set_generalized_force_tensor(joint_f=torch.zeros_like(joint_f))
        state = backend.get_state_views(("qpos", "qvel"))
        backend.set_state_tensor(
            torch.arange(_NUM_ENVS, dtype=torch.int64),
            state["qpos"],
            torch.zeros_like(state["qvel"]),
        )
        backend.step_tensor(_ctrl(backend), nsteps=3)
        np.testing.assert_array_equal(backend.get_state_views("qvel")["qvel"].numpy(), 0.0)
    finally:
        backend.close()


def test_tensor_and_host_selected_reset_preserve_force_and_other_rows(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _SLIDER_MODEL)
    try:
        joint_f = _force_table(backend)
        joint_f[:, 0] = torch.tensor([0.2, 0.4])
        backend.set_generalized_force_tensor(joint_f=joint_f)
        backend.step_tensor(_ctrl(backend))
        increments = joint_f.numpy() / 2.0 * _DT
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(), increments, atol=1e-7
        )

        state = backend.get_state_views(("qpos", "qvel"))
        untouched_qpos = state["qpos"][1].clone()
        backend.set_state_tensor(
            torch.tensor([0], dtype=torch.int64),
            state["qpos"][:1],
            torch.zeros_like(state["qvel"][:1]),
        )
        np.testing.assert_array_equal(backend._entity_qfrc_view, joint_f.numpy())
        torch.testing.assert_close(backend.get_state_views("qpos")["qpos"][1], untouched_qpos)
        backend.step_tensor(_ctrl(backend))
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(),
            np.array([increments[0], 2 * increments[1]]),
            atol=1e-7,
        )

        untouched_qvel = backend.get_state_views("qvel")["qvel"][1].clone()
        backend._host_reset(np.array([0], dtype=np.int32))
        np.testing.assert_array_equal(backend._entity_qfrc_view, joint_f.numpy())
        torch.testing.assert_close(backend.get_state_views("qvel")["qvel"][1], untouched_qvel)
        backend.step_tensor(_ctrl(backend))
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(),
            np.array([increments[0], 3 * increments[1]]),
            atol=1e-7,
        )
    finally:
        backend.close()


def test_ctrl_joint_force_and_interval_wrench_are_additive(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _ADDITIVE_MODEL)
    try:
        joint_f = _force_table(backend)
        joint_f[:, :7] = torch.tensor(
            [[0.8, -0.4, 0.3, 0.12, -0.08, 0.06, 0.05]] * _NUM_ENVS
        )
        ctrl_values = np.full((_NUM_ENVS, 1), 0.07, dtype=np.float32)
        interval_force = np.array([[[0.2, 0.1, -0.05]]] * _NUM_ENVS)
        interval_torque = np.array([[[0.03, -0.02, 0.01]]] * _NUM_ENVS)
        root_id = int(backend.get_body_ids(["root"])[0])
        backend.set_generalized_force_tensor(joint_f=joint_f)
        backend.apply_body_force(
            np.array([root_id], dtype=np.int32), interval_force, torque=interval_torque
        )
        initial = backend.get_state_views(("qpos", "qvel"))
        model = _native_model(tmp_path, _ADDITIVE_MODEL)
        native = []
        for row in range(_NUM_ENVS):
            xfrc = np.zeros((model.nbody, 6))
            xfrc[root_id, :3] = interval_force[row, 0]
            xfrc[root_id, 3:] = interval_torque[row, 0]
            native.append(
                _native_data(
                    model,
                    initial["qpos"][row].numpy(),
                    initial["qvel"][row].numpy(),
                    ctrl=ctrl_values[row],
                    joint_f=joint_f[row].numpy(),
                    xfrc=xfrc,
                )
            )
        backend.step_tensor(_ctrl(backend, 0.07), nsteps=2)
        for data in native:
            mujoco.mj_step(model, data, nstep=2)
        actual = backend.get_state_views(("qpos", "qvel"))
        for name in ("qpos", "qvel"):
            np.testing.assert_allclose(
                actual[name].numpy(),
                np.stack([getattr(data, name) for data in native]),
                rtol=4e-5,
                atol=4e-6,
            )
        np.testing.assert_array_equal(backend._pending_xfrc_applied, 0.0)
        np.testing.assert_array_equal(backend._entity_qfrc_view, joint_f.numpy())

        backend.step_tensor(_ctrl(backend, 0.07))
        np.testing.assert_array_equal(backend._xfrc_view, 0.0)
        for data in native:
            data.xfrc_applied.fill(0.0)
            mujoco.mj_step(model, data)
        actual = backend.get_state_views(("qpos", "qvel"))
        for name in ("qpos", "qvel"):
            np.testing.assert_allclose(
                actual[name].numpy(),
                np.stack([getattr(data, name) for data in native]),
                rtol=4e-5,
                atol=4e-6,
            )
    finally:
        backend.close()


def test_multiple_free_roots_have_independent_columns(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _MULTI_ROOT_MODEL)
    try:
        joint_f = _force_table(backend)
        blocks = torch.tensor(
            [
                [0.3, -0.2, 0.1, 0.04, 0.02, -0.01],
                [-0.5, 0.4, 0.2, -0.03, 0.05, 0.02],
                [0.7, 0.1, -0.4, 0.01, -0.04, 0.03],
            ]
        )
        for root in range(3):
            joint_f[:, root * 6 : (root + 1) * 6] = blocks[root] * (root + 1)
        backend.set_generalized_force_tensor(joint_f=joint_f)
        initial_qpos = backend.get_state_views("qpos")["qpos"].numpy()
        model = _native_model(tmp_path, _MULTI_ROOT_MODEL)
        expected = []
        for row in range(_NUM_ENVS):
            data = _native_data(
                model, initial_qpos[row], np.zeros(model.nv), joint_f=joint_f[row].numpy()
            )
            mujoco.mj_forward(model, data)
            expected.append(data.qacc.copy() * _DT)
        backend.step_tensor(_ctrl(backend))
        np.testing.assert_allclose(
            backend.get_state_views("qvel")["qvel"].numpy(),
            expected,
            rtol=4e-5,
            atol=4e-6,
        )
        np.testing.assert_array_equal(backend._entity_qfrc_view, joint_f.numpy())
    finally:
        backend.close()


def test_validation_fails_closed_without_partial_write(tmp_path: Path) -> None:
    backend = _backend(tmp_path, _SLIDER_MODEL)
    try:
        valid = _force_table(backend)
        valid[:] = 0.25
        backend.set_generalized_force_tensor(joint_f=valid)
        with pytest.raises(ValueError, match="requires joint_f or body_f"):
            backend.set_generalized_force_tensor()
        with pytest.raises(NotImplementedError, match="joint_f only"):
            backend.set_generalized_force_tensor(joint_f=valid, body_f=torch.zeros(2, 1, 6))
        with pytest.raises(TypeError, match="torch.Tensor"):
            backend.set_generalized_force_tensor(joint_f=np.zeros((2, 1), dtype=np.float32))
        with pytest.raises(ValueError, match="shape"):
            backend.set_generalized_force_tensor(joint_f=torch.zeros((2, 2)))
        with pytest.raises(TypeError, match="contiguous float32"):
            backend.set_generalized_force_tensor(joint_f=valid.double())
        with pytest.raises(TypeError, match="contiguous float32"):
            backend.set_generalized_force_tensor(joint_f=torch.zeros((2, 2))[:, :1])
        with pytest.raises(ValueError, match="finite"):
            invalid = valid.clone()
            invalid[0, 0] = float("nan")
            backend.set_generalized_force_tensor(joint_f=invalid)
        np.testing.assert_array_equal(backend._persistent_joint_f, valid.numpy())
        np.testing.assert_array_equal(backend._entity_qfrc_view, valid.numpy())
    finally:
        backend.close()


def test_no_injection_preserves_native_step_and_reset_results_bitwise(tmp_path: Path) -> None:
    backend = MuJoCoBackend(
        SceneCfg(model_file=_write_model(tmp_path, _ADDITIVE_MODEL)),
        num_envs=_NUM_ENVS,
        sim_dt=_DT,
        np_dtype=np.float64,
    )
    backend.materialize()
    try:
        initial = backend.get_state_views(("qpos", "qvel"))
        initial_qpos = initial["qpos"].numpy()
        initial_qvel = initial["qvel"].numpy()
        model = backend._model
        native = [
            _native_data(model, initial_qpos[row], initial_qvel[row])
            for row in range(_NUM_ENVS)
        ]
        for ctrl_value, nsteps in ((0.03, 2), (-0.02, 3)):
            backend._host_step(np.full((_NUM_ENVS, 1), ctrl_value), nsteps=nsteps)
            for data in native:
                data.ctrl[:] = ctrl_value
                mujoco.mj_step(model, data, nstep=nsteps)
            actual = backend.get_state_views(("qpos", "qvel"))
            for name in ("qpos", "qvel"):
                np.testing.assert_array_equal(
                    actual[name].numpy(),
                    np.stack([getattr(data, name) for data in native]),
                )

        backend._host_reset(np.array([0], dtype=np.int32))
        native[0] = mujoco.MjData(model)
        backend._host_step(np.zeros((_NUM_ENVS, 1)), nsteps=2)
        for data in native:
            data.ctrl.fill(0.0)
            mujoco.mj_step(model, data, nstep=2)
        actual = backend.get_state_views(("qpos", "qvel"))
        for name in ("qpos", "qvel"):
            np.testing.assert_array_equal(
                actual[name].numpy(),
                np.stack([getattr(data, name) for data in native]),
            )
    finally:
        backend.close()
