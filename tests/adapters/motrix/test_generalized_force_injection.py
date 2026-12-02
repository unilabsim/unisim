from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unisim import MotrixBackend, SupportLevel
from unisim.scene import SceneCfg

pytest.importorskip("motrixsim")
mujoco = pytest.importorskip("mujoco")


_SINGLE_ROOT = """<mujoco model="motrix_joint_f_single">
  <option gravity="0 0 0" timestep=".0001"/>
  <worldbody>
    <body name="root" quat=".8 .1 -.2 .3">
      <freejoint name="root_free"/>
      <inertial mass="2" pos=".1 .2 .3" diaginertia=".2 .3 .4"/>
      <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>"""

_FIXED_BASE = """<mujoco model="motrix_joint_f_fixed">
  <worldbody>
    <body name="root">
      <joint name="hinge" type="hinge"/>
      <geom type="sphere" size=".1"/>
    </body>
  </worldbody>
</mujoco>"""

_MULTI_ROOT = """<mujoco model="motrix_joint_f_multi">
  <option gravity="0 0 0" timestep=".0001"/>
  <worldbody>
    <body name="left" quat=".8 .1 -.2 .3">
      <freejoint name="left_free"/>
      <inertial mass="2" pos=".1 .2 .3" diaginertia=".2 .3 .4"/>
      <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
      <body name="wrist" pos="0 0 .2">
        <joint name="left_hinge" axis="0 1 0"/>
        <inertial mass=".2" pos="0 0 .05" diaginertia=".01 .02 .03"/>
        <geom type="sphere" size=".03" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="right" pos="1 0 0" quat=".9 -.2 .1 .2">
      <freejoint name="right_free"/>
      <inertial mass="1.5" pos="0 0 0" diaginertia=".15 .25 .35"/>
      <geom type="sphere" size=".08" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator><motor name="left_motor" joint="left_hinge" gear="2"/></actuator>
</mujoco>"""


def _write(tmp_path: Path, xml: str) -> Path:
    path = tmp_path / "model.xml"
    path.write_text(xml, encoding="utf-8")
    return path


def _assert_state_close(
    backend: MotrixBackend, data, *, atol: float = 2e-6
) -> None:
    state = backend._host_get_state()
    np.testing.assert_allclose(state["qvel"][0], data.qvel, atol=atol, rtol=0)
    np.testing.assert_allclose(state["qpos"][0], data.qpos, atol=atol, rtol=0)


def test_offset_com_rotated_free_root_matches_mujoco(tmp_path: Path) -> None:
    path = _write(tmp_path, _SINGLE_ROOT)
    backend = MotrixBackend(SceneCfg(str(path)), num_envs=1, sim_dt=0.0001, base_name="root")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    joint_f = np.asarray((1.2, -0.7, 0.4, 0.2, -0.1, 0.3))
    try:
        assert backend.get_tensor_capabilities().generalized_force_injection
        assert (
            backend.get_capabilities().get("tensor.generalized_force_injection").support
            is SupportLevel.EXACT
        )
        backend._persistent_joint_f[:] = joint_f
        data.qfrc_applied[:6] = joint_f
        for _ in range(4):
            backend._host_step(np.zeros((1, 0)))
            mujoco.mj_step(model, data)
            _assert_state_close(backend, data, atol=1e-6)
    finally:
        backend.close()


def test_multi_root_persistence_reset_and_additive_channels(tmp_path: Path) -> None:
    path = _write(tmp_path, _MULTI_ROOT)
    backend = MotrixBackend(SceneCfg(str(path)), num_envs=1, sim_dt=0.0001, base_name="left")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    joint_f = np.zeros(model.nv)
    joint_f[:6] = (1.2, -0.7, 0.4, 0.2, -0.1, 0.3)
    joint_f[7:13] = (-0.4, 0.8, 0.3, -0.2, 0.25, 0.15)
    ctrl = np.asarray(((0.2,),))
    right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right")
    motrix_right = int(backend._model.get_link("right").index)
    interval_force = np.asarray((0.15, -0.2, 0.35))
    interval_torque = np.asarray((-0.1, 0.05, 0.2))
    try:
        backend._persistent_joint_f[:] = joint_f
        backend.apply_body_force(
            np.asarray((motrix_right,), dtype=np.int32),
            interval_force.reshape(1, 1, 3),
            torque=interval_torque.reshape(1, 1, 3),
        )
        for substep in range(3):
            data.ctrl[:] = ctrl[0]
            data.qfrc_applied[:] = joint_f
            data.xfrc_applied[right, :3] = interval_force if substep == 0 else 0
            data.xfrc_applied[right, 3:] = interval_torque if substep == 0 else 0
            mujoco.mj_step(model, data)
        backend._host_step(ctrl, nsteps=3)
        _assert_state_close(backend, data, atol=3e-6)
        np.testing.assert_allclose(backend._persistent_joint_f[0], joint_f)

        mujoco.mj_resetData(model, data)
        backend._host_reset(np.asarray((0,), dtype=np.int32))
        np.testing.assert_allclose(backend._persistent_joint_f[0], joint_f)
        data.ctrl[:] = ctrl[0]
        data.qfrc_applied[:] = joint_f
        backend._host_step(ctrl)
        mujoco.mj_step(model, data)
        _assert_state_close(backend, data, atol=3e-6)

        backend._persistent_joint_f.fill(0)
        data.ctrl[:] = ctrl[0]
        data.qfrc_applied.fill(0)
        backend._host_step(ctrl)
        mujoco.mj_step(model, data)
        _assert_state_close(backend, data, atol=3e-6)
    finally:
        backend.close()


def test_fixed_base_and_missing_link_api_match_instance_capabilities(tmp_path: Path) -> None:
    fixed_path = _write(tmp_path, _FIXED_BASE)
    fixed = MotrixBackend(SceneCfg(str(fixed_path)), num_envs=1, sim_dt=0.0001)
    try:
        assert not fixed.get_tensor_capabilities().generalized_force_injection
        assert (
            fixed.get_capabilities().get("tensor.generalized_force_injection").support
            is SupportLevel.UNSUPPORTED
        )
    finally:
        fixed.close()

    free_path = _write(tmp_path, _SINGLE_ROOT)
    missing_api = MotrixBackend(SceneCfg(str(free_path)), num_envs=1, sim_dt=0.0001)
    try:
        missing_api._supports_generalized_force_injection = False
        assert not missing_api.get_tensor_capabilities().generalized_force_injection
        assert (
            missing_api.get_capabilities().get("tensor.generalized_force_injection").support
            is SupportLevel.UNSUPPORTED
        )
    finally:
        missing_api.close()


def test_public_joint_f_validation_and_clear(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    path = _write(tmp_path, _MULTI_ROOT)
    backend = MotrixBackend(SceneCfg(str(path)), num_envs=1, sim_dt=0.0001, base_name="left")
    try:
        joint_f = torch.zeros((1, 13), dtype=torch.float32)
        joint_f[0, :6] = torch.tensor((1, 2, 3, 0.1, 0.2, 0.3))
        backend.set_generalized_force_tensor(joint_f=joint_f)
        np.testing.assert_allclose(backend._persistent_joint_f, joint_f.numpy())
        before = backend._persistent_joint_f.copy()
        joint_f[0, 6] = 0.1
        with pytest.raises(NotImplementedError, match="only free-root columns"):
            backend.set_generalized_force_tensor(joint_f=joint_f)
        np.testing.assert_array_equal(backend._persistent_joint_f, before)
        joint_f[0, 6] = 0
        with pytest.raises(ValueError, match="shape"):
            backend.set_generalized_force_tensor(joint_f=joint_f[:, :6])
        with pytest.raises(TypeError, match="contiguous float32"):
            backend.set_generalized_force_tensor(joint_f=joint_f.double())
        with pytest.raises(NotImplementedError, match="joint_f only"):
            backend.set_generalized_force_tensor(body_f=torch.zeros((1, 3, 6)))
        with pytest.raises(ValueError, match="requires joint_f"):
            backend.set_generalized_force_tensor()
        backend.set_generalized_force_tensor(joint_f=torch.zeros_like(joint_f))
        assert not backend._persistent_joint_f.any()
    finally:
        backend.close()
