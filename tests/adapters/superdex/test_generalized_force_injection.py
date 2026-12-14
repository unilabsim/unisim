from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.superdex.backend import SuperDexBackend
from unisim.backend.superdex.tensor import tensor_capabilities
from unisim.utils.math import np_quat_from_angle_axis


class _BatchExecutor:
    def __init__(self) -> None:
        self.calls: list[np.ndarray] = []

    def step(self, dt, forces, *args) -> None:
        del dt
        self.calls.append(forces.copy())
        args[4].fill(0)

    def step_control(self, *args) -> None:
        del args
        raise AssertionError("persistent joint_f must use the convertible substep path")


class _Link:
    def __init__(self, nv: int) -> None:
        self.jacobian = np.zeros((6, nv), dtype=np.float64)
        self.jacobian[:6, :6] = np.eye(6)

    def get_articulated_jacobian(self) -> np.ndarray:
        return self.jacobian


def _whole_backend() -> SuperDexBackend:
    backend = SuperDexBackend.__new__(SuperDexBackend)
    backend._plan = SimpleNamespace(
        nq=8,
        nv=7,
        floating=True,
        actor_plans=(),
        body_link_indices=np.asarray((-1, 0), dtype=np.int32),
        actuator_names=("motor",),
        actuator_qpos_indices=np.asarray((7,), dtype=np.int32),
        actuator_qvel_indices=np.asarray((6,), dtype=np.int32),
        actuator_ctrl_ranges=np.asarray(((-10.0, 10.0),)),
        actuator_kp=np.zeros(1),
        actuator_kd=np.zeros(1),
        actuator_gear=np.ones(1),
        actuator_force_ranges=None,
    )
    backend._num_envs = 2
    backend._dtype = np.dtype(np.float64)
    backend._pid = os.getpid()
    backend._closed = False
    backend._entity_faulted = False
    backend._execution_mode = "batch"
    backend._pre_step_control_fn = None
    backend._dt = 0.002
    backend._qpos = np.zeros((2, 8))
    backend._qpos[:, 3] = 1.0
    backend._qvel = np.zeros((2, 7))
    backend._persistent_joint_f = np.zeros((2, 7))
    backend._native_q = np.zeros((2, 7))
    backend._native_v = np.zeros((2, 7))
    backend._batch_forces = np.zeros((2, 7))
    backend._pending_wrench = np.zeros((2, 2, 6))
    backend._ctrl = np.zeros((2, 1))
    backend._batch_ctrl = np.zeros((2, 1))
    backend._env_ids = np.arange(2, dtype=np.intp)
    backend._all_dofs = np.arange(7, dtype=np.int32)
    backend._native_link_state = np.zeros((2, 0, 16))
    backend._native_contact = np.zeros((2, 0, 3))
    backend._native_diverged = np.zeros(2, dtype=np.uint8)
    backend._links = [[_Link(7)], [_Link(7)]]
    backend._batch_executor = _BatchExecutor()
    backend._default_qpos = backend._qpos.copy()
    backend._refresh = lambda *args, **kwargs: None
    backend._reject_if_debugger_attached = lambda: None
    return backend


def test_free_root_force_converts_body_torque_to_world() -> None:
    backend = _whole_backend()
    backend._qpos[:, 3:7] = np_quat_from_angle_axis(
        np.asarray(np.pi / 2), np.asarray((0.0, 0.0, 1.0))
    )
    backend._persistent_joint_f[:] = (1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.25)

    native = backend._persistent_joint_f_native()

    np.testing.assert_allclose(native[:, :3], np.tile((1.0, 2.0, 3.0), (2, 1)))
    np.testing.assert_allclose(
        native[:, 3:6], np.tile((-1.0, 0.0, 0.0), (2, 1)), atol=1e-7
    )
    np.testing.assert_allclose(native[:, 6], np.full(2, 0.25))


def test_portable_multiple_free_roots_have_independent_mappings() -> None:
    backend = SuperDexBackend.__new__(SuperDexBackend)
    actors = tuple(
        SimpleNamespace(
            physical_kinematic=False,
            floating=True,
            native_order_qpos_indices=np.arange(7 * index, 7 * index + 7),
            native_order_qvel_indices=np.arange(7 * index, 7 * index + 7),
            native_qvel_indices=np.arange(7 * index, 7 * index + 7),
        )
        for index in range(2)
    )
    backend._plan = SimpleNamespace(actor_plans=actors)
    backend._batch_forces = np.zeros((1, 14))
    backend._persistent_joint_f = np.zeros((1, 14))
    backend._persistent_joint_f[0, :7] = (1, 2, 3, 0, 1, 0, 0.5)
    backend._persistent_joint_f[0, 7:] = (4, 5, 6, 1, 0, 0, -0.5)
    backend._qpos = np.zeros((1, 14))
    backend._qpos[0, 3:7] = np_quat_from_angle_axis(
        np.asarray(np.pi / 2), np.asarray((0.0, 0.0, 1.0))
    )
    backend._qpos[0, 10:14] = np_quat_from_angle_axis(
        np.asarray(np.pi / 2), np.asarray((1.0, 0.0, 0.0))
    )

    native = backend._persistent_joint_f_native()

    np.testing.assert_allclose(native[0, :3], (1, 2, 3))
    np.testing.assert_allclose(native[0, 3:6], (-1, 0, 0), atol=1e-7)
    np.testing.assert_allclose(native[0, 6], 0.5)
    np.testing.assert_allclose(native[0, 7:10], (4, 5, 6))
    np.testing.assert_allclose(native[0, 10:13], (1, 0, 0), atol=1e-7)
    np.testing.assert_allclose(native[0, 13], -0.5)


def test_joint_f_persists_and_adds_to_ctrl_and_interval_wrench() -> None:
    backend = _whole_backend()
    backend._persistent_joint_f[:] = (1, 0, 0, 0, 1, 0, 0.5)
    backend._pending_wrench[:, 1] = (0, 2, 0, 0, 0, 3)
    ctrl = np.asarray(((2.0,), (3.0,)))

    backend._host_step(ctrl, nsteps=2)

    executor = backend._batch_executor
    assert isinstance(executor, _BatchExecutor)
    assert len(executor.calls) == 2
    expected = np.tile(np.asarray((1, 2, 0, 0, 1, 3, 0.5)), (2, 1))
    expected[:, 6] += ctrl[:, 0]
    for actual in executor.calls:
        np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(backend._persistent_joint_f[0], (1, 0, 0, 0, 1, 0, 0.5))
    assert not backend._pending_wrench.any()

    before = backend._persistent_joint_f.copy()
    backend._host_set_state = lambda *args: None
    backend._host_reset(np.asarray((0,), dtype=np.intp))
    np.testing.assert_array_equal(backend._persistent_joint_f, before)


def test_native_free_root_matches_mujoco_and_survives_reset(tmp_path) -> None:
    """Compare three 2 ms steps and reset replay with 1e-4 absolute tolerance."""
    pytest.importorskip("superdex.physics")
    mujoco = pytest.importorskip("mujoco")
    from unisim import create_backend
    from unisim.scene import SceneCfg

    path = tmp_path / "joint_f.xml"
    path.write_text(
        """<mujoco model="superdex_joint_f">
          <option gravity="0 0 0" timestep=".002"/>
          <worldbody>
            <body name="root" quat=".8 .1 -.2 .3">
              <freejoint name="root_free"/>
              <inertial mass="2" pos=".1 .2 .3" diaginertia=".2 .3 .4"/>
              <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
              <body name="wrist" pos="0 0 .2">
                <joint name="hinge" axis="0 1 0"/>
                <inertial mass=".2" pos="0 0 .05" diaginertia=".01 .02 .03"/>
                <geom type="sphere" size=".03" contype="0" conaffinity="0"/>
              </body>
            </body>
          </worldbody>
          <actuator><motor name="motor" joint="hinge" gear="2"/></actuator>
        </mujoco>""",
        encoding="utf-8",
    )
    backend = create_backend("superdex", SceneCfg(str(path)), 1, 0.002)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    joint_f = np.asarray((1.2, -0.7, 0.4, 0.2, -0.1, 0.3, 0.05))
    ctrl = np.asarray(((0.2,),))
    interval_force = np.asarray((0.15, -0.2, 0.35))
    interval_torque = np.asarray((-0.1, 0.05, 0.2))
    try:
        assert backend.get_tensor_capabilities().generalized_force_injection
        backend._persistent_joint_f[:] = joint_f
        backend.apply_body_force(
            np.asarray((1,), dtype=np.int32),
            interval_force.reshape(1, 1, 3),
            torque=interval_torque.reshape(1, 1, 3),
        )
        for _ in range(3):
            data.ctrl[:] = ctrl[0]
            data.qfrc_applied[:] = joint_f
            data.xfrc_applied[1, :3] = interval_force
            data.xfrc_applied[1, 3:] = interval_torque
            mujoco.mj_step(model, data)
        backend._host_step(ctrl, nsteps=3)
        state = backend._host_get_state()
        np.testing.assert_allclose(state["qvel"][0], data.qvel, atol=1e-4, rtol=0)
        np.testing.assert_allclose(state["qpos"][0], data.qpos, atol=1e-4, rtol=0)

        mujoco.mj_resetData(model, data)
        backend._host_reset(np.asarray((0,), dtype=np.int32))
        np.testing.assert_allclose(backend._persistent_joint_f[0], joint_f)
        data.ctrl[:] = ctrl[0]
        data.qfrc_applied[:] = joint_f
        backend._host_step(ctrl)
        mujoco.mj_step(model, data)
        state = backend._host_get_state()
        np.testing.assert_allclose(state["qvel"][0], data.qvel, atol=1e-4, rtol=0)
        np.testing.assert_allclose(state["qpos"][0], data.qpos, atol=1e-4, rtol=0)
    finally:
        backend.close()


def test_native_portable_two_free_roots_match_independent_backends(tmp_path) -> None:
    pytest.importorskip("superdex.physics")
    pytest.importorskip("mujoco")
    from unisim import create_backend
    from unisim.dr.types import ModelSourceDescriptor
    from unisim.scene import SceneCfg
    from unisim.scene.entities import SceneEntitySpec

    sources = []
    for name, quat in (("left", ".8 .1 -.2 .3"), ("right", ".9 -.2 .1 .2")):
        path = tmp_path / f"{name}.xml"
        path.write_text(
            f"""<mujoco>
              <option gravity="0 0 0" timestep=".002"/>
              <worldbody><body name="{name}" quat="{quat}">
                <freejoint name="root"/>
                <inertial mass="2" pos=".1 .2 .3" diaginertia=".2 .3 .4"/>
                <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
              </body></worldbody>
            </mujoco>""",
            encoding="utf-8",
        )
        sources.append(path)
    multi = create_backend(
        "superdex",
        SceneCfg(
            entity_assets=tuple(
                SceneEntitySpec(name, ModelSourceDescriptor(str(source)), root_mode="floating")
                for name, source in zip(("left", "right"), sources, strict=True)
            )
        ),
        1,
        0.002,
    )
    singles = [create_backend("superdex", SceneCfg(str(path)), 1, 0.002) for path in sources]
    left_f = np.asarray((1.2, -0.7, 0.4, 0.2, -0.1, 0.3))
    right_f = np.asarray((-0.4, 0.8, 0.3, -0.2, 0.25, 0.15))
    try:
        initial_qpos = np.concatenate([backend._qpos for backend in singles], axis=1)
        multi._host_set_state(
            np.asarray((0,), dtype=np.int32),
            initial_qpos,
            np.zeros((1, 12), dtype=initial_qpos.dtype),
        )
        multi._persistent_joint_f[0, :6] = left_f
        multi._persistent_joint_f[0, 6:12] = right_f
        for backend, joint_f in zip(singles, (left_f, right_f), strict=True):
            backend._persistent_joint_f[:] = joint_f
        for _ in range(2):
            multi._host_step(np.zeros((1, 0)))
            for backend in singles:
                backend._host_step(np.zeros((1, 0)))
        state = multi._host_get_state()["qvel"][0]
        np.testing.assert_allclose(state[:6], singles[0]._qvel[0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(state[6:12], singles[1]._qvel[0], atol=1e-5, rtol=0)

        multi._host_reset(np.asarray((0,), dtype=np.int32))
        np.testing.assert_allclose(multi._persistent_joint_f[0, :6], left_f)
        np.testing.assert_allclose(multi._persistent_joint_f[0, 6:12], right_f)
    finally:
        multi.close()
        for backend in singles:
            backend.close()


def test_generalized_force_capability_and_public_validation() -> None:
    torch = pytest.importorskip("torch")
    backend = _whole_backend()
    backend._variant_assignment = None
    assert tensor_capabilities(backend).generalized_force_injection

    joint_f = torch.arange(14, dtype=torch.float32).reshape(2, 7) / 10
    backend.set_generalized_force_tensor(joint_f=joint_f)
    np.testing.assert_allclose(backend._persistent_joint_f, joint_f.numpy())
    before = backend._persistent_joint_f.copy()
    with pytest.raises(ValueError, match="shape"):
        backend.set_generalized_force_tensor(joint_f=joint_f[:, :1])
    with pytest.raises(TypeError, match="contiguous float32"):
        backend.set_generalized_force_tensor(joint_f=joint_f.double())
    with pytest.raises(NotImplementedError, match="joint_f only"):
        backend.set_generalized_force_tensor(body_f=torch.zeros((2, 1, 6)))
    with pytest.raises(ValueError, match="requires joint_f"):
        backend.set_generalized_force_tensor()
    nonfinite = joint_f.clone()
    nonfinite[0, 0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        backend.set_generalized_force_tensor(joint_f=nonfinite)
    np.testing.assert_array_equal(backend._persistent_joint_f, before)

    backend.set_generalized_force_tensor(joint_f=torch.zeros_like(joint_f))
    assert not backend._persistent_joint_f.any()
