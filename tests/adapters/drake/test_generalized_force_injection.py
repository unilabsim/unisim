from __future__ import annotations

import weakref

import numpy as np
import pytest

from unisim.backend.drake.backend import (
    DrakeBackend,
    _DrakeRuntimeGroup,
    _DrakeUniModelView,
    _runtime_supports_generalized_force,
)
from unisim.backend.drake.tensor import tensor_capabilities
from unisim.utils.math import np_quat_from_angle_axis


class _CapableRuntime:
    def __init__(self, count: int, nq: int, nv: int) -> None:
        self.count = count
        self.nq = nq
        self.nv = nv
        self.state = np.zeros((count, 1 + nq + nv))
        self.state[:, 4] = 1.0
        self.calls: list[tuple[np.ndarray, int, np.ndarray | None, np.ndarray]] = []
        self.closed = False

    def step(
        self,
        ctrl: np.ndarray,
        nsteps: int,
        body_forces: np.ndarray | None = None,
        joint_f: np.ndarray | None = None,
    ) -> dict:
        assert joint_f is not None
        self.calls.append((ctrl.copy(), nsteps, body_forces, joint_f.copy()))
        self.state[:, 4:8] = np_quat_from_angle_axis(
            np.asarray(np.pi / 2), np.asarray((0.0, 0.0, 1.0))
        )
        return {
            "state": self.state.copy(),
            "sensor_data": np.zeros((self.count, 0)),
            "timing": {"step_ms": 0.1},
        }

    def reset(self, rows: np.ndarray, qpos: np.ndarray, qvel: np.ndarray) -> dict:
        state = np.zeros((rows.size, 1 + self.nq + self.nv))
        state[:, 1 : 1 + self.nq] = qpos
        state[:, 1 + self.nq :] = qvel
        self.state[rows] = state
        return {
            "env_ids": rows,
            "state": state,
            "sensor_data": np.zeros((rows.size, 0)),
        }

    def close(self) -> None:
        self.closed = True


class _OldRuntime(_CapableRuntime):
    supports_generalized_force_injection = False

    def step(
        self,
        ctrl: np.ndarray,
        nsteps: int,
        body_forces: np.ndarray | None = None,
    ) -> dict:
        self.calls.append((ctrl.copy(), nsteps, body_forces, np.zeros((self.count, self.nv))))
        return {
            "state": self.state.copy(),
            "sensor_data": np.zeros((self.count, 0)),
        }


def _backend(
    runtime_cls: type[_CapableRuntime] = _CapableRuntime,
    *,
    nq: int = 8,
    nv: int = 7,
    floating_blocks: tuple[tuple[int, int], ...] = ((0, 0),),
) -> DrakeBackend:
    backend = DrakeBackend.__new__(DrakeBackend)
    backend._entity_closed = False
    backend._entity_faulted = False
    backend._composed_scene = None
    backend._entity_layout = None
    backend._host_bridge_plans = weakref.WeakSet()
    backend._direct_host_bridge_plan = None
    backend._variant_assignment = None
    backend._pre_step_control_fn = None
    backend._num_envs = 2
    backend._sim_dt = 0.002
    backend._model = _DrakeUniModelView(nq=nq, nv=nv, nu=1)
    backend._pending_body_forces = np.zeros((2, 1, 3))
    backend._persistent_joint_f = np.zeros((2, nv))
    backend._floating_generalized_force_blocks = floating_blocks
    backend._generalized_force_supported_mask = np.ones(nv, dtype=bool)
    runtime = runtime_cls(2, nq, nv)
    group = _DrakeRuntimeGroup(0, (0, 1), runtime)
    backend._runtime_groups = (group,)
    backend._runtime = runtime
    backend._generalized_force_runtime_available = _runtime_supports_generalized_force(runtime)
    backend._physics_state = runtime.state.copy()
    backend._sensor_data = np.zeros((2, 0))
    backend._sensor_names = ()
    backend._sensor_adr = np.zeros(0, dtype=np.int32)
    backend._sensor_dim = np.zeros(0, dtype=np.int32)
    backend._sensor_views = {}
    return backend


def test_capability_detection_rejects_old_and_opaque_varargs() -> None:
    capable = _backend()
    legacy = _backend(_OldRuntime)
    assert capable.get_tensor_capabilities().generalized_force_injection
    assert not tensor_capabilities(legacy).generalized_force_injection
    with pytest.raises(NotImplementedError, match="drake-uni 0.2.0"):
        legacy._require_generalized_force_runtime()

    class VarArgs:
        def step(self, *args) -> None:
            del args

    assert not _runtime_supports_generalized_force(VarArgs())


def test_multiple_free_roots_reorder_and_rotate_independently() -> None:
    backend = _backend(nq=14, nv=12, floating_blocks=((0, 0), (7, 6)))
    backend._persistent_joint_f[0, :6] = (1, 2, 3, 0, 1, 0)
    backend._persistent_joint_f[0, 6:12] = (4, 5, 6, 1, 0, 0)
    backend._physics_state[0, 4:8] = np_quat_from_angle_axis(
        np.asarray(np.pi / 2), np.asarray((0.0, 0.0, 1.0))
    )
    backend._physics_state[0, 11:15] = np_quat_from_angle_axis(
        np.asarray(np.pi / 2), np.asarray((1.0, 0.0, 0.0))
    )

    native = backend._persistent_joint_f_native(backend._runtime_groups[0])

    np.testing.assert_allclose(native[0, :6], (-1, 0, 0, 1, 2, 3), atol=1e-7)
    np.testing.assert_allclose(native[0, 6:12], (1, 0, 0, 4, 5, 6))
    np.testing.assert_allclose(native[1], 0)


def test_step_reconverts_each_substep_and_composes_all_inputs() -> None:
    backend = _backend()
    backend._persistent_joint_f[:] = (1, 2, 3, 0, 1, 0, 0.25)
    backend._pending_body_forces[:, 0] = (0.5, -0.25, 0.75)
    ctrl = np.asarray(((0.2,), (0.3,)))

    backend._host_step(ctrl, nsteps=2)

    runtime = backend._runtime
    assert isinstance(runtime, _CapableRuntime)
    assert len(runtime.calls) == 2
    first = runtime.calls[0]
    second = runtime.calls[1]
    np.testing.assert_array_equal(first[0], ctrl)
    np.testing.assert_array_equal(second[0], ctrl)
    np.testing.assert_allclose(first[2], backend._pending_body_forces + (0.5, -0.25, 0.75))
    np.testing.assert_allclose(second[2], np.tile((0.5, -0.25, 0.75), (2, 1, 1)))
    np.testing.assert_allclose(first[3], np.tile((0, 1, 0, 1, 2, 3, 0.25), (2, 1)))
    np.testing.assert_allclose(
        second[3], np.tile((-1, 0, 0, 1, 2, 3, 0.25), (2, 1)), atol=1e-7
    )
    assert not backend._pending_body_forces.any()

    before = backend._persistent_joint_f.copy()
    state = backend.get_physics_state()
    backend._host_set_state(
        np.asarray((1,), dtype=np.int32),
        state[[1], 1:9],
        state[[1], 9:],
    )
    np.testing.assert_array_equal(backend._persistent_joint_f, before)


def test_public_joint_f_validation_and_old_diagnostic() -> None:
    torch = pytest.importorskip("torch")
    backend = _backend()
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

    legacy = _backend(_OldRuntime)
    with pytest.raises(NotImplementedError, match="drake-uni 0.2.0"):
        legacy.set_generalized_force_tensor(joint_f=joint_f)
    ball = _backend(nq=4, nv=3, floating_blocks=())
    ball._generalized_force_supported_mask = np.zeros(3, dtype=bool)
    with pytest.raises(NotImplementedError, match="quaternion-floating and single-DoF"):
        ball.set_generalized_force_tensor(joint_f=torch.ones((2, 3), dtype=torch.float32))
    backend.set_generalized_force_tensor(joint_f=torch.zeros_like(joint_f))
    assert not backend._persistent_joint_f.any()
