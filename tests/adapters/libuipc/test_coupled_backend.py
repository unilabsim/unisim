"""Native SimBackend CUDA policy controls, FEM state and selected episode reset."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from unisim import DeformableMesh, create_backend
from unisim.backend.base import TensorExecution
from unisim.backend.libuipc.backend import LibuipcBackend
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

from .test_articulation import _GRIPPER


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("selected", [False, True])
def test_mask_validates_full_state_before_any_write(direct, selected):
    torch = pytest.importorskip("torch")
    backend = object.__new__(LibuipcBackend)
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._device_io = object() if direct else None
    backend._closed = False
    backend._faulted = False
    backend._num_envs = 2
    backend._model = SimpleNamespace(nq=1, nv=1, nu=1)
    backend._stats = dict(d2h_count=0, d2h_bytes=0, synchronization_count=0)
    backend._qpos = torch.zeros(2, 1)
    backend._qvel = torch.zeros(2, 1)
    backend._kp = torch.zeros(2, 1)
    mask = torch.tensor([selected, False])
    for field, invalid in (("qpos", torch.nan), ("qvel", torch.inf), ("kp", -1.0)):
        values = {key: torch.ones(2, 1) for key in ("qpos", "qvel", "kp")}
        values[field][1] = invalid
        payload = TensorResetRandomizationPayload(kp=values["kp"])
        with pytest.raises(ValueError, match="finite|nonnegative"):
            backend.set_state_tensor_mask(mask, values["qpos"], values["qvel"], payload)
    assert backend._stats["d2h_count"] == 3
    assert not backend._faulted
    assert not backend._kp.any()
    assert backend.set_state_tensor_mask(torch.zeros_like(mask), backend._qpos, backend._qvel) == {}


@pytest.mark.parametrize("direct", [False, True])
def test_coupled_simbackend_selected_reset_and_gpu_control(tmp_path, direct):
    sdk = pytest.importorskip("uipc")
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if (
        direct
        and not hasattr(sdk.core, "AffineBodyDeviceStateFeature")
        and (importlib.util.find_spec("_uipc_training_device") is None)
    ):
        pytest.skip("extended libuipc training SDK required")
    xml = _GRIPPER.replace(
        "</mujoco>",
        """<actuator>
        <position name="lift_motor" joint="lift" kp="80" kv="4"/>
        <position name="left_motor" joint="left_slide" kp="40" kv="2"/>
        <position name="right_motor" joint="right_slide" kp="40" kv="2"/>
        </actuator></mujoco>""",
    )
    model_file = tmp_path / "gripper.xml"
    model_file.write_text(xml)
    solid = DeformableMesh(
        "solid",
        np.array([[-0.03, -0.03, 0.01], [0.03, -0.03, 0.01], [0, 0.03, 0.01], [0, 0, 0.07]]),
        np.array([[0, 1, 2, 3]]),
        density=500.0,
    )
    scene = SceneCfg(model_file=str(model_file), deformable_meshes=(solid,))
    backend = create_backend(
        "libuipc",
        scene,
        2,
        0.005,
        libuipc_device_io=direct,
        libuipc_device_id=0,
        workspace=tmp_path,
    )
    try:
        assert backend.get_tensor_execution() is (
            TensorExecution.DEVICE_RESIDENT if direct else TensorExecution.HOST_BRIDGE
        )
        state = backend.get_state_views(device="cuda:0")
        initial_ctrl = state["ctrl"].clone()
        for invalid in (torch.nan, torch.inf, -torch.inf):
            with pytest.raises(ValueError, match="finite"):
                backend.step_tensor(torch.full_like(initial_ctrl, invalid))
            torch.testing.assert_close(
                backend.get_state_views("ctrl", device="cuda:0")["ctrl"], initial_ctrl
            )
        nodes = backend.get_deformable_views("solid")
        initial = nodes["positions"].clone()
        ptr = nodes["positions"].data_ptr()
        tracked = backend.get_sensor_view("track_pos_w_left")
        hand_start = tracked.clone()
        summary = backend.get_sensor_view("deformable:solid")
        torch.testing.assert_close(summary[:, :3], initial.mean(1))
        before = backend.get_tensor_transfer_stats()
        force = torch.zeros_like(nodes["positions"]).contiguous()
        force[1, :, 2] = 0.05
        backend.set_deformable_force_tensor("solid", force)
        staged = backend.get_tensor_transfer_stats()
        if direct:
            # Only the finite flag crosses the host boundary on a force write.
            assert staged["d2h_bytes"] == before["d2h_bytes"] + 1
        ctrl = torch.zeros_like(state["ctrl"])
        ctrl[1, 1:] = 0.03
        backend.step_tensor(ctrl, 4)
        after = backend.get_tensor_transfer_stats()
        assert not torch.equal(tracked[1], hand_start[1])
        assert backend.get_sensor_view("track_pos_w_left").data_ptr() == tracked.data_ptr()
        assert backend.get_sensor_view("deformable:solid").data_ptr() == summary.data_ptr()
        torch.testing.assert_close(summary[:, :3], nodes["positions"].mean(1))
        torch.testing.assert_close(summary[:, 3:6], nodes["velocities"].mean(1))
        assert backend.get_tensor_transfer_stats() == after
        assert after["d2d_count"] > before["d2d_count"]
        if direct:
            # One control validity flag per batch. No control or effort payload.
            assert after["d2h_count"] == staged["d2h_count"] + 1
            assert after["d2h_bytes"] == staged["d2h_bytes"] + 1
        else:
            assert after["d2h_count"] > before["d2h_count"]
            torch.testing.assert_close(state["ctrl"], initial_ctrl)
            state = backend.get_state_views(device="cuda:0")
        assert abs(float(state["qpos"][1, 1])) > 1e-5
        other = nodes["positions"][1].clone()
        rigid_other = state["qpos"][1].clone()
        mask = torch.tensor([True, False], device="cuda:0")
        with pytest.raises(NotImplementedError, match="selected-row"):
            backend.set_state_tensor_mask(mask, state["qpos"], state["qvel"], full_refresh=True)
        before_mask = backend.get_tensor_transfer_stats()
        backend.set_state_tensor_mask(
            mask, torch.zeros_like(state["qpos"]), torch.zeros_like(state["qvel"])
        )
        after_mask = backend.get_tensor_transfer_stats()
        assert after_mask["d2h_count"] == before_mask["d2h_count"] + 1
        if not direct:
            state = backend.get_state_views(device="cuda:0")
        assert nodes["positions"].data_ptr() == ptr
        torch.testing.assert_close(nodes["positions"][0], initial[0])
        torch.testing.assert_close(nodes["positions"][1], other)
        torch.testing.assert_close(
            backend.get_sensor_view("deformable:solid")[:, :3], nodes["positions"].mean(1)
        )
        torch.testing.assert_close(
            state["qpos"][0], torch.zeros(3, device="cuda:0"), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(state["qpos"][1], rigid_other)
    finally:
        backend.close()


def test_close_releases_bound_nodal_views():
    import weakref
    from unittest.mock import Mock

    from unisim.backend.libuipc.fem import FemBatch

    torch = pytest.importorskip("torch")
    backend = object.__new__(LibuipcBackend)
    backend._closed = backend._faulted = False
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._workspace = Mock()
    backend._spatial_sensors = {}
    backend._deformable_meshes = (SimpleNamespace(name="cloth"),)
    backend._fem = FemBatch(None, (), 2)
    backend._fem._device_views["cloth"] = {
        "positions": torch.zeros(2, 3, 3),
        "velocities": torch.zeros(2, 3, 3),
    }
    positions = weakref.ref(backend.get_deformable_views("cloth")["positions"])
    summary = weakref.ref(backend.get_sensor_view("deformable:cloth"))
    vertex = weakref.ref(backend.get_sensor_view("vertex:cloth:0"))
    assert positions() is not None and summary() is not None and vertex() is not None
    backend.close()
    backend.close()
    assert positions() is None and summary() is None and vertex() is None
    backend._workspace.cleanup.assert_called_once()


def test_invalid_step_does_not_stage_control():
    torch = pytest.importorskip("torch")
    backend = object.__new__(LibuipcBackend)
    backend._closed = backend._faulted = False
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._ctrl = torch.zeros(2, 1)
    backend._ctrl_limits = (-1.0, 1.0)
    backend._stats = dict(d2h_count=0, d2h_bytes=0, synchronization_count=0)
    with pytest.raises(ValueError, match="nsteps"):
        backend.step_tensor(torch.ones_like(backend._ctrl), 0)
    assert not backend._ctrl.any()
    assert not backend._stats["d2h_count"]


@pytest.mark.parametrize("direct", [False, True])
def test_nodal_updates_leave_rigid_publication_alone(direct):
    from unittest.mock import Mock

    torch = pytest.importorskip("torch")
    backend = object.__new__(LibuipcBackend)
    backend._closed = backend._faulted = False
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._device_io = Mock() if direct else None
    backend._num_envs = 2
    backend._fem = Mock(meshes={"tet": SimpleNamespace(vertices=np.zeros((4, 3)))})
    backend._stats = dict(d2h_count=0, d2h_bytes=0, synchronization_count=0)
    backend._publish_rigid = Mock()
    backend._publish_deformables = Mock()
    rows = torch.tensor([1])
    backend.set_deformable_state_tensor("tet", rows, torch.ones(1, 4, 3), torch.zeros(1, 4, 3))
    backend.reset_deformables_tensor(rows)
    assert backend._publish_deformables.call_count == 2
    backend._publish_rigid.assert_not_called()
