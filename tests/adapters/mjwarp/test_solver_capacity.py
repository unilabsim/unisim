"""Real-CUDA acceptance for MJWarp solver capacity monitoring."""

# ruff: noqa: E402

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mujoco_warp = pytest.importorskip("mujoco_warp")
warp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from unisim import MjwarpBackend
from unisim.backend.mjwarp.solver_capacity import (
    MjwarpCapacityError,
    validate_check_interval,
)
from unisim.scene import SceneCfg

CONTACT_MODEL = """<mujoco model='solver-capacity-contact'>
  <option timestep='0.01' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='floor' type='plane' size='5 5 0.1'/>
    <body name='ball' pos='0 0 0.49'>
      <freejoint name='root'/>
      <geom name='ball_geom' type='sphere' size='0.5' mass='1'/>
    </body>
  </worldbody>
</mujoco>"""

MULTI_CONTACT_MODEL = """<mujoco model='solver-capacity-multi-contact'>
  <option timestep='0.01' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='floor' type='plane' size='5 5 0.1'/>
    <body name='ball_a' pos='-1 0 0.49'>
      <freejoint name='root_a'/>
      <geom name='ball_a_geom' type='sphere' size='0.5' mass='1'/>
    </body>
    <body name='ball_b' pos='1 0 0.49'>
      <freejoint name='root_b'/>
      <geom name='ball_b_geom' type='sphere' size='0.5' mass='1'/>
    </body>
  </worldbody>
</mujoco>"""


def _backend(
    tmp_path: Path,
    *,
    xml: str = CONTACT_MODEL,
    num_envs: int = 2,
    nconmax: int = 16,
    njmax: int = 64,
    interval: int = 1,
) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp solver capacity tests require an active CUDA Warp device")
    if not torch.cuda.is_available():
        pytest.skip("mjwarp solver capacity tests require a CUDA-capable Torch runtime")
    model = tmp_path / f"capacity-{nconmax}-{njmax}-{interval}-{num_envs}.xml"
    model.write_text(xml)
    return MjwarpBackend(
        SceneCfg(model_file=str(model)),
        num_envs=num_envs,
        sim_dt=0.01,
        nconmax=nconmax,
        njmax=njmax,
        overflow_check_interval=interval,
        validate_tensor_finite=False,
    )


def test_check_interval_validation() -> None:
    assert validate_check_interval(0) == 0
    assert validate_check_interval(np.int64(3)) == 3
    with pytest.raises(TypeError, match="must be an integer"):
        validate_check_interval(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an integer"):
        validate_check_interval(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        validate_check_interval(-1)


def test_normal_occupancy_exposes_each_world_and_limits(tmp_path: Path) -> None:
    backend = _backend(tmp_path, interval=0)
    try:
        qpos = np.tile(backend.get_default_qpos(), (2, 1))
        qvel = np.tile(backend.get_init_qvel(), (2, 1))
        qpos[1, 2] = 2.0
        backend._host_set_state(np.array([0, 1]), qpos, qvel)

        occupancy = backend.get_solver_occupancy()
        assert set(occupancy) == {
            "nacon",
            "nefc",
            "nacon_total",
            "overflow",
            "nconmax",
            "njmax",
            "naconmax",
        }
        np.testing.assert_array_equal(occupancy["nacon"], [1, 0])
        assert occupancy["nefc"][0] > 0
        assert occupancy["nefc"][1] == 0
        assert occupancy["nacon_total"] == 1
        assert occupancy["nconmax"] == 16
        assert occupancy["njmax"] == 64
        assert occupancy["naconmax"] == 32

        backend._host_step(np.zeros((2, 0), dtype=np.float32))
        views = backend.get_solver_occupancy_views()
        assert views["nacon"].is_cuda
        assert views["nefc"].is_cuda
        assert views["nacon_total"].is_cuda
        assert views["overflow"].is_cuda
        np.testing.assert_array_equal(views["nacon"].cpu().numpy(), occupancy["nacon"])
        np.testing.assert_array_equal(views["nefc"].cpu().numpy(), occupancy["nefc"])
        np.testing.assert_array_equal(views["overflow"].cpu().numpy(), occupancy["overflow"])
        assert views["nconmax"] == 16
        assert views["njmax"] == 64
        assert views["naconmax"] == 32
        address = views["nacon"].data_ptr()
        assert backend.get_solver_occupancy_views()["nacon"].data_ptr() == address

        diagnostic = backend.get_tensor_runtime_diagnostics()["solver_overflow_check"]
        assert not diagnostic.requested and not diagnostic.enabled
    finally:
        backend.close()


def test_contact_capacity_overflow_raises_detailed_host_error(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        xml=MULTI_CONTACT_MODEL,
        num_envs=1,
        nconmax=1,
        njmax=64,
    )
    try:
        with pytest.raises(MjwarpCapacityError) as caught:
            backend._host_step(np.zeros((1, 0), dtype=np.float32))
        message = str(caught.value)
        assert "env=0" in message
        assert "overflow=BROADPHASE" in message
        assert "nacon=1" in message
        assert "nconmax=1" in message
        assert "nacon_total=1" in message
        assert "naconmax=1" in message
        assert "nefc=" in message
        assert "njmax=64" in message
    finally:
        backend.close()


def test_constraint_capacity_overflow_raises_detailed_tensor_error(tmp_path: Path) -> None:
    backend = _backend(tmp_path, num_envs=1, nconmax=16, njmax=1)
    try:
        result = backend.step_tensor(torch.zeros((1, 0), dtype=torch.float32, device="cuda"))
        with pytest.raises(MjwarpCapacityError) as caught:
            result["completion"].wait_before_read()
        message = str(caught.value)
        assert "env=0" in message
        assert "overflow=NEFC" in message
        assert "nacon=1" in message
        assert "nconmax=16" in message
        assert "nefc=4" in message
        assert "njmax=1" in message
    finally:
        backend.close()


def test_overflow_check_interval_defers_until_the_configured_step(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        xml=MULTI_CONTACT_MODEL,
        num_envs=1,
        nconmax=1,
        njmax=64,
        interval=2,
    )
    try:
        backend._host_step(np.zeros((1, 0), dtype=np.float32))
        with pytest.raises(MjwarpCapacityError, match="BROADPHASE"):
            backend._host_step(np.zeros((1, 0), dtype=np.float32))
    finally:
        backend.close()


def test_external_graph_replays_the_interval_schedule(tmp_path: Path) -> None:
    backend = _backend(tmp_path, interval=2)
    try:
        ctrl = torch.zeros((2, 0), dtype=torch.float32, device="cuda")
        for _ in range(2):
            backend.step_tensor(ctrl)["completion"].wait_before_read()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with backend.torch_graph_capture_scope() as capture:
                backend.step_tensor(ctrl)
        assert capture.host_transition_names == (
            "mjwarp.step_tensor",
            "mjwarp.step_tensor.solver_capacity",
        )

        graph.replay()
        backend.flush_tensor_validation()
        assert not backend._solver_capacity.pending
        graph.replay()
        capture.replay_host_transitions()
        backend.flush_tensor_validation()
        assert not backend._solver_capacity.pending
        assert backend._solver_capacity._host_steps == 4
        assert int(backend._solver_capacity._device_steps.numpy()[0]) == 4
    finally:
        backend.close()


def test_flush_publishes_scheduled_tensor_overflow(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        xml=MULTI_CONTACT_MODEL,
        num_envs=1,
        nconmax=1,
        njmax=64,
    )
    try:
        backend.step_tensor(torch.zeros((1, 0), dtype=torch.float32, device="cuda"))
        with pytest.raises(MjwarpCapacityError, match="env=0.*BROADPHASE"):
            backend.flush_tensor_validation()
    finally:
        backend.close()


@pytest.mark.parametrize("execution", ["eager", "backend_graph", "external_graph"])
@pytest.mark.parametrize("capacity_overflow", [False, True], ids=["iterations", "capacity"])
def test_overflow_classification_across_execution_paths(
    tmp_path: Path, execution: str, capacity_overflow: bool
) -> None:
    backend = _backend(tmp_path, num_envs=2)
    graph = None
    capture = None
    ctrl = torch.zeros((2, 0), dtype=torch.float32, device="cuda")
    try:
        if execution == "backend_graph" and not backend._cuda_graph_enabled:
            pytest.skip("backend CUDA graphs are unavailable")
        if execution == "external_graph":
            for _ in range(2):
                backend.step_tensor(ctrl)["completion"].wait_before_read()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with backend.torch_graph_capture_scope() as capture:
                    backend.step_tensor(ctrl)

        iteration_bits = int(
            mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS
        )
        bits = (
            int(mujoco_warp.OverflowType.BROADPHASE) | iteration_bits
            if capacity_overflow
            else iteration_bits
        )
        backend._stable_tensor_field_view("overflow").fill_(bits)

        def publish_check() -> None:
            if execution == "eager":
                backend._host_step(np.zeros((2, 0), dtype=np.float32))
            elif execution == "backend_graph":
                backend.step_tensor(ctrl)["completion"].wait_before_read()
            else:
                assert graph is not None and capture is not None
                graph.replay()
                capture.replay_host_transitions()
                backend.flush_tensor_validation()

        if capacity_overflow:
            with pytest.raises(MjwarpCapacityError) as caught:
                publish_check()
            message = str(caught.value)
            assert "env=0" in message
            assert "overflow=BROADPHASE" in message
            assert "iteration_limits=ITERATIONS|LS_ITERATIONS" in message
            assert "nacon=" in message
            assert "nconmax=16" in message
            assert "nacon_total=" in message
            assert "naconmax=32" in message
            assert "nefc=" in message
            assert "njmax=64" in message
            assert backend._entity_faulted
        else:
            publish_check()
            publish_check()
            assert not backend._entity_faulted
            occupancy = backend.get_solver_occupancy()
            np.testing.assert_array_equal(
                occupancy["overflow"] & iteration_bits,
                np.full(2, iteration_bits, dtype=np.int32),
            )
    finally:
        backend.close()
