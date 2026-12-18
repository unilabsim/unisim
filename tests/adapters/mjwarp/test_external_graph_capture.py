"""External (Torch-owned) CUDA graph capture of MJWarp tensor operations."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest

from unisim.backend import graph_capture
from unisim.backend.base import (
    SelectedResetPublication,
    TensorDataPlane,
    TensorExecution,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
)
from unisim.backend.graph_capture import DeviceVerdicts, ExternalGraphCapture, GraphCaptureError

torch = pytest.importorskip("torch")

MODEL = """<mujoco model='unisim-test-mjwarp-capture'>
  <option timestep='0.01'/>
  <worldbody>
    <body name='base'>
      <joint name='slide' type='slide' axis='1 0 0' damping='0.5'/>
      <geom type='box' size='0.05 0.05 0.05' mass='1'/>
    </body>
  </worldbody>
  <sensor><framepos name='base_pos' objtype='body' objname='base'/></sensor>
  <actuator><motor joint='slide' ctrlrange='-10 10'/></actuator>
</mujoco>"""

MOCAP_MODEL = """<mujoco model='unisim-test-mjwarp-capture-mocap'>
  <option timestep='0.01'/>
  <worldbody>
    <body name='marker_a' mocap='true' pos='0 0 0.4'><geom type='sphere' size='0.03'/></body>
    <body name='marker_b' mocap='true' pos='1 0 0.4'><geom type='box' size='0.03 0.02 0.01'/></body>
  </worldbody>
</mujoco>"""

NUM_ENVS = 8


# --------------------------------------------------------------------------- #
# Contract objects (CPU)                                                       #
# --------------------------------------------------------------------------- #


def test_device_verdicts_flush_names_failed_checks_and_clears() -> None:
    verdicts = DeviceVerdicts()
    verdicts.record("a", torch.tensor(True), "a must hold")
    verdicts.record("b", torch.tensor(False), "b must hold")
    verdicts.record("b", torch.tensor(True), "b must hold")  # AND keeps the failure
    assert verdicts.names == ("a", "b")
    assert verdicts.failed() == ("b",)
    with pytest.raises(ValueError, match="b must hold"):
        verdicts.flush()
    assert verdicts.failed() == ()
    verdicts.flush()


def test_device_verdict_flags_keep_a_fixed_address() -> None:
    verdicts = DeviceVerdicts()
    flag = verdicts.ensure("x", device="cpu", message="x")
    verdicts.record("x", torch.tensor(False), "x")
    verdicts.clear()
    verdicts.record("x", torch.tensor(True), "x")
    assert verdicts.device_flags()[0] is flag
    assert bool(flag)


def test_device_verdict_flags_clear_outside_inference_mode() -> None:
    verdicts = DeviceVerdicts()
    with torch.inference_mode():
        verdicts.record("finite", torch.tensor(True), "values must be finite")
    verdicts.clear()
    with torch.inference_mode():
        verdicts.record("finite", torch.tensor(False), "values must be finite")
    with pytest.raises(ValueError, match="values must be finite"):
        verdicts.flush()
    assert verdicts.failed() == ()


def test_external_capture_replays_host_transitions_in_order() -> None:
    log: list[str] = []
    capture = ExternalGraphCapture(torch_stream=None)
    capture.record_host_transition("first", lambda: log.append("first"))
    capture.record_host_transition("second", lambda: log.append("second"))
    assert log == ["first", "second"]
    capture.close()
    capture.replay_host_transitions()
    assert log == ["first", "second", "first", "second"]
    assert capture.host_transition_names == ("first", "second")
    with pytest.raises(GraphCaptureError, match="after the capture scope closed"):
        capture.record_host_transition("late", lambda: None)


def test_external_capture_guards_fail_closed_at_capture_and_replay() -> None:
    state = {"pending": False}
    capture = ExternalGraphCapture(torch_stream=None)
    capture.record_replay_guard(
        "no-pending", lambda: "work is pending" if state["pending"] else None
    )
    capture.check_replay_guards()
    state["pending"] = True
    with pytest.raises(GraphCaptureError, match="cannot replay: no-pending: work is pending"):
        capture.check_replay_guards()
    other = ExternalGraphCapture(torch_stream=None)
    with pytest.raises(GraphCaptureError, match="cannot capture"):
        other.record_replay_guard("no-pending", lambda: "work is pending")


def _capabilities(**overrides: object) -> TensorLifecycleCapabilities:
    values: dict[str, object] = dict(
        execution=TensorExecution.DEVICE_RESIDENT,
        state_views=True,
        state_fields=frozenset({"qpos", "qvel"}),
        stepping=True,
        selected_reset=True,
        process_topology=TensorProcessTopology.IN_PROCESS,
        data_plane=TensorDataPlane.DIRECT,
        stream_event_ownership="test",
        torch_devices=("cuda",),
        selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
        mask_selected_reset=True,
        external_graph_capture=True,
    )
    values.update(overrides)
    return TensorLifecycleCapabilities(**values)  # type: ignore[arg-type]


def test_external_capture_capability_requires_cuda_mask_reset_and_stepping() -> None:
    assert _capabilities().external_graph_capture
    with pytest.raises(ValueError, match="external CUDA graph capture"):
        _capabilities(torch_devices=("cpu",))
    with pytest.raises(ValueError, match="external CUDA graph capture"):
        _capabilities(stepping=False)
    with pytest.raises(ValueError, match="external CUDA graph capture"):
        _capabilities(mask_selected_reset=False)


# --------------------------------------------------------------------------- #
# MJWarp runtime (CUDA)                                                        #
# --------------------------------------------------------------------------- #


def _backend(tmp_path: Path, name: str, *, model: str = MODEL, **options: object):
    pytest.importorskip("mujoco_warp")
    warp = pytest.importorskip("warp")
    from unisim import MjwarpBackend
    from unisim.scene import SceneCfg

    warp.init()
    if not torch.cuda.is_available() or not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp capture tests require CUDA")
    path = tmp_path / f"{name}.xml"
    path.write_text(model)
    return MjwarpBackend(
        SceneCfg(model_file=str(path)), num_envs=NUM_ENVS, sim_dt=0.01, **options
    )


class _Inputs:
    """Static graph inputs: refilled before every replay, never reallocated."""

    def __init__(self, backend) -> None:
        views = backend.get_state_views(("qpos", "qvel"))
        self.ctrl = torch.zeros((NUM_ENVS, 1), dtype=torch.float32, device="cuda")
        self.mask = torch.zeros((NUM_ENVS,), dtype=torch.bool, device="cuda")
        self.qpos = torch.zeros_like(views["qpos"])
        self.qvel = torch.zeros_like(views["qvel"])

    def load(self, k: int) -> None:
        rows = torch.arange(NUM_ENVS, device="cuda")
        self.ctrl.copy_(torch.sin(rows.float() + 0.37 * k).reshape(-1, 1) * 3.0)
        self.mask.copy_((rows + k) % 3 == 0)
        self.qpos.fill_(0.01 * k)
        self.qvel.fill_(-0.02 * k)


def _cycle(backend, inputs: _Inputs) -> None:
    backend.step_tensor(inputs.ctrl, nsteps=2)
    backend.set_state_tensor_mask(inputs.mask, inputs.qpos, inputs.qvel)


def _capture_cycle(backend, inputs: _Inputs):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope() as capture:
            _cycle(backend, inputs)
    return graph, capture


def _state(backend) -> dict[str, torch.Tensor]:
    views = backend.get_state_views(("qpos", "qvel", "time"))
    return {name: value.clone() for name, value in views.items()}


def test_external_graph_replays_geometry_and_multi_mocap_mask(tmp_path: Path) -> None:
    from unisim.dr.types import TensorResetRandomizationPayload

    backend = _backend(tmp_path, "geometry-mocap", model=MOCAP_MODEL)
    mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device="cuda")
    mask[[1, 5]] = True
    views = backend.get_state_views(("qpos", "qvel"))
    qpos = views["qpos"].clone()
    qvel = views["qvel"].clone()
    geom = backend._model_torch_view("geom_size").clone()
    geom[mask, 0] = torch.tensor([0.04, 0.0, 0.0], device="cuda")
    geom[mask, 1] = torch.tensor([0.04, 0.03, 0.02], device="cuda")
    pose_a = torch.zeros((NUM_ENVS, 7), dtype=torch.float32, device="cuda")
    pose_b = torch.zeros_like(pose_a)
    pose_a[:, 3] = 1.0
    pose_b[:, 3] = 1.0
    pose_a[mask, :3] = torch.tensor([2.0, 3.0, 4.0], device="cuda")
    pose_b[mask, :3] = torch.tensor([5.0, 6.0, 7.0], device="cuda")
    payload = TensorResetRandomizationPayload(geom_size=geom)

    # Warm every fixed-address workspace before entering the external capture.
    backend.set_state_tensor_mask(mask, qpos, qvel, payload)
    backend.set_mocap_pose_tensors_mask(
        {"marker_a": (mask, pose_a), "marker_b": (mask, pose_b)}
    )
    backend.flush_mocap_tensor_scatter()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope():
            backend.set_state_tensor_mask(mask, qpos, qvel, payload)
            backend.set_mocap_pose_tensors_mask(
                {"marker_a": (mask, pose_a), "marker_b": (mask, pose_b)}
            )
    graph.replay()
    backend.flush_mocap_tensor_scatter()
    np.testing.assert_allclose(backend._device_model.geom_size.numpy()[[1, 5], 0, 0], 0.04)
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[[1, 5], 0], [[2.0, 3.0, 4.0]] * 2
    )
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[[1, 5], 1], [[5.0, 6.0, 7.0]] * 2
    )

    # Reuse the same graph with a different fixed-width mask and payloads.
    mask.copy_(
        torch.tensor([True, False, True, False, False, False, True, False], device="cuda")
    )
    geom.copy_(backend._model_torch_view("geom_size"))
    geom[mask, 0] = torch.tensor([0.06, 0.0, 0.0], device="cuda")
    pose_a.zero_()
    pose_b.zero_()
    pose_a[:, 3] = 1.0
    pose_b[:, 3] = 1.0
    pose_a[mask, :3] = torch.tensor([8.0, 9.0, 10.0], device="cuda")
    pose_b[mask, :3] = torch.tensor([11.0, 12.0, 13.0], device="cuda")
    graph.replay()
    backend.flush_mocap_tensor_scatter()
    np.testing.assert_allclose(backend._device_model.geom_size.numpy()[[0, 2, 6], 0, 0], 0.06)
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[[0, 2, 6], 0], [[8.0, 9.0, 10.0]] * 3
    )
    backend.close()


def test_selected_batch_invalid_and_valid_rows_fail_closed_in_capture(tmp_path: Path) -> None:
    backend = _backend(
        tmp_path,
        "batch-invalid-row",
        model=MOCAP_MODEL,
        defer_tensor_validation=True,
    )
    rows = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    warm_poses = torch.zeros((2, 7), dtype=torch.float32, device="cuda")
    warm_poses[:, 3] = 1.0
    backend.set_mocap_pose_tensors({"marker_a": (rows, warm_poses)})
    backend.flush_mocap_tensor_scatter()

    rows.copy_(torch.tensor([-1, 0], device="cuda"))
    poses = torch.zeros((2, 7), dtype=torch.float32, device="cuda")
    poses[:, 3] = 1.0
    poses[0, :3] = torch.tensor([9.0, 9.0, 9.0], device="cuda")
    poses[1, :3] = torch.tensor([2.0, 3.0, 4.0], device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope() as capture:
            backend.set_mocap_pose_tensors({"marker_a": (rows, poses)})
    graph.replay()
    capture.replay_host_transitions()
    backend.flush_mocap_tensor_scatter()
    with pytest.raises(ValueError, match="env_indices"):
        backend.flush_tensor_validation()
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[0, 0], [0.0, 0.0, 0.0]
    )
    backend.close()


def test_packed_mask_transaction_replays_on_one_external_graph(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "packed-mocap", model=MOCAP_MODEL)
    transaction = backend.bind_packed_reset()
    mask = torch.zeros(NUM_ENVS, dtype=torch.bool, device="cuda")
    mask[[1, 5]] = True
    views = backend.get_state_views(("qpos", "qvel"))
    qpos = views["qpos"].clone()
    qvel = views["qvel"].clone()
    pose = torch.zeros((NUM_ENVS, 7), dtype=torch.float32, device="cuda")
    pose[:, 3] = 1.0
    pose[mask, :3] = torch.tensor([2.0, 3.0, 4.0], device="cuda")

    # Eagerly warm the packed transaction and all backend workspaces.
    transaction.write_mocap_pose_mask("marker_a", mask, pose)
    transaction.commit_state_mask(mask, qpos, qvel)
    transaction.write_mocap_pose_mask("marker_a", mask, pose)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope() as capture:
            transaction.commit_state_mask(mask, qpos, qvel)

    graph.replay()
    capture.replay_host_transitions()
    assert not backend._mocap_tensor_pending
    assert not backend._tracked_body_state_dirty
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[[1, 5], 0], [[2.0, 3.0, 4.0]] * 2
    )

    # Restage only public transaction inputs and replay the same graph again.
    mask.copy_(
        torch.tensor([True, False, True, False, False, False, True, False], device="cuda")
    )
    pose.zero_()
    pose[:, 3] = 1.0
    pose[mask, :3] = torch.tensor([8.0, 9.0, 10.0], device="cuda")
    transaction.write_mocap_pose_mask("marker_a", mask, pose)
    graph.replay()
    capture.replay_host_transitions()
    assert not backend._mocap_tensor_pending
    assert not backend._tracked_body_state_dirty
    np.testing.assert_allclose(
        backend._device_data.mocap_pos.numpy()[[0, 2, 6], 0], [[8.0, 9.0, 10.0]] * 3
    )
    backend.close()


def test_captured_step_and_mask_reset_match_eager(tmp_path: Path) -> None:
    eager = _backend(tmp_path, "eager")
    graphed = _backend(tmp_path, "graphed")
    # The backend-owned graphs are active, so capture must bypass them.
    assert graphed.get_tensor_runtime_diagnostics()["cuda_graph"].enabled
    assert graphed.get_tensor_capabilities().external_graph_capture
    eager_inputs, graph_inputs = _Inputs(eager), _Inputs(graphed)

    # Warm every captured operation eagerly, identically on both backends.
    for backend, inputs in ((eager, eager_inputs), (graphed, graph_inputs)):
        device = backend._persistent_joint_f.device
        joint_f = torch.zeros(
            (NUM_ENVS, backend.get_public_state_widths().nv), device=device
        )
        joint_f[:, 0] = 0.04
        body_f = torch.zeros((NUM_ENVS, backend._nbody, 6), device=device)
        body_f[:, 1, 0] = 0.03
        body_f[:, 1, 4] = -0.02
        backend.set_generalized_force_tensor(joint_f=joint_f, body_f=body_f)
        inputs.load(0)
        _cycle(backend, inputs)
    graph_inputs.load(1)
    graph, capture = _capture_cycle(graphed, graph_inputs)
    assert capture.host_transition_names == (
        "mjwarp.step_tensor",
        "mjwarp.set_state_tensor_mask",
    )
    # Capture records without executing; run the captured cycle once.
    graph.replay()
    eager_inputs.load(1)
    _cycle(eager, eager_inputs)

    for k in range(2, 12):
        graph_inputs.load(k)
        capture.check_replay_guards()
        graph.replay()
        capture.replay_host_transitions()
        eager_inputs.load(k)
        _cycle(eager, eager_inputs)
        torch.cuda.synchronize()
        expected, actual = _state(eager), _state(graphed)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)

    # Host bookkeeping replayed exactly as eager execution produced it.
    np.testing.assert_array_equal(graphed._time_cache, eager._time_cache)
    assert graphed._authored_sensor_state_dirty == eager._authored_sensor_state_dirty
    assert graphed._tracked_body_state_dirty == eager._tracked_body_state_dirty
    assert graphed._host_cache_stale == eager._host_cache_stale
    torch.testing.assert_close(graphed._persistent_joint_f, eager._persistent_joint_f)
    torch.testing.assert_close(graphed._persistent_body_f, eager._persistent_body_f)
    torch.testing.assert_close(
        graphed._stable_device_xfrc_view(), eager._stable_device_xfrc_view()
    )
    assert graphed._persistent_joint_f[:, 0].min().item() == pytest.approx(0.04)
    assert graphed._persistent_body_f[:, 1, 0].min().item() == pytest.approx(0.03)


@pytest.mark.parametrize("channel", ["joint_f", "body_f"])
def test_capture_before_first_persistent_force_replays_reset_save_restore(
    tmp_path: Path, channel: str
) -> None:
    eager = _backend(tmp_path, f"eager-first-{channel}")
    graphed = _backend(tmp_path, f"graphed-first-{channel}")
    eager_inputs, graph_inputs = _Inputs(eager), _Inputs(graphed)

    # Neither force channel has ever been enabled when the reset is captured.
    for backend, inputs in ((eager, eager_inputs), (graphed, graph_inputs)):
        inputs.load(0)
        _cycle(backend, inputs)
    graph_inputs.load(1)
    graph, _ = _capture_cycle(graphed, graph_inputs)

    device = graphed._persistent_joint_f.device
    joint_f = torch.zeros(
        (NUM_ENVS, graphed.get_public_state_widths().nv), dtype=torch.float32, device=device
    )
    joint_f[:, 0] = 0.08
    body_f = torch.zeros((NUM_ENVS, graphed._nbody, 6), device=device)
    body_f[:, 1, 0] = 0.06
    body_f[:, 1, 4] = -0.03
    force = joint_f if channel == "joint_f" else body_f

    graphed.set_generalized_force_tensor(**{channel: force})
    graph.replay()
    eager.set_generalized_force_tensor(**{channel: force})
    eager_inputs.load(1)
    _cycle(eager, eager_inputs)
    torch.cuda.synchronize()

    for name, expected in _state(eager).items():
        torch.testing.assert_close(_state(graphed)[name], expected, rtol=0, atol=0)
    torch.testing.assert_close(graphed._persistent_joint_f, eager._persistent_joint_f)
    torch.testing.assert_close(graphed._persistent_body_f, eager._persistent_body_f)
    torch.testing.assert_close(
        graphed._stable_device_xfrc_view(), eager._stable_device_xfrc_view()
    )
    expected_force = joint_f if channel == "joint_f" else body_f
    actual_force = (
        graphed._persistent_joint_f if channel == "joint_f" else graphed._persistent_body_f
    )
    torch.testing.assert_close(actual_force, expected_force, rtol=0, atol=0)


def test_non_default_stream_orders_force_update_before_external_graph_replay(
    tmp_path: Path,
) -> None:
    eager = _backend(tmp_path, "eager-stream-replay")
    graphed = _backend(tmp_path, "graphed-stream-replay")
    device = graphed._persistent_joint_f.device
    ctrl = torch.zeros((NUM_ENVS, 1), dtype=torch.float32, device=device)
    for backend in (eager, graphed):
        backend.step_tensor(ctrl, nsteps=8)["completion"].wait_before_read()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with graphed.torch_graph_capture_scope():
            graphed.step_tensor(ctrl, nsteps=8)

    joint_f = torch.zeros(
        (NUM_ENVS, graphed.get_public_state_widths().nv), dtype=torch.float32, device=device
    )
    joint_f[:, 0] = 0.12
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        graphed.set_generalized_force_tensor(joint_f=joint_f)
        graph.replay()
    stream.synchronize()

    eager.set_generalized_force_tensor(joint_f=joint_f)
    eager.step_tensor(ctrl, nsteps=8)["completion"].wait_before_read()
    for name, expected in _state(eager).items():
        torch.testing.assert_close(_state(graphed)[name], expected, rtol=0, atol=0)
    torch.testing.assert_close(graphed._persistent_joint_f, joint_f, rtol=0, atol=0)


def test_capture_defers_value_checks_into_device_verdicts(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "verdicts")
    inputs = _Inputs(backend)
    inputs.load(0)
    _cycle(backend, inputs)
    assert backend.tensor_validation_verdicts() is None  # eager checks by default

    graph, capture = _capture_cycle(backend, inputs)
    verdicts = backend.tensor_validation_verdicts()
    assert verdicts is not None and {"qpos:finite", "qvel:finite"} <= set(verdicts.names)
    graph.replay()
    backend.flush_tensor_validation()

    inputs.qpos[2, 0] = float("nan")
    graph.replay()
    capture.replay_host_transitions()
    with pytest.raises(ValueError, match="qpos must contain finite values"):
        backend.flush_tensor_validation()
    backend.flush_tensor_validation()  # flags were cleared by the failing flush


def test_deferred_validation_option_keeps_eager_steps_sync_free(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "deferred", defer_tensor_validation=True)
    ctrl = torch.zeros((NUM_ENVS, 1), dtype=torch.float32, device="cuda")
    backend.step_tensor(ctrl)
    ctrl[0, 0] = float("inf")
    backend.step_tensor(ctrl)  # no host read: the verdict is latched
    with pytest.raises(ValueError, match="ctrl must contain finite values"):
        backend.flush_tensor_validation()


def test_cyclic_collection_inside_capture_parks_dropped_pinned_storages(tmp_path: Path) -> None:
    """A dropped backend's pinned host storages stay alive through the capture.

    Warp frees pinned host memory with ``cudaFreeHost`` in the array finalizer,
    and under ``torch.cuda.graph``'s default ``"global"`` mode that call
    invalidates the capture.
    """
    backend = _backend(tmp_path, "owner")
    inputs = _Inputs(backend)
    inputs.load(0)
    _cycle(backend, inputs)
    dropped = _backend(tmp_path, "dropped")
    dropped_inputs = _Inputs(dropped)
    dropped_inputs.load(0)
    _cycle(dropped, dropped_inputs)
    cycle = [dropped]
    dropped._test_cycle = cycle  # only a cyclic collection can reach this backend
    del cycle, dropped, dropped_inputs
    parked = graph_capture._parked_releases

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope():
            gc.collect()  # finalizes the dropped backend while the capture is active
            assert parked  # nothing was released inside the capture
            _cycle(backend, inputs)
    graph.replay()

    backend.step_tensor(inputs.ctrl)  # a host-side entry outside any capture
    assert not parked


def test_capture_scope_pauses_cyclic_collection(tmp_path: Path) -> None:
    """The cyclic collector is suspended while the scope is active.

    A collection that starts inside the capture would run a graph finalizer
    there; the backend keeps the collector out of its own captures the same way.
    """
    backend = _backend(tmp_path, "gc")
    inputs = _Inputs(backend)
    inputs.load(0)
    _cycle(backend, inputs)
    assert gc.isenabled()
    finalized: list[bool] = []
    thresholds = gc.get_threshold()

    class Droppable:
        def __del__(self) -> None:
            finalized.append(torch.cuda.is_current_stream_capturing())

    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with backend.torch_graph_capture_scope():
                assert not gc.isenabled()
                gc.set_threshold(1, 1, 1)  # the next allocation starts a collection when enabled
                cycle: list[object] = [Droppable()]
                cycle.append(cycle)
                del cycle  # unreachable: only a cyclic collection can finalize it
                _cycle(backend, inputs)
                gc.set_threshold(*thresholds)
                assert finalized == []
        rejecting = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rejecting):
            with pytest.raises(RuntimeError, match="boom"):
                with backend.torch_graph_capture_scope():
                    inputs.ctrl.zero_()  # keep the otherwise empty capture non-empty
                    raise RuntimeError("boom")
            assert gc.isenabled()
        gc.collect()
        assert len(finalized) == 1
    finally:
        gc.set_threshold(*thresholds)


def test_capture_scope_rejects_host_sync_nesting_and_pending_wrenches(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "guards")
    inputs = _Inputs(backend)
    inputs.load(0)
    _cycle(backend, inputs)

    with pytest.raises(GraphCaptureError, match="active Torch CUDA graph capture"):
        with backend.torch_graph_capture_scope():
            pass
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope():
            with pytest.raises(GraphCaptureError, match="host synchronization"):
                backend._synchronize()
            with pytest.raises(GraphCaptureError, match="cannot nest"):
                with backend.torch_graph_capture_scope():
                    pass
            _cycle(backend, inputs)
    assert backend._external_capture is None

    graph, capture = _capture_cycle(backend, inputs)
    graph.replay()
    backend._device_xfrc_pending = True  # an interval push staged after capture
    with pytest.raises(GraphCaptureError, match="interval wrench or push is staged"):
        capture.check_replay_guards()
    backend._device_xfrc_pending = False
    capture.check_replay_guards()


def test_captured_step_receipt_orders_only_its_own_stream(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "receipt")
    inputs = _Inputs(backend)
    inputs.load(0)
    _cycle(backend, inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with backend.torch_graph_capture_scope() as capture:
            result = backend.step_tensor(inputs.ctrl)
            stream = torch.cuda.current_stream()
    receipt = result["completion"]
    receipt.wait_before_read(stream)
    with pytest.raises(GraphCaptureError, match="capture/replay stream"):
        receipt.wait_before_read(torch.cuda.Stream())
    assert capture.host_transition_names == ("mjwarp.step_tensor",)
    eager = backend.step_tensor(inputs.ctrl)["completion"]
    assert eager.sequence > receipt.sequence


def test_packed_reset_reuses_device_column_selections(tmp_path: Path) -> None:
    backend = _backend(tmp_path, "packed")
    transaction = backend.bind_packed_reset()
    for _ in range(3):
        transaction._column_tensor([0], 1, "qpos")
        transaction._column_tensor(None, 1, "qpos")
    # One upload per distinct host selection; later resets reuse device storage.
    assert len(transaction._column_cache) == 2
