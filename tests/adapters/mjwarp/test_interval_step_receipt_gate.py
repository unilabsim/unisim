"""Real-CUDA tests for the mjwarp device interval step-receipt gate (#621).

A device interval plan follows an asynchronous ``step_tensor`` only once that
step's receipt passed a public read gate.  The gate is its own state: awaiting
a receipt orders device readers and leaves the host NumPy cache stale, while a
tensor reset makes that cache stale without any step being pending.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

# ruff: noqa: E402
from unisim import MjwarpBackend
from unisim.dr.interval import TensorIntervalPayload
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
    IntervalRandomizationPlan,
    IntervalTermOp,
)
from unisim.scene import SceneCfg

pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")
warp = pytest.importorskip("warp")

# A free unit sphere of inertia 1e-3 at rest in zero gravity: a 1 N wrench or
# a 1e-3 N.m torque changes its velocity by exactly one timestep unit per step,
# and nothing else ever changes its velocity.  Both frame sensors equal the
# free-joint qvel columns while the root is unrotated.
MODEL = """<mujoco model='unisim-test-mjwarp-interval-gate'>
  <option timestep='0.01' gravity='0 0 0'/>
  <worldbody>
    <body name='base'>
      <freejoint name='free'/>
      <geom type='sphere' size='0.05' mass='1'/>
    </body>
  </worldbody>
  <sensor>
    <framelinvel name='base_linvel' objtype='body' objname='base'/>
    <frameangvel name='base_angvel' objtype='body' objname='base'/>
  </sensor>
</mujoco>"""

_NUM_ENVS = 2
_DT = 0.01
_ROOT_INERTIA = 1e-3
_GATES = ("synchronize", "stream")

# (term, qvel column a staged wrench moves on the next step, qvel column the
# delta rewrites, axis, value)
_TERM_CASES = (
    pytest.param(INTERVAL_TERM_PUSH, 0, None, 0, 1.0, id="push"),
    pytest.param(INTERVAL_TERM_BODY_FORCE, 0, None, 0, 1.0, id="body-force"),
    pytest.param(INTERVAL_TERM_BODY_TORQUE, 5, None, 2, 1e-3, id="body-torque"),
    pytest.param(INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA, None, 0, 0, 0.2, id="linear-delta"),
    pytest.param(INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA, None, 3, 0, 1.0, id="angular-delta"),
)


def _make_backend(tmp_path: Path, name: str, *, graphs: bool = True) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp interval step-receipt gate tests require real CUDA")
    model_path = tmp_path / f"{name}.xml"
    model_path.write_text(MODEL, encoding="utf-8")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=_NUM_ENVS,
        sim_dt=_DT,
        base_name="base",
    )
    if not graphs:
        backend._cuda_graph_enabled = False
    return backend


def _vector(shape: tuple[int, ...], axis: int = 0, value: float = 0.0) -> Any:
    values = torch.zeros(shape, dtype=torch.float32, device="cuda")
    values[..., axis] = value
    return values


def _full(value: float) -> Any:
    return torch.full((_NUM_ENVS,), value, dtype=torch.float32, device="cuda")


def _ctrl(backend: MjwarpBackend) -> Any:
    # The model has no actuator, so the control tensor is (num_envs, 0).
    return torch.zeros((_NUM_ENVS, backend.num_actuators), dtype=torch.float32, device="cuda")


def _root_velocity(backend: MjwarpBackend) -> Any:
    return backend.get_state_views(("qvel",))["qvel"][:, :6].clone()


def _plan(
    backend: MjwarpBackend, term: str, *, axis: int = 0, value: float = 0.0
) -> IntervalRandomizationPlan:
    if term == INTERVAL_TERM_PUSH:
        push = TensorIntervalPayload(push_force=_vector((_NUM_ENVS, 3), axis, value))
        return IntervalRandomizationPlan(ops=(IntervalTermOp(term, push),))
    body_ids = torch.tensor([backend.get_body_id("base")], dtype=torch.int64, device="cuda")
    return IntervalRandomizationPlan(
        ops=(IntervalTermOp(term, _vector((_NUM_ENVS, 1, 3), axis, value), body_ids=body_ids),)
    )


def _linear_delta_plan(backend: MjwarpBackend, value: float = 0.1) -> IntervalRandomizationPlan:
    return _plan(backend, INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA, value=value)


def _await_receipt(receipt: Any, gate: str) -> None:
    if gate == "synchronize":
        receipt.wait_before_read()
    else:
        receipt.wait_before_read(torch.cuda.current_stream())


def _gated_step(backend: MjwarpBackend, gate: str) -> Any:
    """Advance one step, await its receipt, and return the live root velocity."""
    _await_receipt(backend.step_tensor(_ctrl(backend))["completion"], gate)
    return _root_velocity(backend)


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize(("term", "wrench_column", "delta_column", "axis", "value"), _TERM_CASES)
def test_awaited_receipt_releases_device_interval_terms_without_host_publication(
    tmp_path: Path,
    gate: str,
    term: str,
    wrench_column: int | None,
    delta_column: int | None,
    axis: int,
    value: float,
) -> None:
    backend = _make_backend(tmp_path, f"term-{term}-{gate}.xml")
    try:
        before = _gated_step(backend, gate)
        assert backend._host_cache_stale  # the read gate publishes nothing to the host

        with (
            patch.object(
                backend, "_sync_host_cache", side_effect=AssertionError("host publication leaked")
            ),
            patch.object(backend, "_refresh_host_cache", side_effect=AssertionError("D2H leaked")),
        ):
            backend.apply_interval_randomization(_plan(backend, term, axis=axis, value=value))
        assert backend._host_cache_stale

        expected = torch.zeros_like(before)
        if delta_column is None:
            # A staged wrench waits in the native channel for the next step.
            channel = slice(3, 6) if term == INTERVAL_TERM_BODY_TORQUE else slice(0, 3)
            staged = backend._stable_device_xfrc_view()[
                :, backend.get_body_id("base"), channel
            ].clone()
            torch.testing.assert_close(staged, _vector((_NUM_ENVS, 3), axis, value), rtol=0, atol=0)
            inertia = _ROOT_INERTIA if term == INTERVAL_TERM_BODY_TORQUE else 1.0
            expected[:, wrench_column] = _DT * value / inertia
            torch.testing.assert_close(
                _gated_step(backend, gate), before + expected, rtol=0, atol=1e-5
            )
        else:
            # A delta rewrites live qvel, and the forward replayed right after
            # it republishes the frame sensors from the rewritten value.
            expected[:, delta_column] = value
            torch.testing.assert_close(
                _root_velocity(backend), before + expected, rtol=0, atol=1e-6
            )
            sensordata = backend._stable_tensor_field_view("sensordata")[:, :6].clone()
            torch.testing.assert_close(sensordata, before + expected, rtol=0, atol=1e-5)
    finally:
        backend.close()


def test_stream_ordered_gate_releases_interval_plan_on_a_consumer_stream(
    tmp_path: Path,
) -> None:
    """The downstream shape: step, gate, sample, and apply on one owned stream."""
    backend = _make_backend(tmp_path, "consumer-stream.xml")
    try:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            receipt = backend.step_tensor(_ctrl(backend))["completion"]
            receipt.wait_before_read(stream)
            # The producer samples its term from the gated post-step state on
            # its own stream, which is not the backend execution stream.
            post_step = _root_velocity(backend)[:, 0]
            delta = torch.zeros((_NUM_ENVS, 1, 3), dtype=torch.float32, device="cuda")
            delta[:, 0, 0] = post_step + 0.1
            backend.apply_interval_randomization(
                IntervalRandomizationPlan(
                    ops=(
                        IntervalTermOp(
                            INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                            delta,
                            body_ids=torch.tensor(
                                [backend.get_body_id("base")], dtype=torch.int64, device="cuda"
                            ),
                        ),
                    )
                )
            )
            observed = _root_velocity(backend)[:, 0]
        stream.synchronize()

        torch.testing.assert_close(observed, post_step + 0.1, rtol=0, atol=1e-6)
    finally:
        backend.close()


@pytest.mark.parametrize("gate", _GATES)
@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_tensor_step_loop_applies_interval_plans_after_every_step(
    tmp_path: Path, gate: str, graphs: bool
) -> None:
    backend = _make_backend(tmp_path, f"loop-{gate}-{graphs}.xml", graphs=graphs)
    try:
        for tick in range(1, 8):
            _gated_step(backend, gate)
            backend.apply_interval_randomization(_linear_delta_plan(backend))
            # Every third read phase also stages a push.  The delta goes first:
            # a later plan replaces whatever the previous one staged, so the
            # push has to be the last plan of its read phase to be consumed.
            if tick % 3 == 0:
                backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))
            observed = _root_velocity(backend)[:, 0]
            torch.cuda.synchronize()
            # Every tick adds 0.1 m/s.  Every push adds dt * 1 N / 1 kg when the
            # following step consumes it.
            expected = 0.1 * tick + _DT * ((tick - 1) // 3)
            torch.testing.assert_close(observed, _full(expected), rtol=0, atol=1e-5)
    finally:
        backend.close()


def test_ungated_or_superseded_step_receipt_keeps_the_gate_closed(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, "ungated.xml")
    try:
        older = backend.step_tensor(_ctrl(backend))["completion"]
        with pytest.raises(
            RuntimeError, match="device interval randomization requires the previous tensor step"
        ):
            backend.apply_interval_randomization(_linear_delta_plan(backend))
        with pytest.raises(
            RuntimeError, match="device push requires the previous tensor step receipt"
        ):
            backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))

        # A newer step supersedes the first receipt: awaiting the older one
        # says nothing about the step that interval staging would follow.
        newest = backend.step_tensor(_ctrl(backend))["completion"]
        older.wait_before_read()
        with pytest.raises(RuntimeError, match="previous tensor step receipt"):
            backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))
        newest.wait_before_read()
        backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))
        assert backend._device_xfrc_pending
    finally:
        backend.close()


def test_backend_device_barrier_releases_the_gate_without_a_read_gate(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, "barrier.xml")
    try:
        # A host read ends with a device-wide barrier: nothing is running
        # after it, so the step it published needs no separate read gate.
        backend.step_tensor(_ctrl(backend))
        backend.get_physics_state()
        backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))
        assert backend._device_xfrc_pending
    finally:
        backend.close()


def test_stale_host_cache_without_a_pending_step_does_not_close_the_gate(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path, "stale-without-step.xml")
    try:
        # A tensor reset publishes no receipt.  It leaves the host cache stale
        # without any step being pending.
        qpos = backend.get_state_views(("qpos",))["qpos"].clone()
        qvel = backend.get_state_views(("qvel",))["qvel"].clone()
        rows = torch.arange(_NUM_ENVS, dtype=torch.int64, device="cuda")
        backend.set_state_tensor(rows, qpos, qvel)
        assert backend._host_cache_stale
        backend.apply_interval_randomization(_linear_delta_plan(backend))

        # The delta itself leaves the host cache stale too, so a second plan
        # in the same read phase must not be refused either.
        assert backend._host_cache_stale
        backend.apply_interval_randomization(_plan(backend, INTERVAL_TERM_PUSH, value=1.0))
        torch.testing.assert_close(_root_velocity(backend)[:, 0], _full(0.1), rtol=0, atol=1e-6)
    finally:
        backend.close()


def test_device_velocity_delta_runs_its_write_and_forward_on_the_execution_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a caller-owned stream the qvel write and the forward must still be ordered."""
    backend = _make_backend(tmp_path, "execution-stream.xml")
    try:
        _await_receipt(backend.step_tensor(_ctrl(backend))["completion"], "synchronize")
        device = backend.get_state_views(("qpos",))["qpos"].device
        forward_streams: list[int] = []
        forward = backend._execute_device_forward

        def recording_forward() -> None:
            forward_streams.append(torch.cuda.current_stream().cuda_stream)
            forward()

        monkeypatch.setattr(backend, "_execute_device_forward", recording_forward)
        consumer = torch.cuda.Stream(device=device)
        with torch.cuda.stream(consumer):
            backend.apply_interval_randomization(
                _plan(backend, INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA, value=0.2)
            )
        consumer.synchronize()
        torch.cuda.synchronize()

        execution = backend._torch_execution_stream(device).cuda_stream
        assert consumer.cuda_stream != execution
        # The qvel write precedes the forward inside one stream scope.
        assert forward_streams == [execution]
        sensordata = backend._stable_tensor_field_view("sensordata")[:, 0].clone()
        torch.testing.assert_close(sensordata, _full(0.2), rtol=0, atol=1e-5)
    finally:
        backend.close()


def test_captured_step_receipt_read_gate_releases_the_gate(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, "captured.xml")
    try:
        _await_receipt(backend.step_tensor(_ctrl(backend))["completion"], "synchronize")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with backend.torch_graph_capture_scope():
                receipt = backend.step_tensor(_ctrl(backend))["completion"]
                capture_stream = torch.cuda.current_stream()

        with pytest.raises(RuntimeError, match="previous tensor step receipt"):
            backend.apply_interval_randomization(_linear_delta_plan(backend))
        receipt.wait_before_read(capture_stream)
        backend.apply_interval_randomization(_linear_delta_plan(backend))
        torch.testing.assert_close(_root_velocity(backend)[:, 0], _full(0.1), rtol=0, atol=1e-6)
    finally:
        backend.close()
