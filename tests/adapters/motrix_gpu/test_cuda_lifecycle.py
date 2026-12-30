"""Real CUDA checks for the Motrix GPU tensor and capture lifecycle."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import create_backend
from unisim.backend.motrix_gpu.dependencies import motrix_gpu_available
from unisim.conformance import assert_backend_conformance
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

MODEL = """
<mujoco model="motrix_gpu_test">
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size=".15 .13 .12" mass="1"/>
      <body name="arm" pos=".2 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="box" size=".1 .05 .04" mass=".1"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="drive" joint="hinge" kp="4" kv=".3"/></actuator>
  <sensor><framepos name="base_pos" objtype="body" objname="base"/></sensor>
</mujoco>
"""


@pytest.fixture
def cuda_backend(tmp_path):
    torch = pytest.importorskip("torch")
    if not motrix_gpu_available() or not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("Motrix GPU requires its optional NVIDIA CUDA runtime")
    model = tmp_path / "robot.xml"
    model.write_text(MODEL)
    backend = create_backend(
        "motrix_gpu", scene=SceneCfg(model_file=str(model)), num_envs=4, device="cuda"
    )
    try:
        yield backend, torch
    finally:
        backend.close()


def test_default_stream_tensor_lifecycle_and_reset_baseline(cuda_backend):
    backend, torch = cuda_backend
    assert_backend_conformance(backend)
    state = backend.get_state_views(device="cuda")
    ctrl = torch.zeros((4, 1), device="cuda")
    backend.step_tensor(ctrl, 2)
    before = backend.get_physics_state().copy()
    assert np.isfinite(before).all()
    mask = torch.tensor([True, False, False, True], device="cuda")
    qpos = state["qpos"].clone()
    qpos[mask, 2] += 1.0
    backend.set_state_tensor_mask(mask, qpos, state["qvel"].clone())
    after = backend.get_physics_state()
    np.testing.assert_array_equal(after[[1, 2]], before[[1, 2]])
    np.testing.assert_array_equal(after[[0, 3], 0], np.zeros(2))
    torch.testing.assert_close(backend.get_sensor_view("base_pos")[mask, 2], qpos[mask, 2])


def test_external_capture_replays_changing_masks_and_gain_overrides(cuda_backend):
    backend, torch = cuda_backend
    state = backend.get_state_views(device="cuda")
    ctrl = torch.zeros((4, 1), device="cuda")
    qpos = state["qpos"].clone()
    qvel = torch.zeros_like(state["qvel"])
    mask = torch.zeros(4, dtype=torch.bool, device="cuda")
    kp = torch.full((4, 1), 4.0, device="cuda")
    payload = TensorResetRandomizationPayload(kp=kp)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        backend.step_tensor(ctrl, 2)
        backend.set_state_tensor_mask(mask, qpos, qvel, payload)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), backend.torch_graph_capture_scope():
        backend.step_tensor(ctrl, 2)
        backend.set_state_tensor_mask(mask, qpos, qvel, payload)

    for row, gain in ((1, 5.0), (3, 6.0)):
        mask.zero_()
        mask[row] = True
        kp[row] = gain
        graph.replay()
        backend.tensor_validation_verdicts().flush()
        torch.testing.assert_close(state["qpos"][row], qpos[row])
        assert torch.all(state["qpos"][~mask, 2] < qpos[~mask, 2])
    np.testing.assert_allclose(backend.get_reset_term_default("kp")[:, 0], [4, 5, 4, 6])
    del graph


def test_graph_reset_overrides_and_validation(cuda_backend):
    backend, torch = cuda_backend
    state = backend.get_state_views()
    q, v = state["qpos"].clone(), state["qvel"].clone()
    terms = (
        "gravity",
        "dof_damping",
        "dof_armature",
        "dof_frictionloss",
        "geom_size",
        "geom_solref",
        "geom_solimp",
    )
    assert set(terms) <= backend.get_tensor_capabilities().packed_reset_fields
    baseline = {name: backend.get_reset_term_default(name) for name in terms}
    fields = {
        name: torch.tensor(value, device="cuda").expand(4, *value.shape).clone()
        for name, value in baseline.items()
    }
    fields["gravity"][:, 2] = -3
    for name in ("dof_damping", "dof_armature", "dof_frictionloss"):
        fields[name][:, -1] = 0.02
    fields["geom_size"] *= 0.8
    fields["geom_solref"][:, :, 0] = 0.04
    fields["geom_solimp"][:, :, 1] = 0.93
    mask = torch.zeros(4, device="cuda", dtype=torch.bool)
    payload = TensorResetRandomizationPayload(**fields)
    backend.set_state_tensor_mask(mask, q, v, payload)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), backend.torch_graph_capture_scope():
        backend.set_state_tensor_mask(mask, q, v, payload)
    for row in (0, 2):
        mask.zero_()
        mask[row] = True
        graph.replay()
        backend.tensor_validation_verdicts().flush()
    for name, values in fields.items():
        live = backend.get_reset_term_default(name)
        np.testing.assert_allclose(live[[0, 2]], values.cpu().numpy()[[0, 2]])
        np.testing.assert_array_equal(live[[1, 3]], np.stack([baseline[name]] * 2))
    backend.step_tensor(torch.zeros((4, 1), device="cuda"), 4)
    assert torch.all(state["qvel"][[0, 2], 2] > state["qvel"][[1, 3], 2])
    fields["geom_size"][2, 0, 0] = -1
    graph.replay()
    with pytest.raises(ValueError, match="geom_size"):
        backend.tensor_validation_verdicts().flush()
    assert backend.get_reset_term_default("geom_size")[2, 0, 0] > 0


def test_wrenches_last_one_control_step_and_reset_selected_rows(cuda_backend):
    from unisim.dr.interval import IntervalTermOp, TensorIntervalPayload
    from unisim.dr.types import IntervalRandomizationPlan

    backend, torch = cuda_backend
    state = backend.get_state_views()
    ctrl = torch.zeros((4, 1), device="cuda")
    ids = backend.get_body_ids(["base"])
    force = np.zeros((4, 1, 3), dtype=np.float32)
    force[..., 0] = 1.0
    backend.apply_body_force(ids, force)
    body = torch.as_tensor(ids, device="cuda")
    loads = torch.as_tensor(force, device="cuda")
    plan = IntervalRandomizationPlan(
        ops=(
            IntervalTermOp("push", TensorIntervalPayload(push_force=loads[:, 0])),
            IntervalTermOp("body_force", loads, body),
            IntervalTermOp("body_torque", loads * 0.1, body),
        )
    )
    backend.apply_interval_randomization(plan)
    mask = torch.tensor([False, True, False, True], device="cuda")
    backend.set_state_tensor_mask(mask, state["qpos"].clone(), state["qvel"].clone())
    staged = backend._link_wrenches[:, int(ids[0])]
    assert torch.all(staged[mask] == 0)
    assert torch.all(staged[~mask, 0] == 3)
    assert torch.all(staged[~mask, 3] == 0.1)
    backend.step_tensor(ctrl, 4)
    assert torch.all(staged == 0)
    vx = state["qvel"][:, 0].clone()
    assert torch.all(vx[~mask] > 0)
    torch.testing.assert_close(vx[mask], torch.zeros_like(vx[mask]), atol=1e-7, rtol=0)
    backend.step_tensor(ctrl, 4)
    torch.testing.assert_close(state["qvel"][:, 0], vx, atol=1e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="body_ids"):
        backend.apply_body_force(np.array([-1]), force)
    assert torch.all(staged == 0)


def test_graph_wrench_replays_with_live_body_ids(cuda_backend):
    from unisim.dr.interval import IntervalTermOp
    from unisim.dr.types import IntervalRandomizationPlan

    backend, torch = cuda_backend
    ids = torch.tensor([0], device="cuda")
    force = torch.zeros((4, 1, 3), device="cuda")
    plan = IntervalRandomizationPlan(ops=(IntervalTermOp("body_force", force, ids),))
    ctrl = torch.zeros((4, 1), device="cuda")
    backend.apply_interval_randomization(plan)
    backend.step_tensor(ctrl, 2)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), backend.torch_graph_capture_scope():
        backend.apply_interval_randomization(plan)
        backend.step_tensor(ctrl, 2)
    force[:, 0, 0] = 1.0
    graph.replay()
    backend.tensor_validation_verdicts().flush()
    assert torch.all(backend.get_state_views()["qvel"][:, 0] > 0)
    assert torch.all(backend._link_wrenches == 0)
    ids.fill_(-1)
    graph.replay()
    with pytest.raises(ValueError, match="body_ids"):
        backend.tensor_validation_verdicts().flush()


def test_graph_preserves_early_step_error_bits(cuda_backend, monkeypatch):
    backend, torch = cuda_backend
    ctrl = torch.zeros((4, 1), device="cuda")
    backend.step_tensor(ctrl, 2)
    model = backend._model
    flags = torch.zeros((2, 4), dtype=torch.int32, device="cuda")
    substeps = iter(flags.unbind())

    class StepRecorder:
        def __getattr__(self, name):
            return getattr(model, name)

        def step_no_capture(self, data, **kwargs):
            model.step_no_capture(data, **kwargs)
            backend._step_result.copy_(next(substeps))

    monkeypatch.setattr(backend, "_model", StepRecorder())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream), backend.torch_graph_capture_scope():
        result = backend.step_tensor(ctrl, 2)
    flags[0, 1] = 1
    flags[0, 2] = 2
    flags[1, 2] = 4
    graph.replay()
    assert result["step_result"].tolist() == [0, 1, 6, 0]
    flags.zero_()
    graph.replay()
    assert result["step_result"].tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="StepError"):
        backend.tensor_validation_verdicts().flush()
    backend.tensor_validation_verdicts().flush()
