"""Real-CUDA MJWarp floating-root servo acceptance tests (#582)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from unisim import (
    FloatingRootServoConfig,
    FloatingRootServoGainRandomization,
    assert_floating_root_servo_conformance,
    create_backend,
)
from unisim.backend.graph_capture import GraphCaptureError
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg
from unisim.scene.entities import ModelSourceDescriptor, SceneEntitySpec
from unisim.utils.math import np_quat_from_angle_axis

pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")
warp = pytest.importorskip("warp")

_DT = 0.001
_FREE_XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <body name="root">
      <freejoint name="root_free"/>
      <inertial mass="1" pos="0.2 0 0.1" diaginertia="0.01 0.02 0.03"/>
      <geom type="sphere" size="0.05" mass="0"/>
      <body name="finger" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial mass="0.1" pos="0 0 0" diaginertia="0.001 0.001 0.001"/>
        <geom type="sphere" size="0.01" mass="0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="finger_motor" joint="hinge"/></actuator>
</mujoco>
"""
_COMPOSITE_XML = _FREE_XML.replace(
    '<body name="root">\n      <freejoint name="root_free"/>',
    '<body name="mount_x"><joint name="px" type="slide" axis="1 0 0"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="mount_y"><joint name="py" type="slide" axis="0 1 0"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="mount_z"><joint name="pz" type="slide" axis="0 0 1"/>'
    '<inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>'
    '<body name="root"><joint name="root_ball" type="ball"/>',
).replace(
    "</body>\n  </worldbody>",
    "</body></body></body></body>\n  </worldbody>",
)


def _backend(
    tmp_path: Path, kind="mjwarp", xml=_FREE_XML, name="model.xml", num_envs=2, **options
):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml)
    if kind == "mjwarp":
        warp.init()
        if not bool(warp.get_device().is_cuda):
            pytest.skip("floating-root servo acceptance requires real CUDA")
    kwargs = {"np_dtype": np.float64} if kind == "mujoco" else {"nconmax": 32, "njmax": 32}
    kwargs.update(options)
    backend = create_backend(
        kind, SceneCfg(model_file=str(path)), num_envs=num_envs, sim_dt=_DT, **kwargs
    )
    backend.materialize()
    return backend


def _configure(backend, body_name="root", **kwargs) -> None:
    values = {"kp_t": 12.0, "kd_t": 3.0, "kp_r": 2.0, "kd_r": 0.4, **kwargs}
    backend.configure_floating_root_servo(FloatingRootServoConfig(body_name, **values))


def _target(angle=1.2) -> np.ndarray:
    axis = np.array([1.0, -2.0, 0.5])
    axis /= np.linalg.norm(axis)
    return np.concatenate((np.array([0.1, -0.05, 0.08]), np_quat_from_angle_axis(angle, axis)))


def _ctrl(backend, value=0.0):
    return torch.full(
        (backend.num_envs, backend.num_actuators),
        value,
        dtype=torch.float32,
        device=backend._persistent_joint_f.device,
    )


def test_mujoco_parity_nsteps_and_eager_graph_parity(tmp_path) -> None:
    cpu = _backend(tmp_path, "mujoco", name="cpu.xml")
    batched = _backend(tmp_path / "batch", name="batched.xml")
    singles = _backend(tmp_path / "singles", name="singles.xml")
    eager = _backend(tmp_path / "eager", name="eager.xml")
    try:
        for backend in (cpu, batched, singles, eager):
            _configure(backend)
            backend.set_floating_root_servo_target("root", _target(4.5))
        eager._cuda_graph_enabled = False
        batched._host_step(np.zeros((2, 1)), nsteps=12)
        eager._host_step(np.zeros((2, 1)), nsteps=12)
        cpu._host_step(np.zeros((2, 1)), nsteps=12)
        for _ in range(12):
            singles._host_step(np.zeros((2, 1)), nsteps=1)
        np.testing.assert_allclose(batched._qpos_cache, singles._qpos_cache, atol=0, rtol=0)
        np.testing.assert_allclose(batched._qvel_cache, singles._qvel_cache, atol=0, rtol=0)
        np.testing.assert_allclose(batched._qpos_cache, eager._qpos_cache, atol=0, rtol=0)
        np.testing.assert_allclose(batched._qvel_cache, eager._qvel_cache, atol=0, rtol=0)
        np.testing.assert_allclose(batched._qpos_cache, cpu._qpos_view, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(batched._qvel_cache, cpu._qvel_view, atol=2e-5, rtol=2e-5)
        for field in ("force", "torque"):
            np.testing.assert_allclose(
                getattr(batched.get_floating_root_servo_wrench("root"), field),
                getattr(cpu.get_floating_root_servo_wrench("root"), field),
                atol=2e-5,
                rtol=2e-5,
            )
    finally:
        for backend in (cpu, batched, singles, eager):
            backend.close()


def test_tensor_targets_gains_readback_and_selected_device_reset(tmp_path) -> None:
    backend = _backend(tmp_path)
    try:
        randomization = FloatingRootServoGainRandomization(
            kp_t=(8.0, 8.0), kd_t=(2.0, 2.0), kp_r=(4.0, 4.0), kd_r=(1.0, 1.0)
        )
        backend.configure_floating_root_servo(
            FloatingRootServoConfig("root", reset_randomization=randomization)
        )
        device = backend._persistent_joint_f.device
        gains = torch.tensor([[3.0, 5.0, 6.0, 7.0]], device=device).expand(2, -1).contiguous()
        backend.set_floating_root_servo_gains_tensor("root", gains)
        targets = torch.tensor(
            [[0.1, 0, 0, 1, 0, 0, 0], [0.2, 0, 0, 1, 0, 0, 0]],
            dtype=torch.float32,
            device=device,
        )
        rows = torch.tensor([1], dtype=torch.int64, device=device)
        backend.set_floating_root_servo_target_tensor("root", targets[1:], rows)
        backend.set_floating_root_servo_target_tensor(
            "root", targets[:1], torch.tensor([0], device=device)
        )
        backend.set_floating_root_servo_gains("root", kp_t=9.0, env_ids=[1])
        with (
            patch.object(backend, "_refresh_host_cache", side_effect=AssertionError("D2H leaked")),
            patch.object(backend, "_sync_host_cache", side_effect=AssertionError("sync leaked")),
        ):
            receipt = backend.step_tensor(_ctrl(backend), nsteps=1)["completion"]
        receipt.wait_before_read()
        wrench = backend.get_floating_root_servo_wrench_tensor("root")
        assert wrench.force is backend._floating_root_servos["root"].applied_force
        np.testing.assert_allclose(wrench.force[:, 0].cpu(), [0.3, 1.8], atol=2e-5, rtol=2e-5)

        views = backend.get_state_views(("qpos", "qvel"))
        backend.set_state_tensor(rows, views["qpos"][rows].clone(), views["qvel"][rows].clone())
        current = backend.get_floating_root_servo_gains("root")
        np.testing.assert_array_equal(current.kp_t, [3, 8])
        np.testing.assert_array_equal(current.kd_t, [5, 2])
        np.testing.assert_array_equal(current.kp_r, [6, 4])
        np.testing.assert_array_equal(current.kd_r, [7, 1])
        mask = torch.tensor([True, False], dtype=torch.bool, device=device)
        views = backend.get_state_views(("qpos", "qvel"))
        backend.set_state_tensor_mask(mask, views["qpos"].clone(), views["qvel"].clone())
        np.testing.assert_array_equal(backend.get_floating_root_servo_gains("root").kp_t, [8, 8])
    finally:
        backend.close()


@pytest.mark.parametrize("mask_reset", [False, True], ids=["selected", "mask"])
@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_async_servo_step_reset_orders_device_randomization(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mask_reset: bool, graphs: bool
) -> None:
    backend = _backend(tmp_path)
    try:
        randomization = FloatingRootServoGainRandomization(
            kp_t=(8.0, 8.0), kd_t=(2.0, 2.0), kp_r=(4.0, 4.0), kd_r=(1.0, 1.0)
        )
        backend.configure_floating_root_servo(
            FloatingRootServoConfig("root", reset_randomization=randomization)
        )
        if not graphs:
            backend._cuda_graph_enabled = False
        device = backend._persistent_joint_f.device
        initial = torch.tensor([[1.0, 3.0, 5.0, 7.0]], device=device).expand(2, -1)
        backend.set_floating_root_servo_gains_tensor("root", initial.contiguous())
        backend.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])
        views = backend.get_state_views(("qpos", "qvel"))
        reset_qpos = views["qpos"].clone()
        reset_qvel = torch.zeros_like(views["qvel"])
        servo = backend._floating_root_servos["root"]
        execution_handle = backend._torch_execution_stream(device).cuda_stream
        randomize = servo.randomize_device
        randomize_streams = []

        def record_randomize_stream(*args, **kwargs):
            randomize_streams.append(torch.cuda.current_stream(device).cuda_stream)
            return randomize(*args, **kwargs)

        monkeypatch.setattr(servo, "randomize_device", record_randomize_stream)
        backend.step_tensor(_ctrl(backend), nsteps=8)
        caller_stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(caller_stream):
            if mask_reset:
                backend.set_state_tensor_mask(
                    torch.tensor([True, False], dtype=torch.bool, device=device),
                    reset_qpos,
                    reset_qvel,
                )
            else:
                backend.set_state_tensor(
                    torch.tensor([0], dtype=torch.int64, device=device),
                    reset_qpos[:1],
                    reset_qvel[:1],
                )
        torch.cuda.synchronize()

        assert randomize_streams == [execution_handle]
        gains = backend.get_floating_root_servo_gains("root")
        np.testing.assert_array_equal(gains.kp_t, [8, 1])
        np.testing.assert_array_equal(gains.kd_t, [2, 3])
        np.testing.assert_array_equal(gains.kp_r, [4, 5])
        np.testing.assert_array_equal(gains.kd_r, [1, 7])
        torch.testing.assert_close(
            backend.get_state_views(("qpos",))["qpos"][0], reset_qpos[0], rtol=0, atol=0
        )
    finally:
        backend.close()


@pytest.mark.parametrize("mask_reset", [False, True], ids=["selected", "mask"])
def test_external_capture_servo_randomization_fails_closed_before_writes(
    tmp_path, mask_reset: bool
) -> None:
    backend = _backend(tmp_path)
    try:
        randomization = FloatingRootServoGainRandomization(
            kp_t=(8.0, 11.0), kd_t=(2.0, 4.0), kp_r=(4.0, 7.0), kd_r=(1.0, 3.0)
        )
        backend.configure_floating_root_servo(
            FloatingRootServoConfig("root", reset_randomization=randomization)
        )
        device = backend._persistent_joint_f.device
        views = backend.get_state_views(("qpos", "qvel"))
        servo = backend._floating_root_servos["root"]
        qpos_before = views["qpos"].clone()
        qvel_before = views["qvel"].clone()
        gains_before = servo.gains.clone()
        generator_before = servo._generator.get_state()
        mass_before = backend._device_model.body_mass.numpy().copy()
        mass_mirror_before = backend._dr_body_mass.copy()
        ctrl = _ctrl(backend)
        reset_mask = torch.tensor([True, False], dtype=torch.bool, device=device)
        rows = torch.tensor([0], dtype=torch.int64, device=device)
        reset_qpos = qpos_before + 0.25
        reset_qvel = qvel_before + 0.5
        full_mass = torch.full((2, backend._nbody), 5.0, dtype=torch.float32, device=device)
        selected_mass = full_mass[:1].clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with backend.torch_graph_capture_scope():
                ctrl.zero_()  # Keep the otherwise rejected capture non-empty.
                with pytest.raises(GraphCaptureError, match="private torch.Generator"):
                    if mask_reset:
                        backend.set_state_tensor_mask(
                            reset_mask,
                            reset_qpos,
                            reset_qvel,
                            TensorResetRandomizationPayload(body_mass=full_mass),
                        )
                    else:
                        backend.set_state_tensor(
                            rows,
                            reset_qpos[:1],
                            reset_qvel[:1],
                            TensorResetRandomizationPayload(body_mass=selected_mass),
                        )
        assert backend._external_capture is None
        torch.cuda.synchronize()

        torch.testing.assert_close(views["qpos"], qpos_before, rtol=0, atol=0)
        torch.testing.assert_close(views["qvel"], qvel_before, rtol=0, atol=0)
        torch.testing.assert_close(servo.gains, gains_before, rtol=0, atol=0)
        assert torch.equal(servo._generator.get_state(), generator_before)
        np.testing.assert_array_equal(backend._device_model.body_mass.numpy(), mass_before)
        np.testing.assert_array_equal(backend._dr_body_mass, mass_mirror_before)
    finally:
        backend.close()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("target", [0, 0, 0, 0, 0, 0, 0], "target quaternion must be non-zero"),
        ("target", [float("nan"), 0, 0, 1, 0, 0, 0], "servo target must contain finite values"),
        ("gains", [1.0, -1.0, 1.0, 1.0], "servo gains must be non-negative"),
    ),
    ids=["zero-quaternion", "nan-position", "negative-gain"],
)
def test_tensor_setters_reject_invalid_values_before_writing(
    tmp_path, field, value, message
) -> None:
    backend = _backend(tmp_path)
    try:
        _configure(backend)
        table = getattr(backend._floating_root_servos["root"], field)
        before = table.clone()
        tensor = torch.tensor(value, dtype=torch.float32, device=table.device)
        with pytest.raises(ValueError, match=message):
            getattr(backend, f"set_floating_root_servo_{field}_tensor")(
                "root", tensor.repeat(backend.num_envs, 1)
            )
        torch.testing.assert_close(table, before, rtol=0, atol=0)
    finally:
        backend.close()


@pytest.mark.parametrize("rows", ([0, 0], [0, 2], [0, -1]), ids=["duplicate", "above", "negative"])
def test_tensor_setters_reject_invalid_env_indices_before_writing(tmp_path, rows) -> None:
    backend = _backend(tmp_path)
    try:
        _configure(backend)
        servo = backend._floating_root_servos["root"]
        before = servo.target.clone()
        target = torch.tensor([[0.0, 0, 0, 1, 0, 0, 0]] * len(rows), device=servo.target.device)
        index = torch.tensor(rows, dtype=torch.int64, device=servo.target.device)
        with pytest.raises(ValueError, match="floating-root servo env_indices"):
            backend.set_floating_root_servo_target_tensor("root", target, index)
        torch.testing.assert_close(servo.target, before, rtol=0, atol=0)
    finally:
        backend.close()


_SERVO_WRITE_VERDICTS = {
    "floating-root servo target:servo_target",
    "floating-root servo gains:non_negative",
    "floating-root servo env_indices:rows",
}


def test_deferred_tensor_setters_latch_verdicts_without_host_reads(tmp_path) -> None:
    backend = _backend(tmp_path, defer_tensor_validation=True)
    try:
        _configure(backend)
        servo = backend._floating_root_servos["root"]
        device = servo.target.device
        rows = torch.tensor([0], dtype=torch.int64, device=device)
        target = torch.tensor([[0.1, 0, 0, 2, 0, 0, 0]] * backend.num_envs, device=device)
        gains = torch.tensor([[3.0, 5.0, 6.0, 7.0]] * backend.num_envs, device=device)

        def writes() -> None:
            backend.set_floating_root_servo_target_tensor("root", target)
            backend.set_floating_root_servo_gains_tensor("root", gains)
            backend.set_floating_root_servo_target_tensor("root", target[:1], rows)
            backend.set_floating_root_servo_gains_tensor("root", gains[:1], rows)
            backend.step_tensor(_ctrl(backend), nsteps=2)

        writes()  # eager warm-up creates every verdict flag
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            writes()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        expected = target.clone()
        expected[:, 3] = 1.0  # the (2, 0, 0, 0) quaternion is normalized on write
        torch.testing.assert_close(servo.target, expected, rtol=0, atol=0)
        torch.testing.assert_close(servo.gains, gains, rtol=0, atol=0)
        verdicts = backend.tensor_validation_verdicts()
        assert verdicts is not None and _SERVO_WRITE_VERDICTS <= set(verdicts.names)
        backend.flush_tensor_validation()

        target[1, 3:] = 0.0
        gains[0, 1] = -1.0
        backend.set_floating_root_servo_target_tensor("root", target)
        backend.set_floating_root_servo_gains_tensor("root", gains)
        with pytest.raises(ValueError) as caught:
            backend.flush_tensor_validation()
        assert "floating-root servo target quaternion must be non-zero" in str(caught.value)
        assert "floating-root servo gains must be non-negative" in str(caught.value)
        backend.flush_tensor_validation()  # the failing flush cleared every flag
    finally:
        backend.close()


def test_deferred_out_of_range_servo_rows_fail_closed_at_flush(tmp_path) -> None:
    backend = _backend(tmp_path, defer_tensor_validation=True)
    try:
        _configure(backend)
        servo = backend._floating_root_servos["root"]
        target = torch.tensor([[0.1, 0, 0, 1, 0, 0, 0]], device=servo.target.device)
        first = torch.tensor([0], dtype=torch.int64, device=servo.target.device)
        backend.set_floating_root_servo_target_tensor("root", target, first)
        torch.cuda.synchronize()
        index = torch.tensor([backend.num_envs], dtype=torch.int64, device=servo.target.device)
        backend.set_floating_root_servo_target_tensor("root", target, index)
        torch.cuda.synchronize()  # the clamped row is scattered; no device-side assert
        with pytest.raises(ValueError, match="floating-root servo env_indices must contain"):
            backend.flush_tensor_validation()
    finally:
        backend.close()


def test_external_capture_records_servo_writes_and_defers_verdicts(tmp_path) -> None:
    eager = _backend(tmp_path / "eager", name="eager.xml")
    graphed = _backend(tmp_path / "graphed", name="graphed.xml")
    try:
        for backend in (eager, graphed):
            _configure(backend)
        device = graphed._floating_root_servos["root"].target.device
        # Static graph inputs: refilled before every replay, never reallocated.
        target = torch.tensor([[0.1, 0, 0, 2, 0, 0, 0]] * graphed.num_envs, device=device)
        gains = torch.tensor([[3.0, 5.0, 6.0, 7.0]] * graphed.num_envs, device=device)
        rows = torch.tensor([1], dtype=torch.int64, device=device)
        selected = target[:1].clone()
        ctrl = _ctrl(graphed)

        def refill(k: int) -> None:
            target[:, 0] = 0.1 + 0.01 * k
            selected[:, 1] = -0.02 * k

        def writes(backend) -> None:
            backend.set_floating_root_servo_target_tensor("root", target)
            backend.set_floating_root_servo_gains_tensor("root", gains)
            backend.set_floating_root_servo_target_tensor("root", selected, rows)
            backend.step_tensor(ctrl, nsteps=2)

        def cycle(backend, k: int) -> None:
            refill(k)
            writes(backend)

        def snapshot(backend) -> dict[str, torch.Tensor]:
            servo = backend._floating_root_servos["root"]
            state = backend.get_state_views(("qpos", "qvel"))
            return {
                **{name: value.clone() for name, value in state.items()},
                "target": servo.target.clone(),
                "gains": servo.gains.clone(),
            }

        def assert_matches_eager() -> None:
            expected = snapshot(eager)
            for name, value in snapshot(graphed).items():
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

        for backend in (eager, graphed):  # warm every captured operation eagerly
            cycle(backend, 0)
        refill(1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with graphed.torch_graph_capture_scope() as capture:
                writes(graphed)
        verdicts = graphed.tensor_validation_verdicts()
        assert verdicts is not None and _SERVO_WRITE_VERDICTS <= set(verdicts.names)
        assert capture.host_transition_names == ("mjwarp.step_tensor",)
        graph.replay()  # capture records without executing
        capture.replay_host_transitions()
        cycle(eager, 1)
        torch.cuda.synchronize()
        assert_matches_eager()
        graphed.flush_tensor_validation()

        for k in range(2, 8):
            refill(k)
            capture.check_replay_guards()
            graph.replay()
            capture.replay_host_transitions()
            cycle(eager, k)
            torch.cuda.synchronize()
            assert_matches_eager()

        refill(8)
        target[0, 3:] = 0.0  # a zero quaternion reaches the captured write
        capture.check_replay_guards()
        graph.replay()
        capture.replay_host_transitions()
        with pytest.raises(ValueError, match="target quaternion must be non-zero"):
            graphed.flush_tensor_validation()
        graphed.flush_tensor_validation()  # flags were cleared by the failing flush
    finally:
        eager.close()
        graphed.close()


def test_generalized_body_actuator_and_interval_channels_stay_additive(tmp_path) -> None:
    servo = _backend(tmp_path / "servo", name="servo.xml")
    reference = _backend(tmp_path / "reference", name="reference.xml")
    try:
        servo.configure_floating_root_servo(FloatingRootServoConfig("root", kp_t=10))
        servo.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])
        for index, backend in enumerate((servo, reference)):
            device = backend._persistent_joint_f.device
            joint_f = torch.zeros((2, backend._nv), dtype=torch.float32, device=device)
            joint_f[:, 0] = 0.2
            body_f = torch.zeros((2, backend._nbody, 6), dtype=torch.float32, device=device)
            if index == 1:
                body_f[:, 1, 0] = 1.0
                body_f[:, 1, 4] = -0.1
            backend.set_generalized_force_tensor(joint_f=joint_f, body_f=body_f)
            backend.apply_body_force(
                np.array([1]), np.tile(np.array([0.3, 0, 0], dtype=np.float32), (2, 1, 1))
            )
        servo._host_step(np.full((2, 1), 0.04, dtype=np.float32))
        reference._host_step(np.full((2, 1), 0.04, dtype=np.float32))
        np.testing.assert_allclose(servo._qpos_cache, reference._qpos_cache, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(servo._qvel_cache, reference._qvel_cache, atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(
            servo._persistent_joint_f[:, 0].cpu(), np.full(2, 0.2, dtype=np.float32)
        )
        np.testing.assert_array_equal(servo._persistent_body_f.cpu(), 0.0)
    finally:
        servo.close()
        reference.close()


def test_free_composite_and_exact_180_sign_equivalence(tmp_path) -> None:
    free = _backend(tmp_path / "free", name="free.xml")
    composite = _backend(tmp_path / "composite", xml=_COMPOSITE_XML, name="composite.xml")
    try:
        for backend, body_name in ((free, "root"), (composite, "mount_x")):
            _configure(backend, body_name)
            backend.set_floating_root_servo_target(body_name, _target(2.2))
        free._host_step(np.zeros((2, 1)), nsteps=3)
        composite._host_step(np.zeros((2, 1)), nsteps=3)
        np.testing.assert_allclose(free._qpos_cache[:, :7], composite._qpos_cache[:, :7], atol=3e-5)
        np.testing.assert_allclose(free._qvel_cache[:, :6], composite._qvel_cache[:, :6], atol=3e-4)

        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        quaternion = np_quat_from_angle_axis(np.pi, axis)
        device = free._persistent_joint_f.device
        rows = torch.arange(2, dtype=torch.int64, device=device)
        torques = []
        for sign in (1.0, -1.0):
            views = free.get_state_views(("qpos", "qvel"))
            qpos = torch.zeros_like(views["qpos"])
            qpos[:, 3] = 1.0
            free.set_state_tensor(rows, qpos, torch.zeros_like(views["qvel"]))
            target = np.concatenate((np.zeros(3), sign * quaternion))
            free.set_floating_root_servo_target("root", target)
            free._host_step(np.zeros((2, 1)))
            torques.append(free.get_floating_root_servo_wrench("root").torque)
        np.testing.assert_allclose(torques[0], torques[1], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(torques[0], axis=-1), 2 * np.pi, atol=2e-5)
    finally:
        free.close()
        composite.close()


def test_public_conformance_helper(tmp_path) -> None:
    backend = _backend(tmp_path)
    try:
        assert_floating_root_servo_conformance(backend, "root")
    finally:
        backend.close()


def test_force_and_torque_limits_match_mujoco(tmp_path) -> None:
    cpu = _backend(tmp_path, "mujoco", name="cpu.xml")
    device_backend = _backend(tmp_path / "cuda", name="cuda.xml")
    try:
        for backend in (cpu, device_backend):
            backend.configure_floating_root_servo(
                FloatingRootServoConfig(
                    "root", kp_t=10, kp_r=2, max_force=0.75, max_torque=1.0
                )
            )
            backend.set_floating_root_servo_target("root", [0.1, 0, 0, 1, 0, 0, 0])
        cpu._host_step(np.zeros((2, 1)))
        device_backend._host_step(np.zeros((2, 1)))
        np.testing.assert_allclose(
            np.linalg.norm(cpu.get_floating_root_servo_wrench("root").force, axis=-1),
            0.75,
        )
        np.testing.assert_allclose(
            np.linalg.norm(device_backend.get_floating_root_servo_wrench("root").force, axis=-1),
            0.75,
            atol=2e-6,
        )
        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        target = np.concatenate((np.zeros(3), np_quat_from_angle_axis(np.pi, axis)))
        for backend in (cpu, device_backend):
            backend.set_floating_root_servo_target("root", target)
        for backend in (cpu, device_backend):
            backend._host_set_state(
                np.arange(2),
                np.tile(backend.get_default_qpos(), (2, 1)),
                np.tile(backend.get_init_qvel(), (2, 1)),
            )
        cpu._host_step(np.zeros((2, 1)))
        device_backend._host_step(np.zeros((2, 1)))
        np.testing.assert_allclose(
            np.linalg.norm(cpu.get_floating_root_servo_wrench("root").torque, axis=-1),
            1.0,
        )
        np.testing.assert_allclose(
            np.linalg.norm(device_backend.get_floating_root_servo_wrench("root").torque, axis=-1),
            1.0,
            atol=2e-6,
        )
    finally:
        cpu.close()
        device_backend.close()


def _portable_backend(tmp_path: Path, xml: str):
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("portable floating-root servo acceptance requires real CUDA")
    source = tmp_path / "entity.xml"
    source.write_text(xml)
    backend = create_backend(
        "mjwarp",
        SceneCfg(
            entity_assets=(
                SceneEntitySpec("hand", ModelSourceDescriptor(str(source))),
            )
        ),
        num_envs=2,
        sim_dt=_DT,
        nconmax=32,
        njmax=32,
    )
    backend.materialize()
    return backend


@pytest.mark.parametrize(
    ("xml", "body_name", "terminal_body"),
    (
        (_FREE_XML, "hand/root", "hand/root"),
        (_COMPOSITE_XML, "hand/mount_x", "hand/root"),
    ),
)
def test_portable_qualified_root_servo_survives_selected_reset(
    tmp_path: Path, xml: str, body_name: str, terminal_body: str
) -> None:
    backend = _portable_backend(tmp_path, xml)
    try:
        _configure(backend, body_name)
        backend.set_floating_root_servo_target(body_name, _target(0.0))
        assert backend._floating_root_servos[body_name].body_id == backend.get_body_id(
            terminal_body
        )
        expected_force = np.tile(np.array([1.2, -0.6, 0.96], dtype=np.float32), (2, 1))
        device = backend._persistent_joint_f.device
        for _ in range(2):
            backend._host_step(np.zeros((2, 1), dtype=np.float32))
            np.testing.assert_allclose(
                backend.get_floating_root_servo_wrench(body_name).force,
                expected_force,
                atol=1e-6,
            )
            rows = torch.arange(2, dtype=torch.int64, device=device)
            qpos = np.broadcast_to(backend.get_default_qpos(), (2, backend._nq)).copy()
            backend.set_state_tensor(
                rows,
                torch.as_tensor(qpos, dtype=torch.float32, device=device),
                torch.zeros((2, backend._nv), dtype=torch.float32, device=device),
            )
    finally:
        backend.close()
