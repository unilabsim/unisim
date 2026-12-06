"""Real-CUDA per-body contact wrench oracles, reset isolation, and graph lifecycle."""

# ruff: noqa: E402

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
mujoco = pytest.importorskip("mujoco")
warp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from unisim import ContactWrenchViews, MjwarpBackend
from unisim.scene import SceneCfg

NUM_ENVS = 3
MULTI_CONTACT_MODEL = """<mujoco model='mjwarp-contact-wrench-multi'>
  <option timestep='.005' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='table' type='plane' size='5 5 .1' friction='1 0 0' condim='3'/>
    <body name='hand' pos='-1 0 1'>
      <freejoint name='hand_root'/>
      <geom name='palm' type='box' size='.04 .04 .04' mass='.2'
            friction='1 0 0' condim='3'/>
      <body name='finger' pos='.08 0 0'>
        <geom name='finger_geom' type='capsule' fromto='0 0 0 .12 0 0' size='.025'
              mass='.05' friction='1 0 0' condim='3'/>
      </body>
    </body>
    <body name='object' pos='-.74 0 1'>
      <freejoint name='object_root'/>
      <geom name='object_geom' type='sphere' size='.05' mass='.1'
            friction='1 0 0' condim='3'/>
    </body>
    <body name='second_object' pos='-.66 0 1' quat='.9238795 0 .3826834 0'>
      <freejoint name='second_object_root'/>
      <geom name='second_object_geom' type='box' size='.04 .04 .04' mass='.15'
            friction='1 0 0' condim='3'/>
    </body>
    <body name='table_hand' pos='1 0 .049'>
      <freejoint name='table_hand_root'/>
      <geom name='table_hand_geom' type='sphere' size='.05' mass='.3'
            friction='1 0 0' condim='3'/>
    </body>
  </worldbody>
</mujoco>"""
TORSION_MODEL = """<mujoco model='mjwarp-contact-wrench-torsion'>
  <option timestep='.005' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='table' type='plane' size='2 2 .1' friction='1 .2 .1' condim='6'/>
    <body name='hand' pos='0 0 .049'>
      <freejoint name='root'/>
      <geom name='hand_geom' type='sphere' size='.05' mass='1'
            friction='1 .2 .1' condim='6'/>
    </body>
  </worldbody>
</mujoco>"""


def _backend(tmp_path: Path, name: str, xml: str) -> tuple[MjwarpBackend, Path]:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("MJWarp contact wrench tests require an active CUDA Warp device")
    path = tmp_path / f"{name}.xml"
    path.write_text(xml, encoding="utf-8")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(path)),
        num_envs=NUM_ENVS,
        sim_dt=0.005,
        nconmax=128,
        njmax=256,
    )
    return backend, path


def _step(backend: MjwarpBackend) -> None:
    ctrl = torch.zeros((NUM_ENVS, backend.num_actuators), dtype=torch.float32, device="cuda")
    backend.step_tensor(ctrl)["completion"].wait_before_read()


def _reset_and_step(backend: MjwarpBackend, qvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    state = backend.get_state_views(("qpos", "qvel"))
    qpos = state["qpos"].clone()
    qvel_tensor = torch.as_tensor(qvel, dtype=torch.float32, device="cuda")
    rows = torch.arange(NUM_ENVS, dtype=torch.int64, device="cuda")
    backend.set_state_tensor(rows, qpos, qvel_tensor)
    initial_qpos = qpos.detach().cpu().numpy()
    _step(backend)
    return initial_qpos, qvel


def _cpu_oracle(
    model: Any,
    initial_qpos: np.ndarray,
    initial_qvel: np.ndarray,
    geom_body: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, set[frozenset[int]]]:
    wrench = np.zeros((NUM_ENVS, model.nbody, 6), dtype=np.float64)
    count = np.zeros((NUM_ENVS, model.nbody), dtype=np.int32)
    position = np.zeros((NUM_ENVS, model.nbody, 3), dtype=np.float64)
    pairs: set[frozenset[int]] = set()
    for world in range(NUM_ENVS):
        data = mujoco.MjData(model)
        data.qpos[:] = initial_qpos[world]
        data.qvel[:] = initial_qvel[world]
        mujoco.mj_step(model, data)
        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            local = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(model, data, contact_id, local)
            rotation = contact.frame.reshape(3, 3).T
            world_force = rotation @ local[:3]
            world_torque = rotation @ local[3:]
            bodies = [int(geom_body[geom]) for geom in (contact.geom1, contact.geom2)]
            pairs.add(frozenset(body for body in bodies if body >= 0))
            for side, body in enumerate(bodies):
                if body < 0:
                    continue
                sign = 2 * side - 1
                force = sign * world_force
                torque = sign * world_torque + np.cross(
                    contact.pos - data.xpos[body], force
                )
                wrench[world, body, :3] += force
                wrench[world, body, 3:] += torque
                if side == 0 or bodies[0] != body:
                    count[world, body] += 1
                    position[world, body] += contact.pos
        for body in range(model.nbody):
            if count[world, body]:
                position[world, body] /= count[world, body]
    return wrench, count, position, pairs


def _assert_matches_cpu(
    backend: MjwarpBackend,
    views: ContactWrenchViews,
    initial_qpos: np.ndarray,
    initial_qvel: np.ndarray,
    geom_body: np.ndarray,
) -> set[frozenset[int]]:
    wrench, count, position, pairs = _cpu_oracle(
        backend._cpu_model, initial_qpos, initial_qvel, geom_body
    )
    np.testing.assert_array_equal(views.count.detach().cpu().numpy(), count)
    np.testing.assert_allclose(
        views.wrench_w.detach().cpu().numpy(), wrench, rtol=0.0, atol=0.014
    )
    np.testing.assert_allclose(
        views.position_w.detach().cpu().numpy(), position, rtol=2e-4, atol=2e-5
    )
    return pairs


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_contact_wrench_matches_cpu_for_fixed_child_and_three_contact_classes(
    tmp_path: Path, graphs: bool
) -> None:
    backend, _ = _backend(tmp_path, f"multi-{graphs}", MULTI_CONTACT_MODEL)
    try:
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        hand = backend._body_ids["hand"]
        geom_body[geom_body == backend._body_ids["finger"]] = hand
        views = backend.get_contact_wrench_views(geom_body)
        if not graphs:
            backend._cuda_graph_enabled = False
        qvel = np.zeros((NUM_ENVS, backend._cpu_model.nv), dtype=np.float32)
        qvel[:, 0] = np.linspace(0.1, 0.2, NUM_ENVS)
        qvel[:, 6] = -0.12
        qvel[:, 7] = 0.08
        qvel[:, 12] = 0.06
        qvel[:, 18] = 0.2
        initial_qpos, initial_qvel = _reset_and_step(backend, qvel)

        pairs = _assert_matches_cpu(backend, views, initial_qpos, initial_qvel, geom_body)

        object_id = backend._body_ids["object"]
        second_object = backend._body_ids["second_object"]
        table_hand = backend._body_ids["table_hand"]
        assert {hand, object_id} in pairs
        assert {object_id, second_object} in pairs
        assert {0, table_hand} in pairs
        assert views.wrench_w.shape == (NUM_ENVS, backend._nbody, 6)
        assert views.count.shape == (NUM_ENVS, backend._nbody)
        assert views.position_w.shape == (NUM_ENVS, backend._nbody, 3)
        assert views.count.dtype == torch.int32
        assert views.wrench_w.dtype == views.position_w.dtype == torch.float32
        assert float(views.wrench_w[:, hand, :3].abs().max()) > 0.1
        assert float(views.wrench_w[:, hand, 3:].abs().max()) > 1e-5
    finally:
        backend.close()


def test_contact_wrench_includes_native_torsional_and_rolling_torque(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path, "torsion", TORSION_MODEL)
    try:
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        views = backend.get_contact_wrench_views(geom_body)
        qvel = np.zeros((NUM_ENVS, backend._cpu_model.nv), dtype=np.float32)
        qvel[:, 0] = 0.2
        qvel[:, 5] = 0.4
        initial_qpos, initial_qvel = _reset_and_step(backend, qvel)

        _assert_matches_cpu(backend, views, initial_qpos, initial_qvel, geom_body)

        hand = backend._body_ids["hand"]
        expected, _, _, _ = _cpu_oracle(
            backend._cpu_model, initial_qpos, initial_qvel, geom_body
        )
        assert np.max(np.abs(expected[:, hand, 3:])) > 1e-3
    finally:
        backend.close()


@pytest.mark.parametrize("reset_kind", ["selected", "mask", "mask-full"])
def test_reset_rows_read_zero_until_the_next_solve(tmp_path: Path, reset_kind: str) -> None:
    backend, _ = _backend(tmp_path, f"reset-{reset_kind}", TORSION_MODEL)
    try:
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        views = backend.get_contact_wrench_views(geom_body)
        _step(backend)
        before = views.wrench_w.clone()
        before_count = views.count.clone()
        before_position = views.position_w.clone()
        assert bool((views.count > 0).all())
        state = backend.get_state_views(("qpos", "qvel"))
        qpos = state["qpos"].clone()
        qvel = torch.zeros_like(state["qvel"])
        rows = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
        retained = torch.ones((NUM_ENVS,), dtype=torch.bool, device="cuda")
        retained[rows] = False

        if reset_kind == "selected":
            backend.set_state_tensor(rows, qpos[rows], qvel[rows])
        else:
            mask = ~retained
            backend.set_state_tensor_mask(
                mask, qpos, qvel, full_refresh=reset_kind == "mask-full"
            )

        assert backend.get_contact_wrench_views() is views
        assert backend.get_contact_wrench_views(geom_body) is views
        for field in (views.wrench_w, views.position_w):
            assert torch.count_nonzero(field[rows]) == 0
        assert torch.count_nonzero(views.count[rows]) == 0
        torch.testing.assert_close(views.wrench_w[retained], before[retained], rtol=0, atol=0)
        torch.testing.assert_close(views.count[retained], before_count[retained], rtol=0, atol=0)
        torch.testing.assert_close(
            views.position_w[retained], before_position[retained], rtol=0, atol=0
        )

        _step(backend)
        assert bool((views.count > 0).all())
        with pytest.raises(ValueError, match="geom_body is already bound"):
            backend.get_contact_wrench_views(geom_body.copy())
    finally:
        backend.close()


def test_partial_sensor_refresh_preserves_contact_wrench_complement(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path, "partial-refresh", TORSION_MODEL)
    try:
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        views = backend.get_contact_wrench_views(geom_body)
        _step(backend)
        state = backend.get_state_views(("qpos", "qvel"))
        rows = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
        backend.set_state_tensor(
            rows,
            state["qpos"][rows].clone(),
            torch.zeros_like(state["qvel"][rows]),
        )
        before = {
            field: getattr(views, field).clone()
            for field in ("wrench_w", "count", "position_w")
        }
        for field, value in before.items():
            assert torch.count_nonzero(value[rows]) == 0
        assert int(views.count[1].sum()) > 0

        backend.refresh_sensors([1])

        for field, expected in before.items():
            current = getattr(views, field)
            torch.testing.assert_close(current[rows], expected[rows], rtol=0, atol=0)
        assert int(views.count[1].sum()) > 0
        assert backend.get_contact_wrench_views() is views
    finally:
        backend.close()


def test_contact_wrench_graph_is_owned_replayed_and_retired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = _backend(tmp_path, "graph-lifecycle", TORSION_MODEL)
    try:
        if not backend._cuda_graph_enabled:
            pytest.skip(f"CUDA graphs unavailable: {backend._cuda_graph_disable_reason}")
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        views = backend.get_contact_wrench_views(geom_body)
        assert backend._contact_wrench_graph is not None
        previous = backend._contact_wrench_graph
        backend._initialize_cuda_graphs(backend._device_data.qpos.device)
        assert backend._contact_wrench_graph is not None
        assert backend._contact_wrench_graph is not previous
        current = backend._contact_wrench_graph
        launches: list[Any] = []
        capture_launch = backend._warp.capture_launch
        monkeypatch.setattr(
            backend._warp,
            "capture_launch",
            lambda graph, *args, **kwargs: (
                launches.append(graph),
                capture_launch(graph, *args, **kwargs),
            )[1],
        )
        pointers = (views.wrench_w.data_ptr(), views.count.data_ptr(), views.position_w.data_ptr())
        _step(backend)
        assert current in launches
        assert pointers == (
            views.wrench_w.data_ptr(),
            views.count.data_ptr(),
            views.position_w.data_ptr(),
        )
        backend._disable_cuda_graphs("test retirement")
        assert backend._contact_wrench_graph is None
    finally:
        backend.close()


def test_contact_wrench_external_capture_matches_eager_steps(tmp_path: Path) -> None:
    captured, _ = _backend(tmp_path, "external-capture", TORSION_MODEL)
    eager, _ = _backend(tmp_path, "external-eager", TORSION_MODEL)
    try:
        if not captured._cuda_graph_enabled:
            pytest.skip(f"CUDA graphs unavailable: {captured._cuda_graph_disable_reason}")
        captured_mapping = np.asarray(captured._cpu_model.geom_bodyid, dtype=np.int32).copy()
        eager_mapping = np.asarray(eager._cpu_model.geom_bodyid, dtype=np.int32).copy()
        captured_views = captured.get_contact_wrench_views(captured_mapping)
        eager_views = eager.get_contact_wrench_views(eager_mapping)
        eager._cuda_graph_enabled = False
        ctrl = torch.zeros((NUM_ENVS, 0), dtype=torch.float32, device="cuda")
        outputs = {
            name: torch.zeros_like(getattr(captured_views, name))
            for name in ("wrench_w", "count", "position_w")
        }

        def cycle(backend: MjwarpBackend, views: ContactWrenchViews, destinations: dict) -> None:
            backend.step_tensor(ctrl)
            for name, destination in destinations.items():
                destination.copy_(getattr(views, name))

        eager_outputs = {name: torch.zeros_like(value) for name, value in outputs.items()}
        cycle(captured, captured_views, outputs)
        cycle(eager, eager_views, eager_outputs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with captured.torch_graph_capture_scope() as capture:
                cycle(captured, captured_views, outputs)

        for replay in range(3):
            capture.check_replay_guards()
            graph.replay()
            if replay:
                capture.replay_host_transitions()
            captured.flush_tensor_validation()
            cycle(eager, eager_views, eager_outputs)
            torch.cuda.synchronize()
            for name in outputs:
                torch.testing.assert_close(outputs[name], eager_outputs[name], rtol=0, atol=0)
    finally:
        captured.close()
        eager.close()


def test_contact_wrench_mapping_validation(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path, "validation", TORSION_MODEL)
    try:
        geom_body = np.asarray(backend._cpu_model.geom_bodyid, dtype=np.int32).copy()
        with pytest.raises(ValueError, match="first contact wrench read requires geom_body"):
            backend.get_contact_wrench_views()
        with pytest.raises(ValueError, match="geom_body must have shape"):
            backend.get_contact_wrench_views(geom_body[:-1])
        with pytest.raises(TypeError, match="integer body IDs"):
            backend.get_contact_wrench_views(geom_body.astype(np.float32))
        invalid = geom_body.copy()
        invalid[0] = backend._nbody
        with pytest.raises(ValueError, match="geom_body entries"):
            backend.get_contact_wrench_views(invalid)
        views = backend.get_contact_wrench_views(geom_body, device="cuda")
        assert isinstance(views, ContactWrenchViews)
        with pytest.raises(ValueError, match="requested cpu"):
            backend.get_contact_wrench_views(device="cpu")
    finally:
        backend.close()
