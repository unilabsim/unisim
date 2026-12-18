"""Device-resident reset randomization for the CUDA ``mjwarp`` backend."""

# ruff: noqa: E402
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
warp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from unisim import MjwarpBackend
from unisim.dr.types import TensorResetRandomizationPayload
from unisim.scene import SceneCfg

MODEL = """<mujoco model='unisim-test-mjwarp-device-dr'>
  <option timestep='0.01'/>
  <worldbody><body name='base'><joint name='slide' type='slide' axis='1 0 0'/>
    <geom type='box' size='0.05 0.05 0.05'/></body></worldbody>
  <sensor><framepos name='base_pos' objtype='body' objname='base'/></sensor>
  <actuator><position joint='slide' kp='1' kv='1' ctrlrange='-10 10'/></actuator>
</mujoco>"""

MOCAP_MODEL = """<mujoco model='unisim-test-mjwarp-device-mocap'>
  <option timestep='0.01'/>
  <worldbody>
    <body name='marker_a' mocap='true' pos='0 0 0.4'><geom type='sphere' size='0.03'/></body>
    <body name='marker_b' mocap='true' pos='1 0 0.4'><geom type='box' size='0.03 0.02 0.01'/></body>
  </worldbody>
</mujoco>"""

COM_MODEL = """<mujoco model='unisim-test-mjwarp-device-dr-com'>
  <option timestep='0.01'/>
  <worldbody><body name='base'><joint name='slide' type='slide' axis='1 0 0'/>
    <geom type='box' size='0.05 0.05 0.05'/>
    <body name='tip' pos='0 0 0.5'><geom type='sphere' size='0.05' mass='0.3'/></body>
  </body></worldbody>
  <sensor><subtreecom name='com' body='base'/></sensor>
  <actuator><motor joint='slide' ctrlrange='-10 10'/></actuator>
</mujoco>"""

IPOS_SENSOR_MODEL = """<mujoco model='unisim-test-mjwarp-device-dr-ipos-sensor'>
  <option timestep='0.01'/>
  <worldbody><body name='base' simple='false'><joint name='hinge' type='hinge' axis='0 0 1'/>
    <geom type='box' size='0.05 0.05 0.05'/></body></worldbody>
  <sensor><framelinvel name='base_linvel' objtype='body' objname='base'/></sensor>
</mujoco>"""


def _make_backend(
    tmp_path: Path,
    xml: str = MODEL,
    *,
    num_envs: int = 3,
    add_body_sensors: bool = False,
    defer_tensor_validation: bool = False,
) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp runtime tests require an active CUDA Warp device")
    model_path = tmp_path / "model.xml"
    model_path.write_text(xml)
    return MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=num_envs,
        sim_dt=0.01,
        add_body_sensors=add_body_sensors,
        defer_tensor_validation=defer_tensor_validation,
    )


def _rows_qpos_qvel(backend: MjwarpBackend, rows: list[int]) -> tuple:
    count = len(rows)
    return (
        torch.tensor(rows, dtype=torch.int64, device="cuda"),
        torch.zeros((count, backend._nq), dtype=torch.float32, device="cuda"),
        torch.zeros((count, backend._nv), dtype=torch.float32, device="cuda"),
    )


def _cpu_framelinvel_reference(
    backend: MjwarpBackend,
    model_path: Path,
    body_ipos: np.ndarray,
    qpos: float,
    qvel: float,
) -> np.ndarray:
    model = backend._mujoco.MjModel.from_xml_path(str(model_path))
    model.body_ipos[:] = body_ipos
    data = backend._mujoco.MjData(model)
    backend._mujoco.mj_setConst(model, data)
    data.qpos[0] = qpos
    data.qvel[0] = qvel
    backend._mujoco.mj_forward(model, data)
    return np.asarray(data.sensor("base_linvel").data, dtype=np.float32).copy()


def _select_refresh_mode(
    backend: MjwarpBackend, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> tuple[list, list[dict]]:
    """Run the derived-constant refresh through graphs or eagerly, and record both.

    Returns ``(graph_launches, set_const_calls)``: every graph handed to
    ``warp.capture_launch`` and the keyword arguments of every eager
    ``mujoco_warp.set_const`` call.
    """
    if graphs and not backend._cuda_graph_enabled:
        reason = backend._cuda_graph_disable_reason or "unknown reason"
        pytest.skip(f"test requires mjwarp CUDA graphs; graphs disabled: {reason}")
    graph_launches: list = []
    capture_launch = backend._warp.capture_launch
    monkeypatch.setattr(
        backend._warp,
        "capture_launch",
        lambda graph, *args, **kwargs: (
            graph_launches.append(graph),
            capture_launch(graph, *args, **kwargs),
        )[1],
    )
    set_const_calls: list[dict] = []
    set_const = backend._mujoco_warp.set_const
    monkeypatch.setattr(
        backend._mujoco_warp,
        "set_const",
        lambda *args, **kwargs: (set_const_calls.append(kwargs), set_const(*args, **kwargs))[1],
    )
    if not graphs:
        backend._cuda_graph_enabled = False
    return graph_launches, set_const_calls


def _launched_constant_graphs(
    backend: MjwarpBackend, graph_launches: list
) -> list[tuple[int, bool]]:
    """Refresh variants whose backend-owned graph was handed to ``capture_launch``."""
    return [key for key, graph in backend._set_const_graphs.items() if graph in graph_launches]


def _assert_derived_constant_refresh(
    backend: MjwarpBackend,
    graphs: bool,
    graph_launches: list,
    set_const_calls: list[dict],
    level: int,
    *,
    restore: bool = False,
) -> None:
    """Exactly the ``level`` refresh ran, through its graph or through one eager pass."""
    if graphs:
        assert _launched_constant_graphs(backend, graph_launches) == [(level, restore)]
        assert set_const_calls == []
        return
    groups = backend._mujoco_warp.SetConstGroup
    assert _launched_constant_graphs(backend, graph_launches) == []
    assert set_const_calls == [
        {
            "groups": groups.ALL if level == 2 else groups.KIN0 | groups.INERT0,
            "restore": restore,
        }
    ]


def test_device_reset_randomization_capability_and_diagnostics(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    capabilities = backend.get_tensor_capabilities()
    assert capabilities.device_reset_randomization
    diagnostic = backend.get_tensor_runtime_diagnostics()["device_reset_randomization"]
    assert diagnostic.requested and diagnostic.enabled and diagnostic.disable_reason is None
    backend.close()


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_device_payload_scatter_selected_rows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    backend = _make_backend(tmp_path)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)

    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    nbody = backend._nbody
    ngeom = int(backend._cpu_model.ngeom)
    payload = TensorResetRandomizationPayload(
        body_mass=torch.tensor([[5.0, 2.0], [5.0, 3.0]], dtype=torch.float32, device="cuda"),
        body_ipos=torch.full((2, nbody, 3), 0.01, dtype=torch.float32, device="cuda"),
        geom_friction=torch.full((2, ngeom, 3), 0.7, dtype=torch.float32, device="cuda"),
        kp=torch.full((2, backend._nu), 11.0, dtype=torch.float32, device="cuda"),
        kd=torch.full((2, backend._nu), 0.5, dtype=torch.float32, device="cuda"),
    )
    before_mass = backend._device_model.body_mass.numpy().copy()
    result = backend.set_state_tensor(rows, qpos, qvel, payload)

    assert set(result["timing"]) == {
        "set_state_tensor_mask_ms",
        "set_state_tensor_commit_forward_ms",
        "set_state_tensor_host_cache_refresh_ms",
        "set_state_tensor_model_update_ms",
    }
    assert result["timing"]["set_state_tensor_model_update_ms"] >= 0.0

    # Selected rows carry the scattered values; the untouched row is intact.
    mass = backend._device_model.body_mass.numpy()
    np.testing.assert_array_equal(mass[2], [5.0, 2.0])
    np.testing.assert_array_equal(mass[0], [5.0, 3.0])
    np.testing.assert_array_equal(mass[1], before_mass[1])
    friction = backend._device_model.geom_friction.numpy()
    np.testing.assert_allclose(friction[[2, 0]], 0.7)
    np.testing.assert_array_equal(friction[1], backend._dr_geom_friction[1])
    gainprm = backend._device_model.actuator_gainprm.numpy()
    biasprm = backend._device_model.actuator_biasprm.numpy()
    np.testing.assert_allclose(gainprm[[2, 0], :, 0], 11.0)
    np.testing.assert_allclose(biasprm[[2, 0], :, 1], -11.0)
    np.testing.assert_allclose(biasprm[[2, 0], :, 2], -0.5)
    np.testing.assert_array_equal(gainprm[1], backend._dr_actuator_gainprm[1])
    np.testing.assert_array_equal(biasprm[1], backend._dr_actuator_biasprm[1])

    # Mass/COM scatters refresh derived constants before the reset replay,
    # skipping the redundant restore passes (the lazy full-width refresh and
    # the next forward recompute derived Data state before any consumer reads
    # it).  Active backend graphs replace the eager pass with one launch.
    _assert_derived_constant_refresh(backend, graphs, graph_launches, set_const_calls, 2)

    # Scattered mirrors stay stale until a host read refreshes them.
    assert backend._dr_mirror_stale == {
        "body_mass",
        "body_ipos",
        "geom_friction",
        "actuator_gainprm",
        "actuator_biasprm",
    }
    backend.close()


def test_mask_reset_randomization_applies_only_selected_full_width_rows(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path)
    mask = torch.tensor([False, True, True], dtype=torch.bool, device="cuda")
    qpos = backend.get_state_views(("qpos",))["qpos"].clone()
    qvel = backend.get_state_views(("qvel",))["qvel"].clone()
    full_mass = torch.zeros_like(backend._model_torch_view("body_mass"))
    full_mass[mask] = torch.tensor([[5.0, 7.0], [6.0, 8.0]], device="cuda")
    before_mass = backend._device_model.body_mass.numpy().copy()
    payload = TensorResetRandomizationPayload(body_mass=full_mass)

    result = backend.set_state_tensor_mask(mask, qpos, qvel, payload)
    assert "completion" not in result

    mass = backend._device_model.body_mass.numpy()
    np.testing.assert_array_equal(mass[1], [5.0, 7.0])
    np.testing.assert_array_equal(mass[2], [6.0, 8.0])
    np.testing.assert_array_equal(mass[0], before_mass[0])
    backend.close()


def test_device_payload_mirrors_refresh_on_host_read(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    nbody = backend._nbody
    ipos = np.zeros((2, nbody, 3), dtype=np.float32)
    ipos[:, 1, 0] = [0.02, 0.03]
    payload = TensorResetRandomizationPayload(
        body_ipos=torch.as_tensor(ipos, dtype=torch.float32, device="cuda")
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)
    assert "body_ipos" in backend._dr_mirror_stale

    # A mirror-backed public getter refreshes its own mirror from the device.
    readback = backend.get_body_ipos(env_ids=np.array([0, 1, 2]))
    assert "body_ipos" not in backend._dr_mirror_stale
    np.testing.assert_allclose(readback[0, 1, 0], 0.03)
    np.testing.assert_allclose(readback[2, 1, 0], 0.02)
    np.testing.assert_allclose(readback[1], np.zeros((nbody, 3), dtype=np.float32))

    # The NumPy preparation path refreshes every remaining stale mirror first.
    backend.set_state_tensor(
        *_rows_qpos_qvel(backend, [1]),
        TensorResetRandomizationPayload(
            geom_friction=torch.full((1, 1, 3), 0.4, dtype=torch.float32, device="cuda")
        ),
    )
    assert "geom_friction" in backend._dr_mirror_stale
    backend._prepare_reset_randomization(np.array([1]), TensorResetRandomizationPayload())
    assert not backend._dr_mirror_stale
    np.testing.assert_allclose(backend._dr_geom_friction[1], 0.4)
    np.testing.assert_allclose(backend._dr_body_ipos[0, 1, 0], 0.03)
    backend.close()


def test_device_payload_accepts_negative_body_ipos(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    nbody = backend._nbody
    # body_ipos is a center-of-mass offset, not a magnitude: negative
    # components are legitimate (host path validates it finite-only).
    ipos = torch.full((2, nbody, 3), -0.03, dtype=torch.float32, device="cuda")
    payload = TensorResetRandomizationPayload(body_ipos=ipos)
    backend.set_state_tensor(rows, qpos, qvel, payload)
    device_ipos = backend._device_model.body_ipos.numpy()
    np.testing.assert_allclose(device_ipos[[2, 0]], -0.03)
    np.testing.assert_allclose(device_ipos[1], backend._dr_body_ipos[1])
    readback = backend.get_body_ipos(env_ids=np.array([0, 2]))
    np.testing.assert_allclose(readback, -0.03)
    backend.close()


def test_device_geom_size_updates_selected_rows_and_derived_bounds(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    ngeom = int(backend._cpu_model.ngeom)
    before_size = backend._device_model.geom_size.numpy().copy()
    before_rbound = backend._device_model.geom_rbound.numpy().copy()
    before_aabb = backend._device_model.geom_aabb.numpy().copy()
    payload = TensorResetRandomizationPayload(
        geom_size=torch.full((1, ngeom, 3), 0.1, dtype=torch.float32, device="cuda"),
        body_mass=torch.tensor([[5.0, 2.0]], dtype=torch.float32, device="cuda"),
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)

    np.testing.assert_allclose(backend._device_model.geom_size.numpy()[0], 0.1)
    np.testing.assert_array_equal(backend._device_model.geom_size.numpy()[1:], before_size[1:])
    np.testing.assert_allclose(backend._device_model.geom_rbound.numpy()[0], np.sqrt(0.03))
    np.testing.assert_array_equal(
        backend._device_model.geom_rbound.numpy()[1:], before_rbound[1:]
    )
    np.testing.assert_allclose(backend._device_model.geom_aabb.numpy()[0, 0, 1], 0.1)
    np.testing.assert_array_equal(backend._device_model.geom_aabb.numpy()[1:], before_aabb[1:])
    np.testing.assert_array_equal(backend._device_model.body_mass.numpy()[0], [5.0, 2.0])
    assert "geom_size" in backend._dr_mirror_stale
    ray_state = backend.get_ray_geometry_state()
    np.testing.assert_allclose(backend._dr_geom_size[0], 0.1)
    np.testing.assert_allclose(ray_state.geom_sizes[0], 0.1)
    assert "geom_size" not in backend._dr_mirror_stale
    backend.close()


def test_device_geom_size_invalid_input_preserves_model(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    before_size = backend._device_model.geom_size.numpy().copy()
    before_rbound = backend._device_model.geom_rbound.numpy().copy()
    before_aabb = backend._device_model.geom_aabb.numpy().copy()
    invalid = torch.full(
        (1, int(backend._cpu_model.ngeom), 3), -1.0, dtype=torch.float32, device="cuda"
    )
    with pytest.raises(ValueError, match="geom_size"):
        backend.set_state_tensor(
            rows, qpos, qvel, TensorResetRandomizationPayload(geom_size=invalid)
        )
    np.testing.assert_array_equal(backend._device_model.geom_size.numpy(), before_size)
    np.testing.assert_array_equal(backend._device_model.geom_rbound.numpy(), before_rbound)
    np.testing.assert_array_equal(backend._device_model.geom_aabb.numpy(), before_aabb)
    backend.close()


def test_mask_geom_size_preserves_unselected_rows(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    mask = torch.tensor([False, True, True], dtype=torch.bool, device="cuda")
    qpos = backend.get_state_views(("qpos",))["qpos"].clone()
    qvel = backend.get_state_views(("qvel",))["qvel"].clone()
    before_size = backend._device_model.geom_size.numpy().copy()
    full_size = backend._model_torch_view("geom_size").clone()
    full_size[0] = torch.nan
    full_size[1] = 0.1
    full_size[2] = 0.2
    backend.set_state_tensor_mask(
        mask, qpos, qvel, TensorResetRandomizationPayload(geom_size=full_size)
    )

    sizes = backend._device_model.geom_size.numpy()
    np.testing.assert_array_equal(sizes[0], before_size[0])
    np.testing.assert_allclose(sizes[1], 0.1)
    np.testing.assert_allclose(sizes[2], 0.2)
    np.testing.assert_allclose(backend._device_model.geom_rbound.numpy()[1], np.sqrt(0.03))
    np.testing.assert_allclose(backend._device_model.geom_rbound.numpy()[2], np.sqrt(0.12))
    backend.close()


def test_masked_mocap_writes_share_mask_and_preserve_inactive_rows(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, MOCAP_MODEL, num_envs=4)
    mask = torch.tensor([False, True, False, True], dtype=torch.bool, device="cuda")
    pose_a = torch.zeros((4, 7), dtype=torch.float32, device="cuda")
    pose_b = torch.zeros((4, 7), dtype=torch.float32, device="cuda")
    pose_a[:, 3] = 1.0
    pose_b[:, 3] = 1.0
    pose_a[mask, :3] = torch.tensor([2.0, 3.0, 4.0], device="cuda")
    pose_b[mask, :3] = torch.tensor([5.0, 6.0, 7.0], device="cuda")
    backend.set_mocap_pose_tensors_mask(
        {"marker_a": (mask, pose_a), "marker_b": (mask, pose_b)}
    )
    backend.flush_mocap_tensor_scatter()
    actual = backend._device_data.mocap_pos.numpy()
    np.testing.assert_allclose(actual[[1, 3], 0], [[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]])
    np.testing.assert_allclose(actual[[1, 3], 1], [[5.0, 6.0, 7.0], [5.0, 6.0, 7.0]])
    np.testing.assert_allclose(actual[[0, 2], 0], [[0.0, 0.0, 0.4]] * 2)
    np.testing.assert_allclose(actual[[0, 2], 1], [[1.0, 0.0, 0.4]] * 2)
    backend.close()


def test_masked_mocap_invalid_active_pose_does_not_scatter(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, MOCAP_MODEL, num_envs=2)
    mask = torch.ones(2, dtype=torch.bool, device="cuda")
    pose = torch.zeros((2, 7), dtype=torch.float32, device="cuda")
    pose[:, 3] = 1.0
    backend.set_mocap_pose_tensors_mask({"marker_a": (mask, pose)})
    backend.flush_mocap_tensor_scatter()
    before = backend._device_data.mocap_pos.numpy().copy()
    bad = pose.clone()
    bad[0, 3] = 2.0
    with pytest.raises(ValueError, match="unit wxyz"):
        backend.set_mocap_pose_tensors_mask({"marker_a": (mask, bad)})
    np.testing.assert_array_equal(backend._device_data.mocap_pos.numpy(), before)
    backend.close()


@pytest.mark.parametrize("problem", ["negative_mass", "negative_friction", "shape", "nan", "dtype"])
def test_device_payload_validation_fails_closed(tmp_path: Path, problem: str) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    ngeom = int(backend._cpu_model.ngeom)
    payload = TensorResetRandomizationPayload()
    if problem == "negative_mass":
        payload.body_mass = torch.full((1, backend._nbody), -1.0, device="cuda")
    elif problem == "negative_friction":
        payload.geom_friction = torch.full((1, ngeom, 3), -0.1, device="cuda")
    elif problem == "shape":
        payload.body_mass = torch.ones((1, backend._nbody + 1), device="cuda")
    elif problem == "nan":
        payload.kp = torch.full((1, backend._nu), torch.nan, device="cuda")
    elif problem == "dtype":
        payload.kd = torch.zeros((1, backend._nu), dtype=torch.float64, device="cuda")
    before = backend._device_model.body_mass.numpy().copy()
    with pytest.raises((ValueError, TypeError)):
        backend.set_state_tensor(rows, qpos, qvel, payload)
    np.testing.assert_array_equal(backend._device_model.body_mass.numpy(), before)
    assert not backend._dr_mirror_stale
    backend.close()


def test_host_plane_payload_path_unchanged(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [1])
    mass = np.array([[5.0, 4.0]], dtype=np.float32)
    # A torch.cpu payload is the host plane: it takes the host mirror
    # model-update path instead of the device scatter.
    payload = TensorResetRandomizationPayload(body_mass=torch.as_tensor(mass))
    result = backend.set_state_tensor(rows, qpos, qvel, payload)
    assert result["timing"]["set_state_tensor_model_update_ms"] == 0.0
    np.testing.assert_array_equal(backend._device_model.body_mass.numpy()[1], mass[0])
    # The host path writes its mirrors directly; nothing is marked stale and
    # no device scatter views were bound.
    assert not backend._dr_mirror_stale
    assert not backend._model_torch_views
    np.testing.assert_array_equal(backend._dr_body_mass[1], mass[0])
    backend.close()


def test_mixed_plane_payload_fails_closed_naming_field(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    payload = TensorResetRandomizationPayload(
        body_mass=torch.ones((1, backend._nbody), dtype=torch.float32, device="cuda"),
        kp=torch.ones((1, backend._nu), dtype=torch.float32),
    )
    before = backend._device_model.body_mass.numpy().copy()
    with pytest.raises(ValueError, match="kp"):
        backend.set_state_tensor(rows, qpos, qvel, payload)
    np.testing.assert_array_equal(backend._device_model.body_mass.numpy(), before)
    backend.close()


def test_host_prepare_rejects_device_plane_payload(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    payload = TensorResetRandomizationPayload(
        body_mass=torch.ones((1, backend._nbody), dtype=torch.float32, device="cuda")
    )
    with pytest.raises(ValueError, match="body_mass"):
        backend._prepare_reset_randomization(np.array([0]), payload)
    backend.close()


def test_device_payload_base_mass_delta_merges_with_default(tmp_path: Path) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp runtime tests require an active CUDA Warp device")
    model_path = tmp_path / "model.xml"
    model_path.write_text(COM_MODEL)
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=3,
        sim_dt=0.01,
        base_name="base",
    )
    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    base_id = backend._base_body_id
    default_mass = backend._device_model.body_mass.numpy().copy()
    payload = TensorResetRandomizationPayload(
        base_mass_delta=torch.tensor([0.5, -0.2], dtype=torch.float32, device="cuda")
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)
    mass = backend._device_model.body_mass.numpy()
    np.testing.assert_allclose(mass[2, base_id], default_mass[2, base_id] + 0.5, rtol=1e-6)
    np.testing.assert_allclose(mass[0, base_id], default_mass[0, base_id] - 0.2, rtol=1e-6)
    # Other bodies keep their current values; the untouched row is intact.
    np.testing.assert_array_equal(mass[1], default_mass[1])
    assert "body_mass" in backend._dr_mirror_stale
    backend.close()


def test_device_payload_skips_scratch_sensor_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _make_backend(tmp_path)
    published = []
    monkeypatch.setattr(
        backend,
        "_publish_selected_tensor_reset_sensors",
        lambda rows: (published.append(rows), False)[1],
    )
    rows, qpos, qvel = _rows_qpos_qvel(backend, [1])
    payload = TensorResetRandomizationPayload(
        body_mass=torch.tensor([[5.0, 4.0]], dtype=torch.float32, device="cuda")
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)
    # The scratch replay reads model rows 0..n-1 for scratch worlds, so a
    # randomized model must fall back to the lazy full-model refresh.
    assert published == []
    assert backend._tracked_body_state_dirty is False  # no tracked bodies configured

    # The committed model rows stay nonuniform, so a later state-only reset
    # must keep using the full-model refresh too.
    backend.set_state_tensor(*_rows_qpos_qvel(backend, [1]))
    assert published == []
    backend.close()


def test_pure_state_reset_after_body_ipos_randomization_uses_live_model_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _make_backend(tmp_path, xml=IPOS_SENSOR_MODEL, num_envs=1024)
    assert backend._can_use_reset_scratch(1)
    body_ipos = np.zeros((backend._nbody, 3), dtype=np.float32)
    body_ipos[1, 0] = 0.2
    rows, qpos, qvel = _rows_qpos_qvel(backend, [1])
    payload = TensorResetRandomizationPayload(
        body_ipos=torch.as_tensor(body_ipos[None], device="cuda")
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)

    qpos[0, 0] = 0.35
    qvel[0, 0] = 1.75
    backend.set_state_tensor(rows, qpos, qvel)
    expected = _cpu_framelinvel_reference(
        backend, tmp_path / "model.xml", body_ipos, 0.35, 1.75
    )
    np.testing.assert_allclose(
        backend.get_sensor_view("base_linvel")[1].cpu().numpy(), expected, atol=1e-6
    )

    mask = torch.zeros(backend._num_envs, dtype=torch.bool, device="cuda")
    mask[1] = True
    full_qpos = torch.zeros((backend._num_envs, 1), dtype=torch.float32, device="cuda")
    full_qvel = torch.zeros_like(full_qpos)
    full_qpos[1, 0] = -0.2
    full_qvel[1, 0] = -2.5
    monkeypatch.setattr(
        backend,
        "_publish_selected_tensor_reset_sensors",
        lambda rows: pytest.fail("mask reset must not use selected-row scratch publication"),
    )
    backend.set_state_tensor_mask(mask, full_qpos, full_qvel)
    expected = _cpu_framelinvel_reference(
        backend, tmp_path / "model.xml", body_ipos, -0.2, -2.5
    )
    np.testing.assert_allclose(
        backend.get_sensor_view("base_linvel")[1].cpu().numpy(), expected, atol=1e-6
    )
    backend.close()


def test_device_payload_tracked_refresh_matches_host_reference(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, xml=COM_MODEL, add_body_sensors=True)
    host_dir = tmp_path / "host"
    host_dir.mkdir()
    host = _make_backend(host_dir, xml=COM_MODEL, add_body_sensors=True)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    mass = np.array([[0.0, 1.0, 5.0]], dtype=np.float32)
    payload = TensorResetRandomizationPayload(
        body_mass=torch.as_tensor(mass, dtype=torch.float32, device="cuda")
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)
    host.set_state_tensor(
        rows,
        qpos,
        qvel,
        TensorResetRandomizationPayload(body_mass=payload.body_mass),
    )
    np.testing.assert_allclose(
        backend._host_read_sensor("com"), host._host_read_sensor("com"), atol=1e-6
    )
    backend.close()
    host.close()


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_device_payload_extended_scatter_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    backend = _make_backend(tmp_path)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    ngeom = int(backend._cpu_model.ngeom)
    nv = backend._nv
    payload = TensorResetRandomizationPayload(
        gravity=torch.tensor(
            [[0.0, 0.0, -4.9], [0.0, 0.0, -3.7]], dtype=torch.float32, device="cuda"
        ),
        geom_solref=torch.full((2, ngeom, 2), 0.02, dtype=torch.float32, device="cuda"),
        geom_solimp=torch.tensor(
            [0.9, 0.95, 0.001, 0.5, 2.0], dtype=torch.float32, device="cuda"
        ).repeat(2, ngeom, 1),
        dof_damping=torch.full((2, nv), 0.3, dtype=torch.float32, device="cuda"),
        dof_frictionloss=torch.full((2, nv), 0.1, dtype=torch.float32, device="cuda"),
    )
    before_gravity = backend._device_model.opt.gravity.numpy().copy()
    backend.set_state_tensor(rows, qpos, qvel, payload)

    gravity = backend._device_model.opt.gravity.numpy()
    np.testing.assert_allclose(gravity[2], [0.0, 0.0, -4.9])
    np.testing.assert_allclose(gravity[0], [0.0, 0.0, -3.7])
    np.testing.assert_array_equal(gravity[1], before_gravity[1])
    np.testing.assert_allclose(backend._device_model.geom_solref.numpy()[[2, 0]], 0.02)
    np.testing.assert_array_equal(
        backend._device_model.geom_solref.numpy()[1], backend._dr_geom_solref[1]
    )
    np.testing.assert_allclose(
        backend._device_model.geom_solimp.numpy()[[2, 0]],
        np.broadcast_to([0.9, 0.95, 0.001, 0.5, 2.0], (2, ngeom, 5)),
    )
    np.testing.assert_allclose(backend._device_model.dof_damping.numpy()[[2, 0]], 0.3)
    np.testing.assert_array_equal(
        backend._device_model.dof_damping.numpy()[1], backend._dr_dof_damping[1]
    )
    np.testing.assert_allclose(backend._device_model.dof_frictionloss.numpy()[[2, 0]], 0.1)

    # refresh=0 fields skip every derived-constant pass, whether it would
    # replay a graph or launch eagerly, and each scattered field marks its
    # host mirror stale.
    assert _launched_constant_graphs(backend, graph_launches) == []
    assert set_const_calls == []
    assert backend._dr_mirror_stale == {
        "gravity",
        "geom_solref",
        "geom_solimp",
        "dof_damping",
        "dof_frictionloss",
    }

    # The NumPy preparation path refreshes the stale mirrors from the device.
    backend._prepare_reset_randomization(np.array([1]), TensorResetRandomizationPayload())
    assert not backend._dr_mirror_stale
    np.testing.assert_allclose(backend._dr_gravity[2], [0.0, 0.0, -4.9])
    np.testing.assert_allclose(backend._dr_dof_damping[0], 0.3)
    backend.close()


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_device_payload_refresh_level_one_uses_qpos0_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    backend = _make_backend(tmp_path)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [1])
    payload = TensorResetRandomizationPayload(
        body_inertia=torch.full((1, backend._nbody, 3), 0.01, dtype=torch.float32, device="cuda"),
        dof_armature=torch.full((1, backend._nv), 0.05, dtype=torch.float32, device="cuda"),
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)

    np.testing.assert_allclose(backend._device_model.body_inertia.numpy()[1], 0.01)
    np.testing.assert_allclose(backend._device_model.dof_armature.numpy()[1], 0.05)
    # Inertia/armature rows need only the qpos0-dependent groups, still
    # skipping the redundant restore passes.
    _assert_derived_constant_refresh(backend, graphs, graph_launches, set_const_calls, 1)
    assert "body_inertia" in backend._dr_mirror_stale
    assert "dof_armature" in backend._dr_mirror_stale
    backend.close()


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_device_payload_body_iquat_scatter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    backend = _make_backend(tmp_path)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    iquat = torch.zeros((1, backend._nbody, 4), dtype=torch.float32, device="cuda")
    iquat[..., 0] = 1.0
    backend.set_state_tensor(rows, qpos, qvel, TensorResetRandomizationPayload(body_iquat=iquat))
    np.testing.assert_allclose(backend._device_model.body_iquat.numpy()[0], iquat[0].cpu().numpy())
    # Inertial orientation is a refresh=2 field, with restore passes skipped.
    _assert_derived_constant_refresh(backend, graphs, graph_launches, set_const_calls, 2)
    assert "body_iquat" in backend._dr_mirror_stale
    backend.close()


def test_device_payload_validation_single_fused_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _make_backend(tmp_path)
    fused_calls = []
    fused = backend._validate_torch_fused
    monkeypatch.setattr(
        backend,
        "_validate_torch_fused",
        lambda entries: (fused_calls.append(len(entries)), fused(entries))[1],
    )
    rows, qpos, qvel = _rows_qpos_qvel(backend, [2, 0])
    ngeom = int(backend._cpu_model.ngeom)
    payload = TensorResetRandomizationPayload(
        body_mass=torch.full((2, backend._nbody), 2.0, dtype=torch.float32, device="cuda"),
        geom_friction=torch.full((2, ngeom, 3), 0.7, dtype=torch.float32, device="cuda"),
        gravity=torch.tensor([[0.0, 0.0, -9.81], [0.0, 0.0, -9.81]], device="cuda"),
        dof_damping=torch.full((2, backend._nv), 0.3, dtype=torch.float32, device="cuda"),
        kp=torch.full((2, backend._nu), 11.0, dtype=torch.float32, device="cuda"),
        kd=torch.full((2, backend._nu), 0.5, dtype=torch.float32, device="cuda"),
    )
    backend.set_state_tensor(rows, qpos, qvel, payload)
    # env_indices + qpos + qvel + six payload fields aggregate into one fused
    # reduction (one D2H sync) instead of one sync per operand.
    assert fused_calls == [9]

    backend.set_state_tensor(*_rows_qpos_qvel(backend, [1]))
    assert fused_calls == [9, 3]
    backend.close()


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("geom_solref", "geom_solref"),
        ("geom_solimp", "geom_solimp"),
        ("dof_damping", "dof_damping"),
        ("dof_frictionloss", "dof_frictionloss"),
        ("body_inertia", "body_inertia"),
    ],
)
def test_device_payload_extended_validation_names_field(
    tmp_path: Path, field: str, match: str
) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    ngeom = int(backend._cpu_model.ngeom)
    tails = {
        "geom_solref": (1, ngeom, 2),
        "geom_solimp": (1, ngeom, 5),
        "dof_damping": (1, backend._nv),
        "dof_frictionloss": (1, backend._nv),
        "body_inertia": (1, backend._nbody, 3),
    }
    values = torch.zeros(tails[field], dtype=torch.float32, device="cuda")
    if field == "geom_solref":
        values[..., 0] = 0.02
        values[..., 1] = -1.0  # mixed-sign pair
    elif field == "geom_solimp":
        values[...] = torch.tensor(
            [0.9, 0.95, 0.001, 1.5, 2.0], dtype=torch.float32, device="cuda"
        )  # midpoint outside (0, 1)
    else:
        values.fill_(-0.1)
    before = backend._device_model.geom_solref.numpy().copy()
    with pytest.raises(ValueError, match=match):
        backend.set_state_tensor(
            rows, qpos, qvel, TensorResetRandomizationPayload(**{field: values})
        )
    np.testing.assert_array_equal(backend._device_model.geom_solref.numpy(), before)
    assert not backend._dr_mirror_stale
    backend.close()


def test_device_payload_rejects_non_unit_body_iquat(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    rows, qpos, qvel = _rows_qpos_qvel(backend, [0])
    iquat = torch.zeros((1, backend._nbody, 4), dtype=torch.float32, device="cuda")
    iquat[..., 0] = 2.0
    with pytest.raises(ValueError, match="body_iquat"):
        backend.set_state_tensor(
            rows, qpos, qvel, TensorResetRandomizationPayload(body_iquat=iquat)
        )
    assert not backend._dr_mirror_stale
    backend.close()
class _RecordingExecutionStream:
    """Proxy for the backend execution stream that records ``wait_stream`` calls."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self._stream = stream
        self.wait_stream_calls: list[torch.cuda.Stream] = []

    def wait_stream(self, stream: torch.cuda.Stream) -> None:
        self.wait_stream_calls.append(stream)
        self._stream.wait_stream(stream)

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


def _record_execution_stream(
    backend: MjwarpBackend, monkeypatch: pytest.MonkeyPatch
) -> _RecordingExecutionStream:
    """Wrap ``_torch_execution_stream`` so its ``wait_stream`` calls are counted."""
    execution_stream = backend._torch_execution_stream
    device = backend._stable_tensor_field_view("qpos").device
    recorder = _RecordingExecutionStream(execution_stream(device))
    monkeypatch.setattr(backend, "_torch_execution_stream", lambda device: recorder)
    return recorder


def _count_stream_synchronize(monkeypatch: pytest.MonkeyPatch) -> list[torch.cuda.Stream]:
    """Record every ``torch.cuda.Stream.synchronize`` call without failing."""
    calls: list[torch.cuda.Stream] = []

    def _recorded(self: torch.cuda.Stream) -> None:
        calls.append(self)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", _recorded)
    return calls


def _mask_qpos_qvel(backend: MjwarpBackend) -> tuple:
    return (
        torch.tensor([False, True, True], dtype=torch.bool, device="cuda"),
        backend.get_state_views(("qpos",))["qpos"].clone(),
        backend.get_state_views(("qvel",))["qvel"].clone(),
    )


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_mask_reset_randomization_orders_streams_without_blocking_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    """Deferred mask resets must order scatter/refresh without a host sync.

    Regression coverage for Motphys/UniLab#2623: the device payload scatter used
    to drain the caller's Torch stream with ``torch.cuda.current_stream(device).
    synchronize()`` on every reset; it must now enqueue a single cross-stream
    event wait instead.
    """
    backend = _make_backend(tmp_path, defer_tensor_validation=True)
    synchronize_calls = _count_stream_synchronize(monkeypatch)
    recorder = _record_execution_stream(backend, monkeypatch)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)

    mask, qpos, qvel = _mask_qpos_qvel(backend)
    full_mass = torch.zeros_like(backend._model_torch_view("body_mass"))
    full_mass[mask] = torch.tensor([[5.0, 7.0], [6.0, 8.0]], device="cuda")
    before_mass = backend._device_model.body_mass.numpy().copy()
    backend.set_state_tensor_mask(
        mask, qpos, qvel, TensorResetRandomizationPayload(body_mass=full_mass)
    )

    assert synchronize_calls == []
    assert len(recorder.wait_stream_calls) == 1
    mass = backend._device_model.body_mass.numpy()
    np.testing.assert_array_equal(mass[1], [5.0, 7.0])
    np.testing.assert_array_equal(mass[2], [6.0, 8.0])
    np.testing.assert_array_equal(mass[0], before_mass[0])
    _assert_derived_constant_refresh(backend, graphs, graph_launches, set_const_calls, 2)
    backend.close()


@pytest.mark.parametrize("graphs", [True, False], ids=["graph", "eager"])
def test_mask_reset_randomization_gain_only_skips_refresh_but_still_avoids_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, graphs: bool
) -> None:
    """Eager validation keeps its fused read; gain-only payloads skip the refresh."""
    backend = _make_backend(tmp_path)
    synchronize_calls = _count_stream_synchronize(monkeypatch)
    recorder = _record_execution_stream(backend, monkeypatch)
    graph_launches, set_const_calls = _select_refresh_mode(backend, monkeypatch, graphs)

    mask, qpos, qvel = _mask_qpos_qvel(backend)
    payload = TensorResetRandomizationPayload(
        kp=torch.where(
            mask[:, None],
            torch.full((3, backend._nu), 11.0, device="cuda"),
            backend._model_torch_view("actuator_gainprm")[:, :, 0],
        ),
        kd=torch.where(
            mask[:, None],
            torch.full((3, backend._nu), 0.5, device="cuda"),
            -backend._model_torch_view("actuator_biasprm")[:, :, 2],
        ),
    )
    backend.set_state_tensor_mask(mask, qpos, qvel, payload)

    assert synchronize_calls == []
    assert len(recorder.wait_stream_calls) == 1
    assert _launched_constant_graphs(backend, graph_launches) == []
    assert set_const_calls == []
    gainprm = backend._device_model.actuator_gainprm.numpy()
    biasprm = backend._device_model.actuator_biasprm.numpy()
    np.testing.assert_allclose(gainprm[[1, 2], :, 0], 11.0)
    np.testing.assert_allclose(biasprm[[1, 2], :, 1], -11.0)
    np.testing.assert_allclose(biasprm[[1, 2], :, 2], -0.5)
    np.testing.assert_array_equal(gainprm[0, :, 0], backend._dr_actuator_gainprm[0, :, 0])
    backend.close()


def test_mask_reset_randomization_under_external_capture_skips_stream_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside an external capture the shared bridged stream is the only ordering."""
    from unisim.backend.graph_capture import ExternalGraphCapture

    backend = _make_backend(tmp_path, defer_tensor_validation=True)
    synchronize_calls = _count_stream_synchronize(monkeypatch)
    recorder = _record_execution_stream(backend, monkeypatch)
    capture = ExternalGraphCapture(torch_stream=None)
    backend._external_capture = capture

    mask, qpos, qvel = _mask_qpos_qvel(backend)
    full_mass = torch.zeros_like(backend._model_torch_view("body_mass"))
    full_mass[mask] = torch.tensor([[5.0, 7.0], [6.0, 8.0]], device="cuda")
    backend.set_state_tensor_mask(
        mask, qpos, qvel, TensorResetRandomizationPayload(body_mass=full_mass)
    )

    assert synchronize_calls == []
    assert recorder.wait_stream_calls == []
    assert "mjwarp.reset_randomization.mirrors" in capture.host_transition_names
    mass = backend._device_model.body_mass.numpy()
    np.testing.assert_array_equal(mass[1], [5.0, 7.0])
    np.testing.assert_array_equal(mass[2], [6.0, 8.0])
    backend.close()


MOCAP_GEOM_MODEL = """<mujoco model='unisim-test-mjwarp-mocap-packed'>
  <option timestep='0.01'/>
  <worldbody>
    <body name='robot'><joint name='slide' type='slide' axis='1 0 0'/>
      <geom name='robot_geom' type='box' size='0.05 0.05 0.05'/>
    </body>
    <body name='box0' mocap='true' pos='0 0 0.4'>
      <geom name='box0_geom' type='box' size='0.04 0.04 0.04'/>
    </body>
    <body name='box1' mocap='true' pos='1 0 0.4'>
      <geom name='box1_geom' type='box' size='0.04 0.04 0.04'/>
    </body>
  </worldbody>
</mujoco>"""


def test_packed_reset_combines_robot_mocap_and_geom_size_selected_rows(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path, xml=MOCAP_GEOM_MODEL, num_envs=4)
    transaction = backend.bind_packed_reset()
    rows = torch.tensor([3, 1], dtype=torch.int64, device="cuda")
    transaction.set_state_default(
        torch.zeros(backend._nq, dtype=torch.float32, device="cuda"),
        torch.zeros(backend._nv, dtype=torch.float32, device="cuda"),
    )
    transaction.begin_state(rows)
    qpos, _ = transaction.state_views()
    qpos[rows, 0] = torch.tensor([0.2, 0.4], device="cuda")
    box0 = torch.tensor(
        [[0.3, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], [0.8, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]],
        device="cuda",
    )
    box1 = torch.tensor(
        [[1.3, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], [1.8, 0.0, 0.6, 1.0, 0.0, 0.0, 0.0]],
        device="cuda",
    )
    transaction.write_mocap_pose("box0", rows, box0)
    transaction.write_mocap_pose("box1", rows, box1)
    sizes = torch.full(
        (2, backend._cpu_model.ngeom, 3), 0.04, dtype=torch.float32, device="cuda"
    )
    transaction.write_model_field("geom_size", rows, sizes)
    transaction.commit(rows)

    state = backend.get_state_views(("qpos",))["qpos"].cpu()
    torch.testing.assert_close(state[[3, 1], 0], torch.tensor([0.2, 0.4]))
    snapshot = backend.get_physics_state()
    layout = backend.get_physics_state_layout()
    parts = layout.split_state(snapshot)
    assert parts.mocap_pos is not None
    np.testing.assert_allclose(parts.mocap_pos[[3, 1], 0], box0[:, :3].cpu(), atol=1e-6)
    np.testing.assert_allclose(parts.mocap_pos[[3, 1], 1], box1[:, :3].cpu(), atol=1e-6)
    np.testing.assert_allclose(
        parts.mocap_pos[[0, 2]], [[[0, 0, 0.4], [1, 0, 0.4]]] * 2, atol=1e-6
    )
    np.testing.assert_allclose(backend._device_model.geom_size.numpy()[[3, 1], 1], 0.04)
    np.testing.assert_allclose(
        backend._device_model.geom_rbound.numpy()[[3, 1], 1], np.sqrt(3 * 0.04**2)
    )
    backend.close()


def test_mask_reset_combines_mocap_defaults_and_geom_size_isolation(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, xml=MOCAP_GEOM_MODEL, num_envs=4)
    mask = torch.tensor([False, True, False, True], dtype=torch.bool, device="cuda")
    qpos = backend.get_state_views(("qpos",))["qpos"].clone()
    qvel = backend.get_state_views(("qvel",))["qvel"].clone()
    sizes = backend._model_torch_view("geom_size").clone()
    sizes[1, 1] = 0.1
    sizes[3, 1] = 0.2
    backend.set_state_tensor_mask(
        mask,
        qpos,
        qvel,
        TensorResetRandomizationPayload(geom_size=sizes),
    )
    actual = backend._device_model.geom_size.numpy()
    np.testing.assert_allclose(actual[1, 1], 0.1)
    np.testing.assert_allclose(actual[3, 1], 0.2)
    np.testing.assert_array_equal(actual[[0, 2]], backend._dr_geom_size[[0, 2]])
    snapshot = backend.get_physics_state()
    layout = backend.get_physics_state_layout()
    parts = layout.split_state(snapshot)
    assert parts.mocap_pos is not None
    np.testing.assert_allclose(
        parts.mocap_pos[[1, 3]], [[[0, 0, 0.4], [1, 0, 0.4]]] * 2, atol=1e-6
    )
    backend.close()
