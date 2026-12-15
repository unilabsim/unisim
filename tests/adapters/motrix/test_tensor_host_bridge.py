"""Packed host-bridge tensor lifecycle tests for MotrixSim."""

from __future__ import annotations

import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("motrixsim")
pytest.importorskip("mujoco")

from tests.adapters.motrix.test_portable_batch_parity import _fixed_variant_scene
from tests.adapters.motrix.test_portable_entities import _scene
from unisim import MotrixBackend, SupportLevel, UnsupportedCapabilityError
from unisim.backend.base import (
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorProcessTopology,
)
from unisim.backend.motrix import tensor as motrix_tensor
from unisim.capabilities.inventory import _assert_tensor_platform_capabilities
from unisim.dr.types import (
    FixedVariantLayout,
    ModelSourceDescriptor,
    TensorResetRandomizationPayload,
)
from unisim.perception import GeomType, require_perception_support
from unisim.scene import SceneCfg, TerrainSceneCfg
from unisim.scene.entities import EntityInitialState, SceneEntitySpec
from unisim.terrain.generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainHeightField,
    TerrainOutput,
)

torch = pytest.importorskip("torch")

MODEL = """<mujoco model='unisim-motrix-tensor'>
  <option gravity='0 0 0'/>
  <worldbody>
    <body name='base' pos='0 0 1'>
      <freejoint name='root'/>
      <inertial pos='0 0 0' mass='1' diaginertia='.2 .2 .2'/>
      <geom name='base_geom' type='sphere' size='.08'/>
      <body name='link' pos='0 0 .2'>
        <joint name='drive' type='hinge' axis='0 1 0'/>
        <inertial pos='0 0 0' mass='.2' diaginertia='.03 .03 .03'/>
        <geom name='link_geom' type='sphere' size='.03'/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name='drive' joint='drive'/></actuator>
  <sensor>
    <jointpos name='angle' joint='drive'/>
    <jointvel name='speed' joint='drive'/>
  </sensor>
</mujoco>"""


@pytest.fixture
def backend(tmp_path: Path) -> MotrixBackend:
    model_path = tmp_path / "model.xml"
    model_path.write_text(MODEL, encoding="utf-8")
    result = MotrixBackend(SceneCfg(str(model_path)), num_envs=3, sim_dt=0.002)
    try:
        yield result
    finally:
        result.close()


def test_tensor_capability_matrix_is_narrow_and_fail_closed(backend: MotrixBackend) -> None:
    capabilities = backend.get_tensor_capabilities()
    _assert_tensor_platform_capabilities("motrix", capabilities)
    assert backend.get_tensor_execution() is TensorExecution.HOST_BRIDGE
    assert capabilities.execution is TensorExecution.HOST_BRIDGE
    assert capabilities.state_fields == frozenset({"qpos", "qvel", "ctrl"})
    assert capabilities.sensor_views
    assert capabilities.stepping
    assert capabilities.selected_reset
    assert capabilities.packed_host_bridge
    assert capabilities.process_topology is TensorProcessTopology.IN_PROCESS
    assert capabilities.data_plane is TensorDataPlane.HOST_BRIDGE
    assert capabilities.torch_devices == ("cpu", "cuda")
    assert capabilities.stream_event_ownership
    assert capabilities.reset_randomization
    assert capabilities.device_reset_randomization
    assert capabilities.packed_reset
    assert not capabilities.fixed_variants
    assert not capabilities.host_pre_step_control


def test_ray_scene_description_is_cold_path_public_projection(
    backend: MotrixBackend,
) -> None:
    scene = backend.get_ray_scene_description(("link", "base"))

    assert scene.body_names == ("link", "base")
    assert scene.num_bodies == 2
    assert tuple(scene.geom_body_ids.tolist()) == (1, 0)
    assert set(scene.geom_types) == {"sphere"}
    collision = backend.get_ray_collision_description(("link", "base"))
    assert collision.geom_names == ("base_geom", "link_geom")
    assert collision.scene.body_names == ("link", "base")
    np.testing.assert_array_equal(collision.scene.geom_body_ids, scene.geom_body_ids)
    np.testing.assert_array_equal(collision.body_parent_ids, [1, -1])
    with pytest.raises(KeyError, match="missing from the scene"):
        backend.get_ray_scene_description(("base", "missing"))

    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.get_ray_scene_description(("base",))


def _flat_terrain() -> SubTerrainCfg:
    class FlatTerrain(SubTerrainCfg):
        horizontal_scale: float = 0.05
        vertical_scale: float = 0.005

        def function(self, difficulty: float, rng: np.random.Generator) -> TerrainOutput:
            del difficulty, rng  # The deterministic profile is flat.
            noise = np.zeros((int(self.size[0] / 0.05), int(self.size[1] / 0.05)), dtype=np.int16)
            heightfield = TerrainHeightField(noise, self.size, 0.05, 0.005, 0, 0, 0, 0.05, 0.0)
            return TerrainOutput(np.asarray((0.1, 0.1, 0.0)), heightfield)

    return FlatTerrain()


def test_ray_projection_reads_generated_terrain_from_the_native_scene(tmp_path: Path) -> None:
    """Generated terrain exists only in the compiled model, which the projection reads."""
    model_path = tmp_path / "terrain-model.xml"
    model_path.write_text(MODEL, encoding="utf-8")
    scene = SceneCfg(
        str(model_path),
        terrain=TerrainSceneCfg(
            generator=TerrainGeneratorCfg(
                size=(0.2, 0.2),
                sub_terrains={"flat": _flat_terrain()},
                seed=7,
            )
        ),
    )
    backend = MotrixBackend(scene, num_envs=1, sim_dt=0.002)
    try:
        assert backend._model.num_geoms == 3
        capabilities = backend.get_perception_capabilities()
        assert capabilities.get("perception.ray_collision").support is SupportLevel.EXACT
        assert (
            capabilities.get("perception.ray_collision.heightfield").support is SupportLevel.EXACT
        )
        # A heightfield is a mesh asset, which only the collision projection carries.
        with pytest.raises(NotImplementedError, match="heightfield is a mesh asset"):
            backend.get_ray_scene_description()
        collision = backend.get_ray_collision_description()
        assert collision.scene.body_names == ("world", "base", "link")
        assert collision.geom_names == ("floor", "base_geom", "link_geom")
        assert collision.scene.geom_types == (GeomType.MESH, GeomType.SPHERE, GeomType.SPHERE)
        np.testing.assert_array_equal(collision.geom_mesh_ids, [0, -1, -1])
        assert collision.geom_tags == (
            ("motrix:collision_group:4294967295",),
            ("motrix:collision_group:1",),
            ("motrix:collision_group:1",),
        )
        (terrain,) = collision.meshes
        assert terrain.asset_id.startswith("motrix:hfield:")
        compiled = backend._model.get_hfield(0)
        heights = np.asarray(compiled.height_matrix)
        bound = np.asarray(compiled.bound, dtype=np.float64)
        # The engine raycasts the double-sided top surface: the compiled
        # heights once, without the skirt or base a re-parsed solid would add.
        assert terrain.points.shape == (heights.size, 3)
        np.testing.assert_allclose(terrain.points[:, 2].reshape(heights.shape), heights, atol=1e-7)
        np.testing.assert_allclose(
            [terrain.points[:, 0].min(), terrain.points[:, 0].max()], bound[[0, 3]], atol=1e-7
        )
        np.testing.assert_allclose(
            [terrain.points[:, 1].min(), terrain.points[:, 1].max()], bound[[1, 4]], atol=1e-7
        )
    finally:
        backend.close()


def test_ray_projection_reads_source_heightfield_as_motrix_compiled_it(tmp_path: Path) -> None:
    """Motrix renormalizes and flips heightfield rows; the compiled heights are the world."""
    model_path = tmp_path / "source-hfield.xml"
    model_path.write_text(
        """<mujoco model='source-hfield'>
          <asset>
            <hfield name='terrain' nrow='3' ncol='4' size='2 1 0.5 0.2'
                    elevation='0 0.1 0.2 0.3 0.4 0.5 0.6 0.2 0.4 0.1 0.3 0.5'/>
          </asset>
          <worldbody>
            <geom name='terrain' type='hfield' hfield='terrain'/>
            <body name='base' pos='0 0 1'>
              <freejoint name='root'/>
              <inertial pos='0 0 0' mass='1' diaginertia='.2 .2 .2'/>
              <geom name='base_geom' type='sphere' size='.08'/>
            </body>
          </worldbody>
        </mujoco>""",
        encoding="utf-8",
    )
    backend = MotrixBackend(SceneCfg(str(model_path)), num_envs=1, sim_dt=0.002)
    try:
        compiled = backend._model.get_hfield(0)
        heights = np.asarray(compiled.height_matrix)
        collision = backend.get_ray_collision_description()
        (terrain,) = collision.meshes
        top = terrain.points[: heights.size]
        np.testing.assert_allclose(top[:, 2].reshape(heights.shape), heights, atol=1e-7)
        assert np.ptp(heights) > 0.1
        np.testing.assert_array_equal(collision.geom_mesh_ids, [0, -1])
        np.testing.assert_array_equal(collision.body_parent_ids, [-1, 0])
    finally:
        backend.close()


def test_ray_projection_fails_closed_on_mesh_the_native_model_cannot_expose(
    tmp_path: Path,
) -> None:
    """A collision mesh fails both projections and is declared before any call."""
    model_path = tmp_path / "source-mesh.xml"
    model_path.write_text(
        """<mujoco model='source-mesh'>
          <asset>
            <mesh name='tetra' vertex='0 0 0  1 0 0  0 1 0  0 0 1'
                  face='0 2 1  0 1 3  0 3 2  1 2 3'/>
          </asset>
          <worldbody>
            <body name='base' pos='0 0 1'>
              <freejoint name='root'/>
              <inertial pos='0 0 0' mass='1' diaginertia='.2 .2 .2'/>
              <geom name='base_geom' type='sphere' size='.08'/>
            </body>
            <geom type='mesh' mesh='tetra'/>
          </worldbody>
        </mujoco>""",
        encoding="utf-8",
    )
    backend = MotrixBackend(SceneCfg(str(model_path)), num_envs=1, sim_dt=0.002)
    try:
        for project in (
            backend.get_ray_collision_description,
            backend.get_ray_scene_description,
        ):
            with pytest.raises(NotImplementedError, match="no mesh vertex or face introspection"):
                project()
        capabilities = backend.get_perception_capabilities()
        for feature in ("perception.ray_scene", "perception.ray_collision"):
            declaration = capabilities.get(feature)
            assert declaration.support is SupportLevel.UNSUPPORTED
            assert "mesh" in declaration.reason
        with pytest.raises(UnsupportedCapabilityError, match="ray_collision"):
            require_perception_support(capabilities, "ray_collision", "body_pose")
        # The pose plane does not read geometry and stays served.
        assert backend.bind_body_pose().body_names == ("world", "base")
    finally:
        backend.close()


def test_ray_site_frames_project_body_local_pose(backend: MotrixBackend, tmp_path: Path) -> None:
    model_path = tmp_path / "site-frame.xml"
    model_path.write_text(
        """<mujoco model='site-frame'>
          <worldbody>
            <body name='site_body' pos='1 2 3'>
              <site name='tip' pos='0.1 0.2 0.3' quat='0.70710678 0 0 0.70710678'/>
            </body>
          </worldbody>
        </mujoco>""",
        encoding="utf-8",
    )
    backend._scene_model_file = str(model_path)

    (frame,) = backend.get_ray_site_frames(("tip",))

    assert frame.site_name == "tip"
    assert frame.body_name == "site_body"
    np.testing.assert_allclose(frame.pos, (0.1, 0.2, 0.3), atol=1e-7)
    np.testing.assert_allclose(frame.quat, (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)), atol=1e-7)


def test_public_state_widths_match_tensor_reset_layout(backend: MotrixBackend) -> None:
    """The public width contract must agree with packed reset validation."""

    widths = backend.get_public_state_widths()
    state = backend._host_get_state()

    assert widths.nq == state["qpos"].shape[1]
    assert widths.nv == state["qvel"].shape[1]

    with pytest.raises(ValueError, match=r"qpos must have shape"):
        backend.set_state_tensor(
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((1, widths.nq + 1), dtype=torch.float32),
            torch.zeros((1, widths.nv), dtype=torch.float32),
        )


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_packed_lifecycle_and_semantic_transfer_counts(
    backend: MotrixBackend, device_name: str
) -> None:
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device(device_name)
    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device=device,
        )
    )
    assert plan.transfer_stats == {
        "d2h_count": 0,
        "h2d_count": 0,
        "d2h_bytes": 0,
        "h2d_bytes": 0,
        "synchronization_count": 0,
    }

    plan.write_control(torch.zeros((3, 1), dtype=torch.float32, device=device))
    plan.step(2)
    views = plan.read_state_sensors()
    expected_state = backend._host_get_state()
    np.testing.assert_allclose(
        views["qpos"].detach().cpu().numpy(), expected_state["qpos"], atol=1e-6
    )
    np.testing.assert_allclose(
        views["qvel"].detach().cpu().numpy(), expected_state["qvel"], atol=1e-6
    )
    np.testing.assert_allclose(
        views["angle"].detach().cpu().numpy(),
        backend._host_read_sensor("angle"),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        views["speed"].detach().cpu().numpy(),
        backend._host_read_sensor("speed"),
        atol=1e-6,
    )
    first_pointers = {name: view.data_ptr() for name, view in views.items()}
    plan.read_state_sensors()
    assert {name: view.data_ptr() for name, view in views.items()} == first_pointers

    state = backend._host_get_state()
    rows = torch.tensor([1, 0], dtype=torch.int64, device=device)
    qpos = state["qpos"][[1, 0]].copy()
    qvel = state["qvel"][[1, 0]].copy()
    qpos[:, 0] = [0.4, -0.2]
    qpos[:, 7] = [0.3, -0.4]
    qvel[:, 6] = [1.5, -0.7]
    result = plan.apply_reset(
        rows,
        torch.tensor(qpos, dtype=torch.float32, device=device),
        torch.tensor(qvel, dtype=torch.float32, device=device),
    )
    assert result is not None and result["timing"]
    selected_rows = rows.detach().clone()
    rows.fill_(-1)
    updated = plan.read_selected_state_sensors()
    np.testing.assert_allclose(
        updated["qpos"].detach().cpu().numpy()[selected_rows.cpu()], qpos, atol=1e-6
    )
    np.testing.assert_allclose(
        updated["qvel"].detach().cpu().numpy()[selected_rows.cpu()], qvel, atol=1e-6
    )
    np.testing.assert_allclose(
        updated["angle"].detach().cpu().numpy()[selected_rows.cpu()],
        qpos[:, 7:8],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        updated["qpos"].detach().cpu().numpy()[2], state["qpos"][2], atol=1e-6
    )

    expected_sync = 5 if device.type == "cuda" else 0
    reset_width = 1 + backend.model.num_dof_pos + backend.model.num_dof_vel
    assert plan.transfer_stats == {
        "d2h_count": 2,
        "h2d_count": 3,
        "d2h_bytes": 12 + 2 * reset_width * 4,
        "h2d_bytes": 2 * (3 * 17 * 4) + 2 * 17 * 4,
        "synchronization_count": expected_sync,
    }
    plan.close()
    with pytest.raises(RuntimeError, match="plan is closed"):
        plan.read_state_sensors()


def test_selected_read_before_full_read_preserves_all_rows_or_fails_closed(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_empty = torch.empty

    with monkeypatch.context() as patch:

        def sentinel_empty(*args, **kwargs):
            return original_empty(*args, **kwargs).fill_(-123.0)

        patch.setattr(torch, "empty", sentinel_empty)
        plan = backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel"),
                sensor_names=("angle", "speed"),
                device="cpu",
            )
        )

    assert plan.transfer_stats["h2d_count"] == 0
    state = backend.get_state_views(("qpos", "qvel"))
    rows = torch.tensor([1], dtype=torch.int64)
    qpos = state["qpos"][[1]].clone()
    qvel = state["qvel"][[1]].clone()
    qpos[:, 0] = 0.25
    qvel[:, -1] = -0.5
    plan.apply_reset(rows, qpos, qvel)
    updated = plan.read_selected_state_sensors()

    expected_state = backend.get_state_views(("qpos", "qvel"))
    for name in ("qpos", "qvel"):
        np.testing.assert_allclose(
            updated[name].detach().numpy(), expected_state[name].numpy(), atol=1e-6
        )
    for name in ("angle", "speed"):
        np.testing.assert_allclose(
            updated[name].detach().numpy(), backend._host_read_sensor(name), atol=1e-6
        )


def test_mask_reset_publishes_selected_rows_to_host_bridge_plans(backend: MotrixBackend) -> None:
    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device="cpu",
        )
    )
    full_views = plan.read_state_sensors()
    mask = torch.tensor([False, True, True])
    qpos = full_views["qpos"].clone()
    qvel = full_views["qvel"].clone()
    qpos[mask, 0] = torch.tensor([0.4, -0.2])
    qvel[mask, -1] = torch.tensor([1.5, -0.7])

    backend.set_state_tensor_mask(mask, qpos, qvel)
    selected = plan.read_selected_state_sensors()

    np.testing.assert_allclose(selected["qpos"].detach().numpy(), qpos, atol=1e-6)
    np.testing.assert_allclose(selected["qvel"].detach().numpy(), qvel, atol=1e-6)
    np.testing.assert_allclose(
        selected["angle"].detach().numpy()[mask],
        qpos[mask, 7:8],
        atol=1e-6,
    )


def test_rotated_root_qvel_readback_preserves_body_frame(backend: MotrixBackend) -> None:
    state = backend.get_state_views(("qpos", "qvel"), device="cpu")
    qpos = state["qpos"].clone()
    qvel = state["qvel"].clone()
    reset_mask = torch.tensor([False, True, False])
    half_sqrt = float(np.sqrt(0.5))
    qpos[1, 3:7] = torch.tensor([half_sqrt, 0.0, 0.0, half_sqrt])
    qvel[1, 3:6] = torch.tensor([0.0, -1.0, 0.0])

    backend.set_state_tensor_mask(reset_mask, qpos, qvel)

    updated = backend.get_state_views(("qvel",), device="cpu")["qvel"]
    torch.testing.assert_close(updated[1], qvel[1], rtol=0.0, atol=2e-6)
    selected = motrix_tensor._read_selected_states(backend, ("qvel",), np.asarray([1]))
    np.testing.assert_allclose(selected["qvel"][0], qvel[1].numpy(), atol=2e-6)
    np.testing.assert_allclose(backend._host_get_base_ang_vel()[1], [1.0, 0.0, 0.0], atol=2e-6)


def test_selected_physical_sensors_use_one_batched_read(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device="cpu",
        )
    )
    full_views = plan.read_state_sensors()
    rows = np.asarray((2, 0), dtype=np.int64)
    qpos = full_views["qpos"][rows].clone()
    qvel = full_views["qvel"][rows].clone()
    qpos[:, 0] = torch.tensor((0.3, -0.1), dtype=torch.float32)
    qvel[:, -1] = torch.tensor((-0.4, 0.8), dtype=torch.float32)
    plan.apply_reset(
        torch.tensor(rows, dtype=torch.int64),
        qpos,
        qvel,
    )

    original_sensor_rows_batch = backend._host_read_sensor_rows_batch
    calls: list[Sequence[str]] = []

    def tracking_sensor_rows_batch(names: Sequence[str], env_ids):
        calls.append(tuple(names))
        return original_sensor_rows_batch(names, env_ids)

    monkeypatch.setattr(backend, "_host_read_sensor_rows_batch", tracking_sensor_rows_batch)

    def fail_base_read(*args: object, name: str = "") -> None:
        raise AssertionError(f"{name} should not be read after apply_reset")

    for name in (
        "_host_get_base_pos",
        "_host_get_base_quat",
        "_host_get_base_lin_vel",
        "_host_get_base_ang_vel",
    ):
        monkeypatch.setattr(backend, name, partial(fail_base_read, name=name))
    selected = plan.read_selected_state_sensors()

    assert calls == [("angle", "speed")]
    np.testing.assert_allclose(
        selected["angle"].numpy()[rows],
        qpos[:, 7:8],
    )
    np.testing.assert_allclose(
        selected["speed"].numpy()[rows],
        qvel[:, -1:],
    )


def test_selected_reset_payload_matches_canonical_reread(backend: MotrixBackend) -> None:
    """The cached reset packet remains equivalent to authoritative state reads."""

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device="cpu",
        )
    )
    state = backend._host_get_state()
    rows = np.asarray((2, 0), dtype=np.int64)
    qpos = state["qpos"][rows].copy()
    qvel = state["qvel"][rows].copy()
    qpos[:, 0] = (0.3, -0.1)
    qpos[:, 7] = (0.4, -0.2)
    qvel[:, -1] = (1.5, -0.7)
    plan.apply_reset(
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(qpos, dtype=torch.float32),
        torch.tensor(qvel, dtype=torch.float32),
    )

    selected = plan.read_selected_state_sensors()
    canonical = backend._host_get_state()

    for name, expected_rows in (("qpos", qpos), ("qvel", qvel)):
        np.testing.assert_allclose(selected[name].numpy()[rows], expected_rows, atol=1e-6)
        np.testing.assert_allclose(selected[name].numpy()[rows], canonical[name][rows], atol=1e-6)
    np.testing.assert_allclose(
        selected["angle"].numpy()[rows], backend._host_read_sensor("angle")[rows], atol=1e-6
    )
    np.testing.assert_allclose(
        selected["speed"].numpy()[rows], backend._host_read_sensor("speed")[rows], atol=1e-6
    )


def test_selected_read_does_not_compute_unselected_rows(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selected publication must avoid full-batch body-state allocation."""

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device="cpu",
        )
    )
    plan.write_control(torch.zeros((3, 1), dtype=torch.float32))
    plan.step()
    state = backend._host_get_state()
    rows = np.asarray([2], dtype=np.int64)
    qpos = state["qpos"][[2]].copy()
    qvel = state["qvel"][[2]].copy()
    qpos[:, 0] = 0.3
    qvel[:, -1] = -0.4
    plan.apply_reset(
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(qpos, dtype=torch.float32),
        torch.tensor(qvel, dtype=torch.float32),
    )

    original_state = backend._host_get_state

    def reject_full_body_state(body_ids):
        raise AssertionError("selected read computed full-batch body state")

    def reject_full_state(fields=None):
        raise AssertionError("selected read computed full-batch public state")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "_host_get_body_state_w", reject_full_body_state)
        patch.setattr(backend, "_host_get_state", reject_full_state)
        selected = plan.read_selected_state_sensors()

    expected = original_state(("qpos", "qvel"))
    for name, values in (("qpos", qpos), ("qvel", qvel)):
        np.testing.assert_allclose(selected[name].detach().numpy()[rows], values, atol=1e-6)
    np.testing.assert_allclose(
        selected[name].detach().numpy()[[0, 1]], expected[name][[0, 1]], atol=1e-6
    )


def test_selected_body_read_matches_full_world_views(backend: MotrixBackend) -> None:
    """Selected body aliases remain numerically identical to full world reads."""

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos",),
            sensor_names=(
                "track_pos_w_base",
                "track_pos_w_link",
                "track_quat_w_link",
                "track_linvel_w_link",
                "track_angvel_w_link",
            ),
            device="cpu",
        )
    )
    plan.write_control(torch.zeros((3, 1), dtype=torch.float32))
    plan.step(2)
    full = plan.read_state_sensors()
    body_ids = backend.get_body_ids(("base", "link"))
    positions, quaternions, linear_velocities, angular_velocities = backend._host_get_body_state_w(
        body_ids
    )
    link_index = 1
    expected = {
        "track_pos_w_base": positions[:, 0],
        "track_pos_w_link": positions[:, link_index],
        "track_quat_w_link": quaternions[:, link_index],
        "track_linvel_w_link": linear_velocities[:, link_index],
        "track_angvel_w_link": angular_velocities[:, link_index],
    }
    for name, values in expected.items():
        np.testing.assert_allclose(full[name].detach().numpy(), values, atol=1e-6)

    state = backend._host_get_state()
    rows = np.asarray([1, 2], dtype=np.int64)
    qpos = state["qpos"][rows].copy()
    qvel = state["qvel"][rows].copy()
    qpos[:, 0] = [0.2, -0.1]
    plan.apply_reset(
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(qpos, dtype=torch.float32),
        torch.tensor(qvel, dtype=torch.float32),
    )
    selected = plan.read_selected_state_sensors()
    reference = backend._host_get_body_state_w(body_ids)
    for index, name in enumerate(
        (
            "track_pos_w_base",
            "track_pos_w_link",
            "track_quat_w_link",
            "track_linvel_w_link",
            "track_angvel_w_link",
        )
    ):
        selected_values = selected[name].detach().numpy()
        reference_values = (
            reference[0][:, 0],
            reference[0][:, 1],
            reference[1][:, 1],
            reference[2][:, 1],
            reference[3][:, 1],
        )[index]
        np.testing.assert_allclose(selected_values[rows], reference_values[rows], atol=1e-6)


def test_cuda_packed_hot_path_avoids_hidden_cpu_detours(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    def fail_detour(name: str) -> None:
        raise AssertionError(f"hidden CPU detour through Tensor.{name}")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", lambda self, *a, **k: fail_detour("cpu"))
        patch.setattr(torch.Tensor, "item", lambda self, *a, **k: fail_detour("item"))
        patch.setattr(torch.Tensor, "tolist", lambda self, *a, **k: fail_detour("tolist"))
        plan = backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel"),
                sensor_names=("angle", "speed"),
                device="cuda",
            )
        )
        plan.write_control(torch.zeros((3, 1), dtype=torch.float32, device="cuda"))
        plan.step(1)
        state = backend._host_get_state()
        rows = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        plan.apply_reset(
            rows,
            torch.tensor(state["qpos"][[1, 2]], dtype=torch.float32, device="cuda"),
            torch.tensor(state["qvel"][[1, 2]], dtype=torch.float32, device="cuda"),
        )
        plan.read_selected_state_sensors()
        stats = plan.transfer_stats

    assert stats["d2h_count"] == 2
    assert stats["h2d_count"] == 1
    assert stats["synchronization_count"] == 3


@pytest.mark.parametrize("entry", ["selected", "mask"])
@pytest.mark.parametrize("payload_kind", ["kp", "kd", "mask-only"])
def test_tensor_reset_rejects_actuator_masks_before_host_writes(
    backend: MotrixBackend,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    payload_kind: str,
) -> None:
    state = backend._host_get_state(("qpos", "qvel"))
    row_count = 2 if entry == "selected" else backend.num_envs
    term = "kd" if payload_kind == "kd" else "kp"
    fields = {f"{term}_mask": torch.ones(backend.num_actuators, dtype=torch.bool)}
    if payload_kind != "mask-only":
        fields[term] = torch.ones((row_count, backend.num_actuators), dtype=torch.float32)
    payload = TensorResetRandomizationPayload(**fields)
    writes = []

    def record_write(*args):
        writes.append(args)
        return {}

    monkeypatch.setattr(backend, "_host_set_state", record_write)
    with pytest.raises(ValueError, match=f"{term}_mask.*not supported"):
        if entry == "selected":
            rows = torch.tensor([2, 0], dtype=torch.int64)
            backend.set_state_tensor(
                rows,
                torch.as_tensor(state["qpos"][[2, 0]], dtype=torch.float32),
                torch.as_tensor(state["qvel"][[2, 0]], dtype=torch.float32),
                payload,
            )
        else:
            backend.set_state_tensor_mask(
                torch.tensor([False, True, False]),
                torch.as_tensor(state["qpos"], dtype=torch.float32),
                torch.as_tensor(state["qvel"], dtype=torch.float32),
                payload,
            )
    assert writes == []


def test_direct_tensor_apis_use_public_contract(backend: MotrixBackend) -> None:
    state_views = backend.get_state_views(("qpos", "qvel", "ctrl"))
    expected_state = backend._host_get_state()
    np.testing.assert_allclose(
        state_views["qpos"].detach().numpy(), expected_state["qpos"], atol=1e-6
    )
    np.testing.assert_allclose(
        state_views["qvel"].detach().numpy(), expected_state["qvel"], atol=1e-6
    )
    assert state_views["ctrl"].shape == (3, backend.num_actuators)
    np.testing.assert_allclose(
        backend.get_sensor_view("angle").detach().numpy(),
        backend._host_read_sensor("angle"),
        atol=1e-6,
    )

    step_result = backend.step_tensor(torch.zeros((3, 1), dtype=torch.float32))
    assert step_result is not None
    assert step_result["timing"]["tensor_control_packed_d2h_ms"] >= 0
    # Synchronous host bridges emit no completion receipt.
    assert "completion" not in step_result
    direct_plan = backend._direct_host_bridge_plan
    assert direct_plan is not None
    assert backend.step_tensor(torch.full((3, 1), 0.1, dtype=torch.float32)) is not None
    assert backend._direct_host_bridge_plan is direct_plan
    before = backend._host_get_state()
    selected_rows = np.asarray([2, 1], dtype=np.int64)
    qpos = before["qpos"][selected_rows].copy()
    qvel = before["qvel"][selected_rows].copy()
    qpos[:, 0] = [0.3, -0.4]
    qvel[:, 6] = [1.2, -0.6]
    reset_result = backend.set_state_tensor(
        torch.tensor(selected_rows, dtype=torch.int64),
        torch.tensor(qpos, dtype=torch.float32),
        torch.tensor(qvel, dtype=torch.float32),
    )
    assert reset_result is not None
    assert reset_result["timing"]["tensor_reset_packed_d2h_ms"] >= 0
    assert "completion" not in reset_result
    assert backend._direct_host_bridge_plan is direct_plan
    assert direct_plan.transfer_stats == {
        "d2h_count": 3,
        "h2d_count": 0,
        "d2h_bytes": 2 * (3 * backend.num_actuators * 4)
        + 2 * (1 + backend.model.num_dof_pos + backend.model.num_dof_vel) * 4,
        "h2d_bytes": 0,
        "synchronization_count": 0,
    }
    after = backend._host_get_state()
    np.testing.assert_allclose(after["qpos"][selected_rows], qpos, atol=1e-6)
    np.testing.assert_allclose(after["qvel"][selected_rows], qvel, atol=1e-6)
    np.testing.assert_allclose(after["qpos"][0], before["qpos"][0], atol=1e-6)
    assert backend.set_state_tensor(
        torch.empty((0,), dtype=torch.int64),
        torch.empty((0, backend.model.num_dof_pos), dtype=torch.float32),
        torch.empty((0, backend.model.num_dof_vel), dtype=torch.float32),
    ) == {"timing": {}}


def test_portable_generalized_tensor_parity_and_persistent_counters(
    tmp_path: Path,
) -> None:
    """Match a no-variant portable scene against its NumPy control path."""

    reference = MotrixBackend(_scene(tmp_path / "reference"), 3, 0.002, base_name="robot/base")
    candidate = MotrixBackend(_scene(tmp_path / "candidate"), 3, 0.002, base_name="robot/base")
    try:
        sensor_names = tuple(sorted(candidate._sensor_names))[:2]
        plan = candidate.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel"),
                sensor_names=sensor_names,
            )
        )
        initial = motrix_tensor._canonical_states(candidate, ("qpos", "qvel"))
        reference_state = motrix_tensor._canonical_states(reference, ("qpos", "qvel"))
        for name in ("qpos", "qvel"):
            np.testing.assert_allclose(initial[name], reference_state[name], atol=1e-6)

        rows = np.asarray([2, 0], dtype=np.int64)
        qpos = initial["qpos"][rows].copy()
        qvel = initial["qvel"][rows].copy()
        qpos[:, 0] = [0.08, -0.06]
        qvel[:, 0] = [0.2, -0.3]
        reference._host_set_state(rows, qpos.copy(), qvel.copy())
        plan.apply_reset(
            torch.tensor(rows, dtype=torch.int64),
            torch.tensor(qpos, dtype=torch.float32),
            torch.tensor(qvel, dtype=torch.float32),
        )
        selected = plan.read_selected_state_sensors()
        for name in ("qpos", "qvel"):
            np.testing.assert_allclose(
                selected[name].detach().numpy()[rows], qpos if name == "qpos" else qvel, atol=1e-6
            )

        ctrl = np.asarray([[0.05], [-0.04], [0.03]], dtype=np.float32)
        plan.write_control(torch.from_numpy(ctrl.copy()))
        plan.step(2)
        reference._host_step(ctrl, 2)
        views = plan.read_state_sensors()
        expected_state = motrix_tensor._canonical_states(candidate, ("qpos", "qvel"))
        reference_state = motrix_tensor._canonical_states(reference, ("qpos", "qvel"))
        for name in ("qpos", "qvel"):
            np.testing.assert_allclose(
                views[name].detach().numpy(), expected_state[name], atol=1e-6
            )
            np.testing.assert_allclose(expected_state[name], reference_state[name], atol=1e-5)
        for name in sensor_names:
            np.testing.assert_allclose(
                views[name].detach().numpy(), candidate.get_sensor_data(name), atol=1e-6
            )
            np.testing.assert_allclose(
                candidate.get_sensor_data(name), reference._host_read_sensor(name), atol=1e-5
            )

        assert plan.transfer_stats["d2h_count"] == 2
        assert plan.transfer_stats["h2d_count"] == 2
        assert plan.transfer_stats["synchronization_count"] == 0
    finally:
        reference.close()
        candidate.close()


def test_packed_reset_validation_is_bounded_timed_and_producer_owned(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos", "qvel")))
    finite_ctrl = torch.zeros((backend.num_envs, backend.num_actuators), dtype=torch.float32)
    plan.write_control(finite_ctrl)
    before_stats = dict(plan.transfer_stats)
    nonfinite_ctrl = finite_ctrl.clone()
    nonfinite_ctrl[0, 0] = torch.nan
    plan.write_control(nonfinite_ctrl)
    assert plan.transfer_stats["d2h_count"] == before_stats["d2h_count"] + 1
    assert plan.last_timing["tensor_control_packed_d2h_bytes"] == float(nonfinite_ctrl.numel() * 4)
    plan.write_control(finite_ctrl)

    before_state = backend._host_get_state()
    nan_qpos = before_state["qpos"].copy()
    nan_qpos[1, 0] = np.nan
    result = plan.apply_reset(
        torch.tensor([1], dtype=torch.int64),
        torch.tensor(nan_qpos[[1]], dtype=torch.float32),
        torch.tensor(before_state["qvel"][[1]], dtype=torch.float32),
    )
    assert result is not None
    assert np.isnan(backend._host_get_state()["qpos"][1, 0])
    after_nan_state = backend._host_get_state()

    before_stats = dict(plan.transfer_stats)
    with pytest.raises(ValueError, match=r"in \[0"):
        plan.apply_reset(
            torch.tensor([-1], dtype=torch.int64),
            torch.tensor(before_state["qpos"][:1], dtype=torch.float32),
            torch.tensor(before_state["qvel"][:1], dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="unique values"):
        plan.apply_reset(
            torch.tensor([0, 0], dtype=torch.int64),
            torch.tensor(before_state["qpos"][:2], dtype=torch.float32),
            torch.tensor(before_state["qvel"][:2], dtype=torch.float32),
        )
    assert plan.transfer_stats == before_stats
    np.testing.assert_array_equal(backend._host_get_state()["qpos"], after_nan_state["qpos"])

    original_validate = motrix_tensor._validate_reset_rows

    def timed_validate(rows, num_envs, owner):
        time.sleep(0.002)
        original_validate(rows, num_envs, owner)

    monkeypatch.setattr(motrix_tensor, "_validate_reset_rows", timed_validate)
    result = plan.apply_reset(
        torch.arange(backend.num_envs, dtype=torch.int64),
        torch.tensor(before_state["qpos"], dtype=torch.float32),
        torch.tensor(before_state["qvel"], dtype=torch.float32),
    )
    assert result is not None
    assert result["timing"]["tensor_reset_packed_d2h_ms"] >= 2.0


def test_body_state_sensor_aliases_use_public_world_views(backend: MotrixBackend) -> None:
    body_ids = backend.get_body_ids(("base", "link"))
    positions, quaternions, linear_velocities, angular_velocities = backend._host_get_body_state_w(
        body_ids
    )
    link_index = int(np.flatnonzero(body_ids == backend.get_body_ids(("link",))[0])[0])

    direct_views = {
        "track_pos_w_link": backend.get_sensor_view("track_pos_w_link"),
        "track_quat_w_link": backend.get_sensor_view("track_quat_w_link"),
        "track_linvel_w_link": backend.get_sensor_view("track_linvel_w_link"),
        "track_angvel_w_link": backend.get_sensor_view("track_angvel_w_link"),
    }
    np.testing.assert_allclose(
        direct_views["track_pos_w_link"].detach().numpy(), positions[:, link_index], atol=1e-6
    )
    np.testing.assert_allclose(
        direct_views["track_quat_w_link"].detach().numpy(), quaternions[:, link_index], atol=1e-6
    )
    np.testing.assert_allclose(
        direct_views["track_linvel_w_link"].detach().numpy(),
        linear_velocities[:, link_index],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        direct_views["track_angvel_w_link"].detach().numpy(),
        angular_velocities[:, link_index],
        atol=1e-6,
    )

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=(
                "angle",
                "track_pos_w_base",
                "track_pos_w_link",
                "track_quat_w_link",
                "track_linvel_w_link",
                "track_angvel_w_link",
            ),
        )
    )
    views = plan.read_state_sensors()
    positions, quaternions, linear_velocities, angular_velocities = backend._host_get_body_state_w(
        body_ids
    )
    np.testing.assert_allclose(
        views["track_pos_w_base"].detach().numpy(), positions[:, 0], atol=1e-6
    )
    np.testing.assert_allclose(
        views["track_pos_w_link"].detach().numpy(), positions[:, link_index], atol=1e-6
    )
    np.testing.assert_allclose(
        views["track_quat_w_link"].detach().numpy(), quaternions[:, link_index], atol=1e-6
    )
    np.testing.assert_allclose(
        views["track_linvel_w_link"].detach().numpy(), linear_velocities[:, link_index], atol=1e-6
    )
    np.testing.assert_allclose(
        views["track_angvel_w_link"].detach().numpy(), angular_velocities[:, link_index], atol=1e-6
    )


def test_host_bridge_rejects_unsupported_layouts_and_inputs(backend: MotrixBackend) -> None:
    with pytest.raises(ValueError, match="supports qpos, qvel, and ctrl"):
        backend.bind_host_bridge_io(TensorIOSpec(state_fields=("time",)))
    with pytest.raises(KeyError, match="Unknown Motrix sensor"):
        backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos",), sensor_names=("missing",)))

    plan = backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos", "qvel")))
    with pytest.raises(RuntimeError, match="write_control.*before"):
        plan.step()
    with pytest.raises(TypeError, match="contiguous float32"):
        plan.write_control(torch.zeros((3, 1), dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="does not support randomization"):
        plan.apply_reset(
            torch.tensor([0], dtype=torch.int64),
            torch.zeros((1, backend.model.num_dof_pos), dtype=torch.float32),
            torch.zeros((1, backend.model.num_dof_vel), dtype=torch.float32),
            randomization=object(),
        )
    with pytest.raises(ValueError, match="unique values"):
        plan.apply_reset(
            torch.tensor([0, 0], dtype=torch.int64),
            torch.zeros((2, backend.model.num_dof_pos), dtype=torch.float32),
            torch.zeros((2, backend.model.num_dof_vel), dtype=torch.float32),
        )


def test_tensor_stepping_fails_closed_with_host_callback(backend: MotrixBackend) -> None:
    backend._pre_step_control_fn = lambda ctrl: ctrl
    try:
        with pytest.raises(NotImplementedError, match="host pre-step control"):
            backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos", "qvel")))
        with pytest.raises(NotImplementedError, match="host pre-step control"):
            backend.step_tensor(torch.zeros((3, 1), dtype=torch.float32))
    finally:
        backend._pre_step_control_fn = None


def test_fixed_variant_tensor_lifecycle_publishes_canonical_rows(tmp_path: Path) -> None:
    assignment = (1, 0, 0, 1)
    backend = MotrixBackend(
        _fixed_variant_scene(tmp_path, assignment),
        len(assignment),
        0.002,
        base_name="robot/base",
        add_body_sensors=True,
    )
    try:
        capabilities = backend.get_tensor_capabilities()
        assert capabilities.fixed_variants
        assert backend.get_dr_capabilities().supported_fixed_variant_layouts == frozenset(
            {FixedVariantLayout.SAME_LAYOUT}
        )
        layout = backend.get_scene_layout()
        passive = layout.get_entity("passive")
        passive_body = passive.body_ids[0]
        np.testing.assert_allclose(
            backend.get_body_mass()[:, passive_body],
            [1.7, 0.7, 0.7, 1.7],
            rtol=2e-6,
        )
        passive_geom = layout.get_geom_ids(("passive/base_geom",))[0]
        variant_sizes = backend._portable_variant_geom_sizes
        assert variant_sizes is not None
        np.testing.assert_allclose(variant_sizes[:, passive_geom, 0], [0.06, 0.12], rtol=2e-7)

        sensor_name = "track_pos_b_passive/base"
        direct_state = backend.get_state_views(device="cpu")
        assert direct_state["qpos"].shape == (4, layout.nq)
        assert direct_state["qvel"].shape == (4, layout.nv)
        assert backend.get_sensor_view(sensor_name, device="cpu").shape == (4, 3)

        plan = backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel", "ctrl"),
                sensor_names=(sensor_name,),
                body_names=("passive/base",),
                body_fields=("pos_w", "quat_w"),
                device="cpu",
            )
        )
        before = plan.read_state_sensors()
        before_poses = plan.get_body_pose_views()
        assert before_poses.pos_w is not None
        assert before_poses.quat_w is not None
        qpos = before["qpos"].clone()
        qvel = before["qvel"].clone()
        submitted_rows = (3, 0, 1)  # Deliberately unsorted and variant-crossing.
        root_pose_indices = np.asarray(passive.root_qpos_indices[:3], dtype=np.intp)
        root_velocity_indices = np.asarray(passive.root_qvel_indices[:3], dtype=np.intp)
        poses_by_row = {
            0: np.asarray([1.31, 0.12, 2.14], dtype=np.float32),
            1: np.asarray([1.23, -0.21, 2.11], dtype=np.float32),
            3: np.asarray([1.42, 0.31, 2.08], dtype=np.float32),
        }
        velocities_by_row = {
            0: np.asarray([-0.11, 0.07, 0.18], dtype=np.float32),
            1: np.asarray([0.12, -0.08, 0.21], dtype=np.float32),
            3: np.asarray([-0.23, 0.16, 0.09], dtype=np.float32),
        }
        for row, submitted_pose in poses_by_row.items():
            qpos[row, root_pose_indices] = torch.from_numpy(submitted_pose)
            qvel[row, root_velocity_indices] = torch.from_numpy(velocities_by_row[row])

        plan.apply_reset(
            torch.tensor(submitted_rows, dtype=torch.int64),
            qpos[list(submitted_rows)].contiguous(),
            qvel[list(submitted_rows)].contiguous(),
        )
        after = plan.read_selected_state_sensors()
        after_poses = plan.get_body_pose_views()
        selected_rows = [0, 1, 3]
        untouched = [2]
        assert after_poses.pos_w is not None
        torch.testing.assert_close(after["qpos"][selected_rows], qpos[selected_rows])
        torch.testing.assert_close(after["qvel"][selected_rows], qvel[selected_rows])
        torch.testing.assert_close(after["ctrl"][selected_rows], before["ctrl"][selected_rows])
        torch.testing.assert_close(
            after[sensor_name][selected_rows],
            backend.get_sensor_view(sensor_name, device="cpu")[selected_rows],
        )
        expected_poses = backend._host_get_body_state_w(backend.get_body_ids(("passive/base",)))
        assert after_poses.pos_w is not None
        torch.testing.assert_close(
            after_poses.pos_w[selected_rows],
            torch.from_numpy(expected_poses[0][selected_rows].copy()),
        )
        for name in ("qpos", "qvel", "ctrl", sensor_name):
            torch.testing.assert_close(after[name][untouched], before[name][untouched])
        assert after_poses.pos_w is not None
        assert before_poses.pos_w is not None
        torch.testing.assert_close(after_poses.pos_w[untouched], before_poses.pos_w[untouched])
        assert after_poses.quat_w is not None
        assert before_poses.quat_w is not None
        torch.testing.assert_close(after_poses.quat_w[untouched], before_poses.quat_w[untouched])

        baseline_mass = torch.from_numpy(
            np.array(backend.get_reset_term_default("body_mass"), dtype=np.float32, copy=True)
        )
        requested_mass = baseline_mass.clone()
        requested_mass[1, passive_body] += 0.4
        reset_mask = torch.tensor([False, True, False, False])
        backend.set_state_tensor_mask(
            reset_mask,
            qpos.contiguous(),
            qvel.contiguous(),
            TensorResetRandomizationPayload(body_mass=requested_mass),
        )
        randomized = plan.read_selected_state_sensors()
        torch.testing.assert_close(randomized["qpos"], after["qpos"])
        torch.testing.assert_close(randomized["qvel"], after["qvel"])
        randomized_row = 1
        committed_mass = backend.get_reset_term_default("body_mass")
        np.testing.assert_allclose(
            committed_mass[randomized_row, passive_body],
            float(baseline_mass[randomized_row, passive_body]) + 0.4,
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            committed_mass[[0, 2, 3], passive_body],
            baseline_mass[[0, 2, 3], passive_body].numpy(),
            rtol=2e-6,
            atol=1e-7,
        )
    finally:
        backend.close()


def test_fixed_variant_tensor_step_matches_independent_runtimes(tmp_path: Path) -> None:
    assignment = (1, 0, 0, 1)
    batch = MotrixBackend(
        _fixed_variant_scene(tmp_path / "batch", assignment),
        len(assignment),
        0.002,
        base_name="robot/base",
        add_body_sensors=True,
    )
    singles: list[MotrixBackend] = []
    try:
        for row, variant in enumerate(assignment):
            singles.append(
                MotrixBackend(
                    _fixed_variant_scene(tmp_path / f"single-{row}", (variant,)),
                    1,
                    0.002,
                    base_name="robot/base",
                    add_body_sensors=True,
                )
            )
        controls = torch.asarray([[0.31], [-0.12], [0.27], [0.44]], dtype=torch.float32)
        batch.step_tensor(controls, nsteps=3)
        for row, single in enumerate(singles):
            single.step_tensor(controls[row : row + 1], nsteps=3)

        batch_state = batch.get_state_views(device="cpu")
        sensor_name = "track_pos_b_passive/base"
        batch_sensor = batch.get_sensor_view(sensor_name, device="cpu")
        for row, single in enumerate(singles):
            single_state = single.get_state_views(device="cpu")
            torch.testing.assert_close(
                batch_state["qpos"][row], single_state["qpos"][0], rtol=2e-6, atol=2e-6
            )
            torch.testing.assert_close(
                batch_state["qvel"][row], single_state["qvel"][0], rtol=2e-6, atol=2e-6
            )
            torch.testing.assert_close(
                batch_sensor[row],
                single.get_sensor_view(sensor_name, device="cpu")[0],
                rtol=2e-6,
                atol=2e-6,
            )
        np.testing.assert_array_equal(batch._portable_current_controls(), controls.numpy())
    finally:
        for single in singles:
            single.close()
        batch.close()


def test_backend_close_releases_compiled_host_bridge_plan(backend: MotrixBackend) -> None:
    plan = backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos", "qvel")))
    backend.close()
    with pytest.raises(RuntimeError, match="plan is closed"):
        plan.read_state_sensors()


def test_portable_zero_actuator_tensor_lifecycle_does_not_submit_empty_control(
    tmp_path: Path,
) -> None:
    """A passive portable body owns no control columns to submit."""
    body = tmp_path / "body.xml"
    floor = tmp_path / "floor.xml"
    body.write_text(
        """<mujoco><option gravity='0 0 -9.81'/><worldbody>
          <body name='base'><freejoint name='root'/>
          <inertial pos='0 0 0' mass='.1' diaginertia='.0000267 .0000267 .0000267'/>
          <geom name='geom' type='box' size='.02 .02 .02'/></body></worldbody></mujoco>""",
        encoding="utf-8",
    )
    floor.write_text(
        """<mujoco><option gravity='0 0 -9.81'/><worldbody>
          <body name='base' pos='0 0 -.1'><inertial pos='0 0 0' mass='10'
          diaginertia='1 1 1'/><geom name='floor' type='box' size='5 5 .1'/>
          </body></worldbody></mujoco>""",
        encoding="utf-8",
    )
    scene = SceneCfg(
        entity_assets=(
            SceneEntitySpec(
                "object",
                ModelSourceDescriptor(str(body)),
                kind="rigid",
                root_mode="floating",
                initial_state=EntityInitialState((0.0, 0.0, 0.02)),
            ),
            SceneEntitySpec(
                "floor",
                ModelSourceDescriptor(str(floor)),
                kind="rigid",
                root_mode="fixed",
                initial_state=EntityInitialState((0.0, 0.0, -0.1)),
            ),
        )
    )
    backend = MotrixBackend(scene, 2, 0.002, base_name="object/base")
    try:
        assert backend.num_actuators == 0
        rows = torch.tensor([0, 1], dtype=torch.int64)
        state = backend.get_state_views(("qpos", "qvel"))
        qvel = state["qvel"].clone()
        qvel[:, 0] = torch.tensor([1.0, -1.0])
        backend.set_state_tensor(rows, state["qpos"].clone(), qvel)
        result = backend.step_tensor(
            torch.empty((2, 0), dtype=torch.float32),
            nsteps=2,
        )
        assert result is not None
        after = backend.get_state_views(("qpos", "qvel"))
        assert backend.get_tensor_execution() is TensorExecution.HOST_BRIDGE
        assert torch.isfinite(after["qpos"]).all()
        assert torch.isfinite(after["qvel"]).all()
    finally:
        backend.close()


def test_packed_reads_do_not_reread_sensor_layout(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated full/selected packed reads reuse the compile-time layout.

    Sensor widths are validated once at compile time. Hot packed reads must
    not re-read every physical sensor through ``get_sensor_data``; packing
    goes through the batched/row-local readers instead.
    """

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle", "speed"),
            device="cpu",
        )
    )
    calls: list[str] = []
    original_get_sensor_data = backend._host_read_sensor

    def tracking_get_sensor_data(name: str) -> np.ndarray:
        calls.append(name)
        return original_get_sensor_data(name)

    monkeypatch.setattr(backend, "_host_read_sensor", tracking_get_sensor_data)
    plan.write_control(torch.zeros((3, 1), dtype=torch.float32))
    plan.step()
    for _ in range(3):
        plan.read_state_sensors()

    state = backend._host_get_state()
    rows = torch.tensor([0, 2], dtype=torch.int64)
    plan.apply_reset(
        rows,
        torch.tensor(state["qpos"][[0, 2]], dtype=torch.float32),
        torch.tensor(state["qvel"][[0, 2]], dtype=torch.float32),
    )
    for _ in range(3):
        plan.read_selected_state_sensors()

    assert calls == []


def test_compile_fails_closed_on_sensor_layout_drift(
    backend: MotrixBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sensor width that drifts before compile validation fails closed."""

    original_get_sensor_data = backend._host_read_sensor
    calls = 0

    def drifting_get_sensor_data(name: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        values = np.asarray(original_get_sensor_data(name), dtype=np.float32)
        if calls > 2:
            return values.reshape(backend.num_envs, -1)[:, :-1]
        return values

    monkeypatch.setattr(backend, "_host_read_sensor", drifting_get_sensor_data)
    with pytest.raises(RuntimeError, match="layout changed after compilation"):
        backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel"),
                sensor_names=("angle", "speed"),
                device="cpu",
            )
        )


def test_packed_reads_fail_closed_on_buffer_layout_change(backend: MotrixBackend) -> None:
    """Hot reads still re-check the plan-owned staging buffer shapes."""

    plan = backend.bind_host_bridge_io(
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("angle",),
            device="cpu",
        )
    )
    buffers = plan._buffer_slots[0]
    buffers.host_packet = torch.empty((backend.num_envs, plan._row_width + 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="host layout changed after compilation"):
        plan.read_state_sensors()


def test_packed_body_pose_blocks_share_one_h2d_packet(backend: MotrixBackend) -> None:
    """Selected poses are packed, reordered, and published with all other fields."""

    spec = TensorIOSpec(
        state_fields=("qpos",),
        sensor_names=("angle",),
        body_names=("link", "base"),
        body_fields=("pos_w", "quat_w"),
        device="cpu",
    )
    plan = backend.bind_host_bridge_io(spec)
    packet = plan._buffer_slots[0].device_packet
    state_width = plan._field_widths["qpos"] + plan._sensor_widths["angle"]
    pos_offset = plan._offsets["body_pos_w"]
    quat_offset = plan._offsets["body_quat_w"]
    assert (pos_offset, quat_offset) == (state_width, state_width + 6)
    assert packet.shape == (
        backend.num_envs,
        plan._field_widths["qpos"] + plan._sensor_widths["angle"] + 14,
    )

    plan.write_control(torch.zeros((backend.num_envs, backend.num_actuators), dtype=torch.float32))
    plan.step(2)
    views = plan.read_state_sensors()
    poses = plan.get_body_pose_views()
    assert poses.body_names == ("link", "base")
    assert views["body_pos_w"].stride() == packet.stride()
    assert views["body_quat_w"].stride() == packet.stride()
    assert not views["body_pos_w"].is_contiguous()
    assert not views["body_quat_w"].is_contiguous()
    assert poses.pos_w.shape == (backend.num_envs, 2, 3)
    assert poses.quat_w.shape == (backend.num_envs, 2, 4)
    assert poses.pos_w.data_ptr() == packet.data_ptr() + pos_offset * packet.element_size()
    assert poses.quat_w.data_ptr() == packet.data_ptr() + quat_offset * packet.element_size()
    expected = backend._host_get_body_state_w(backend.get_body_ids(("link", "base")))[:2]
    np.testing.assert_allclose(poses.pos_w.detach().numpy(), expected[0], atol=1e-6)
    np.testing.assert_allclose(poses.quat_w.detach().numpy(), expected[1], atol=1e-6)
    assert plan.transfer_stats["h2d_count"] == 1
    assert plan.transfer_stats["h2d_bytes"] == packet.numel() * packet.element_size()

    state = backend._host_get_state()
    rows = np.asarray([1, 2], dtype=np.int64)
    qpos = state["qpos"][rows].copy()
    qpos[:, 0] = [0.2, -0.1]
    plan.apply_reset(
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(qpos, dtype=torch.float32),
        torch.tensor(state["qvel"][rows], dtype=torch.float32),
    )
    selected = plan.read_selected_state_sensors()
    selected_poses = plan.get_body_pose_views()
    assert selected["qpos"].data_ptr() == packet.data_ptr()
    assert selected_poses.pos_w.data_ptr() == poses.pos_w.data_ptr()
    reference = backend._host_get_body_state_w(backend.get_body_ids(("link", "base")))[:2]
    np.testing.assert_allclose(
        selected_poses.pos_w.detach().numpy()[rows], reference[0][rows], atol=1e-6
    )
    np.testing.assert_allclose(
        selected_poses.quat_w.detach().numpy()[rows], reference[1][rows], atol=1e-6
    )
    assert plan.transfer_stats["h2d_count"] == 2

    plan.close()
    with pytest.raises(RuntimeError, match="plan is closed"):
        plan.get_body_pose_views()


def test_packed_body_pose_request_fails_closed(backend: MotrixBackend) -> None:
    """Malformed requests and missing bodies never enter the hot path."""

    valid = {
        "body_names": ("base",),
        "body_fields": ("pos_w", "quat_w"),
        "device": "cpu",
    }
    with pytest.raises(ValueError, match="body request must name at least one body field"):
        TensorIOSpec(**{**valid, "body_fields": ()})
    with pytest.raises(ValueError, match="only body fields pos_w and quat_w"):
        TensorIOSpec(**{**valid, "body_fields": ("lin_vel_w",)})
    with pytest.raises(KeyError, match="missing from the scene"):
        backend.bind_host_bridge_io(TensorIOSpec(**{**valid, "body_names": ("missing",)}))
    # The world body is a constant row of the pose block, not a tracked body.
    plan = backend.bind_host_bridge_io(TensorIOSpec(**{**valid, "body_names": ("world", "base")}))
    plan.read_state_sensors()
    views = plan.get_body_pose_views()
    np.testing.assert_array_equal(views.pos_w[:, 0].detach().numpy(), 0.0)
    np.testing.assert_array_equal(views.quat_w[:, 0].detach().numpy(), [[1.0, 0.0, 0.0, 0.0]] * 3)
    plan.close()
