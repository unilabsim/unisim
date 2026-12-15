"""DEVICE_RESIDENT pose plane of the MJWarp backend over the canonical perception scene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytest.importorskip("warp")

import torch  # noqa: E402
import warp  # noqa: E402

from unisim import SupportLevel, create_backend, require_perception_support  # noqa: E402
from unisim.backend.base import TensorExecution  # noqa: E402
from unisim.conformance import assert_body_pose_provider_conformance  # noqa: E402
from unisim.errors import UnsupportedCapabilityError  # noqa: E402
from unisim.perception import CONTRACT_QPOS, CONTRACT_SCENE_XML, contract_pose  # noqa: E402
from unisim.perception.providers import PoseTransfer  # noqa: E402
from unisim.scene import SceneCfg  # noqa: E402

COUNT = len(CONTRACT_QPOS)


def _make_backend(tmp_path: Path, **kwargs):
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("the MJWarp pose plane needs an active CUDA Warp device")
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    return create_backend(
        "mjwarp",
        SceneCfg(model_file=str(model_path)),
        num_envs=COUNT,
        sim_dt=0.01,
        body_state_required=True,
        **kwargs,
    )


def _commit(backend, contract: np.ndarray) -> None:
    """Write contract joint coordinates into the device state of every environment."""
    views = backend.get_state_views()
    qpos, qvel = views["qpos"].clone(), views["qvel"].clone()
    columns = torch.as_tensor(
        np.asarray(backend.get_joint_state_qpos_indices(("slide", "yaw")), dtype=np.intp),
        device=qpos.device,
    )
    qpos[:, columns] = torch.tensor(contract, dtype=torch.float32, device=qpos.device)
    backend.set_state_tensor(torch.arange(COUNT, device=qpos.device, dtype=torch.int64), qpos, qvel)


def _assert_contract_pose(view) -> None:
    expected = contract_pose(CONTRACT_QPOS)
    positions = view.pos_w.detach().cpu().double().numpy()
    quaternions = view.quat_w.detach().cpu().double().numpy()
    for column, name in enumerate(view.body_names):
        np.testing.assert_allclose(positions[:, column], expected[name][0], atol=2e-5)
        np.testing.assert_allclose(quaternions[:, column], expected[name][1], atol=2e-5)


def test_pose_plane_is_aliased_device_storage_that_follows_state(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    try:
        assert backend.get_tensor_execution() is TensorExecution.DEVICE_RESIDENT
        capabilities = backend.get_perception_capabilities()
        require_perception_support(capabilities, "body_pose", "ray_collision", "render_scene")
        assert capabilities.get("perception.body_pose.transfer").reason.startswith("aliased")
        assert_body_pose_provider_conformance(backend)
        source = backend.bind_body_pose(device="cuda")
        assert source.body_names == ("world", "table", "base")
        assert source.transfer is PoseTransfer.ALIASED
        _commit(backend, CONTRACT_QPOS)
        view = source.pose_view()
        assert view.pos_w.is_cuda and view.pos_w.dtype == torch.float32
        _assert_contract_pose(view)
        # Every later read is the same storage and transfers nothing.
        assert source.pose_view().pos_w.data_ptr() == view.pos_w.data_ptr()
        assert source.transfer_stats["publication_count"] == 2
        stats = source.transfer_stats
        assert (stats["h2d_count"], stats["d2h_count"], stats["synchronization_count"]) == (
            0,
            0,
            0,
        )
        source.close()
    finally:
        backend.close()


def test_reads_neither_synchronize_nor_allocate(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path)
    try:
        source = backend.bind_body_pose(("base", "world", "table"), device="cuda")
        ctrl = torch.zeros((COUNT, backend.num_actuators), dtype=torch.float32, device="cuda")
        for _ in range(3):
            backend.step_tensor(ctrl)
            source.pose_view()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(10):
                backend.step_tensor(ctrl)
                view = source.pose_view()
                # The render prefix of the shared axis is a view, never a copy.
                assert view.select(("base",)).pos_w.data_ptr() == view.pos_w.data_ptr()
            _ = view.pos_w[:, 2, 0]
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert source.transfer_stats["synchronization_count"] == 0
        assert source.transfer_stats["h2d_bytes"] == source.transfer_stats["d2h_bytes"] == 0
    finally:
        backend.close()


def test_untracked_static_bodies_become_constant_rows(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, tracked_body_names=("base",))
    try:
        source = backend.bind_body_pose(("base", "world", "table"), device="cuda")
        assert source.body_names == ("base", "world", "table")
        _commit(backend, CONTRACT_QPOS)
        view = source.pose_view()
        _assert_contract_pose(view)
        assert view.pos_w.stride(1) >= 3 and view.pos_w.stride(-1) == 1
        assert view.pos_w.data_ptr() == source.pose_view().pos_w.data_ptr()
        with pytest.raises(KeyError, match="missing from the scene"):
            backend.bind_body_pose(("base", "table", "missing"), device="cuda")
    finally:
        backend.close()


def test_backend_without_tracked_bodies_declares_the_gap(tmp_path: Path) -> None:
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    backend = create_backend(
        "mjwarp", SceneCfg(model_file=str(model_path)), num_envs=COUNT, sim_dt=0.01
    )
    try:
        capabilities = backend.get_perception_capabilities()
        for feature in ("body_pose", "body_pose.static_bodies", "body_pose.transfer"):
            declaration = capabilities.get("perception." + feature)
            assert declaration.support is SupportLevel.UNSUPPORTED
            assert "body_state_required=True" in declaration.reason
        assert capabilities.get("perception.render_scene").support is SupportLevel.EXACT
        with pytest.raises(UnsupportedCapabilityError, match="body_pose"):
            require_perception_support(capabilities, "body_pose")
        with pytest.raises(NotImplementedError, match="does not track"):
            backend.bind_body_pose()
    finally:
        backend.close()


ASSET_SCENE = """<mujoco model="assets">
  <asset>
    <hfield name="hill" nrow="3" ncol="4" size="1 0.8 0.3 0.1"
            elevation="0 0.2 0.4 0.1 0.3 0.5 0.2 0.4 0.1 0.3 0.5 0.2"/>
    <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 2 1  0 1 3  0 3 2  1 2 3"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1"/>
    <geom name="hill" type="hfield" hfield="hill" pos="2 0 0"/>
    <geom name="rock" type="mesh" mesh="tetra" pos="-2 0 0.5" quat="0.9 0.1 0.3 0.3"/>
    <geom name="deco" type="sphere" size="0.3" pos="0 3 1" contype="0" conaffinity="0" group="2"/>
    <body name="base" pos="0 0 1">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="pad" type="box" size="0.1 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>"""


def test_a_mujoco_warp_model_projects_like_its_source(tmp_path: Path) -> None:
    """A ray plugin holding only the Warp model gets the MuJoCo projection of the source."""
    import mujoco
    import mujoco_warp

    from unisim.backend.mjwarp.ray_scene import ray_collision_from_mujoco_warp_model
    from unisim.backend.ray_scene import ray_collision_from_mujoco_model

    model_path = tmp_path / "assets.xml"
    model_path.write_text(ASSET_SCENE, encoding="utf-8")
    source = mujoco.MjModel.from_xml_path(str(model_path))
    compiled = ray_collision_from_mujoco_warp_model(mujoco_warp.put_model(source))
    reference = ray_collision_from_mujoco_model(source)
    # Only collision geoms are projected, and the visual-only sphere is dropped.
    assert reference.geom_names == ("floor", "hill", "rock", "pad")
    assert compiled.geom_names == ("geom_0", "geom_1", "geom_2", "geom_4")
    # A Warp model has no names: the world keeps the one MuJoCo always gives
    # it, so the two projections share their root, and a named body is aliased.
    assert reference.scene.body_names == ("world", "base")
    assert compiled.scene.body_names == ("world", "body_1")
    assert compiled.scene.geom_types == reference.scene.geom_types
    np.testing.assert_array_equal(compiled.scene.geom_body_ids, reference.scene.geom_body_ids)
    np.testing.assert_array_equal(compiled.geom_mesh_ids, reference.geom_mesh_ids)
    np.testing.assert_array_equal(compiled.body_parent_ids, reference.body_parent_ids)
    np.testing.assert_allclose(compiled.scene.geom_sizes, reference.scene.geom_sizes, atol=1e-6)
    np.testing.assert_allclose(
        compiled.scene.geom_local_pos, reference.scene.geom_local_pos, atol=1e-6
    )
    np.testing.assert_allclose(
        compiled.scene.geom_local_quat, reference.scene.geom_local_quat, atol=1e-6
    )
    assert [mesh.asset_id for mesh in compiled.meshes] == [
        "mujoco:hfield:0",
        "mujoco:mesh:0",
    ]
    for mine, theirs in zip(compiled.meshes, reference.meshes, strict=True):
        np.testing.assert_array_equal(mine.indices, theirs.indices)
        np.testing.assert_allclose(mine.points, theirs.points, atol=1e-5)
    assert compiled.geom_tags == (
        ("mujoco:geom_group:0",),
        ("mujoco:geom_group:0",),
        ("mujoco:geom_group:0",),
        ("mujoco:geom_group:0",),
    )
