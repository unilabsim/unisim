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
