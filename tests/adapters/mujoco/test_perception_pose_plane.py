"""HOST_BRIDGE pose plane of the MuJoCo backend over the canonical perception scene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")

from unisim import (  # noqa: E402
    FakeRayCaster,
    MuJoCoBackend,
    SupportLevel,
    TensorIOSpec,
    require_perception_support,
)
from unisim.backend.base import TensorExecution  # noqa: E402
from unisim.conformance import (  # noqa: E402
    assert_body_pose_provider_conformance,
    assert_perception_stack_conformance,
)
from unisim.errors import UnsupportedCapabilityError  # noqa: E402
from unisim.perception import CONTRACT_QPOS, CONTRACT_SCENE_XML  # noqa: E402
from unisim.perception.providers import PoseTransfer  # noqa: E402
from unisim.scene import SceneCfg  # noqa: E402

COUNT = len(CONTRACT_QPOS)

NO_BASE_MODEL = """<mujoco model='no-base'>
  <worldbody>
    <geom name='floor' type='plane' size='2 2 0.1'/>
    <body name='slider' pos='-1 0 0.3'>
      <joint name='slide' type='slide' axis='1 0 0'/>
      <geom name='slider_geom' type='sphere' size='0.05'/>
    </body>
  </worldbody>
</mujoco>"""


def _make_backend(tmp_path: Path, **kwargs) -> MuJoCoBackend:
    model_path = tmp_path / "contract.xml"
    model_path.write_text(CONTRACT_SCENE_XML, encoding="utf-8")
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)), num_envs=COUNT, sim_dt=0.01, **kwargs
    )
    backend.materialize()
    return backend


def _state_callables(backend: MuJoCoBackend):
    widths = backend.get_public_state_widths()
    columns = np.asarray(backend.get_joint_state_qpos_indices(("slide", "yaw")), dtype=np.intp)

    def commit(rows: np.ndarray, contract: np.ndarray | None) -> None:
        qpos = torch.zeros((rows.size, widths.nq), dtype=torch.float32)
        if contract is not None:
            qpos[:, torch.from_numpy(columns)] = torch.tensor(contract, dtype=torch.float32)
        qvel = torch.zeros((rows.size, widths.nv), dtype=torch.float32)
        backend.set_state_tensor(torch.tensor(rows, dtype=torch.int64), qpos, qvel)

    def set_qpos(contract: np.ndarray) -> None:
        commit(np.arange(COUNT), contract)

    def reset(env_ids: np.ndarray | None) -> None:
        commit(np.arange(COUNT) if env_ids is None else np.asarray(env_ids), None)

    return set_qpos, reset


def test_host_bridge_backend_passes_the_frozen_vectors_through_the_reference_consumer(
    tmp_path: Path,
) -> None:
    """The same public code that passes on the fake producer passes on MuJoCo."""
    backend = _make_backend(tmp_path, base_name="base", add_body_sensors=True)
    try:
        assert backend.get_tensor_execution() is TensorExecution.HOST_BRIDGE
        assert_body_pose_provider_conformance(backend)
        assert_perception_stack_conformance(
            backend,
            *_state_callables(backend),
            ray_caster=lambda collision: FakeRayCaster(
                num_envs=COUNT, num_rays=9, collision=collision
            ),
            device="cpu",
        )
    finally:
        backend.close()


def test_pose_source_counts_one_packed_transfer_per_read(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, base_name="base", add_body_sensors=True)
    try:
        capabilities = backend.get_perception_capabilities()
        transfer = capabilities.get("perception.body_pose.transfer")
        assert transfer.support is SupportLevel.EXACT
        assert transfer.reason.startswith("packed_packet")
        source = backend.bind_body_pose(device="cpu")
        assert source.transfer is PoseTransfer.PACKED_PACKET
        view = source.pose_view()
        stats = source.transfer_stats
        assert stats["publication_count"] == 1
        # Three bodies, seven floats, four environments: one float32 packet.
        assert stats["h2d_count"] == 1 and stats["h2d_bytes"] == COUNT * 3 * 7 * 4
        assert stats["d2h_count"] == stats["d2h_bytes"] == stats["synchronization_count"] == 0
        assert view.pos_w.data_ptr() == source.pose_view().pos_w.data_ptr()
        assert source.transfer_stats["h2d_count"] == 2
        with pytest.raises(RuntimeError, match="closed"):
            source.close()
            source.pose_view()
    finally:
        backend.close()


def test_pose_plane_shares_one_packed_packet_with_a_collector(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, base_name="base", add_body_sensors=True)
    try:
        plan = backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos",),
                body_names=("world", "table", "base"),
                body_fields=("pos_w", "quat_w"),
                device="cpu",
            )
        )
        source = backend.bind_body_pose(packet=plan)
        assert source.body_names == ("world", "table", "base")
        packet = plan.read_state_sensors()["qpos"]
        assert packet.numel() == COUNT * backend.get_public_state_widths().nq
        transfers = plan.transfer_stats["h2d_count"]
        view = source.pose_view()
        # A source over a caller's packet never transfers on its own.
        assert plan.transfer_stats["h2d_count"] == transfers
        assert source.transfer_stats["publication_count"] == 1
        poses = plan.get_body_pose_views()
        assert view.pos_w.data_ptr() == poses.pos_w.data_ptr()
        assert view.quat_w.data_ptr() == poses.quat_w.data_ptr()
        assert view.pos_w.stride() == poses.pos_w.stride()
        assert view.pos_w.stride(-1) == 1 and view.pos_w.stride(1) >= 3
        # The caller's plan outlives the source bound over it.
        source.close()
        plan.read_state_sensors()
        with pytest.raises(ValueError, match="must request exactly the pose axis"):
            backend.bind_body_pose(("base",), packet=plan)
        plan.close()
    finally:
        backend.close()


def test_untracked_backend_declares_the_gap_and_fails_closed_with_the_fix(
    tmp_path: Path,
) -> None:
    backend = _make_backend(tmp_path, base_name="base")
    try:
        capabilities = backend.get_perception_capabilities()
        declaration = capabilities.get("perception.body_pose")
        assert declaration.support is SupportLevel.UNSUPPORTED
        assert "body_state_required=True" in declaration.reason
        assert capabilities.get("perception.render_scene").support is SupportLevel.EXACT
        with pytest.raises(UnsupportedCapabilityError, match="body_state_required=True"):
            require_perception_support(capabilities, "render_scene", "body_pose")
        with pytest.raises(NotImplementedError, match="body_state_required=True"):
            backend.bind_body_pose()
        assert require_perception_support(capabilities, "render_scene", "ray_collision") is None
    finally:
        backend.close()


def test_tracking_a_scene_without_a_base_link_keeps_the_pose_plane(tmp_path: Path) -> None:
    """A scene that names no base link used to crash while building its sensor views."""
    model_path = tmp_path / "no-base.xml"
    model_path.write_text(NO_BASE_MODEL, encoding="utf-8")
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=3,
        sim_dt=0.01,
        add_body_sensors=True,
        tracked_body_names=("slider",),
    )
    try:
        backend.materialize()
        source = backend.bind_body_pose(("world", "slider"))
        assert source.body_names == ("world", "slider")
        view = source.pose_view()
        assert np.allclose(view.pos_w[:, 1].numpy(), (-1.0, 0.0, 0.3), atol=1e-6)
        np.testing.assert_allclose(view.pos_w[:, 0].numpy(), 0.0, atol=1e-7)
        assert_body_pose_provider_conformance(backend, device="cpu")
    finally:
        backend.close()
