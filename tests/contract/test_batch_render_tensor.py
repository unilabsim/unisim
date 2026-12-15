"""Torch-profile contract tests for the batch camera-render protocol.

The module skips as a whole when Torch is unavailable, matching the suite's
convention for optional runtime tests.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from unisim import (  # noqa: E402
    BackendError,
    CameraSpec,
    FakeBatchRenderer,
    GeomType,
    PoseTensorView,
    RenderSceneDescription,
    assert_batch_renderer_conformance,
)

SIZE = 8
IDENTITY = [1.0, 0.0, 0.0, 0.0]
CENTER = (SIZE // 2, SIZE // 2)


def _scene() -> RenderSceneDescription:
    """A slab, a post standing off-center on the slab's body, and a ground."""
    return RenderSceneDescription(
        body_names=("slab", "post"),
        geom_types=(GeomType.PLANE, GeomType.BOX, GeomType.BOX),
        geom_sizes=np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.1], [0.1, 0.1, 0.5]]),
        geom_local_pos=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.5]]),
        geom_local_quat=np.tile(IDENTITY, (3, 1)),
        geom_body_ids=np.array([-1, 0, 1], dtype=np.intp),
        geom_colors=np.array(
            [(0.0, 0.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0)], dtype=np.float32
        ),
        geom_names=("ground", "slab", "post"),
        body_parent_ids=np.array([-1, 0], dtype=np.intp),
    )


def _camera(name: str = "cam", **overrides: object) -> CameraSpec:
    values: dict[str, object] = {
        "name": name,
        "width": SIZE,
        "height": SIZE,
        "fov_y": 90.0,
        "offset_pos": [0.0, 0.0, 2.0],
        "offset_quat": IDENTITY,
    }
    values.update(overrides)
    return CameraSpec(**values)  # type: ignore[arg-type]


def _pose(heights: np.ndarray) -> PoseTensorView:
    """A pose view with every body translated along z by ``heights`` per row."""
    num_envs = len(heights)
    pos_w = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
    quat_w = torch.zeros((num_envs, 2, 4), dtype=torch.float32)
    pos_w[..., 2] = torch.as_tensor(heights, dtype=torch.float32)[:, None]
    quat_w[..., 0] = 1.0
    return PoseTensorView(body_names=("slab", "post"), pos_w=pos_w, quat_w=quat_w)


def _center_depth(result: object) -> np.ndarray:
    tensor = getattr(result, "rgbd")[..., CENTER[0], CENTER[1], 3]
    return tensor.float().cpu().numpy()


def _bound(num_envs: int = 2, num_cameras: int = 1) -> FakeBatchRenderer:
    renderer = FakeBatchRenderer(num_envs, num_cameras, SIZE, SIZE)
    renderer.materialize(_scene())
    renderer.bind_pose_layout(("slab", "post"))
    renderer.bind_cameras(tuple(_camera(f"cam_{index}") for index in range(num_cameras)))
    return renderer


@pytest.mark.parametrize("num_envs, num_cameras", [(3, 2), (1, 1)])
def test_conformance_runs_the_tensor_profile(num_envs: int, num_cameras: int) -> None:
    capabilities = FakeBatchRenderer(num_envs, num_cameras, SIZE, SIZE).get_render_capabilities()
    assert capabilities.supports_device_output and capabilities.torch_devices == ("cpu",)
    assert capabilities.stream_event_ownership == "caller"
    assert not capabilities.supports_cuda_graph
    assert_batch_renderer_conformance(FakeBatchRenderer(num_envs, num_cameras, SIZE, SIZE))


def test_reference_renderer_enters_the_tensor_profile_with_writable_float32() -> None:
    """The float64 NumPy reference crosses into the caster's CPU ``float32`` profile.

    ``FakeBatchRenderer`` evaluates in NumPy float64 and composes ``FakeRayCaster``
    through its public tensor profile. The caster rejects a float64 ray or pose
    tensor with ``TypeError``, but Torch only warns about a read-only NumPy
    array, so this render pins both halves of that boundary: the explicit
    ``float32`` dtype and the writable copy handed to the caster.
    """
    renderer = _bound(3, 2)
    renderer.update_pose_tensor(_pose(np.array([0.0, 1.0, 0.5])))
    origins = torch.zeros((3, 3), dtype=torch.float32)
    origins[:, 0] = 1.5
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*not writable.*")
        result = renderer.render_tensor(origins, torch.tensor([2, 0]))
    np.testing.assert_allclose(_center_depth(result)[:, 0], [1.4, 1.9], atol=2e-3)


def test_tensor_output_is_persistent_float16() -> None:
    renderer = _bound(2, 2)
    renderer.update_pose_tensor(_pose(np.array([0.0, 1.0])))
    result = renderer.render_tensor()
    assert str(result.rgbd.dtype) == "torch.float16" and result.rgbd.device.type == "cpu"
    assert tuple(result.rgbd.shape) == (2, 2, SIZE, SIZE, 4)
    assert result.rgb.data_ptr() == result.rgbd.data_ptr()
    assert tuple(result.depth.shape) == (2, 2, SIZE, SIZE, 1)
    depth = _center_depth(result)
    np.testing.assert_allclose(depth, [[1.9] * 2, [0.9] * 2], atol=2e-3)
    # The slab top hangs 1.9 metres below the camera in every pixel of every camera.
    np.testing.assert_allclose(
        result.depth[..., 0].float().numpy(),
        np.broadcast_to(depth[..., None, None], (2, 2, SIZE, SIZE)),
        atol=2e-3,
    )
    # The same row count reuses the same buffer; another row count gets its own.
    assert renderer.render_tensor().rgbd is result.rgbd
    selected = renderer.render_tensor(env_ids=torch.tensor([1]))
    assert tuple(selected.rgbd.shape) == (1, 2, SIZE, SIZE, 4)
    assert selected.rgbd is not result.rgbd
    np.testing.assert_allclose(_center_depth(selected), [[0.9] * 2], atol=2e-3)
    assert renderer.render_tensor(env_ids=torch.tensor([1])).rgbd is selected.rgbd


def test_env_origins_and_pose_views_are_validated() -> None:
    renderer = _bound(2, 1)
    origins = torch.tensor([[4.0, 0.0, 0.0], [-2.0, 1.0, 0.0]])
    with pytest.raises(TypeError, match="env_origins must be a torch.Tensor"):
        renderer.render_tensor(origins.numpy())
    with pytest.raises(TypeError, match="dtype float32"):
        renderer.render_tensor(origins.double())
    with pytest.raises(ValueError, match="must be contiguous"):
        renderer.render_tensor(origins.t().contiguous().t())
    with pytest.raises(ValueError, match=r"must have shape \(2, 3\)"):
        renderer.render_tensor(origins[:1])
    with pytest.raises(TypeError, match="env_ids must be a torch.Tensor"):
        renderer.render_tensor(env_ids=np.array([0]))
    with pytest.raises(TypeError, match="1-D int64"):
        renderer.render_tensor(env_ids=torch.tensor([0.0]))
    with pytest.raises(ValueError, match="distinct and in range"):
        renderer.render_tensor(env_ids=torch.tensor([0, 0]))
    # The fixed camera follows its environment frame over the world-posed slab,
    # which still fills the centre pixel at the same local depth.
    depth = renderer.render_tensor(origins).depth.float().numpy()
    centre = depth[..., depth.shape[-2] // 2, depth.shape[-1] // 2, 0]
    np.testing.assert_allclose(centre, 1.9, atol=2e-3)

    pose = _pose(np.array([0.0, 0.0]))
    with pytest.raises(TypeError, match="PoseTensorView"):
        renderer.update_pose_tensor(pose.pos_w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not match bound layout"):
        renderer.update_pose_tensor(PoseTensorView(("post", "slab"), pose.pos_w, pose.quat_w))
    with pytest.raises(TypeError, match="pos_w must have dtype float32"):
        renderer.update_pose_tensor(
            PoseTensorView(("slab", "post"), pose.pos_w.double(), pose.quat_w)
        )
    with pytest.raises(ValueError, match=r"must have shape \(2, 2, 3\)"):
        renderer.update_pose_tensor(
            PoseTensorView(("slab", "post"), pose.pos_w[:1], pose.quat_w[:1])
        )
    with pytest.raises(ValueError, match="innermost stride 1"):
        strided_pos = torch.zeros((2, 2, 6), dtype=torch.float32)[:, :, ::2]
        renderer.update_pose_tensor(PoseTensorView(("slab", "post"), strided_pos, pose.quat_w))
    with pytest.raises(ValueError, match="positive strides"):
        expanded = pose.pos_w[:, :1].expand(-1, 2, -1)
        renderer.update_pose_tensor(PoseTensorView(("slab", "post"), expanded, pose.quat_w))


def test_packed_column_pose_views_are_accepted_without_materialization() -> None:
    renderer = _bound(2, 1)
    # A packed host-bridge packet stores one (envs, 2 * 7) row of poses.
    packet = torch.zeros((2, 14), dtype=torch.float32)
    packet[:, 9] = 1.0
    packet[:, 13] = 1.0
    pos_w = packet[:, 0:6].reshape(2, 2, 3)
    quat_w = packet[:, 6:14].reshape(2, 2, 4)
    assert pos_w.data_ptr() == packet.data_ptr() and not pos_w.is_contiguous()
    view = PoseTensorView(("slab", "post"), pos_w, quat_w)
    renderer.update_pose_tensor(view)
    assert renderer._tensor_pos is pos_w and renderer._tensor_quat is quat_w
    np.testing.assert_allclose(_center_depth(renderer.render_tensor())[:, 0], [1.9, 1.9], atol=2e-3)
    # The bound view stays the pose source until the next tensor update or
    # close, so an in-place write into the caller's packet needs no second update.
    packet[1, 2] = 1.0
    np.testing.assert_allclose(_center_depth(renderer.render_tensor())[:, 0], [1.9, 0.9], atol=2e-3)
    renderer.close()
    assert renderer._tensor_pos is None and renderer._tensor_quat is None


def test_layout_binding_and_rebuild_invalidate_tensor_state() -> None:
    renderer = FakeBatchRenderer(2, 1, SIZE, SIZE)
    renderer.materialize(_scene())
    with pytest.raises(BackendError, match="bind_pose_layout"):
        renderer.update_pose_tensor(_pose(np.zeros(2)))
    with pytest.raises(ValueError, match="must equal the scene body layout"):
        renderer.bind_pose_layout(("slab",))
    renderer.bind_pose_layout(("slab", "post"))
    with pytest.raises(BackendError, match="already bound"):
        renderer.bind_pose_layout(("slab", "post"))
    renderer.bind_cameras((_camera(),))
    renderer.update_pose_tensor(_pose(np.array([0.0, 1.0])))
    before = renderer.render_tensor()

    renderer.rebuild(_scene())
    with pytest.raises(BackendError, match="bind_cameras"):
        renderer.render_tensor()
    renderer.bind_cameras((_camera(),))
    with pytest.raises(BackendError, match="bind_pose_layout"):
        renderer.render_tensor()
    renderer.bind_pose_layout(("slab", "post"))
    # Rebuild reset every pose to the identity, so both rows see the slab again.
    after = renderer.render_tensor()
    assert after.rgbd is not before.rgbd
    np.testing.assert_allclose(_center_depth(after)[:, 0], [1.9, 1.9], atol=2e-3)
    renderer.close()
    with pytest.raises(BackendError, match="closed"):
        renderer.render_tensor()
