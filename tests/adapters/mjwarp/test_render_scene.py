"""Render-scene projection coverage for the CUDA ``mjwarp`` backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytest.importorskip("warp")

import mujoco  # noqa: E402
import torch  # noqa: E402
import warp  # noqa: E402

from unisim import FakeBatchRenderer, MjwarpBackend, MuJoCoBackend, PoseTensorView  # noqa: E402
from unisim.dr.types import (  # noqa: E402
    FixedVariantPlan,
    ModelSourceDescriptor,
    TensorResetRandomizationPayload,
)
from unisim.scene import SceneCfg  # noqa: E402

# A floor, a static table with a camera, and a slider whose collision box and
# visual sphere are separate geoms. ``top`` looks straight down at the slider.
MODEL = """<mujoco model='unisim-test-mjwarp-render'>
  <option timestep='0.01'/>
  <worldbody>
    <geom name='floor' type='plane' size='2 2 0.05'/>
    <body name='table' pos='1 0 0.5'>
      <geom name='table_top' type='box' size='0.5 0.5 0.05' group='1'/>
      <camera name='on_table' pos='0 0 0.2'/>
    </body>
    <body name='slider' pos='-1 0 0.3'>
      <joint name='slide' type='slide' axis='1 0 0'/>
      <geom name='slider_collision' type='box' size='0.05 0.05 0.05' group='3'/>
      <geom name='slider_visual' type='sphere' size='0.1' group='2' contype='0' conaffinity='0'
            rgba='1 0 0 1'/>
      <camera name='on_slider' pos='0 0 0.3'/>
    </body>
    <camera name='overview' pos='0 -2 1' xyaxes='1 0 0 0 0.5 0.86'/>
    <camera name='top' pos='-1 0 1' xyaxes='1 0 0 0 1 0'/>
  </worldbody>
</mujoco>"""
CAMERAS = ("overview", "on_table", "on_slider", "top")
SLIDER_HEIGHT = 0.3
SLIDER_RADIUS = 0.1
SLIDE = 0.15

# A free body whose mass and material color differ per variant. A fixed variant
# may change mass and material, never a shared field such as a geom's own color.
VARIANT_XML = """<mujoco model='unisim-test-mjwarp-render-variant'>
  <option timestep='0.01'/>
  <asset><material name='tool_material' rgba='{rgba}'/></asset>
  <worldbody>
    <geom name='floor' type='plane' size='1 1 0.1'/>
    <body name='tool' pos='0 0 1'>
      <freejoint/>
      <geom name='tool' type='box' size='0.1 0.1 0.1' mass='{mass}' material='tool_material'/>
    </body>
  </worldbody>
</mujoco>"""


def _make_backend(scene: SceneCfg) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp render projection tests require an active CUDA Warp device")
    return MjwarpBackend(scene, num_envs=2, sim_dt=0.01, skip_intermediate_sensors=True)


def _camera_tuples(cameras) -> list[tuple]:
    return [
        (
            spec.name,
            spec.mount_body,
            spec.offset_pos.tolist(),
            spec.offset_quat.tolist(),
            spec.fov_y,
            spec.far,
        )
        for spec in cameras
    ]


def test_mjwarp_projects_the_same_canonical_scene_as_mujoco(tmp_path: Path) -> None:
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    mjwarp = _make_backend(SceneCfg(model_file=str(path)))
    reference = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.01)
    try:
        # The MJWarp visual twin is the source file; physics runs with visuals discarded.
        assert Path(mjwarp.get_playback_model()).resolve() == path.resolve()
        scene = mjwarp.get_render_scene_description()
        expected = reference.get_render_scene_description()
        assert scene.geom_names == expected.geom_names == ("floor", "table_top", "slider_visual")
        assert scene.body_names == expected.body_names == ("slider",)
        assert scene.geom_types == expected.geom_types
        for field in (
            "geom_sizes",
            "geom_local_pos",
            "geom_local_quat",
            "geom_body_ids",
            "geom_colors",
            "body_parent_ids",
        ):
            np.testing.assert_array_equal(getattr(scene, field), getattr(expected, field))
        # The collision box is group 3 and never rendered.
        assert scene.geom_tags == expected.geom_tags

        cameras = mjwarp.get_render_cameras(CAMERAS, width=16, height=8)
        assert _camera_tuples(cameras) == _camera_tuples(
            reference.get_render_cameras(CAMERAS, width=16, height=8)
        )
        assert [spec.mount_body for spec in cameras] == [None, None, "slider", None]
        with pytest.raises(ValueError, match="Camera 'nope' not found"):
            mjwarp.get_render_cameras(("nope",), width=8, height=8)
    finally:
        mjwarp.close()
        reference.close()


def test_render_pose_follows_mjwarp_device_state(tmp_path: Path) -> None:
    """A pose read back from device state drives the canonical scene."""
    # An odd resolution puts the center pixel exactly on the optical axis.
    size = 65
    center = size // 2
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    backend = _make_backend(SceneCfg(model_file=str(path)))
    try:
        scene = backend.get_render_scene_description()
        (top,) = backend.get_render_cameras(("top",), width=size, height=size)
        visual = mujoco.MjModel.from_xml_path(backend.get_playback_model())
        views = backend.get_state_views()
        qpos = views["qpos"].clone()
        qpos[1, 0] = SLIDE
        backend.set_state_tensor(
            torch.arange(2, dtype=torch.int64, device=qpos.device),
            qpos,
            torch.zeros_like(views["qvel"]),
        )
        state = backend.get_state_views("qpos")["qpos"].cpu().numpy()
    finally:
        backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.get_render_scene_description()
    np.testing.assert_allclose(state[:, 0], [0.0, SLIDE])

    # Forward kinematics on the visual twin turns generalized state into body poses.
    data = mujoco.MjData(visual)
    slider = visual.body("slider").id
    body_pos = np.zeros((2, scene.num_bodies, 3))
    body_quat = np.tile([1.0, 0.0, 0.0, 0.0], (2, scene.num_bodies, 1))
    for env in range(2):
        data.qpos[:] = state[env]
        mujoco.mj_forward(visual, data)
        body_pos[env, 0] = data.xpos[slider]
    renderer = FakeBatchRenderer(num_envs=2, num_cameras=1, width=size, height=size)
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras((top,))
    renderer.update_pose_tensor(
        PoseTensorView(
            scene.body_names,
            torch.as_tensor(body_pos, dtype=torch.float32),
            torch.as_tensor(body_quat, dtype=torch.float32),
        )
    )
    depth = renderer.render_tensor().depth[:, 0].float().cpu().numpy()
    renderer.close()

    # At rest the sphere top is ``SLIDER_HEIGHT + radius`` below the camera, in the
    # center pixel. The tensor profile stores depth as float16, so the tolerance
    # covers its quantization step (about 5e-4 at this depth).
    np.testing.assert_allclose(
        depth[0, center, center], 1.0 - SLIDER_HEIGHT - SLIDER_RADIUS, atol=1e-3
    )
    # After the slide the center column sees the floor. The sphere is on the +x
    # side of the image, which is the image right for this camera, between the
    # columns where the tangent rays to its center aim.
    middle_row = depth[1, center]
    np.testing.assert_allclose(middle_row[center], 1.0, atol=1e-6)
    hit = np.nonzero(middle_row < 1.0)[0]
    drop = 1.0 - SLIDER_HEIGHT
    reach = float(np.hypot(SLIDE, drop))
    aim = float(np.arctan2(SLIDE, drop))
    half_angle = float(np.arcsin(SLIDER_RADIUS / reach))
    scale = (size / 2) / np.tan(np.deg2rad(top.fov_y / 2))
    edges = [center + 0.5 + scale * np.tan(aim + sign * half_angle) for sign in (-1.0, 1.0)]
    assert abs(hit[0] - edges[0]) <= 1.0 and abs(hit[-1] + 1 - edges[1]) <= 1.0
    # Depth is measured along the optical axis, so the sideways slide leaves the
    # nearest depth, at the top of the sphere, where it was.
    np.testing.assert_allclose(depth[1].min(), 1.0 - SLIDER_HEIGHT - SLIDER_RADIUS, atol=1e-3)


def test_mjwarp_fixed_variants_fail_closed(tmp_path: Path) -> None:
    """Each environment owns a different model, so there is no single canonical scene."""
    paths = []
    for name, mass, rgba in (("light", "1.0", "1 0 0 1"), ("heavy", "2.0", "0 0 1 1")):
        path = tmp_path / f"{name}.xml"
        path.write_text(VARIANT_XML.format(mass=mass, rgba=rgba))
        paths.append(path)
    plan = FixedVariantPlan(
        np.array([0, 1], dtype=np.int32),
        tuple(ModelSourceDescriptor(str(path)) for path in paths),
    )
    backend = _make_backend(SceneCfg(model_file=str(paths[0]), fixed_variant_plan=plan))
    try:
        assert backend.get_playback_model(0) == str(paths[0])
        with pytest.raises(NotImplementedError, match="per-environment fixed variants"):
            backend.get_render_scene_description()
        with pytest.raises(NotImplementedError, match="per-environment fixed variants"):
            backend.get_render_cameras(("top",), width=8, height=8)
    finally:
        backend.close()


def _resize_geoms(backend: MjwarpBackend, sizes: np.ndarray) -> None:
    """Write one full per-world ``geom_size`` table through a tensor reset."""
    views = backend.get_state_views()
    device = views["qpos"].device
    payload = TensorResetRandomizationPayload(
        geom_size=torch.as_tensor(sizes, dtype=torch.float32, device=device)
    )
    backend.set_state_tensor(
        torch.arange(backend.num_envs, dtype=torch.int64, device=device),
        views["qpos"].clone(),
        torch.zeros_like(views["qvel"]),
        payload,
    )


def test_mjwarp_projection_pins_the_sizes_of_rendered_simulated_geoms(tmp_path: Path) -> None:
    """A projected scene is static: resizing a rendered geom would not render."""
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    backend = _make_backend(SceneCfg(model_file=str(path)))
    try:
        backend._geom_pinned_torch_metadata(backend._persistent_joint_f.device)
        backend.get_render_scene_description()
        authored = backend._dr_geom_size.copy()
        table = backend._cpu_model.geom("table_top").id
        pad = backend._cpu_model.geom("slider_collision").id

        # The term stays supported: the collision-only box may resize.
        resized_pad = authored.copy()
        resized_pad[:, pad] *= 0.5
        _resize_geoms(backend, resized_pad)
        backend._require_fresh_dr_mirror("geom_size")
        np.testing.assert_allclose(
            backend._dr_geom_size[:, pad], authored[:, pad] * 0.5, rtol=1e-6
        )
        resized_table = backend._dr_geom_size.copy()
        resized_table[:, table, 1] *= 0.5
        before = backend._dr_geom_size.copy()
        with pytest.raises(NotImplementedError, match="pins the size of rendered geom 'table_top'"):
            _resize_geoms(backend, resized_table)
        np.testing.assert_array_equal(backend._dr_geom_size, before)
    finally:
        backend.close()


def test_mjwarp_projection_rejects_sizes_randomized_before_it(tmp_path: Path) -> None:
    """A scene projected after a resize would not match physics from the start."""
    path = tmp_path / "model.xml"
    path.write_text(MODEL)
    backend = _make_backend(SceneCfg(model_file=str(path)))
    try:
        resized = backend._dr_geom_size.copy()
        resized[:, backend._cpu_model.geom("table_top").id, 1] *= 0.5
        _resize_geoms(backend, resized)
        with pytest.raises(NotImplementedError, match="physics size already differs"):
            backend.get_render_scene_description()
    finally:
        backend.close()
