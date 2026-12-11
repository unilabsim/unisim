"""Render-scene projection coverage for the MuJoCo backend."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
mjbatch = pytest.importorskip("mjbatch")

import mujoco  # noqa: E402

requires_variant_executor = pytest.mark.skipif(
    not hasattr(mjbatch.VariantPack, "builder"),
    reason="mjbatch VariantPack builder API is required",
)

from unisim import FakeBatchRenderer, MuJoCoBackend, PoseTensorView  # noqa: E402
from unisim.backend.ray_scene import ray_collision_from_mujoco_model  # noqa: E402
from unisim.backend.render_scene import (  # noqa: E402
    render_cameras_from_mujoco_model,
    render_scene_from_mujoco_model,
)
from unisim.dr.types import (  # noqa: E402
    RESET_TERM_GEOM_SIZE,
    FixedVariantPlan,
    ModelSourceDescriptor,
)
from unisim.scene import SceneCfg, TerrainSceneCfg  # noqa: E402
from unisim.terrain.generator import (  # noqa: E402
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainHeightField,
    TerrainOutput,
)
from unisim.utils.math import (  # noqa: E402
    np_matrix_from_quat,
    np_quat_apply,
    np_quat_mul,
)

# A static table, a jointed arm with a collision capsule, a visual mesh and a
# welded hand, a mocap prop, and cameras on a static, a welded, a world, and a
# mocap frame. Visual-only geoms live in group 2; the collision capsule in
# group 3.
PROJECTION_XML = """<mujoco model='render-projection'>
  <asset>
    <mesh name='hand_mesh' vertex='0 0 0 0.1 0 0 0 0.1 0 0 0 0.1'
          face='0 2 1 0 1 3 0 3 2 1 2 3'/>
  </asset>
  <worldbody>
    <geom name='floor' type='plane' size='0 0 0.05' rgba='0.3 0.3 0.3 1'/>
    <body name='table' pos='1 0 0.5'>
      <geom name='table_top' type='box' size='0.5 0.5 0.05' group='1' rgba='0.8 0.6 0.3 1'/>
      <camera name='fixed_on_table' pos='0 0 0.2'/>
    </body>
    <body name='arm' pos='0 0 0.4'>
      <joint name='hinge' type='hinge' axis='0 0 1'/>
      <geom name='arm_collision' type='capsule' size='0.05 0.2' group='3' rgba='0.2 0.6 0.2 0.3'/>
      <geom name='arm_visual' type='mesh' mesh='hand_mesh' group='2' contype='0' conaffinity='0'/>
      <body name='hand' pos='0 0 0.3'>
        <geom name='hand_visual' type='box' size='0.05 0.05 0.05' group='2'
              contype='0' conaffinity='0' rgba='1 0 0 1'/>
        <camera name='wrist' pos='0.1 0 0' xyaxes='0 -1 0 0 0 1'/>
      </body>
    </body>
    <body name='prop' mocap='true' pos='2 0 0.1'>
      <geom name='prop_visual' type='sphere' size='0.1' group='2' contype='0' conaffinity='0'
            rgba='0 0 1 1'/>
      <camera name='on_prop' pos='0 0 0.3'/>
    </body>
    <camera name='overview' pos='0 -2 1' xyaxes='1 0 0 0 0.5 0.86'/>
  </worldbody>
</mujoco>"""

CAMERA_NAMES = ("overview", "wrist", "fixed_on_table", "on_prop")

# Fixed variants may only change geom-level fields, and a camera-free model
# keeps their derived body fields shared.
VARIANT_XML = """<mujoco model='render-variant'>
  <worldbody>
    <geom name='floor' type='plane' size='1 1 0.1'/>
    <body name='table' pos='1 0 0.5'>
      <geom name='table_top' type='box' size='0.5 0.5 0.05' group='1'/>
    </body>
    <body name='arm' pos='0 0 0.4'>
      <joint name='hinge' type='hinge' axis='0 0 1'/>
      <geom name='arm_visual' type='capsule' size='0.05 0.2' group='2' contype='0'
            conaffinity='0'/>
    </body>
  </worldbody>
</mujoco>"""


def _write(tmp_path: Path, xml: str, name: str = "scene.xml") -> Path:
    path = tmp_path / name
    path.write_text(xml, encoding="utf-8")
    return path


def _body_world_pose(model, data, name: str) -> tuple[np.ndarray, np.ndarray]:
    body = model.body(name).id
    return np.array(data.xpos[body]), np.array(data.xquat[body])


def _flat_terrain() -> SubTerrainCfg:
    """A flat generated terrain; only the fact that terrain is generated matters here."""

    class FlatTerrain(SubTerrainCfg):
        horizontal_scale: float = 0.2
        vertical_scale: float = 0.005

        def function(self, difficulty: float, rng: np.random.Generator) -> TerrainOutput:
            del difficulty, rng
            rows = int(round(self.size[0] / self.horizontal_scale))
            cols = int(round(self.size[1] / self.horizontal_scale))
            noise = np.zeros((rows, cols), dtype=np.int16)
            heightfield = TerrainHeightField(
                noise, self.size, self.horizontal_scale, self.vertical_scale, 0, 0, 0, 0.2, 0.0
            )
            origin = np.asarray((self.size[0] * 0.5, self.size[1] * 0.5, 0.0))
            return TerrainOutput(origin, heightfield)

    return FlatTerrain()


def test_projection_selects_declared_visual_geometry() -> None:
    model = mujoco.MjModel.from_xml_string(PROJECTION_XML)
    scene = render_scene_from_mujoco_model(model)
    # Welded bodies fold into their jointed or mocap ancestor; static ones bake away.
    assert scene.body_names == ("arm", "prop")
    assert scene.geom_names == (
        "floor",
        "table_top",
        "arm_visual",
        "hand_visual",
        "prop_visual",
    )
    assert tuple(geom_type.value for geom_type in scene.geom_types) == (
        "plane",
        "box",
        "mesh",
        "box",
        "sphere",
    )
    np.testing.assert_array_equal(scene.geom_body_ids, [-1, -1, 0, 0, 1])
    np.testing.assert_array_equal(scene.body_parent_ids, [-1, -1])
    np.testing.assert_allclose(scene.geom_local_pos[1], [1.0, 0.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(scene.geom_local_pos[3], [0.0, 0.0, 0.3], atol=1e-12)
    # MuJoCo centers a mesh asset on its center of mass and compensates with the
    # geom position, so the triangles already live in the geom frame.
    np.testing.assert_allclose(scene.geom_local_pos[2], [0.025, 0.025, 0.025], atol=1e-6)
    assert scene.geom_tags == tuple(
        (f"mujoco:geom_group:{group}",) for group in (0, 1, 2, 2, 2)
    )
    assert [mesh.asset_id for mesh in scene.meshes] == ["mujoco:mesh:hand_mesh"]
    assert scene.meshes[0].indices.size == 12
    np.testing.assert_allclose(scene.meshes[0].points.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_array_equal(scene.geom_mesh_ids, [-1, -1, 0, -1, -1])
    # A geom keeps its own rgba; the material-less visual mesh keeps the default gray.
    np.testing.assert_allclose(
        scene.geom_colors,
        [
            [0.3, 0.3, 0.3, 1.0],
            [0.8, 0.6, 0.3, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        atol=1e-6,
    )
    assert scene.approximations == () and not scene.has_transparency


# A heightfield and two mesh assets that both projections carry.
SHARED_ASSETS_XML = """<mujoco model='shared-assets'>
  <asset>
    <hfield name='terrain' nrow='3' ncol='4' size='1 0.8 0.1 0.2'
            elevation='0.2 0.4 0.3 0.1 0 0.5 0.6 0.2 0.1 0.3 0.9 0.7'/>
    <mesh name='rock' vertex='0 0 0 0.1 0 0 0 0.1 0 0 0 0.1'
          face='0 2 1 0 1 3 0 3 2 1 2 3'/>
    <mesh name='crate' vertex='0 0 0 0.2 0 0 0 0.2 0 0 0 0.2'
          face='0 2 1 0 1 3 0 3 2 1 2 3'/>
  </asset>
  <worldbody>
    <geom name='ground' type='hfield' hfield='terrain'/>
    <geom name='rock' type='mesh' mesh='rock' pos='-1 0 0.1'/>
    <geom name='crate' type='mesh' mesh='crate' pos='1 0 0.2'/>
    <body name='ball' pos='0 1 0.5'>
      <freejoint/>
      <geom name='ball' type='sphere' size='0.1'/>
    </body>
  </worldbody>
</mujoco>"""


def test_render_and_ray_projections_read_one_model_through_the_same_assets() -> None:
    model = mujoco.MjModel.from_xml_string(SHARED_ASSETS_XML)
    scene = render_scene_from_mujoco_model(model)
    collision = ray_collision_from_mujoco_model(model)

    # One asset reader behind both projections: the same identities, mesh
    # triangles, and tags, each mesh read from its own compiled asset.
    asset_ids = ["mujoco:hfield:terrain", "mujoco:mesh:rock", "mujoco:mesh:crate"]
    assert [mesh.asset_id for mesh in scene.meshes] == asset_ids
    assert [mesh.asset_id for mesh in collision.meshes] == asset_ids
    for rendered, collided in zip(scene.meshes, collision.meshes, strict=True):
        assert rendered is not collided
        if rendered.asset_id.startswith("mujoco:mesh:"):
            np.testing.assert_array_equal(rendered.points, collided.points)
            np.testing.assert_array_equal(rendered.indices, collided.indices)
            data_id = int(model.mesh(rendered.asset_id.removeprefix("mujoco:mesh:")).id)
            address = int(model.mesh_faceadr[data_id])
            count = int(model.mesh_facenum[data_id])
            np.testing.assert_array_equal(
                collided.indices.reshape(-1, 3), model.mesh_face[address : address + count]
            )
    rendered_tags = dict(zip(scene.geom_names, scene.geom_tags, strict=True))
    collision_tags = dict(zip(collision.geom_names, collision.geom_tags, strict=True))
    # Every rendered geom of this model is also a collision geom.
    assert {name: rendered_tags[name] for name in collision.geom_names} == collision_tags

    # The heightfield differs in form only: an image shows the surface and a
    # ray intersects the closed solid built on that same surface.
    surface, solid = scene.meshes[0], collision.meshes[0]
    assert solid.indices.size > surface.indices.size
    np.testing.assert_allclose(solid.points[: surface.points.shape[0]], surface.points, atol=0.0)
    assert solid.points[:, 2].min() < 0.0 < surface.points[:, 2].max()


def test_backend_projects_the_playback_model_without_collision_ghosts(tmp_path: Path) -> None:
    path = _write(tmp_path, PROJECTION_XML)
    backend = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.01)
    try:
        assert backend.model.nmesh == 0, "physics discards the visual-only mesh"
        scene = backend.get_render_scene_description()
        expected = render_scene_from_mujoco_model(
            backend.get_playback_model(), physics_model=backend.model
        )
        assert scene.geom_names == expected.geom_names
        assert "arm_collision" not in scene.geom_names
        assert scene.body_names == expected.body_names == ("arm", "prop")
        np.testing.assert_array_equal(scene.geom_body_ids, expected.geom_body_ids)
        np.testing.assert_allclose(scene.geom_local_pos, expected.geom_local_pos)
        np.testing.assert_allclose(scene.geom_local_quat, expected.geom_local_quat)
    finally:
        backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.get_render_scene_description()


def test_cameras_reproduce_mujoco_camera_frames() -> None:
    model = mujoco.MjModel.from_xml_string(PROJECTION_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    specs = render_cameras_from_mujoco_model(model, CAMERA_NAMES, width=32, height=16)
    assert [spec.mount_body for spec in specs] == [None, "arm", None, "prop"]
    for spec in specs:
        camera_id = model.camera(spec.name).id
        if spec.mount_body is None:
            world_pos, world_quat = spec.offset_pos, spec.offset_quat
        else:
            body_pos, body_quat = _body_world_pose(model, data, spec.mount_body)
            world_pos = body_pos + np_quat_apply(body_quat, spec.offset_pos)
            world_quat = np_quat_mul(body_quat, spec.offset_quat)
        np.testing.assert_allclose(world_pos, data.cam_xpos[camera_id], atol=1e-9)
        # The columns of the camera matrix are its axes in world coordinates.
        axes = np.array(data.cam_xmat[camera_id]).reshape(3, 3)
        np.testing.assert_allclose(np_matrix_from_quat(world_quat), axes, atol=1e-9)
        # A MuJoCo camera is an OpenGL frame with a vertical field of view.
        assert spec.fov_y == float(model.cam_fovy[camera_id]) == 45.0
        assert (spec.width, spec.height) == (32, 16)
    # The camera on the static table keeps the table's offset baked in.
    np.testing.assert_allclose(specs[2].offset_pos, [1.0, 0.0, 0.7], atol=1e-12)
    np.testing.assert_allclose(specs[1].offset_pos, [0.1, 0.0, 0.3], atol=1e-12)  # welded


def test_camera_projection_fails_closed() -> None:
    model = mujoco.MjModel.from_xml_string(PROJECTION_XML)
    with pytest.raises(ValueError, match="Camera 'nope' not found"):
        render_cameras_from_mujoco_model(model, ("nope",), width=8, height=8)
    with pytest.raises(TypeError, match="sequence of camera names"):
        render_cameras_from_mujoco_model(model, "overview", width=8, height=8)
    tracking = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
          <body name='target'><geom type='sphere' size='0.1'/></body>
          <camera name='tracker' mode='track' target='target'/>
        </worldbody></mujoco>"""
    )
    with pytest.raises(NotImplementedError, match="fixed cameras only"):
        render_cameras_from_mujoco_model(tracking, ("tracker",), width=8, height=8)


_JOINTED = """<mujoco><worldbody>
  <body name='a' pos='0 0 1'><joint name='j' type='hinge'/>
    <geom type='box' size='0.1 0.1 0.1'/></body>
</worldbody></mujoco>"""


@pytest.mark.parametrize(
    "physics_xml, match",
    [
        (
            "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>",
            "absent from",
        ),
        (
            "<mujoco><worldbody><body name='a' pos='0 0 1'>"
            "<geom type='box' size='0.1 0.1 0.1'/></body></worldbody></mujoco>",
            "static in the physics model",
        ),
        (
            "<mujoco><worldbody><body name='a' pos='0 0 1.5'><joint name='j' type='hinge'/>"
            "<geom type='box' size='0.1 0.1 0.1'/></body></worldbody></mujoco>",
            "offset from",
        ),
        (
            "<mujoco><worldbody><body name='p' pos='0 1 0'><joint name='pj' type='hinge'/>"
            "<geom type='sphere' size='0.05'/><body name='a' pos='0 0 1'>"
            "<joint name='j' type='hinge'/><geom type='box' size='0.1 0.1 0.1'/></body>"
            "</body></worldbody></mujoco>",
            "posed parent differs",
        ),
    ],
)
def test_visual_twin_must_be_poseable_from_physics(physics_xml: str, match: str) -> None:
    visual = mujoco.MjModel.from_xml_string(_JOINTED)
    physics = mujoco.MjModel.from_xml_string(physics_xml)
    with pytest.raises(NotImplementedError, match=match):
        render_scene_from_mujoco_model(visual, physics_model=physics)


def test_visual_only_welded_bodies_fold_into_a_physics_body() -> None:
    """A visual-only welded body needs no physics counterpart."""
    visual = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
          <body name='a' pos='0 0 1'><joint name='j' type='hinge'/>
            <geom type='box' size='0.1 0.1 0.1'/>
            <body name='deco' pos='0 0 0.2'>
              <geom name='deco_geom' type='sphere' size='0.05' group='2'
                    contype='0' conaffinity='0'/></body>
          </body>
        </worldbody></mujoco>"""
    )
    physics = mujoco.MjModel.from_xml_string(_JOINTED)
    scene = render_scene_from_mujoco_model(visual, physics_model=physics)
    assert scene.body_names == ("a",)
    assert scene.geom_names == ("geom_0", "deco_geom")
    np.testing.assert_array_equal(scene.geom_body_ids, [0, 0])
    np.testing.assert_allclose(scene.geom_local_pos[1], [0.0, 0.0, 0.2], atol=1e-12)


def test_heightfields_become_upward_surface_meshes() -> None:
    model = mujoco.MjModel.from_xml_string(
        """<mujoco>
          <asset><hfield name='terrain' nrow='3' ncol='4' size='2 1 0.5 0.2'/></asset>
          <worldbody>
            <geom name='ground' type='hfield' hfield='terrain' group='2'/>
            <geom name='floor' type='plane' size='1 1 0.1' group='2'/>
          </worldbody>
        </mujoco>"""
    )
    model.hfield_data[:] = np.arange(model.hfield_data.size, dtype=np.float32) % 3
    scene = render_scene_from_mujoco_model(model)
    assert scene.geom_names == ("ground", "floor")
    assert scene.geom_types == (scene.geom_types[0], scene.geom_types[1])
    (mesh,) = scene.meshes
    assert mesh.asset_id == "mujoco:hfield:terrain"
    assert mesh.points.shape == (12, 3) and mesh.indices.size == 36
    triangles = mesh.points[mesh.indices.reshape(-1, 3)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(normals[:, 2] > 0.0), "every face winds upward"
    np.testing.assert_allclose(mesh.points[:, 2].max(), 1.0, atol=1e-6)


_TEXTURED = """<mujoco>
  <asset>
    <texture name='checker' type='2d' builtin='checker' rgb1='1 0 0' rgb2='0 0 1'
             width='8' height='8'/>
    <material name='mat' texture='checker' rgba='0 1 0 1'/>
  </asset>
  <worldbody>
    <geom name='floor' type='plane' size='1 1 0.1' material='mat'/>
    <geom name='own_color' type='box' size='0.1 0.1 0.1' pos='0 0 0.1'
          material='mat' rgba='1 0.5 0 1'/>
  </worldbody>
</mujoco>"""


def test_textures_are_rejected_or_flattened_by_an_explicit_policy() -> None:
    model = mujoco.MjModel.from_xml_string(_TEXTURED)
    with pytest.raises(NotImplementedError, match=r"\['floor', 'own_color'\] reference"):
        render_scene_from_mujoco_model(model)
    scene = render_scene_from_mujoco_model(model, textures="base_color")
    assert scene.approximations == ("mujoco:texture:base_color",)
    np.testing.assert_allclose(scene.geom_colors, [[0, 1, 0, 1], [1, 0.5, 0, 1]], atol=1e-6)
    with pytest.raises(ValueError, match="textures must be"):
        render_scene_from_mujoco_model(model, textures="keep")


def test_visual_groups_and_alpha_decide_what_is_enabled() -> None:
    model = mujoco.MjModel.from_xml_string(PROJECTION_XML)
    assert render_scene_from_mujoco_model(model, visual_groups=(3,)).geom_names == (
        "arm_collision",
    )
    assert render_scene_from_mujoco_model(model, visual_groups=(0, 3)).geom_names == (
        "floor",
        "arm_collision",
    )
    with pytest.raises(NotImplementedError, match="no visible geom"):
        render_scene_from_mujoco_model(model, visual_groups=(4,))
    with pytest.raises(ValueError, match=r"\[0, 5\]"):
        render_scene_from_mujoco_model(model, visual_groups=(6,))
    with pytest.raises(TypeError, match="sequence of geom groups"):
        render_scene_from_mujoco_model(model, visual_groups=0)
    invisible = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody>
          <geom name='hidden' type='box' size='0.1 0.1 0.1' rgba='1 0 0 0'/>
          <geom name='glass' type='sphere' size='0.1' pos='0.5 0 0' rgba='1 0 0 0.4'/>
        </worldbody></mujoco>"""
    )
    scene = render_scene_from_mujoco_model(invisible)
    assert scene.geom_names == ("glass",) and scene.has_transparency


@requires_variant_executor
def test_fixed_variants_fail_closed(tmp_path: Path) -> None:
    """Each environment owns a different model, so there is no single canonical scene."""
    model_paths = (tmp_path / "variant-0.xml", tmp_path / "variant-1.xml")
    # A fixed variant may change geom size, which is what a variant plan carries.
    for model_path, half_height in zip(model_paths, ("0.05", "0.08"), strict=True):
        _write(
            tmp_path,
            VARIANT_XML.replace("size='0.5 0.5 0.05'", f"size='0.5 0.5 {half_height}'"),
            model_path.name,
        )
    plan = FixedVariantPlan(
        np.array([0, 1], dtype=np.int32),
        tuple(ModelSourceDescriptor(str(path)) for path in model_paths),
    )
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_paths[0]), fixed_variant_plan=plan), num_envs=2, sim_dt=0.01
    )
    try:
        with pytest.raises(NotImplementedError, match="per-environment fixed variants"):
            backend.get_render_scene_description()
        with pytest.raises(NotImplementedError, match="per-environment fixed variants"):
            backend.get_render_cameras(("any",), width=8, height=8)
    finally:
        backend.close()


def test_generated_terrain_fails_closed(tmp_path: Path) -> None:
    """Generated terrain gives every environment its own heightfield and origin."""
    # The materialization writes the heightfield image through imageio, which no
    # extra declares: only the ``viz`` extra installs it, through Viser.
    pytest.importorskip("imageio")
    robot = _write(
        tmp_path,
        """<mujoco><worldbody>
          <body name='base' pos='0 0 0.5'><freejoint/><geom type='sphere' size='0.1'/></body>
        </worldbody></mujoco>""",
        "robot.xml",
    )
    terrain = MuJoCoBackend(
        SceneCfg(
            model_file=str(robot),
            terrain=TerrainSceneCfg(
                generator=TerrainGeneratorCfg(
                    seed=42,
                    curriculum=True,
                    size=(4.0, 4.0),
                    horizontal_scale=0.2,
                    vertical_scale=0.005,
                    border_width=2.0,
                    num_rows=2,
                    num_cols=1,
                    sub_terrains={"flat": _flat_terrain()},
                )
            ),
        ),
        num_envs=2,
        sim_dt=0.01,
    )
    try:
        assert terrain.terrain_origins is not None
        with pytest.raises(NotImplementedError, match="generated terrain"):
            terrain.get_render_scene_description()
        with pytest.raises(NotImplementedError, match="generated terrain"):
            terrain.get_render_cameras((), width=8, height=8)
    finally:
        terrain.close()


# A rendered box that physics also simulates, a collision-only pad, and a
# visual-only decoration. The plane has no resizable size.
PIN_XML = """<mujoco model='render-pin'>
  <worldbody>
    <geom name='floor' type='plane' size='2 2 0.1'/>
    <body name='box' pos='1 0 0.2'>
      <freejoint/>
      <geom name='box' type='box' size='0.2 0.2 0.2'/>
      <geom name='box_pad' type='box' size='0.25 0.25 0.25' group='3'/>
      <geom name='box_deco' type='sphere' size='0.3' group='2' contype='0' conaffinity='0'/>
    </body>
  </worldbody>
</mujoco>"""


def _pin_tables(backend: MuJoCoBackend) -> tuple[np.ndarray, int, int]:
    """Per-world physics sizes with the physics ids of ``box`` and ``box_pad``."""
    sizes = np.asarray(backend._pool.expand("geom_size"), dtype=np.float64).copy()
    return sizes, backend.model.geom("box").id, backend.model.geom("box_pad").id


def test_projection_pins_the_sizes_of_rendered_simulated_geoms(tmp_path: Path) -> None:
    """A projected scene is static: resizing a rendered geom would not render."""
    path = _write(tmp_path, PIN_XML)
    backend = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.01)
    backend.materialize()
    try:
        scene = backend.get_render_scene_description()
        assert scene.geom_names == ("floor", "box", "box_deco")
        # The term stays supported: collision-only geoms may still resize.
        terms = backend.get_dr_capabilities().supported_reset_terms
        assert RESET_TERM_GEOM_SIZE in terms
        sizes, box, pad = _pin_tables(backend)
        rows = np.array([0, 1])

        resized_pad = sizes.copy()
        resized_pad[:, pad] *= 0.5
        writes = backend._prepare_reset_randomization({"geom_size": resized_pad}, rows)
        assert [write.field for write in writes] == ["geom_size"]
        resized_box = sizes.copy()
        resized_box[1, box, 0] *= 0.5
        with pytest.raises(NotImplementedError, match="pins the size of rendered geom 'box'"):
            backend._prepare_reset_randomization({"geom_size": resized_box}, rows)
        # Writing the authored size back is not a change.
        restored = sizes.copy()
        restored[:, box] = backend.model.geom_size[box]
        backend._prepare_reset_randomization({"geom_size": restored}, rows)
    finally:
        backend.close()


def test_projection_rejects_sizes_randomized_before_it(tmp_path: Path) -> None:
    """A scene projected after a resize would not match physics from the start."""
    path = _write(tmp_path, PIN_XML)
    backend = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.01)
    backend.materialize()
    try:
        sizes, box, _pad = _pin_tables(backend)
        sizes[1, box] *= 0.5
        backend._pool.expand("geom_size")[:] = sizes
        with pytest.raises(NotImplementedError, match="physics size already differs"):
            backend.get_render_scene_description()
    finally:
        backend.close()


def test_projection_requires_named_rendered_simulated_primitives(tmp_path: Path) -> None:
    """The physics counterpart of a resizable rendered geom is found by name."""
    path = _write(tmp_path, PIN_XML.replace("<geom name='box' ", "<geom "), "unnamed.xml")
    backend = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=2, sim_dt=0.01)
    try:
        with pytest.raises(NotImplementedError, match="unnamed rendered geom 1"):
            backend.get_render_scene_description()
    finally:
        backend.close()


# Renders the named cameras of one model with MuJoCo's off-screen renderer. The
# GL backend is resolved the way playback resolves it, before MuJoCo loads.
# Off-screen multisampling is switched off: a multisampled depth readback
# resolves one subsample position per pixel, which biases every depth by a
# fraction of that pixel's depth slope.
_NATIVE_RENDER = textwrap.dedent(
    """
    import sys

    import numpy as np

    import unisim.visualization.render_many  # noqa: F401 - resolves MUJOCO_GL
    import mujoco

    model_path, qpos_path, output_path = sys.argv[1:4]
    width, height = int(sys.argv[4]), int(sys.argv[5])
    model = mujoco.MjModel.from_xml_path(model_path)
    model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    data.qpos[:] = np.load(qpos_path)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames = {}
    for name in sys.argv[6:]:
        camera = model.camera(name).id
        renderer.update_scene(data, camera=camera)
        frames[name + "_rgb"] = renderer.render()
        renderer.enable_depth_rendering()
        frames[name + "_depth"] = renderer.render()
        renderer.disable_depth_rendering()
    np.savez(output_path, **frames)
    """
)

# A floor and a static blue block, a free red crate that carries a camera, and
# a green wedge mesh on a hinge. The crate is moved and yawed and the wedge is
# turned, so every dynamic pose differs from the authored one.
PARITY_XML = """<mujoco model='render-parity'>
  <asset>
    <mesh name='ramp' vertex='-0.3 -0.3 0 0.3 -0.3 0 0 0.3 0 0 0 0.25'
          face='0 2 1 0 1 3 0 3 2 1 2 3'/>
  </asset>
  <worldbody>
    <light pos='0 -2 3' dir='0 0.5 -1' directional='true'/>
    <geom name='floor' type='plane' size='4 4 0.1' rgba='0.5 0.5 0.5 1'/>
    <body name='block' pos='-1.2 0.4 0.15'>
      <geom name='block' type='box' size='0.15 0.15 0.15' rgba='0 0 1 1'/>
    </body>
    <body name='crate' pos='0.4 0.5 0.15'>
      <freejoint name='crate_free'/>
      <geom name='crate' type='box' size='0.15 0.15 0.15' rgba='1 0 0 1'/>
      <camera name='crate_cam' pos='0.3 0 0.2' xyaxes='0 -1 0 0.5 0 0.86'/>
    </body>
    <body name='wedge' pos='-0.5 0.6 0.25'>
      <joint name='wedge_hinge' type='hinge' axis='0 0 1'/>
      <geom name='wedge' type='mesh' mesh='ramp' rgba='0 1 0 1'/>
    </body>
    <camera name='overview' pos='0 -2.2 1.4' xyaxes='1 0 0 0 0.5 0.86' fovy='55'/>
  </worldbody>
</mujoco>"""
# Crate free joint, then the wedge hinge.
PARITY_QPOS = [0.6, 0.35, 0.15, 0.9238795, 0.0, 0.0, 0.3826834, 0.7]
SKY, CRATE, WEDGE, FLOOR, BLOCK = 0, 1, 2, 3, 4
STATIC = (FLOOR, BLOCK)
DYNAMIC = (CRATE, WEDGE)


def _surface_labels(rgb: np.ndarray) -> np.ndarray:
    """Classify pixels by hue: red crate, green wedge, blue block, gray floor, sky."""
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top = rgb.max(axis=-1)
    labels = np.full(red.shape, -1, dtype=np.int64)
    labels[top < 0.03] = SKY
    labels[green > 1.8 * np.maximum(red, blue)] = WEDGE
    labels[red > 1.8 * np.maximum(green, blue)] = CRATE
    labels[blue > 1.8 * np.maximum(red, green)] = BLOCK
    gray = (
        (top >= 0.03)
        & (np.abs(red - green) < 0.25 * top)
        & (np.abs(green - blue) < 0.25 * top)
        & (np.abs(red - blue) < 0.25 * top)
    )
    labels[gray & (labels == -1)] = FLOOR
    return labels


def test_fake_depth_matches_mujoco_native_geometry(tmp_path: Path) -> None:
    """The fake reproduces MuJoCo's own silhouettes and depth for the same model.

    MuJoCo draws a plane as a finite quad while the contract plane is infinite,
    so pixels where the native frame sees the sky are left out. Every other
    pixel must show the same surface at the same depth, within rasterization
    rounding.
    """
    size = 64
    names = ("overview", "crate_cam")
    path = _write(tmp_path, PARITY_XML)
    qpos = tmp_path / "qpos.npy"
    output = tmp_path / "native.npz"
    np.save(qpos, np.asarray(PARITY_QPOS, dtype=np.float64))
    outcome = subprocess.run(
        [
            sys.executable,
            "-c",
            _NATIVE_RENDER,
            str(path),
            str(qpos),
            str(output),
            str(size),
            str(size),
            *names,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if outcome.returncode != 0:
        pytest.skip(f"MuJoCo off-screen rendering is unavailable: {outcome.stderr[-300:]}")
    native = np.load(output)

    backend = MuJoCoBackend(SceneCfg(model_file=str(path)), num_envs=1, sim_dt=0.01)
    try:
        scene = backend.get_render_scene_description()
        cameras = backend.get_render_cameras(names, width=size, height=size)
        visual = backend.get_playback_model(0)
    finally:
        backend.close()
    assert scene.body_names == ("crate", "wedge")
    assert [spec.mount_body for spec in cameras] == [None, "crate"]
    data = mujoco.MjData(visual)
    data.qpos[:] = PARITY_QPOS
    mujoco.mj_forward(data.model, data)
    body_pos = np.zeros((1, scene.num_bodies, 3))
    body_quat = np.zeros((1, scene.num_bodies, 4))
    for index, name in enumerate(scene.body_names):
        body_pos[0, index], body_quat[0, index] = _body_world_pose(data.model, data, name)
    torch = pytest.importorskip("torch")
    renderer = FakeBatchRenderer(num_envs=1, num_cameras=2, width=size, height=size)
    renderer.materialize(scene)
    renderer.bind_pose_layout(scene.body_names)
    renderer.bind_cameras(cameras)
    renderer.update_pose_tensor(
        PoseTensorView(
            scene.body_names,
            torch.as_tensor(body_pos, dtype=torch.float32),
            torch.as_tensor(body_quat, dtype=torch.float32),
        )
    )
    mine = renderer.render_tensor()
    renderer.close()

    compared: dict[str, list[str]] = {"static": [], "dynamic": []}
    overview = _surface_labels(native["overview_rgb"] / 255.0)
    overview[native["overview_depth"] >= native["overview_depth"].max() * 0.999] = SKY
    for surface in (CRATE, WEDGE, FLOOR, BLOCK, SKY):
        assert np.count_nonzero(overview == surface) > 20, "each surface must be in view"
    for index, name in enumerate(names):
        native_depth = native[f"{name}_depth"].astype(np.float64)
        native_labels = _surface_labels(native[f"{name}_rgb"] / 255.0)
        native_labels[native_depth >= native_depth.max() * 0.999] = SKY
        seen = native_labels != SKY
        assert seen.sum() > size * size // 4
        labels = _surface_labels(mine.rgb[0, index].float().cpu().numpy())
        assert np.mean(labels[seen] == native_labels[seen]) > 0.99, name
        depth = mine.depth[0, index, :, :, 0].float().cpu().numpy()
        # A ray that finds no surface within ``far`` reports exactly ``far``.
        assert np.all(depth[seen & (labels == SKY)] == 50.0)
        agrees = seen & (labels == native_labels)
        # Static geometry would be a baked background and dynamic geometry a posed
        # mesh, so the two classes are compared on their own.
        for kind, members in (("static", STATIC), ("dynamic", DYNAMIC)):
            mask = agrees & np.isin(labels, members)
            if mask.any():
                compared[kind].append(name)
                np.testing.assert_allclose(
                    depth[mask],
                    native_depth[mask],
                    rtol=2e-3,
                    err_msg=f"{name} {kind} depth disagrees with MuJoCo",
                )
    assert all(compared.values()), compared
