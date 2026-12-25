"""EnJade MJCF bridging: URDF export and site sensors from MJCF scene fragments."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from unisim.backend.enjade.mjcf import (
    MjcfTranslationError,
    SiteSensor,
    translate_spec_to_urdf,
    write_urdf,
)
from unisim.backend.enjade.sources import mjcf_robot_urdf, mjcf_site_sensors
from unisim.scene import SceneCfg
from unisim.scene.deformables import DeformableMesh

mujoco = pytest.importorskip("mujoco")

_FRANKA = (
    Path(__file__).resolve().parents[4] / "UniLab/src/unilab/assets/robots/franka/franka.xml"
).resolve()

# Two moving joints, a fixed child, a capsule collider and a site: the constructs
# the UniLab Franka scene uses, in a minimal fixture.
_ARM = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial mass="2" pos="0 0 0" diaginertia="0.01 0.01 0.01"/>
      <geom name="base_box" type="box" size="0.05 0.05 0.05"/>
      <body name="upper" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-1 1"/>
        <inertial mass="1" pos="0 0 0.05" diaginertia="0.005 0.005 0.005"/>
        <geom name="upper_cyl" type="cylinder" size="0.02 0.05"/>
        <body name="tip" pos="0 0 0.15" quat="0.9238795 0 0 -0.3826834">
          <geom name="tip_capsule" type="capsule" size="0.01 0.03"/>
          <site name="pinch" pos="0 0 0.02"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _spec(xml: str) -> object:
    return mujoco.MjSpec.from_string(xml)


def test_translates_links_joints_fixed_children_and_sites(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")  # the fixture exports a capsule collider
    tree, sites = translate_spec_to_urdf(_spec(_ARM), asset_dir=tmp_path)
    root = tree.getroot()
    assert [link.get("name") for link in root.findall("link")] == ["base", "upper", "tip"]
    joints = {joint.get("name"): joint for joint in root.findall("joint")}
    assert set(joints) == {"shoulder", "upper_to_tip_fixed"}
    assert joints["shoulder"].get("type") == "revolute"
    assert joints["shoulder"].find("axis").get("xyz") == "0 1 0"
    assert joints["shoulder"].find("limit").get("lower") == "-1"
    assert joints["upper_to_tip_fixed"].get("type") == "fixed"
    # The fixed child's pose carries its MJCF orientation as RPY.
    rpy = [float(v) for v in joints["upper_to_tip_fixed"].find("origin").get("rpy").split()]
    np.testing.assert_allclose(rpy, [0.0, 0.0, -np.pi / 4], atol=1e-6)
    assert sites == [SiteSensor(name="pinch", body="tip", offset=(0.0, 0.0, 0.02))]
    # Visual-only geoms (contype=conaffinity=0) would be skipped; all three here collide.
    collisions = {c.get("name") for c in root.iter("collision")}
    assert collisions == {"base_box", "upper_cyl", "tip_capsule"}


def test_capsule_becomes_a_trimesh_mesh_next_to_the_urdf(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")
    tree, _ = translate_spec_to_urdf(_spec(_ARM), asset_dir=tmp_path)
    tip = next(link for link in tree.getroot().findall("link") if link.get("name") == "tip")
    mesh = tip.find("collision/geometry/mesh")
    assert mesh is not None
    exported = Path(mesh.get("filename"))
    assert exported.exists() and exported.suffix == ".obj" and exported.parent == tmp_path


def test_inertia_follows_the_explicit_mjcf_values(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")  # the fixture exports a capsule collider
    tree, _ = translate_spec_to_urdf(_spec(_ARM), asset_dir=tmp_path)
    upper = next(link for link in tree.getroot().findall("link") if link.get("name") == "upper")
    assert float(upper.find("inertial/mass").get("value")) == 1.0
    assert upper.find("inertial/origin").get("xyz") == "0 0 0.05"
    assert upper.find("inertial/inertia").get("iyy") == "0.005"


def test_unsupported_joint_and_geom_fail_closed(tmp_path: Path) -> None:
    ball = _ARM.replace('type="hinge" axis="0 1 0" range="-1 1"', 'type="ball"')
    with pytest.raises(MjcfTranslationError, match="JNT_BALL"):
        translate_spec_to_urdf(_spec(ball), asset_dir=tmp_path)
    plane = _ARM.replace('type="box" size="0.05 0.05 0.05"', 'type="plane" size="1 1 1"')
    with pytest.raises(MjcfTranslationError, match="no URDF counterpart"):
        translate_spec_to_urdf(_spec(plane), asset_dir=tmp_path)


def test_site_sensors_merge_with_user_sensors_and_skip_nameless_sites(tmp_path: Path) -> None:
    scene = tmp_path / "arm.xml"
    scene.write_text(_ARM)
    user = {"pinch": {"kind": "position", "link": "custom", "offset": [0, 0, 1]}}
    merged = mjcf_site_sensors(str(scene), user)
    assert merged["pinch"] == user["pinch"], "user-declared sensors win a clash"
    alone = mjcf_site_sensors(str(scene), None)
    assert alone == {"pinch": {"kind": "position", "link": "tip", "offset": [0.0, 0.0, 0.02]}}


def test_mjcf_robot_urdf_writes_a_loadable_file(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")
    scene = tmp_path / "arm.xml"
    scene.write_text(_ARM)
    urdf = Path(mjcf_robot_urdf(str(scene), tmp_path / "out"))
    assert urdf.exists() and urdf.parent == tmp_path / "out"
    root = ET.parse(urdf).getroot()
    assert root.tag == "robot" and root.get("name") == "base"


def test_resolve_source_bridges_an_mjcf_scene_with_portable_shells(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")  # the fixture exports a capsule collider
    from tests.adapters.enjade.test_sources import _sdk

    scene_file = tmp_path / "arm.xml"
    scene_file.write_text(_ARM)
    sheet = DeformableMesh(
        "veil",
        np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.3], [0.1, 0.1, 0.3], [0.0, 0.1, 0.3]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        thickness=0.002,
    )
    scene = SceneCfg(model_file=str(scene_file), deformable_meshes=(sheet,))
    from unisim.backend.enjade.sources import resolve_source

    source, path, root = resolve_source(
        _sdk(), scene, None, None, None, None, None, tmp_path / "ws"
    )
    assert path == str(scene_file.resolve()) and root is None
    assert source.kwargs["robot"].fixed_base is True
    assert source.kwargs["robot"].path.endswith("arm.urdf")
    assert set(source.kwargs["cloth"]) == {"veil"}


@pytest.mark.slow
def test_real_franka_mjcf_translates_with_three_colliders_and_a_gripper_site(
    tmp_path: Path,
) -> None:
    if not _FRANKA.is_file():
        pytest.skip("UniLab Franka asset not available")
    pytest.importorskip("trimesh")
    tree, sites = translate_spec_to_urdf(mujoco.MjSpec.from_file(str(_FRANKA)), asset_dir=tmp_path)
    root = tree.getroot()
    moving = [j for j in root.findall("joint") if j.get("type") != "fixed"]
    assert [j.get("name") for j in moving] == [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "finger_joint1",
        "finger_joint2",
    ]
    assert sum(j.get("type") == "fixed" for j in root.findall("joint")) == 1
    collisions = sorted(c.get("name") for c in root.iter("collision"))
    assert collisions == ["hand_capsule", "left_finger_pad", "right_finger_pad"]
    # The gripper site plus the two fingertip grasp sites the cloth task binds.
    assert sites == [
        SiteSensor(name="gripper", body="hand", offset=(0.0, 0.0, 0.1)),
        SiteSensor(name="left_tip", body="left_finger", offset=(0.0, 0.0, 0.045)),
        SiteSensor(name="right_tip", body="right_finger", offset=(0.0, 0.0, 0.045)),
    ]
    assert write_urdf(tree, tmp_path / "franka.urdf").exists()


@pytest.mark.slow
def test_enjade_consumes_the_franka_mjcf_with_a_portable_cloth() -> None:
    """The bridge end to end: MJCF scene + deformable_meshes, no .npz."""
    pytest.importorskip("enjade")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("EnJade requires CUDA")
    from unisim import create_backend

    cloth = DeformableMesh(
        "cloth",
        np.array(
            [[0.15, -0.1, 0.0005], [0.25, -0.1, 0.0005], [0.25, 0.0, 0.0005], [0.15, 0.0, 0.0005]]
        ),
        np.array([[0, 1, 2], [0, 2, 3]]),
        youngs_modulus=1.0e4,
        density=300.0,
        thickness=0.001,
    )
    scene = SceneCfg(model_file=str(_FRANKA), deformable_meshes=(cloth,))
    backend = create_backend("enjade", scene, num_envs=2, sim_dt=0.01)
    try:
        assert backend.get_deformable_names() == ("cloth",)
        assert backend.num_actuators == 9
        names = backend.get_sensor_names()
        # The MJCF site became a link sensor and the derived namespace followed.
        assert "gripper" in names and "deformable:cloth" in names
        views = backend.get_deformable_views("cloth")
        assert views["positions"].shape == (2, 4, 3) and views["positions"].is_cuda
        assert backend.get_sensor_view("gripper").shape == (2, 3)
        assert backend.get_sensor_view("deformable:cloth").shape == (2, 12)
    finally:
        backend.close()


@pytest.mark.slow
def test_translated_urdf_kinematics_match_mujoco_forward_kinematics(tmp_path: Path) -> None:
    """Every link's world pose under yourdfpy must equal MuJoCo's FK.

    ``MjsBody.quat`` returns the literal MJCF attribute (``"1 1 0 0"`` for a
    quarter turn) without normalizing it, so the exporter must normalize before
    deriving RPY; this test pins that against the real Franka at its home pose.
    """
    if not _FRANKA.is_file():
        pytest.skip("UniLab Franka asset not available")
    pytest.importorskip("trimesh")
    pytest.importorskip("yourdfpy")
    from yourdfpy import URDF

    scene = _FRANKA.with_name("scene_grasp_cloth.xml")
    if not scene.is_file():
        pytest.skip("UniLab cloth scene not available")
    spec = mujoco.MjSpec.from_file(str(scene))
    tree, _ = translate_spec_to_urdf(spec, asset_dir=tmp_path)
    urdf_path = write_urdf(tree, tmp_path / "franka.urdf")
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    qpos = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i): float(
            data.qpos[model.jnt_qposadr[i]]
        )
        for i in range(model.njnt)
    }
    urdf = URDF.load(str(urdf_path), build_scene_graph=True, load_meshes=False)
    urdf.update_cfg(qpos)
    for link in ("link2", "link4", "link7", "hand", "left_finger", "right_finger"):
        pose = urdf.get_transform(link, urdf.base_link)[:3, 3]
        np.testing.assert_allclose(pose, data.body(link).xpos, atol=1e-6, err_msg=link)
