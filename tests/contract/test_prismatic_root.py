"""``root_mode="prismatic"``: mount a clean-rooted asset on a compiler-built rail."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import (
    EntityInitialState,
    EntityStatePatch,
    PrismaticDrive,
    SceneEntitySpec,
    SceneResetRequest,
)
from unisim.scene.mjcf_compiler import compose_scene

mujoco = pytest.importorskip("mujoco")

# A two-link arm whose root carries no joint: the shape a fixed mount wants.
_ARM = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <inertial mass="1" pos="0 0 0" diaginertia="0.01 0.01 0.01"/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <body name="upper" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-1 1"/>
        <inertial mass="1" pos="0 0 0.05" diaginertia="0.005 0.005 0.005"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator><position name="shoulder_act" joint="shoulder" kp="50" kv="2"/></actuator>
</mujoco>
"""


@pytest.fixture
def arm(tmp_path):
    from unisim.scene.compiler import load_portable_mjcf_compiler

    load_portable_mjcf_compiler()
    path = tmp_path / "arm.xml"
    path.write_text(_ARM)
    return str(path)


def _scene(path: str, **rail) -> SceneCfg:
    return SceneCfg(
        entity_assets=(
            SceneEntitySpec(
                "arm",
                ModelSourceDescriptor(path),
                root_mode="prismatic",
                root_axis=rail.get("axis", (0.0, 0.0, 1.0)),
                root_range=rail.get("range", (-0.1, 0.2)),
                root_drive=rail.get("drive", PrismaticDrive("lift", 2000, 80, 100)),
                initial_state=rail.get("state", EntityInitialState()),
            ),
        )
    )


def test_rail_becomes_an_ordinary_named_joint_with_its_own_servo(arm):
    composed = compose_scene(_scene(arm), 2, 0.005)
    model = composed.model
    entity = composed.layout.get_entity("arm")
    # The rail is an ordinary joint, not a public root column.
    assert entity.root_mode == "prismatic"
    assert entity.root_qpos_indices == () and entity.root_qvel_indices == ()
    assert entity.joints[0].name == "lift"
    assert entity.joints[0].kind == "slide"
    assert entity.actuator_names[0] == "lift"
    assert entity.actuator_joint_names[0] == "lift"
    lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm/lift")
    assert lift >= 0 and mujoco.mjtJoint(model.jnt_type[lift]) == mujoco.mjtJoint.mjJNT_SLIDE
    np.testing.assert_allclose(model.jnt_axis[lift], [0, 0, 1])
    np.testing.assert_allclose(model.jnt_range[lift], [-0.1, 0.2])
    # The servo is a position law with the declared travel as its ctrl range.
    actuator = entity.actuator_indices[0]
    np.testing.assert_allclose(model.actuator_ctrlrange[actuator], [-0.1, 0.2])
    np.testing.assert_allclose(model.actuator_gainprm[actuator, :3], [2000.0, 0, 0])
    np.testing.assert_allclose(model.actuator_biasprm[actuator, :3], [0, -2000.0, -80.0])


def test_rail_axis_and_travel_follow_the_declaration(arm):
    composed = compose_scene(_scene(arm, axis=(-1.0, 0.0, 0.0), range=(-0.03, 0.15)), 1, 0.005)
    model = composed.model
    lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm/lift")
    np.testing.assert_allclose(model.jnt_axis[lift], [-1, 0, 0])
    np.testing.assert_allclose(model.jnt_range[lift], [-0.03, 0.15])
    assert composed.content_identity != compose_scene(_scene(arm), 1, 0.005).content_identity


def test_asset_follows_the_rail(arm):
    composed = compose_scene(_scene(arm, axis=(1.0, 0.0, 0.0)), 1, 0.005)
    model = composed.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("arm/upper").id
    rest = data.xpos[body].copy()
    lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm/lift")
    data.qpos[model.jnt_qposadr[lift]] = 0.07
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.xpos[body] - rest, [0.07, 0, 0], atol=1e-9)


def test_rotated_mount_applies_pose_once_and_preserves_keyframes(arm):
    from pathlib import Path

    source = Path(arm)
    source.write_text(
        source.read_text().replace(
            "</mujoco>", '<keyframe><key name="home" qpos=".2" ctrl=".3"/></keyframe></mujoco>'
        )
    )
    half = np.sqrt(0.5)
    scene = _scene(
        arm,
        axis=(-2, 0, 0),
        state=EntityInitialState((0, 0, 0.1), (half, 0, half, 0)),
        drive=PrismaticDrive("slide", 750, 14, 25),
    )
    composed = compose_scene(scene, 1, 0.005)
    model = composed.model
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    np.testing.assert_allclose(data.qpos, [0, 0.2])
    np.testing.assert_allclose(data.ctrl, [0, 0.3])
    np.testing.assert_allclose(model.actuator("arm/slide").forcerange, [-25, 25])
    np.testing.assert_allclose(model.actuator("arm/slide").biasprm[:3], [0, -750, -14])
    for distance in (0.0, 0.12):
        data.qpos[0] = distance
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.body("arm/base").xpos, [0, 0, 0.1 + distance], atol=1e-9)
        np.testing.assert_allclose(data.body("arm/slide_mount").xpos, [0, 0, 0.1])


def test_worker_source_contains_matching_slide(arm):
    import xml.etree.ElementTree as ET

    from unisim.backend.subprocess_ipc.scene_materialization import prepare_worker_scene

    worker = prepare_worker_scene(_scene(arm), 2, 0.005)
    try:
        entry = worker.payload["scene_entities"][0]
        xml = ET.parse(entry["sources"][0])
        for name, axis in [("lift", [0, 0, 1]), ("shoulder", [0, 1, 0])]:
            joint = xml.find(f"./worldbody//joint[@name='{name}']")
            np.testing.assert_allclose(np.fromstring(joint.attrib["axis"], sep=" "), axis)
        source = mujoco.MjModel.from_xml_path(entry["sources"][0])
        np.testing.assert_allclose(source.joint("lift").axis, [0, 0, 1])
        assert entry["variants"][0]["joint_names"] == ["lift", "shoulder"]
        np.testing.assert_allclose(entry["variants"][0]["dof_stiffness"], [2000, 50])
    finally:
        worker.close()


def test_prismatic_rejects_a_root_that_already_carries_a_joint(tmp_path):
    from unisim.scene.compiler import load_portable_mjcf_compiler

    load_portable_mjcf_compiler()
    path = tmp_path / "jointed.xml"
    path.write_text(
        _ARM.replace(
            '<body name="base" pos="0 0 0.1">',
            '<body name="base" pos="0 0 0.1"><joint name="rail" type="slide" axis="0 0 1"/>',
        )
    )
    with pytest.raises(ValueError, match="requires a fixed root body"):
        compose_scene(_scene(str(path)), 1, 0.005)


def test_declaration_is_validated():
    with pytest.raises(ValueError, match="articulation"):
        SceneEntitySpec("x", ModelSourceDescriptor("a.xml"), root_mode="prismatic", kind="rigid")
    with pytest.raises(ValueError, match="root_drive"):
        SceneEntitySpec(
            "x",
            ModelSourceDescriptor("a.xml"),
            root_mode="prismatic",
            root_axis=(1, 0, 0),
            root_range=(-0.1, 0.1),
        )
    with pytest.raises(ValueError, match="mount_inertia"):
        PrismaticDrive("lift", 100, 2, 10, mount_mass=1)
    with pytest.raises(ValueError, match="force_limit"):
        PrismaticDrive("lift", 100, 2, -10)
    with pytest.raises(ValueError, match="invalid prismatic kp"):
        PrismaticDrive("lift", float("nan"), 2, 10)
    with pytest.raises(ValueError, match="root_axis"):
        SceneEntitySpec(
            "x", ModelSourceDescriptor("a.xml"), root_mode="prismatic", root_range=(0.0, 1.0)
        )
    with pytest.raises(ValueError, match="root_range"):
        SceneEntitySpec(
            "x", ModelSourceDescriptor("a.xml"), root_mode="prismatic", root_axis=(0, 0, 1)
        )
    with pytest.raises(ValueError, match="apply only to prismatic"):
        SceneEntitySpec("x", ModelSourceDescriptor("a.xml"), root_mode="fixed", root_axis=(0, 0, 1))


def test_prismatic_entity_refuses_root_pose_writes(arm):
    composed = compose_scene(_scene(arm), 1, 0.005)
    request = SceneResetRequest(
        env_ids=(0,),
        patches=(
            EntityStatePatch(
                entity="arm",
                root_pose=np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]),
            ),
        ),
    )
    with pytest.raises(ValueError, match="does not allow root writes"):
        composed.layout.validate_reset(request, num_envs=1)
