"""Real Motrix acceptance for the bounded portable-entity profile."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("motrixsim")

from unisim.backend.motrix.backend import MotrixBackend
from unisim.dr.types import (
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
    FixedVariantLayout,
    FixedVariantPlan,
    IntervalRandomizationPlan,
    IntervalTermOp,
    ModelSourceDescriptor,
    TensorResetRandomizationPayload,
)
from unisim.scene import SceneCfg
from unisim.scene.entities import (
    EntityInitialState,
    EntityStatePatch,
    EntityVariantBinding,
    SceneEntitySpec,
    SceneResetRequest,
)


def _write(tmp_path: Path, name: str, xml: str) -> ModelSourceDescriptor:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{name}.xml"
    path.write_text(xml, encoding="utf-8")
    return ModelSourceDescriptor(str(path))


def _reset_payload(**fields):
    torch = pytest.importorskip("torch")
    return TensorResetRandomizationPayload(
        **{name: torch.as_tensor(np.asarray(value)) for name, value in fields.items()}
    )


def _rotate_wxyz(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    wxyz = np.asarray(quaternion, dtype=np.float64)
    xyzw = wxyz[[1, 2, 3, 0]]
    xyz, w = xyzw[:3], xyzw[3]
    return (
        2.0 * np.dot(xyz, vector) * xyz
        + (w * w - np.dot(xyz, xyz)) * vector
        + 2.0 * w * np.cross(xyz, vector)
    )


def _robot(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path,
        "robot",
        """
        <mujoco><compiler angle="radian"/><option gravity="0 0 -9.81"/>
        <worldbody><body name="base" pos="0 0 1">
          <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/>
          <geom name="base_geom" type="sphere" size=".08"/>
          <body name="link" pos="0 0 .2">
            <joint name="drive" axis="0 1 0" ref="0.1"/>
            <inertial pos="0 0 0" mass=".2" diaginertia=".03 .03 .03"/>
            <geom name="link_geom" type="sphere" size=".03"/>
          </body>
        </body></worldbody>
        <actuator><motor name="drive" joint="drive"/></actuator></mujoco>
        """,
    )


def _robot_with_control_default(tmp_path: Path) -> ModelSourceDescriptor:
    source = _robot(tmp_path / "control-default")
    xml = Path(source.model_file).read_text(encoding="utf-8")
    xml = xml.replace(
        '<motor name="drive" joint="drive"/>',
        '<motor name="drive" joint="drive" ctrlrange="-0.2 0.4"/>',
    ).replace(
        "</mujoco>",
        '<keyframe><key name="home" qpos="0.45" qvel="1.2" ctrl="0.8"/></keyframe></mujoco>',
    )
    return _write(tmp_path / "control-default", "robot-home", xml)


def _robot_with_activation_default(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path / "activation-default",
        "robot-activation",
        """
        <mujoco><compiler angle="radian"/><option gravity="0 0 -9.81"/>
        <worldbody><body name="base" pos="0 0 1">
          <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/>
          <geom name="base_geom" type="sphere" size=".08"/>
          <body name="link" pos="0 0 .2">
            <joint name="drive" axis="0 1 0" ref="0.1"/>
            <inertial pos="0 0 0" mass=".2" diaginertia=".03 .03 .03"/>
            <geom name="link_geom" type="sphere" size=".03"/>
          </body>
        </body></worldbody>
        <actuator>
          <general name="drive" joint="drive" dyntype="filter" dynprm=".1"/>
        </actuator>
        <keyframe><key name="home" qpos="0.45" qvel="1.2" ctrl=".8" act=".7"/></keyframe>
        </mujoco>
        """,
    )


def _robot_with_source_sensor(tmp_path: Path) -> ModelSourceDescriptor:
    source = _robot(tmp_path / "source-sensor")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor>"
            "<framepos name='source_pos' objtype='body' objname='base'/>"
            "<framequat name='source_quat' objtype='body' objname='link'/>"
            "</sensor>",
        )
    )
    return _write(tmp_path / "source-sensor", "robot-source-sensor", xml)


def _robot_with_joint_sensor(tmp_path: Path) -> ModelSourceDescriptor:
    source = _robot(tmp_path / "joint-sensor")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><jointpos name='source_joint' joint='drive'/></sensor>",
        )
    )
    return _write(tmp_path / "joint-sensor", "robot-joint-sensor", xml)


def _robot_with_source_body_motion_sensor(tmp_path: Path) -> ModelSourceDescriptor:
    source = _robot(tmp_path / "source-body-motion")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framelinvel name='source_linvel' objtype='body' "
            "objname='base'/></sensor>",
        )
    )
    return _write(tmp_path / "source-body-motion", "robot-source-body-motion", xml)


def _passive_with_source_quat(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "source-sensor")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framequat name='source_quat' objtype='body' "
            "objname='child'/></sensor>",
        )
    )
    return _write(tmp_path / "source-sensor", "passive-source-sensor", xml)


def _passive_with_source_pos(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "source-pos")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framepos name='source_pos' objtype='body' "
            "objname='child'/></sensor>",
        )
    )
    return _write(tmp_path / "source-pos", "passive-source-pos", xml)


def _passive_with_site_sensors(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "site-sensors")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor>"
            "<framepos name='site_pos' objtype='site' objname='child_site'/>"
            "<framequat name='site_quat' objtype='site' objname='child_site'/>"
            "</sensor>",
        )
    )
    return _write(tmp_path / "site-sensors", "passive-site-sensors", xml)


def _passive_with_site_motion_sensors(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "site-motion-sensors")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor>"
            "<velocimeter name='site_vel' site='child_site'/>"
            "<gyro name='site_gyro' site='child_site'/>"
            "</sensor>",
        )
        .replace(
            '<site name="child_site" pos=".05 0 0"/>',
            '<site name="child_site" pos=".05 0 0" quat="0 1 0 0"/>',
        )
    )
    return _write(tmp_path / "site-motion-sensors", "passive-site-motion", xml)


def _passive_with_rotated_site(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "rotated-site")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            '<site name="child_site" pos=".05 0 0"/>',
            '<site name="child_site" pos=".05 0 0" quat="0 1 0 0"/>',
        )
    )
    return _write(tmp_path / "rotated-site", "passive-rotated-site", xml)


def _passive_with_source_site_frame_motion_sensor(
    tmp_path: Path,
) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "source-site-frame-motion")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framelinvel name='passive/source_site_linvel' "
            "objtype='site' objname='child_site'/></sensor>",
        )
    )
    return _write(
        tmp_path / "source-site-frame-motion",
        "passive-source-site-frame-motion",
        xml,
    )


def _heavy_passive_with_site_motion_sensors(tmp_path: Path) -> ModelSourceDescriptor:
    source = _heavy_passive(tmp_path / "heavy-site-motion")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor>"
            "<velocimeter name='site_vel' site='child_site'/>"
            "<gyro name='site_gyro' site='child_site'/>"
            "</sensor>",
        )
        .replace(
            '<site name="child_site" pos=".05 0 0"/>',
            '<site name="child_site" pos=".05 0 0" quat="0 1 0 0"/>',
        )
    )
    return _write(tmp_path / "heavy-site-motion", "heavy-passive-site-motion", xml)


def _heavy_passive_with_rotated_site(
    tmp_path: Path, *, drift: bool = False
) -> ModelSourceDescriptor:
    source = _heavy_passive(tmp_path / "rotated-site")
    site = (
        '<site name="child_site" pos=".06 0 0" quat="0 0 1 0"/>'
        if drift
        else '<site name="child_site" pos=".05 0 0" quat="0 1 0 0"/>'
    )
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            '<site name="child_site" pos=".05 0 0"/>',
            site,
        )
    )
    return _write(tmp_path / "rotated-site", "heavy-passive-rotated-site", xml)


def _passive_with_referenced_site_sensor(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "site-reference")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framepos name='site_pos' objtype='site' "
            "objname='child_site' reftype='site' refname='child_site'/></sensor>",
        )
    )
    return _write(tmp_path / "site-reference", "passive-site-reference", xml)


def _passive_with_site_accelerometer(tmp_path: Path) -> ModelSourceDescriptor:
    source = _passive(tmp_path / "site-accelerometer")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><accelerometer name='site_acc' site='child_site'/></sensor>",
        )
    )
    return _write(tmp_path / "site-accelerometer", "passive-site-accelerometer", xml)


def _frame_sensor_fragment(
    tmp_path: Path, *, body_name: str = "passive/child", motion: bool = False
) -> Path:
    target = tmp_path / "frame-sensors.xml"
    motion_sensors = (
        f"<framelinvel name='cross_linvel' objtype='body' objname='{body_name}'/>"
        f"<frameangvel name='cross_angvel' objtype='body' objname='{body_name}'/>"
        if motion
        else ""
    )
    target.write_text(
        "<mujoco><sensor>"
        f"<framepos name='cross_pos' objtype='body' objname='{body_name}'/>"
        f"<framequat name='cross_quat' objtype='body' objname='{body_name}'/>"
        f"{motion_sensors}"
        "</sensor></mujoco>",
        encoding="utf-8",
    )
    return target


def _site_frame_sensor_fragment(tmp_path: Path, *, motion: bool = False) -> Path:
    target = tmp_path / "site-frame-sensors.xml"
    motion_sensors = (
        "<framelinvel name='cross_site_linvel' objtype='site' "
        "objname='passive/child_site'/>"
        "<frameangvel name='cross_site_angvel' objtype='site' "
        "objname='passive/child_site'/>"
        if motion
        else ""
    )
    target.write_text(
        "<mujoco><sensor>"
        "<framepos name='cross_site_pos' objtype='site' objname='passive/child_site'/>"
        "<framequat name='cross_site_quat' objtype='site' "
        "objname='passive/child_site'/>"
        f"{motion_sensors}"
        "</sensor></mujoco>",
        encoding="utf-8",
    )
    return target


def _contact_sensor_fragment(tmp_path: Path) -> Path:
    target = tmp_path / "contact-sensors.xml"
    target.write_text(
        "<mujoco><sensor>"
        "<contact name='object_table_force' geom1='object/object_geom' "
        "geom2='table/table_geom' data='force' reduce='netforce'/>"
        "<contact name='object_table_found' geom1='object/object_geom' "
        "geom2='table/table_geom' data='found' num='1'/>"
        "</sensor></mujoco>",
        encoding="utf-8",
    )
    return target


def _passive(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path,
        "passive",
        """
        <mujoco><compiler angle="radian"/><option gravity="0 0 -9.81"/>
        <worldbody><body name="base" pos="1 0 2">
          <freejoint name="root"/><inertial pos="0 0 0" mass=".7"
            diaginertia=".1 .1 .1"/>
          <geom name="base_geom" type="sphere" size=".06"/>
          <body name="child" pos=".15 0 0">
            <joint name="passive_hinge" axis="0 1 0"/>
            <inertial pos="0 0 0" mass=".1" diaginertia=".01 .01 .01"/>
            <geom name="child_geom" type="sphere" size=".02"/>
            <site name="child_site" pos=".05 0 0"/>
          </body>
        </body></worldbody></mujoco>
        """,
    )


def _object(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path,
        "object",
        """
        <mujoco><compiler angle="radian"/><option gravity="0 0 -9.81"/>
        <worldbody><body name="base" pos="2 0 2">
          <freejoint name="root"/><inertial pos=".01 0 0" mass=".5"
            diaginertia=".02 .03 .04"/>
          <geom name="object_geom" type="sphere" size=".1"/>
        </body></worldbody></mujoco>
        """,
    )


def _heavy_passive(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path / "variant",
        "heavy-passive",
        """
        <mujoco><compiler angle="radian"/><option gravity="0 0 -9.81"/>
        <worldbody><body name="base" pos="1 0 2">
          <freejoint name="root"/><inertial pos="-.04 0 .02" mass="1.7"
            diaginertia=".11 .12 .13"/>
          <geom name="base_geom" type="sphere" size=".12"/>
          <body name="child" pos=".2 0 0">
            <joint name="passive_hinge" axis="0 1 0"/>
            <inertial pos="0 0 0" mass=".3" diaginertia=".04 .04 .04"/>
            <geom name="child_geom" type="sphere" size=".04"/>
            <site name="child_site" pos=".05 0 0"/>
          </body>
        </body></worldbody></mujoco>
        """,
    )


def _heavy_passive_with_source_sensor(tmp_path: Path) -> ModelSourceDescriptor:
    source = _heavy_passive(tmp_path / "source-sensor")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor><framepos name='source_pos' objtype='body' "
            "objname='child'/></sensor>",
        )
    )
    return _write(tmp_path / "source-sensor", "heavy-passive-source-sensor", xml)


def _heavy_passive_with_site_sensors(tmp_path: Path) -> ModelSourceDescriptor:
    source = _heavy_passive(tmp_path / "site-sensors")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            "</worldbody>",
            "</worldbody><sensor>"
            "<framepos name='site_pos' objtype='site' objname='child_site'/>"
            "<framequat name='site_quat' objtype='site' objname='child_site'/>"
            "</sensor>",
        )
    )
    return _write(tmp_path / "site-sensors", "heavy-passive-site-sensors", xml)


def _heavy_passive_with_joint_range(tmp_path: Path) -> ModelSourceDescriptor:
    source = _heavy_passive(tmp_path / "limited")
    xml = (
        Path(source.model_file)
        .read_text(encoding="utf-8")
        .replace(
            '<joint name="passive_hinge" axis="0 1 0"/>',
            '<joint name="passive_hinge" axis="0 1 0" limited="true" range="-.2 .2"/>',
        )
    )
    return _write(tmp_path, "heavy-passive-limited", xml)


def _table(tmp_path: Path) -> ModelSourceDescriptor:
    return _write(
        tmp_path,
        "table",
        """
        <mujoco><option gravity="0 0 -9.81"/><worldbody>
          <body name="base" pos="0 0 -.1"><inertial pos="0 0 0" mass="10"
            diaginertia="1 1 1"/><geom name="table_geom" type="box"
            size="1 1 .1"/></body>
        </worldbody></mujoco>
        """,
    )


def _scene(tmp_path: Path) -> SceneCfg:
    return SceneCfg(
        entity_assets=(
            SceneEntitySpec(
                "robot",
                _robot(tmp_path),
                root_mode="fixed",
                initial_state=EntityInitialState((0.0, 0.0, 1.0)),
            ),
            SceneEntitySpec(
                "passive",
                _passive(tmp_path),
                initial_state=EntityInitialState((1.0, 0.0, 2.0)),
            ),
            SceneEntitySpec(
                "object",
                _object(tmp_path),
                kind="rigid",
                initial_state=EntityInitialState((2.0, 0.0, 2.0)),
            ),
            SceneEntitySpec(
                "table",
                _table(tmp_path),
                kind="rigid",
                root_mode="fixed",
                initial_state=EntityInitialState((0.0, 0.0, -0.1)),
            ),
        )
    )


def test_portable_entities_layout_properties_and_selected_reset(tmp_path: Path):
    backend = MotrixBackend(_scene(tmp_path), 5, 0.002, base_name="robot/base")
    composed_path = Path(backend.get_scene_model_file())
    try:
        layout = backend.get_scene_layout()
        assert backend.get_entity_names() == ("robot", "passive", "object", "table")
        assert (layout.nq, layout.nv, layout.nu, layout.nbody, layout.ngeom) == (
            16,
            14,
            1,
            7,
            6,
        )
        assert backend.get_body_ids(
            ("robot/base", "passive/base", "object/base", "table/base")
        ).tolist() == [1, 3, 5, 6]
        assert backend.get_geom_names() == (
            "robot/base_geom",
            "robot/link_geom",
            "passive/base_geom",
            "passive/child_geom",
            "object/object_geom",
            "table/table_geom",
        )
        assert backend.get_actuator_names() == ("robot/drive",)
        assert backend.get_actuator_joint_names() == ("robot/drive",)
        np.testing.assert_array_equal(
            backend._portable_public_to_native_body, [-1, 0, 1, 2, 3, 4, 5]
        )
        np.testing.assert_array_equal(backend._portable_public_to_native_geom, np.arange(6))
        assert backend.get_body_subtree_ids(1).tolist() == [1, 2]
        assert backend.get_body_subtree_ids(2).tolist() == [2]
        np.testing.assert_allclose(
            backend.get_geom_size("robot/base_geom"), [0.08, 0.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(backend.get_default_dof_pos(), [0.1, 0.0], atol=1e-7)
        np.testing.assert_allclose(
            backend.get_entity_state("robot")["joint_positions"], 0.1, atol=1e-6
        )
        np.testing.assert_allclose(
            backend.get_entity_state("table")["root_pose"][:, :3],
            np.tile((0.0, 0.0, -0.1), (5, 1)),
            atol=1e-6,
        )

        object_body = layout.get_entity("object").body_ids[0]
        passive_joint = layout.get_entity("passive").joints[0].qpos_indices[0]
        np.testing.assert_allclose(backend.get_body_mass()[object_body], 0.5, rtol=2e-6)
        np.testing.assert_allclose(
            backend.get_body_ipos(np.asarray((1, 4)))[:, object_body, 0],
            [0.01, 0.01],
            rtol=2e-6,
        )
        assert backend.get_body_ipos().shape == (layout.nbody, 3)

        controls = np.asarray([[0.1], [0.2], [0.3], [0.4], [0.5]], dtype=np.float32)
        backend._host_step(controls, nsteps=2)
        before = {
            name: {
                field: np.asarray(values).copy()
                for field, values in backend.get_entity_state(name).items()
            }
            for name in backend.get_entity_names()
        }
        physics_before = backend.get_physics_state().copy()
        rows = np.asarray((4, 1), dtype=np.intp)
        pose = np.asarray(
            [(2.5, 0.3, 2.4, 0.5, 0.5, 0.5, 0.5), (2.7, -0.2, 2.1, 0, 0, 1, 0)],
            dtype=np.float32,
        )
        velocity = np.asarray(
            [(0.4, -0.2, 0.1, 0.2, -0.1, 0.3), (-0.3, 0.2, 0.2, 0.1, 0.2, -0.4)],
            dtype=np.float32,
        )
        backend.reset_entities(
            SceneResetRequest(
                tuple(rows.tolist()),
                (EntityStatePatch("object", root_pose=pose, root_velocity=velocity),),
            )
        )
        object_state = backend.get_entity_state("object")
        np.testing.assert_allclose(object_state["root_pose"][rows], pose, atol=1e-6)
        np.testing.assert_allclose(object_state["root_velocity"][rows], velocity, atol=1e-5)
        for name in ("robot", "passive", "table"):
            for field, values in before[name].items():
                np.testing.assert_array_equal(
                    np.asarray(backend.get_entity_state(name)[field]), values
                )
        untouched = np.asarray((0, 2, 3), dtype=np.intp)
        np.testing.assert_array_equal(
            backend.get_physics_state()[untouched], physics_before[untouched]
        )
        np.testing.assert_array_equal(backend._data.actuator_ctrls, controls)

        backend._host_step(controls)
        assert not np.array_equal(
            backend.get_entity_state("object")["root_pose"][rows, :3], pose[:, :3]
        )

        joint_before = backend.get_entity_state("object")["root_pose"].copy()
        object_before = backend.get_entity_state("object")["root_velocity"].copy()
        backend.reset_entities(
            SceneResetRequest(
                (2,),
                (
                    EntityStatePatch(
                        "passive",
                        joint_positions=np.asarray([[0.35]], np.float32),
                        joint_velocities=np.asarray([[1.5]], np.float32),
                    ),
                ),
            )
        )
        passive_state = backend.get_entity_state("passive")
        np.testing.assert_allclose(passive_state["joint_positions"][2], 0.35, atol=1e-6)
        np.testing.assert_allclose(passive_state["joint_velocities"][2], 1.5, atol=1e-6)
        np.testing.assert_array_equal(backend.get_entity_state("object")["root_pose"], joint_before)
        np.testing.assert_array_equal(
            backend.get_entity_state("object")["root_velocity"], object_before
        )
        assert passive_joint == 8

        backend._host_step(np.zeros((5, 1), np.float32), nsteps=2)
        assert backend.get_entity_state("passive")["joint_positions"][2, 0] != 0.35

        controls_before_restore = backend._portable_current_controls().copy()
        backend.reset_entities(
            SceneResetRequest(
                (0,),
                (EntityStatePatch("object", root_pose=pose[:1]),),
                restore_default_controls=True,
            )
        )
        np.testing.assert_array_equal(backend._portable_current_controls(), controls_before_restore)
    finally:
        backend.close()

    assert not composed_path.exists()
    with pytest.raises(RuntimeError, match="closed"):
        backend.get_entity_state("object")


def test_portable_tracking_sensors_read_and_selected_reset(tmp_path: Path):
    backend = MotrixBackend(
        _scene(tmp_path), 3, 0.002, base_name="robot/base", add_body_sensors=True
    )
    try:
        robot_pos = backend._host_read_sensor("track_pos_b_robot/link")
        robot_quat = backend._host_read_sensor("track_quat_b_robot/link")
        assert robot_pos.shape == (3, 3)
        assert robot_quat.shape == (3, 4)
        np.testing.assert_allclose(
            robot_pos, np.broadcast_to((0.0, 0.0, 0.2), robot_pos.shape), atol=1e-6
        )
        np.testing.assert_allclose(
            robot_quat,
            np.broadcast_to((1.0, 0.0, 0.0, 0.0), robot_quat.shape),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("track_pos_b_robot/link", np.asarray((2, 0, 2))),
            robot_pos[[2, 0, 2]],
        )
        batch = backend._host_read_sensor_batch(
            ("track_pos_b_robot/link", "track_quat_b_robot/link")
        )
        np.testing.assert_array_equal(batch, np.concatenate((robot_pos, robot_quat), axis=1))
        assert batch.shape == (3, 7)
        view = backend.bind_sensor_data(("track_pos_b_robot/link", "track_quat_b_robot/link"))
        np.testing.assert_array_equal(view.read(), batch)

        object_pos_before = backend._host_read_sensor("track_pos_b_object/base").copy()
        passive_quat_before = backend._host_read_sensor("track_quat_b_passive/child").copy()
        object_pose = np.asarray([(3.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0)], np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch("object", root_pose=object_pose),
                    EntityStatePatch(
                        "passive",
                        joint_positions=np.asarray([[0.4]], dtype=np.float32),
                        joint_velocities=np.asarray([[0.0]], dtype=np.float32),
                    ),
                ),
            )
        )
        object_pos_after = backend._host_read_sensor("track_pos_b_object/base")
        passive_quat_after = backend._host_read_sensor("track_quat_b_passive/child")
        np.testing.assert_allclose(object_pos_after[1], (3.0, 0.0, 1.0), atol=1e-6)
        np.testing.assert_array_equal(object_pos_after[[0, 2]], object_pos_before[[0, 2]])
        assert not np.allclose(passive_quat_after[1], passive_quat_before[1], atol=1e-6)
        np.testing.assert_array_equal(passive_quat_after[[0, 2]], passive_quat_before[[0, 2]])
    finally:
        backend.close()


def test_portable_source_and_generated_sensors_read_and_selected_reset(tmp_path: Path):
    scene = _scene(tmp_path)
    entities = list(scene.entity_assets)
    entities[0] = replace(entities[0], source=_robot_with_source_sensor(tmp_path))
    entities[1] = replace(entities[1], source=_passive_with_source_quat(tmp_path))
    scene.entity_assets = tuple(entities)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base", add_body_sensors=True)
    try:
        robot_source_pos = backend._host_read_sensor("robot/source_pos")
        robot_source_quat = backend._host_read_sensor("robot/source_quat")
        robot_generated_pos = backend._host_read_sensor("track_pos_b_robot/link")
        assert robot_source_pos.shape == (3, 3)
        assert robot_source_quat.shape == (3, 4)
        np.testing.assert_allclose(
            robot_source_pos, np.broadcast_to((0.0, 0.0, 1.0), (3, 3)), atol=1e-6
        )
        np.testing.assert_allclose(
            robot_source_quat,
            np.broadcast_to((1.0, 0.0, 0.0, 0.0), (3, 4)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            robot_generated_pos, np.broadcast_to((0.0, 0.0, 0.2), (3, 3)), atol=1e-6
        )
        batch = backend._host_read_sensor_batch(
            ("robot/source_pos", "track_pos_b_robot/link", "robot/source_quat")
        )
        assert batch.shape == (3, 10)
        np.testing.assert_array_equal(
            batch,
            np.concatenate((robot_source_pos, robot_generated_pos, robot_source_quat), axis=1),
        )
        assert all(len(runtime.sensor_names) == 15 for runtime in backend._portable_runtimes)

        passive_source_quat_before = backend._host_read_sensor("passive/source_quat").copy()
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "passive",
                        joint_positions=np.asarray([[0.45]], dtype=np.float32),
                        joint_velocities=np.asarray([[0.0]], dtype=np.float32),
                    ),
                ),
            )
        )
        passive_source_quat_after = backend._host_read_sensor("passive/source_quat")
        assert not np.allclose(
            passive_source_quat_after[1], passive_source_quat_before[1], atol=1e-6
        )
        np.testing.assert_array_equal(
            passive_source_quat_after[[0, 2]], passive_source_quat_before[[0, 2]]
        )
    finally:
        backend.close()


def test_portable_source_sensors_do_not_require_generated_sensors(tmp_path: Path):
    scene = _scene(tmp_path)
    entities = list(scene.entity_assets)
    entities[0] = replace(entities[0], source=_robot_with_source_sensor(tmp_path))
    scene.entity_assets = tuple(entities)
    backend = MotrixBackend(scene, 2, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {"robot/source_pos", "robot/source_quat"}
        np.testing.assert_allclose(
            backend._host_read_sensor("robot/source_pos"),
            np.broadcast_to((0.0, 0.0, 1.0), (2, 3)),
            atol=1e-6,
        )
    finally:
        backend.close()


def test_portable_site_sensors_read_and_selected_reset(tmp_path: Path):
    scene = _scene(tmp_path)
    entities = list(scene.entity_assets)
    entities[1] = replace(entities[1], source=_passive_with_site_sensors(tmp_path))
    scene.entity_assets = tuple(entities)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {"passive/site_pos", "passive/site_quat"}
        positions = backend._host_read_sensor("passive/site_pos")
        quaternions = backend._host_read_sensor("passive/site_quat")
        assert positions.shape == (3, 3)
        assert quaternions.shape == (3, 4)
        np.testing.assert_allclose(positions, np.tile((1.2, 0.0, 2.0), (3, 1)), atol=1e-6)
        np.testing.assert_allclose(quaternions, np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)), atol=1e-6)

        angle = 0.6
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "passive",
                        joint_positions=np.asarray([[angle]], dtype=np.float32),
                        joint_velocities=np.asarray([[0.0]], dtype=np.float32),
                    ),
                ),
            )
        )
        positions_after = backend._host_read_sensor("passive/site_pos")
        quaternions_after = backend._host_read_sensor("passive/site_quat")
        expected_position = np.asarray(
            (1.15 + 0.05 * np.cos(angle), 0.0, 2.0 - 0.05 * np.sin(angle))
        )
        expected_quaternion = np.asarray(
            (np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0), dtype=np.float32
        )
        np.testing.assert_allclose(positions_after[1], expected_position, atol=2e-6)
        np.testing.assert_allclose(quaternions_after[1], expected_quaternion, atol=2e-6)
        np.testing.assert_array_equal(positions_after[[0, 2]], positions[[0, 2]])
        np.testing.assert_array_equal(quaternions_after[[0, 2]], quaternions[[0, 2]])
    finally:
        backend.close()


def test_portable_site_motion_sensors_read_site_frame_and_selected_reset(tmp_path: Path):
    scene = _scene(tmp_path)
    entities = list(scene.entity_assets)
    entities[1] = replace(entities[1], source=_passive_with_site_motion_sensors(tmp_path))
    scene.entity_assets = tuple(entities)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {"passive/site_vel", "passive/site_gyro"}
        layout = backend.get_scene_layout()
        passive = layout.get_entity("passive")
        site_id = int(backend.get_site_ids(("passive/child_site",))[0])
        site_dofs = np.concatenate((passive.root_qvel_indices, passive.joints[0].qvel_indices))
        root_velocity = np.asarray((0.3, -0.2, 0.15, 0.1, 0.6, -0.4), dtype=np.float32)
        joint_velocity = np.asarray([[0.8]], dtype=np.float32)
        before_linear = backend._host_read_sensor("passive/site_vel").copy()
        before_angular = backend._host_read_sensor("passive/site_gyro").copy()

        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "passive",
                        root_velocity=root_velocity[None, :],
                        joint_velocities=joint_velocity,
                    ),
                ),
            )
        )
        jacp, jacr = backend.get_site_jacobian_w(site_id, site_dofs)
        qvel = np.concatenate((root_velocity, joint_velocity[0]))
        world_linear = jacp[1] @ qvel
        world_angular = jacr[1] @ qvel
        # The MJCF quat is a 180-degree rotation about X, so Motrix' local sensor
        # frame differs from the public world Jacobian by diag(1, -1, -1).
        site_frame_linear = np.asarray((world_linear[0], -world_linear[1], -world_linear[2]))
        site_frame_angular = np.asarray((world_angular[0], -world_angular[1], -world_angular[2]))
        np.testing.assert_allclose(
            backend._host_read_sensor("passive/site_vel")[1],
            site_frame_linear,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            backend._host_read_sensor("passive/site_gyro")[1],
            site_frame_angular,
            atol=2e-6,
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("passive/site_vel")[[0, 2]], before_linear[[0, 2]]
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("passive/site_gyro")[[0, 2]], before_angular[[0, 2]]
        )
    finally:
        backend.close()


def test_cross_entity_frame_sensor_fragment_reads_and_selected_reset(tmp_path: Path):
    scene = _scene(tmp_path)
    scene.fragment_files = (str(_frame_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base", add_body_sensors=True)
    try:
        assert {"cross_pos", "cross_quat"} <= set(backend._sensor_names)
        cross_pos = backend._host_read_sensor("cross_pos")
        cross_quat = backend._host_read_sensor("cross_quat")
        np.testing.assert_allclose(
            cross_pos,
            np.tile((1.15, 0.0, 2.0), (3, 1)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            cross_quat,
            np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)),
            atol=1e-6,
        )
        batch = backend._host_read_sensor_batch(("cross_quat", "cross_pos"))
        np.testing.assert_array_equal(batch, np.concatenate((cross_quat, cross_pos), axis=1))

        robot_pos_before = backend._host_read_sensor("track_pos_b_robot/base").copy()
        pose = np.asarray([(2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0)], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (EntityStatePatch("passive", root_pose=pose),),
            )
        )
        cross_pos_after = backend._host_read_sensor("cross_pos")
        np.testing.assert_allclose(
            cross_pos_after[[0, 2]],
            np.tile((1.15, 0.0, 2.0), (2, 1)),
            atol=1e-6,
        )
        np.testing.assert_allclose(cross_pos_after[1], (2.15, 0.0, 2.0), atol=1e-6)
        np.testing.assert_array_equal(
            backend._host_read_sensor("track_pos_b_robot/base"), robot_pos_before
        )
    finally:
        backend.close()


def test_cross_entity_body_motion_sensor_fragment_reads_assignment_rows(tmp_path: Path):
    scene = _scene(tmp_path)
    scene.fragment_files = (
        str(_frame_sensor_fragment(tmp_path, body_name="object/base", motion=True)),
    )
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base")
    try:
        assert {"cross_linvel", "cross_angvel"} <= set(backend._sensor_names)
        before_linear = backend._host_read_sensor("cross_linvel").copy()
        before_angular = backend._host_read_sensor("cross_angvel").copy()
        np.testing.assert_allclose(before_linear, 0.0, atol=2e-6)
        np.testing.assert_allclose(before_angular, 0.0, atol=2e-6)

        root_pose = np.asarray(
            [(2.1, -0.1, 2.05, 0.70710678, 0.0, 0.70710678, 0.0)],
            dtype=np.float32,
        )
        root_velocity = np.asarray([(0.4, -0.3, 0.2, 0.1, 0.2, -0.1)], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "object",
                        root_pose=root_pose,
                        root_velocity=root_velocity,
                    ),
                ),
            )
        )

        layout = backend.get_scene_layout()
        object_body_id = int(layout.get_entity("object").body_ids[0])
        _, link_quat, link_linear, link_angular = backend._host_get_body_state_w(
            np.asarray((object_body_id,), dtype=np.intp)
        )
        offset_world = _rotate_wxyz(link_quat[1, 0], backend.get_body_ipos()[object_body_id])
        expected_linear = link_linear[1, 0] + np.cross(link_angular[1, 0], offset_world)
        expected_angular = link_angular[1, 0]
        np.testing.assert_allclose(
            backend._host_read_sensor("cross_linvel")[1], expected_linear, atol=2e-6
        )
        np.testing.assert_allclose(
            backend._host_read_sensor("cross_angvel")[1], expected_angular, atol=2e-6
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("cross_linvel")[[0, 2]], before_linear[[0, 2]]
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("cross_angvel")[[0, 2]], before_angular[[0, 2]]
        )
    finally:
        backend.close()


def test_cross_entity_site_sensor_fragment_reads_and_selected_reset(tmp_path: Path):
    scene = _scene(tmp_path)
    scene.fragment_files = (str(_site_frame_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {"cross_site_pos", "cross_site_quat"}
        positions = backend._host_read_sensor("cross_site_pos")
        quaternions = backend._host_read_sensor("cross_site_quat")
        np.testing.assert_allclose(
            positions,
            np.tile((1.2, 0.0, 2.0), (3, 1)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            quaternions,
            np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)),
            atol=1e-6,
        )

        angle = 0.6
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "passive",
                        joint_positions=np.asarray([[angle]], dtype=np.float32),
                        joint_velocities=np.asarray([[0.0]], dtype=np.float32),
                    ),
                ),
            )
        )
        positions_after = backend._host_read_sensor("cross_site_pos")
        quaternions_after = backend._host_read_sensor("cross_site_quat")
        expected_position = np.asarray(
            (1.15 + 0.05 * np.cos(angle), 0.0, 2.0 - 0.05 * np.sin(angle))
        )
        expected_quaternion = np.asarray(
            (np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0), dtype=np.float32
        )
        np.testing.assert_allclose(positions_after[1], expected_position, atol=2e-6)
        np.testing.assert_allclose(quaternions_after[1], expected_quaternion, atol=2e-6)
        np.testing.assert_array_equal(positions_after[[0, 2]], positions[[0, 2]])
        np.testing.assert_array_equal(quaternions_after[[0, 2]], quaternions[[0, 2]])
    finally:
        backend.close()


def test_cross_entity_site_motion_sensor_fragment_reads_world_frame(tmp_path: Path):
    scene = _scene(tmp_path)
    entities = list(scene.entity_assets)
    entities[1] = replace(entities[1], source=_passive_with_rotated_site(tmp_path))
    scene.entity_assets = tuple(entities)
    scene.fragment_files = (str(_site_frame_sensor_fragment(tmp_path, motion=True)),)
    backend = MotrixBackend(scene, 3, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {
            "cross_site_pos",
            "cross_site_quat",
            "cross_site_linvel",
            "cross_site_angvel",
        }
        before_linear = backend._host_read_sensor("cross_site_linvel").copy()
        before_angular = backend._host_read_sensor("cross_site_angvel").copy()
        np.testing.assert_allclose(before_linear, 0.0, atol=2e-6)
        np.testing.assert_allclose(before_angular, 0.0, atol=2e-6)

        root_pose = np.asarray(
            [(1.2, -0.1, 2.05, 0.70710678, 0.0, 0.70710678, 0.0)],
            dtype=np.float32,
        )
        root_velocity = np.asarray([(0.4, -0.3, 0.2, 0.1, 0.2, -0.1)], dtype=np.float32)
        joint_velocity = np.asarray([[0.8]], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (1,),
                (
                    EntityStatePatch(
                        "passive",
                        root_pose=root_pose,
                        root_velocity=root_velocity,
                        joint_velocities=joint_velocity,
                    ),
                ),
            )
        )
        layout = backend.get_scene_layout()
        passive = layout.get_entity("passive")
        site_id = int(backend.get_site_ids(("passive/child_site",))[0])
        site_dofs = np.concatenate((passive.root_qvel_indices, passive.joints[0].qvel_indices))
        jacp, jacr = backend.get_site_jacobian_w(site_id, site_dofs)
        qvel = backend._portable_state_qvel()[1, site_dofs]
        expected_linear = jacp[1] @ qvel
        expected_angular = jacr[1] @ qvel
        np.testing.assert_allclose(
            backend._host_read_sensor("cross_site_linvel")[1],
            expected_linear,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            backend._host_read_sensor("cross_site_angvel")[1],
            expected_angular,
            atol=2e-6,
        )
        rows = np.asarray((2, 1, 0), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("cross_site_linvel", rows),
            backend._host_read_sensor("cross_site_linvel")[rows],
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("cross_site_linvel")[[0, 2]],
            before_linear[[0, 2]],
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor("cross_site_angvel")[[0, 2]],
            before_angular[[0, 2]],
        )
    finally:
        backend.close()


def test_contact_sensor_fragments_read_native_force_and_found(tmp_path: Path):
    scene = _scene(tmp_path)
    scene.fragment_files = (str(_contact_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 2, 0.002, base_name="robot/base")
    try:
        assert set(backend._sensor_names) == {"object_table_force", "object_table_found"}
        pose = np.asarray([(0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0)] * 2, dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (0, 1),
                (EntityStatePatch("object", root_pose=pose),),
            )
        )
        backend._host_step(np.zeros((2, 1), dtype=np.float32), nsteps=2)
        found = backend._host_read_sensor("object_table_found")
        force = backend._host_read_sensor("object_table_force")
        assert found.shape == (2, 1)
        assert force.shape == (2, 3)
        np.testing.assert_allclose(found, 1.0, atol=0)
        assert np.all(np.isfinite(force))
        assert np.any(np.abs(force) > 0.0)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("object_table_found", np.asarray((1, 0))),
            found[[1, 0]],
        )
    finally:
        backend.close()


def test_fixed_variant_tracking_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base", add_body_sensors=True)
    try:
        values = backend._host_read_sensor("track_pos_b_passive/child")
        np.testing.assert_allclose(
            values[:, 0],
            [1.2, 1.2, 1.15, 1.2, 1.15],
            atol=1e-6,
        )
        batch = backend._host_read_sensor_batch(
            ("track_pos_b_passive/child", "track_quat_b_passive/child")
        )
        assert batch.shape == (5, 7)
        assert all(len(runtime.sensor_names) == 12 for runtime in backend._portable_runtimes)
        assert all(
            runtime.sensor_names == backend._portable_runtimes[0].sensor_names
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_cross_entity_frame_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    scene.fragment_files = (str(_frame_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base", add_body_sensors=True)
    try:
        positions = backend._host_read_sensor("cross_pos")
        quaternions = backend._host_read_sensor("cross_quat")
        np.testing.assert_allclose(positions[:, 0], [1.2, 1.2, 1.15, 1.2, 1.15], atol=1e-6)
        np.testing.assert_allclose(
            quaternions,
            np.tile((1.0, 0.0, 0.0, 0.0), (5, 1)),
            atol=1e-6,
        )
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("cross_pos", rows), positions[rows]
        )
        assert all(len(runtime.sensor_names) == 14 for runtime in backend._portable_runtimes)
        assert all(
            runtime.sensor_names == backend._portable_runtimes[0].sensor_names
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_cross_entity_site_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    scene.fragment_files = (str(_site_frame_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        positions = backend._host_read_sensor("cross_site_pos")
        quaternions = backend._host_read_sensor("cross_site_quat")
        np.testing.assert_allclose(positions[:, 0], [1.25, 1.25, 1.2, 1.25, 1.2], atol=1e-6)
        np.testing.assert_allclose(
            quaternions,
            np.tile((1.0, 0.0, 0.0, 0.0), (5, 1)),
            atol=1e-6,
        )
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("cross_site_pos", rows), positions[rows]
        )
        assert all(
            runtime.sensor_names == ("cross_site_pos", "cross_site_quat")
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_cross_entity_site_motion_sensors_gather_by_assignment(
    tmp_path: Path,
):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive_entity = replace(
        passive_entity, source=_passive_with_rotated_site(tmp_path / "variant-motion")
    )
    scene.entity_assets = tuple(
        passive_entity if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (
                passive_entity.source,
                _heavy_passive_with_rotated_site(tmp_path / "variant-motion"),
            ),
        ),
    )
    scene.fragment_files = (str(_site_frame_sensor_fragment(tmp_path, motion=True)),)
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        layout = backend.get_scene_layout()
        passive = layout.get_entity("passive")
        site_id = int(backend.get_site_ids(("passive/child_site",))[0])
        site_dofs = np.concatenate((passive.root_qvel_indices, passive.joints[0].qvel_indices))
        root_velocity = np.tile(
            np.asarray((0.25, -0.1, 0.2, -0.2, 0.5, 0.3), dtype=np.float32), (5, 1)
        )
        joint_velocity = np.asarray([[0.1], [0.3], [0.5], [0.7], [0.9]], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                tuple(range(5)),
                (
                    EntityStatePatch(
                        "passive",
                        root_velocity=root_velocity,
                        joint_velocities=joint_velocity,
                    ),
                ),
            )
        )
        jacp, jacr = backend.get_site_jacobian_w(site_id, site_dofs)
        state_qvel = backend._portable_state_qvel()
        linear = backend._host_read_sensor("cross_site_linvel")
        angular = backend._host_read_sensor("cross_site_angvel")
        assert linear.shape == angular.shape == (5, 3)
        for row in range(5):
            qvel = state_qvel[row, site_dofs]
            np.testing.assert_allclose(linear[row], jacp[row] @ qvel, atol=2e-6)
            np.testing.assert_allclose(angular[row], jacr[row] @ qvel, atol=2e-6)
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("cross_site_linvel", rows), linear[rows]
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("cross_site_angvel", rows), angular[rows]
        )
        assert all(
            runtime.sensor_names
            == ("cross_site_pos", "cross_site_quat", "cross_site_linvel", "cross_site_angvel")
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_site_motion_fragment_rejects_site_identity_drift(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive_entity = replace(
        passive_entity, source=_passive_with_rotated_site(tmp_path / "variant-drift")
    )
    scene.entity_assets = tuple(
        passive_entity if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (
                passive_entity.source,
                _heavy_passive_with_rotated_site(tmp_path / "variant-drift", drift=True),
            ),
        ),
    )
    scene.fragment_files = (str(_site_frame_sensor_fragment(tmp_path, motion=True)),)
    with pytest.raises(RuntimeError, match="site.*identity differs"):
        MotrixBackend(scene, 5, 0.002, base_name="robot/base")


def test_fixed_variant_contact_sensors_preserve_identity_and_rows(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    scene.fragment_files = (str(_contact_sensor_fragment(tmp_path)),)
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        assert all(
            runtime.sensor_names == ("object_table_force", "object_table_found")
            for runtime in backend._portable_runtimes
        )
        pose = np.asarray([(0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0)] * 5, dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                tuple(range(5)),
                (EntityStatePatch("object", root_pose=pose),),
            )
        )
        backend._host_step(np.zeros((5, 1), dtype=np.float32), nsteps=2)
        np.testing.assert_allclose(backend._host_read_sensor("object_table_found"), 1.0, atol=0)
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("object_table_force", rows),
            backend._host_read_sensor("object_table_force")[rows],
        )
    finally:
        backend.close()


def test_fixed_variant_source_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive_entity = replace(
        passive_entity, source=_passive_with_source_pos(tmp_path / "variant-source")
    )
    scene.entity_assets = tuple(
        passive_entity if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (
                passive_entity.source,
                _heavy_passive_with_source_sensor(tmp_path / "variant-source"),
            ),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base", add_body_sensors=True)
    try:
        values = backend._host_read_sensor("passive/source_pos")
        assert values.shape == (5, 3)
        np.testing.assert_allclose(values[:, 0], [1.2, 1.2, 1.15, 1.2, 1.15], atol=1e-6)
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("passive/source_pos", rows), values[rows]
        )
        assert all(len(runtime.sensor_names) == 13 for runtime in backend._portable_runtimes)
        assert all(
            runtime.sensor_names == backend._portable_runtimes[0].sensor_names
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_site_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive_entity = replace(
        passive_entity, source=_passive_with_site_sensors(tmp_path / "variant-source")
    )
    scene.entity_assets = tuple(
        passive_entity if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (
                passive_entity.source,
                _heavy_passive_with_site_sensors(tmp_path / "variant-source"),
            ),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        positions = backend._host_read_sensor("passive/site_pos")
        assert positions.shape == (5, 3)
        np.testing.assert_allclose(positions[:, 0], [1.25, 1.25, 1.2, 1.25, 1.2], atol=1e-6)
        quaternions = backend._host_read_sensor("passive/site_quat")
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("passive/site_pos", rows), positions[rows]
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("passive/site_quat", rows), quaternions[rows]
        )
        assert all(
            runtime.sensor_names == ("passive/site_pos", "passive/site_quat")
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variant_site_motion_sensors_gather_by_assignment(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive_entity = replace(
        passive_entity,
        source=_passive_with_site_motion_sensors(tmp_path / "variant-motion"),
    )
    scene.entity_assets = tuple(
        passive_entity if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (
                passive_entity.source,
                _heavy_passive_with_site_motion_sensors(tmp_path / "variant-motion"),
            ),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        layout = backend.get_scene_layout()
        passive = layout.get_entity("passive")
        site_id = int(backend.get_site_ids(("passive/child_site",))[0])
        site_dofs = np.concatenate((passive.root_qvel_indices, passive.joints[0].qvel_indices))
        root_velocity = np.tile(
            np.asarray((0.25, -0.1, 0.2, -0.2, 0.5, 0.3), dtype=np.float32), (5, 1)
        )
        joint_velocity = np.asarray([[0.1], [0.3], [0.5], [0.7], [0.9]], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                tuple(range(5)),
                (
                    EntityStatePatch(
                        "passive",
                        root_velocity=root_velocity,
                        joint_velocities=joint_velocity,
                    ),
                ),
            )
        )
        jacp, jacr = backend.get_site_jacobian_w(site_id, site_dofs)
        linear = backend._host_read_sensor("passive/site_vel")
        angular = backend._host_read_sensor("passive/site_gyro")
        assert linear.shape == angular.shape == (5, 3)
        for row in range(5):
            qvel = np.concatenate((root_velocity[row], joint_velocity[row]))
            world_linear = jacp[row] @ qvel
            world_angular = jacr[row] @ qvel
            np.testing.assert_allclose(
                linear[row],
                (world_linear[0], -world_linear[1], -world_linear[2]),
                atol=2e-6,
            )
            np.testing.assert_allclose(
                angular[row],
                (world_angular[0], -world_angular[1], -world_angular[2]),
                atol=2e-6,
            )
        rows = np.asarray((4, 0, 2), dtype=np.intp)
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("passive/site_vel", rows), linear[rows]
        )
        np.testing.assert_array_equal(
            backend._host_read_sensor_rows("passive/site_gyro", rows), angular[rows]
        )
        assert all(
            runtime.sensor_names == ("passive/site_vel", "passive/site_gyro")
            for runtime in backend._portable_runtimes
        )
    finally:
        backend.close()


def test_fixed_variants_preserve_public_layout_and_native_identity(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    composed_path = Path(backend.get_scene_model_file())
    try:
        layout = backend.get_scene_layout()
        assert (layout.nq, layout.nv, layout.nu, layout.nbody, layout.ngeom) == (
            16,
            14,
            1,
            7,
            6,
        )
        assert tuple(backend._portable_variant_assignment) == (1, 1, 0, 1, 0)
        assert backend.get_dr_capabilities().supports_fixed_variants
        assert backend.get_dr_capabilities().supported_fixed_variant_layouts == frozenset(
            {FixedVariantLayout.SAME_LAYOUT}
        )
        site_id = int(backend.get_site_ids(("passive/child_site",))[0])
        passive_dof = int(layout.get_entity("passive").qvel_indices[-1])
        angles = np.asarray((0.0, np.pi / 2, np.pi, -np.pi / 2, 0.3), dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                tuple(range(5)),
                (EntityStatePatch("passive", joint_positions=angles[:, None]),),
            )
        )
        jacp, jacr = backend.get_site_jacobian_w(site_id, np.asarray((passive_dof,), dtype=np.intp))
        assert jacp.shape == jacr.shape == (5, 3, 1)
        expected_jacp = np.zeros((5, 3), dtype=np.float32)
        expected_jacp[:, 0] = -0.05 * np.sin(angles)
        expected_jacp[:, 2] = -0.05 * np.cos(angles)
        np.testing.assert_allclose(jacp[:, :, 0], expected_jacp, atol=2e-6)
        np.testing.assert_allclose(jacr[:, 1, 0], 1.0, atol=1e-6)
        np.testing.assert_allclose(np.delete(jacr, 1, axis=1), 0.0, atol=1e-6)
        with pytest.raises(ValueError, match="is not present in site Jacobian"):
            backend.get_site_jacobian_w(site_id, np.asarray((0,), dtype=np.intp))
        with pytest.raises(NotImplementedError, match="fixed-variant scenes yet"):
            backend.bind_renderer()
        with pytest.raises(NotImplementedError, match="fixed-variant scenes yet"):
            backend.run_playback(env=None, initialize=None, step=None, num_steps=1)

        passive_body = layout.get_entity("passive").body_ids[0]
        passive_geom_id = layout.get_geom_ids(("passive/base_geom",))[0]
        np.testing.assert_allclose(
            backend.get_body_mass()[:, passive_body],
            [1.7, 1.7, 0.7, 1.7, 0.7],
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            backend.get_body_ipos(np.arange(5))[:, passive_body, 0],
            [-0.04, -0.04, 0.0, -0.04, 0.0],
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            backend._portable_variant_geom_sizes[:, passive_geom_id, 0],
            [0.06, 0.12],
            rtol=2e-7,
        )
        controls = np.asarray([[0.1], [0.2], [0.3], [0.4], [0.5]], dtype=np.float32)
        backend._host_step(controls, nsteps=2)
        before = {
            name: {
                field: np.asarray(values).copy()
                for field, values in backend.get_entity_state(name).items()
            }
            for name in backend.get_entity_names()
        }
        physics_before = backend.get_physics_state().copy()
        rows = np.asarray((0, 3), dtype=np.intp)
        pose = np.asarray(
            [(2.4, 0.2, 2.3, 0.5, 0.5, 0.5, 0.5), (2.6, -0.2, 2.2, 0, 0, 1, 0)],
            dtype=np.float32,
        )
        velocity = np.asarray(
            [(0.3, -0.1, 0.2, 0.1, 0.2, -0.3), (-0.2, 0.1, 0.1, 0.2, -0.1, 0.4)],
            dtype=np.float32,
        )
        backend.reset_entities(
            SceneResetRequest(
                tuple(rows.tolist()),
                (EntityStatePatch("object", root_pose=pose, root_velocity=velocity),),
            )
        )
        object_state = backend.get_entity_state("object")
        np.testing.assert_allclose(object_state["root_pose"][rows], pose, atol=1e-6)
        np.testing.assert_allclose(object_state["root_velocity"][rows], velocity, atol=1e-5)
        for name in ("robot", "passive", "table"):
            for field, values in before[name].items():
                np.testing.assert_array_equal(
                    np.asarray(backend.get_entity_state(name)[field]), values
                )
        untouched = np.asarray((1, 2, 4), dtype=np.intp)
        np.testing.assert_array_equal(
            backend.get_physics_state()[untouched], physics_before[untouched]
        )
        for runtime in backend._portable_runtimes:
            if runtime.variant == 1:
                np.testing.assert_array_equal(runtime.data.actuator_ctrls, controls[runtime.rows])

        passive_child_body = layout.get_entity("passive").body_ids[1]
        joint_velocity_before = backend.get_entity_state("passive")["joint_velocities"][:, 0].copy()
        # Motrix does not expose inertia readback. Equal joint torques on the
        # scalar child verify distinct effective native inertia identity.
        for runtime in backend._portable_runtimes:
            passive_link = runtime.binding.links_by_id[
                int(runtime.binding.public_to_native_body[passive_child_body])
            ]
            torque = np.zeros((runtime.rows.size, 3), dtype=np.float32)
            torque[:, 1] = 8.0
            passive_link.add_external_torque(runtime.data, np.ascontiguousarray(torque), local=True)
        for runtime in backend._portable_runtimes:
            runtime.model.step(runtime.data)
        backend._refresh_link_pose_cache()
        backend._invalidate_link_velocity_cache()
        joint_velocity_after = backend.get_entity_state("passive")["joint_velocities"][:, 0]
        delta = joint_velocity_after - joint_velocity_before
        assert delta[2] > delta[0] * 2
        assert np.all(np.isfinite(delta))
    finally:
        backend.close()

    assert not composed_path.exists()


def test_fixed_variants_selected_reset_randomization_mass(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="passive/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert capabilities.supported_reset_terms == frozenset(
            {
                "body_mass",
                "base_mass_delta",
                "body_ipos",
                "base_com_offset",
                "dof_armature",
                "dof_frictionloss",
                "geom_friction",
                "gravity",
            }
        )
        default_mass = backend.get_reset_term_default("body_mass")
        default_base_delta = backend.get_reset_term_default("base_mass_delta")
        assert default_base_delta.shape == (5,)
        np.testing.assert_array_equal(default_base_delta, np.zeros((5,)))
        with pytest.raises(NotImplementedError, match="does not support reset term"):
            backend.get_reset_term_default("kp")

        layout = backend.get_scene_layout()
        object_body_id = layout.get_entity("object").body_ids[0]
        passive_body_id = layout.get_entity("passive").body_ids[0]

        def native_body_mass(public_body_id: int) -> np.ndarray:
            values = np.empty((5,), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                native_id = int(runtime.binding.public_to_native_body[public_body_id])
                link = runtime.binding.links_by_id[native_id]
                values[runtime.rows] = np.asarray(
                    link.get_mass_override(runtime.data),
                    dtype=np.float32,
                ).reshape(-1)
            return values

        rows = np.asarray((0, 1, 2, 3), dtype=np.intp)
        requested_mass = default_mass[rows].astype(np.float32).copy()
        requested_mass[:, object_body_id] = (0.75, 0.9, 1.1, 1.9)
        requested_mass[:, passive_body_id] = (0.8, 1.8, 0.9, 2.0)
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        unmapped_mass = requested_mass.copy()
        unmapped_mass[:, 0] = 1.0
        with pytest.raises(ValueError, match="without native Motrix links"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_mass=unmapped_mass),
            )
        with pytest.raises(ValueError, match="body_mass must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_mass=requested_mass[:, :2]),
            )
        nonfinite_mass = requested_mass.copy()
        nonfinite_mass[0, object_body_id] = np.nan
        with pytest.raises(ValueError, match="body_mass must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_mass=nonfinite_mass),
            )
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(body_mass=requested_mass),
        )

        np.testing.assert_allclose(
            native_body_mass(object_body_id),
            (0.75, 0.9, 1.1, 1.9, 0.5),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_mass(passive_body_id),
            (0.8, 1.8, 0.9, 2.0, 0.7),
            rtol=2e-6,
            atol=1e-7,
        )

        upward_force = np.zeros((5, 1, 3), dtype=np.float32)
        upward_force[:, 0, 2] = 8.0
        backend.apply_body_force(np.asarray((passive_body_id,), dtype=np.int32), upward_force)
        backend._host_step(np.zeros((5, 1), dtype=np.float32))
        vertical_velocity = backend.get_entity_state("passive")["root_velocity"][:, 2]
        assert (
            vertical_velocity[4]
            > vertical_velocity[2]
            > vertical_velocity[0]
            > vertical_velocity[1]
            > vertical_velocity[3]
        )

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        later_rows = np.asarray((1, 4), dtype=np.intp)
        backend._host_set_state(
            later_rows,
            qpos[later_rows],
            qvel[later_rows],
            randomization=_reset_payload(
                base_mass_delta=np.asarray((0.25, -0.4), dtype=np.float32)
            ),
        )
        np.testing.assert_allclose(
            native_body_mass(passive_body_id),
            (0.8, 1.95, 0.9, 2.0, 0.3),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_mass(object_body_id),
            (0.75, 0.5, 1.1, 1.9, 0.5),
            rtol=2e-6,
            atol=1e-7,
        )
        # Reset-term defaults track committed randomization: mapped columns
        # read back the live overrides, unmapped columns keep defaults, and
        # delta-term baselines stay zero.
        live_mass = backend.get_reset_term_default("body_mass")
        np.testing.assert_allclose(
            live_mass[:, object_body_id], native_body_mass(object_body_id), rtol=2e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            live_mass[:, passive_body_id], native_body_mass(passive_body_id), rtol=2e-6, atol=1e-7
        )
        np.testing.assert_array_equal(live_mass[:, 0], default_mass[:, 0])
        np.testing.assert_array_equal(
            backend.get_reset_term_default("base_mass_delta"), default_base_delta
        )

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        with pytest.raises(
            NotImplementedError,
            match="reset randomization does not support terms",
        ):
            backend._host_set_state(
                later_rows,
                qpos[later_rows],
                qvel[later_rows],
                randomization=_reset_payload(dof_damping=np.zeros((2, layout.nv))),
            )
    finally:
        backend.close()


def test_fixed_variants_selected_reset_randomization_com(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="passive/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert capabilities.supported_reset_terms == frozenset(
            {
                "body_mass",
                "base_mass_delta",
                "body_ipos",
                "base_com_offset",
                "dof_armature",
                "dof_frictionloss",
                "geom_friction",
                "gravity",
            }
        )
        default_mass = backend.get_reset_term_default("body_mass")
        default_base_mass_delta = backend.get_reset_term_default("base_mass_delta")
        default_ipos = backend.get_reset_term_default("body_ipos")
        default_base_com = backend.get_reset_term_default("base_com_offset")
        assert default_ipos.shape == (5, backend.get_scene_layout().nbody, 3)
        assert default_base_com.shape == (5, 3)
        assert not default_ipos.flags.writeable
        assert not default_base_com.flags.writeable
        np.testing.assert_array_equal(default_base_com, np.zeros((5, 3)))

        layout = backend.get_scene_layout()
        passive_body_id = layout.get_entity("passive").body_ids[0]
        passive_child_body_id = layout.get_entity("passive").body_ids[1]
        object_body_id = layout.get_entity("object").body_ids[0]

        def native_body_ipos(public_body_id: int) -> np.ndarray:
            values = np.empty((5, 3), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                native_id = int(runtime.binding.public_to_native_body[public_body_id])
                link = runtime.binding.links_by_id[native_id]
                values[runtime.rows] = np.asarray(
                    link.get_center_of_mass_override(runtime.data),
                    dtype=np.float32,
                ).reshape(-1, 3)
            return values

        def native_body_mass(public_body_id: int) -> np.ndarray:
            values = np.empty((5,), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                native_id = int(runtime.binding.public_to_native_body[public_body_id])
                link = runtime.binding.links_by_id[native_id]
                values[runtime.rows] = np.asarray(
                    link.get_mass_override(runtime.data),
                    dtype=np.float32,
                ).reshape(-1)
            return values

        rows = np.asarray((0, 1, 2, 3), dtype=np.intp)
        requested_mass = default_mass[rows].astype(np.float32).copy()
        requested_mass[:, passive_body_id] = (0.8, 1.8, 0.9, 2.0)
        requested_mass[:, object_body_id] = (0.75, 0.9, 1.1, 1.9)
        requested_ipos = default_ipos[rows].astype(np.float32).copy()
        requested_ipos[:, passive_body_id, 0] = (0.08, -0.12, 0.06, 0.02)
        requested_ipos[:, object_body_id, 0] = (0.03, -0.02, 0.04, 0.06)
        requested_ipos[0, passive_child_body_id, 1] = 0.05

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        unmapped_ipos = requested_ipos.copy()
        unmapped_ipos[:, 0, 0] = 0.1
        with pytest.raises(ValueError, match="without native Motrix links"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_ipos=unmapped_ipos),
            )
        with pytest.raises(ValueError, match="body_ipos must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_ipos=requested_ipos[:, :2, :]),
            )
        nonfinite_ipos = requested_ipos.copy()
        nonfinite_ipos[0, object_body_id, 0] = np.nan
        with pytest.raises(ValueError, match="body_ipos must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(body_ipos=nonfinite_ipos),
            )
        np.testing.assert_array_equal(
            native_body_ipos(passive_body_id), default_ipos[:, passive_body_id]
        )
        np.testing.assert_array_equal(
            native_body_mass(passive_body_id), default_mass[:, passive_body_id]
        )

        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(
                body_mass=requested_mass,
                body_ipos=requested_ipos,
            ),
        )
        np.testing.assert_allclose(
            native_body_ipos(passive_body_id)[:, 0],
            (0.08, -0.12, 0.06, 0.02, 0.0),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_ipos(object_body_id)[:, 0],
            (0.03, -0.02, 0.04, 0.06, 0.01),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_ipos(passive_child_body_id)[:, 1],
            (0.05, 0.0, 0.0, 0.0, 0.0),
            rtol=2e-6,
            atol=1e-7,
        )

        world_force = np.zeros((5, 1, 3), dtype=np.float32)
        world_force[:, 0, 2] = 2.0
        backend.apply_body_force(np.asarray((passive_body_id,), dtype=np.int32), world_force)
        backend._host_step(np.zeros((5, 1), dtype=np.float32))
        angular_velocity = backend.get_entity_state("passive")["root_velocity"][:, 4]
        assert angular_velocity[1] < angular_velocity[4] < angular_velocity[3]
        assert angular_velocity[3] < angular_velocity[2] < angular_velocity[0]

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        later_rows = np.asarray((1, 4), dtype=np.intp)
        backend._host_set_state(
            later_rows,
            qpos[later_rows],
            qvel[later_rows],
            randomization=_reset_payload(
                base_com_offset=np.asarray(((0.03, 0, 0), (-0.02, 0, 0)), dtype=np.float32)
            ),
        )
        np.testing.assert_allclose(
            native_body_ipos(passive_body_id)[:, 0],
            (0.08, -0.01, 0.06, 0.02, -0.02),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_ipos(object_body_id)[:, 0],
            (0.03, 0.01, 0.04, 0.06, 0.01),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_ipos(passive_child_body_id)[:, 1],
            (0.05, 0.0, 0.0, 0.0, 0.0),
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            native_body_mass(passive_body_id),
            (0.8, 1.8, 0.9, 2.0, 0.7),
            rtol=2e-6,
            atol=1e-7,
        )
        # Reset-term defaults track committed randomization: mapped columns
        # read back the live overrides, unmapped columns keep defaults, and
        # delta-term baselines stay zero.
        live_mass = backend.get_reset_term_default("body_mass")
        np.testing.assert_allclose(
            live_mass[:, passive_body_id], native_body_mass(passive_body_id), rtol=2e-6, atol=1e-7
        )
        np.testing.assert_array_equal(live_mass[:, 0], default_mass[:, 0])
        np.testing.assert_array_equal(
            backend.get_reset_term_default("base_mass_delta"), default_base_mass_delta
        )
        live_ipos = backend.get_reset_term_default("body_ipos")
        for body_id in (passive_body_id, passive_child_body_id, object_body_id):
            np.testing.assert_allclose(
                live_ipos[:, body_id, :], native_body_ipos(body_id), rtol=2e-6, atol=1e-7
            )
        np.testing.assert_array_equal(live_ipos[:, 0, :], default_ipos[:, 0, :])
        np.testing.assert_array_equal(
            backend.get_reset_term_default("base_com_offset"), default_base_com
        )

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        with pytest.raises(
            NotImplementedError,
            match="reset randomization does not support terms",
        ):
            backend._host_set_state(
                later_rows,
                qpos[later_rows],
                qvel[later_rows],
                randomization=_reset_payload(dof_damping=np.zeros((2, layout.nv))),
            )
    finally:
        backend.close()


def _robot_with_visual_geom(tmp_path: Path) -> ModelSourceDescriptor:
    source = _robot(tmp_path / "visual-geom")
    xml = Path(source.model_file).read_text(encoding="utf-8").replace(
        '<geom name="base_geom" type="sphere" size=".08"/>',
        '<geom name="base_geom" type="sphere" size=".08"/>'
        '<geom name="base_visual" type="sphere" size=".09" contype="0" conaffinity="0"/>',
    )
    return _write(tmp_path / "visual-geom", "robot-visual", xml)


def _scene_with_visual_geom(tmp_path: Path) -> SceneCfg:
    scene = _scene(tmp_path)
    robot = next(entity for entity in scene.entity_assets if entity.name == "robot")
    scene.entity_assets = tuple(
        replace(robot, source=_robot_with_visual_geom(tmp_path))
        if entity.name == "robot"
        else entity
        for entity in scene.entity_assets
    )
    return scene


def test_portable_selected_reset_randomization_geom_friction(tmp_path: Path):
    backend = MotrixBackend(_scene(tmp_path), 5, 0.002, base_name="robot/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert "geom_friction" in capabilities.supported_reset_terms
        default_friction = backend.get_reset_term_default("geom_friction")
        layout = backend.get_scene_layout()
        assert default_friction.shape == (5, layout.ngeom, 3)
        assert not default_friction.flags.writeable
        np.testing.assert_array_equal(
            default_friction,
            np.broadcast_to(backend.get_geom_friction(), (5, layout.ngeom, 3)),
        )

        def native_geom_friction(public_geom_id: int) -> np.ndarray:
            values = np.empty((5, 3), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                native_id = int(runtime.binding.public_to_native_geom[public_geom_id])
                geom = runtime.binding.geoms_by_id[native_id]
                values[runtime.rows] = np.asarray(
                    geom.get_friction_override(runtime.data), dtype=np.float32
                ).reshape(-1, 3)
            return values

        object_geom_id = layout.get_geom_ids(("object/object_geom",))[0]
        robot_link_geom_id = layout.get_geom_ids(("robot/link_geom",))[0]

        rows = np.asarray((0, 1, 2, 3), dtype=np.intp)
        requested = default_friction[rows].astype(np.float32).copy()
        requested[:, object_geom_id, :] = (
            (0.3, 0.1, 0.05),
            (0.9, 0.4, 0.1),
            (0.5, 0.2, 0.01),
            (1.4, 0.6, 0.2),
        )
        requested[:, robot_link_geom_id, :] = (
            (0.8, 0.3, 0.02),
            (0.7, 0.25, 0.03),
            (1.1, 0.5, 0.08),
            (0.6, 0.2, 0.01),
        )
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        with pytest.raises(ValueError, match="geom_friction must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(geom_friction=requested[:, :1, :]),
            )
        nonfinite = requested.copy()
        nonfinite[0, object_geom_id, 0] = np.nan
        with pytest.raises(ValueError, match="geom_friction must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(geom_friction=nonfinite),
            )
        negative = requested.copy()
        negative[1, object_geom_id, 1] = -0.1
        with pytest.raises(ValueError, match="geom_friction must contain only non-negative"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(geom_friction=negative),
            )
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(geom_friction=requested),
        )

        expected_object = np.concatenate(
            (requested[:, object_geom_id, :], default_friction[4:, object_geom_id, :])
        )
        expected_link = np.concatenate(
            (requested[:, robot_link_geom_id, :], default_friction[4:, robot_link_geom_id, :])
        )
        np.testing.assert_allclose(
            native_geom_friction(object_geom_id), expected_object, rtol=2e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            native_geom_friction(robot_link_geom_id), expected_link, rtol=2e-6, atol=1e-7
        )
        # Unselected columns and rows keep their construction defaults.
        np.testing.assert_array_equal(
            native_geom_friction(0), np.broadcast_to(default_friction[0, 0], (5, 3))
        )
        # Reset-term defaults track committed randomization through native readback.
        live = backend.get_reset_term_default("geom_friction")
        np.testing.assert_allclose(
            live[:, object_geom_id, :], expected_object, rtol=2e-6, atol=1e-7
        )
        np.testing.assert_array_equal(live[:, 0, :], default_friction[:, 0, :])
        np.testing.assert_array_equal(live[4, :, :], default_friction[4, :, :])
    finally:
        backend.close()


def test_portable_geom_friction_visual_only_fails_closed(tmp_path: Path):
    backend = MotrixBackend(_scene_with_visual_geom(tmp_path), 4, 0.002, base_name="robot/base")
    try:
        layout = backend.get_scene_layout()
        visual_geom_id = layout.get_geom_ids(("robot/base_visual",))[0]
        collision_geom_id = layout.get_geom_ids(("robot/base_geom",))[0]
        default_friction = backend.get_reset_term_default("geom_friction")
        assert default_friction.shape == (4, layout.ngeom, 3)

        def native_geom_friction(public_geom_id: int) -> np.ndarray:
            values = np.empty((4, 3), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                native_id = int(runtime.binding.public_to_native_geom[public_geom_id])
                geom = runtime.binding.geoms_by_id[native_id]
                values[runtime.rows] = np.asarray(
                    geom.get_friction_override(runtime.data), dtype=np.float32
                ).reshape(-1, 3)
            return values

        rows = np.asarray((0, 2), dtype=np.intp)
        requested = default_friction[rows].astype(np.float32).copy()
        requested[:, collision_geom_id, :] = ((0.4, 0.15, 0.03), (0.8, 0.35, 0.06))
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()

        visual_change = requested.copy()
        visual_change[:, visual_geom_id, 0] = 3.0
        with pytest.raises(ValueError, match="only supports collision geoms"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(geom_friction=visual_change),
            )

        # Visual-only rows keep construction defaults and the collision write lands.
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(geom_friction=requested),
        )
        np.testing.assert_allclose(
            native_geom_friction(collision_geom_id)[[0, 2]],
            requested[:, collision_geom_id, :],
            rtol=2e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(
            native_geom_friction(visual_geom_id),
            np.broadcast_to(default_friction[0, visual_geom_id], (4, 3)),
        )
    finally:
        backend.close()


def test_portable_selected_reset_randomization_gravity(tmp_path: Path):
    backend = MotrixBackend(_scene(tmp_path), 4, 0.002, base_name="robot/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert "gravity" in capabilities.supported_reset_terms
        default_gravity = backend.get_reset_term_default("gravity")
        assert default_gravity.shape == (4, 3)
        assert not default_gravity.flags.writeable
        np.testing.assert_allclose(default_gravity[0], (0.0, 0.0, -9.81), rtol=1e-6)

        def native_gravity() -> np.ndarray:
            values = np.empty((4, 3), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                values[runtime.rows] = np.asarray(
                    runtime.model.get_gravity_override(runtime.data), dtype=np.float32
                ).reshape(-1, 3)
            return values

        rows = np.asarray((0, 2), dtype=np.intp)
        requested = default_gravity[rows].astype(np.float32).copy()
        requested[:, 2] = (-8.0, -11.0)
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        with pytest.raises(ValueError, match="gravity must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(gravity=requested[:, :2]),
            )
        nonfinite = requested.copy()
        nonfinite[0, 0] = np.inf
        with pytest.raises(ValueError, match="gravity must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(gravity=nonfinite),
            )
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(gravity=requested),
        )
        expected = default_gravity[:, 2].copy()
        expected[rows] = requested[:, 2]
        np.testing.assert_allclose(native_gravity()[:, 2], expected, rtol=2e-6, atol=1e-7)
        live = backend.get_reset_term_default("gravity")
        np.testing.assert_allclose(live[:, 2], expected, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(live[[1, 3]], default_gravity[[1, 3]], rtol=0.0, atol=0.0)
    finally:
        backend.close()


def _robot_position(tmp_path: Path) -> ModelSourceDescriptor:
    xml = Path(_robot(tmp_path / "position").model_file).read_text(encoding="utf-8")
    xml = xml.replace(
        '<motor name="drive" joint="drive"/>',
        '<position name="drive" joint="drive" kp="12" kv="1.5"/>',
    )
    return _write(tmp_path / "position", "robot-position", xml)


def test_portable_selected_reset_randomization_actuator_gains(tmp_path: Path):
    scene = _scene(tmp_path)
    scene.entity_assets = tuple(
        replace(entity, source=_robot_position(tmp_path))
        if entity.name == "robot"
        else entity
        for entity in scene.entity_assets
    )
    backend = MotrixBackend(scene, 4, 0.002, base_name="robot/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert "kp" in capabilities.supported_reset_terms
        assert "kd" in capabilities.supported_reset_terms
        default_kp = backend.get_reset_term_default("kp")
        default_kd = backend.get_reset_term_default("kd")
        assert default_kp.shape == (4, 1)
        assert default_kd.shape == (4, 1)
        assert not default_kp.flags.writeable
        np.testing.assert_allclose(default_kp, 12.0, rtol=2e-6)
        np.testing.assert_allclose(default_kd, 1.5, rtol=2e-6)

        def native_gains(getter: str) -> np.ndarray:
            values = np.empty((4, 1), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                for actuator in runtime.model.actuators:
                    values[runtime.rows, int(actuator.index)] = np.asarray(
                        getattr(actuator, getter)(runtime.data), dtype=np.float32
                    ).reshape(-1)
            return values

        rows = np.asarray((0, 2), dtype=np.intp)
        requested_kp = np.asarray(default_kp[rows], dtype=np.float32).copy()
        requested_kd = np.asarray(default_kd[rows], dtype=np.float32).copy()
        requested_kp[:, 0] = (18.0, 24.0)
        requested_kd[:, 0] = (2.0, 2.5)
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        with pytest.raises(ValueError, match="kp must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(kp=requested_kp[:, :0]),
            )
        nonfinite = requested_kd.copy()
        nonfinite[0, 0] = np.inf
        with pytest.raises(ValueError, match="kd must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(kd=nonfinite),
            )
        negative = requested_kp.copy()
        negative[0, 0] = -1.0
        with pytest.raises(ValueError, match="kp must contain only non-negative values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(kp=negative),
            )
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(kp=requested_kp, kd=requested_kd),
        )
        expected_kp = np.asarray(default_kp, dtype=np.float32).copy()
        expected_kp[rows] = requested_kp
        expected_kd = np.asarray(default_kd, dtype=np.float32).copy()
        expected_kd[rows] = requested_kd
        np.testing.assert_allclose(native_gains("get_kp_override"), expected_kp, rtol=2e-6)
        np.testing.assert_allclose(native_gains("get_kd_override"), expected_kd, rtol=2e-6)
        live_kp = backend.get_reset_term_default("kp")
        live_kd = backend.get_reset_term_default("kd")
        np.testing.assert_allclose(live_kp, expected_kp, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(live_kd, expected_kd, rtol=2e-6, atol=1e-7)
    finally:
        backend.close()


def test_fixed_variants_selected_reset_randomization_dof_properties(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="passive/base")
    try:
        layout = backend.get_scene_layout()
        defaults = {
            "dof_armature": backend.get_reset_term_default("dof_armature"),
            "dof_frictionloss": backend.get_reset_term_default("dof_frictionloss"),
        }
        for default in defaults.values():
            assert default.shape == (5, layout.nv)
            np.testing.assert_array_equal(default, np.zeros((5, layout.nv)))
            assert not default.flags.writeable

        rows = np.asarray((1, 4), dtype=np.intp)
        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        malformed = np.zeros((2, layout.nv, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="dof_armature must have shape"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(dof_armature=malformed),
            )
        negative = np.zeros((2, layout.nv), dtype=np.float32)
        negative[:, 0] = -0.1
        with pytest.raises(ValueError, match="dof_frictionloss must contain only non-negative"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(dof_frictionloss=negative),
            )
        nonfinite = np.zeros((2, layout.nv), dtype=np.float32)
        nonfinite[:, -1] = np.nan
        with pytest.raises(ValueError, match="dof_armature must contain only finite values"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(dof_armature=nonfinite),
            )
        unmapped = np.zeros((2, layout.nv), dtype=np.float32)
        passive_root_dof = layout.get_entity("passive").root_qvel_indices[0]
        unmapped[:, passive_root_dof] = 0.1
        with pytest.raises(ValueError, match="without native Motrix scalar joints"):
            backend._host_set_state(
                rows,
                qpos[rows],
                qvel[rows],
                randomization=_reset_payload(dof_armature=unmapped),
            )

        requested = {term: np.zeros((2, layout.nv), dtype=np.float32) for term in defaults}
        robot_dof = layout.get_entity("robot").qvel_indices[0]
        passive_dof = layout.get_entity("passive").qvel_indices[-1]
        requested["dof_armature"][:, robot_dof] = (0.01, 0.08)
        requested["dof_armature"][:, passive_dof] = (0.02, 0.3)
        requested["dof_frictionloss"][:, robot_dof] = 0.03
        requested["dof_frictionloss"][:, passive_dof] = 0.04
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(**requested),
        )

        expected = {term: np.zeros((5, layout.nv), dtype=np.float32) for term in defaults}
        for term in expected:
            expected[term][rows] = requested[term]
        getters = {
            "dof_armature": "get_armature_override",
            "dof_frictionloss": "get_frictionloss_override",
        }

        def native_dof_values(term: str) -> np.ndarray:
            values = np.zeros((5, layout.nv), dtype=np.float32)
            for runtime in backend._portable_runtimes:
                for public_dof, joint in runtime.binding.joints_by_public_dof.items():
                    values[runtime.rows, public_dof] = np.asarray(
                        getattr(joint, getters[term])(runtime.data), dtype=np.float32
                    ).reshape(-1)
            return values

        for term in defaults:
            np.testing.assert_allclose(
                native_dof_values(term), expected[term], rtol=2e-6, atol=1e-7
            )

        qpos = backend._portable_state_qpos()
        qvel = backend._portable_state_qvel()
        backend._host_set_state(
            rows,
            qpos[rows],
            qvel[rows],
            randomization=_reset_payload(base_mass_delta=np.zeros((2,), dtype=np.float32)),
        )
        for term in defaults:
            np.testing.assert_allclose(
                native_dof_values(term), expected[term], rtol=2e-6, atol=1e-7
            )
            # Reset-term defaults track committed randomization via live reads.
            np.testing.assert_allclose(
                backend.get_reset_term_default(term), expected[term], rtol=2e-6, atol=1e-7
            )

        passive_child_body = layout.get_entity("passive").body_ids[1]
        force = np.zeros((5, 1, 3), dtype=np.float32)
        torque = np.zeros_like(force)
        torque[:, 0, 1] = 0.05
        backend.apply_body_force(
            np.asarray((passive_child_body,), dtype=np.int32), force, torque=torque
        )
        for _ in range(10):
            backend._host_step(np.zeros((5, 1), dtype=np.float32))
        passive_velocities = backend.get_entity_state("passive")["joint_velocities"][:, 0]
        assert abs(passive_velocities[1]) > abs(passive_velocities[4]) > 0.0
    finally:
        backend.close()


def test_portable_packed_baseline_tracks_committed_writes(tmp_path: Path):
    """Portable packed-reset baselines reflect committed randomization.

    Equivalent coverage to ``assert_reset_randomization_conformance``: the
    generic helper writes every public column, which the portable unmapped-
    column guards deliberately reject, so this test writes a fully mapped DoF
    term instead and re-reads the baseline through a fresh transaction.
    """
    torch = pytest.importorskip("torch")
    backend = MotrixBackend(_scene(tmp_path), 5, 0.002, base_name="passive/base")
    try:
        layout = backend.get_scene_layout()
        term = "dof_armature"
        default = backend.get_reset_term_default(term)
        assert default.shape == (5, layout.nv)
        mapped_dofs = sorted(
            {
                public_dof
                for runtime in backend._portable_runtimes
                for public_dof in runtime.binding.joints_by_public_dof
            }
        )
        written = default[0].astype(np.float32).copy()
        written[mapped_dofs] += np.float32(0.05)

        qpos = torch.as_tensor(backend.get_default_qpos()[None], dtype=torch.float32)
        qvel = torch.as_tensor(backend.get_init_qvel()[None], dtype=torch.float32)
        rows = torch.tensor([0], dtype=torch.int64)
        backend.set_state_tensor(
            rows,
            qpos.contiguous(),
            qvel.contiguous(),
            TensorResetRandomizationPayload(
                dof_armature=torch.as_tensor(written[None], dtype=torch.float32)
            ),
        )

        transaction = backend.bind_packed_reset(device=torch.device("cpu"))
        baseline = transaction.baseline(term)
        assert baseline.shape[0] == backend.num_envs
        torch.testing.assert_close(baseline[0], torch.as_tensor(written), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            baseline[1], torch.as_tensor(default[1], dtype=torch.float32), rtol=1e-4, atol=1e-5
        )
    finally:
        backend.close()


def test_fixed_variants_map_body_forces_and_reset_scope(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert capabilities.supported_interval_terms == frozenset(
            {INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE, INTERVAL_TERM_PUSH}
        )

        passive_body = np.asarray(
            [backend.get_scene_layout().get_entity("passive").body_ids[0]], dtype=np.int32
        )
        force = np.zeros((5, 1, 3), dtype=np.float32)
        force[:, 0, 2] = 4.0
        with pytest.raises(ValueError, match="body_ids must be"):
            backend.apply_body_force(np.asarray([-1], dtype=np.int32), force[:, :1])

        backend.apply_body_force(passive_body, force)
        backend.apply_body_force(passive_body, force)
        np.testing.assert_allclose(
            backend._portable_pending_body_forces[int(passive_body[0])][:, 2], 8.0, atol=0
        )

        # Resetting an unrelated entity must not cancel passive's pending force.
        object_state = backend.get_entity_state("object")
        backend.reset_entities(
            SceneResetRequest(
                (0, 3),
                (
                    EntityStatePatch(
                        "object",
                        root_pose=object_state["root_pose"][[0, 3]].copy(),
                        root_velocity=object_state["root_velocity"][[0, 3]].copy(),
                    ),
                ),
            )
        )
        velocity_before = backend.get_entity_state("passive")["root_velocity"][:, 2].copy()
        backend._host_step(np.zeros((5, 1), dtype=np.float32))
        velocity_with_force = backend.get_entity_state("passive")["root_velocity"][:, 2]
        assert velocity_with_force[2] > 0.0
        assert velocity_with_force[4] > 0.0
        assert np.all(velocity_with_force[[0, 1, 3]] < -0.008)
        assert np.all(backend._portable_pending_body_forces[int(passive_body[0])] == 0.0)

        backend.apply_body_force(passive_body, force)
        backend.apply_body_force(passive_body, force)
        passive_state = backend.get_entity_state("passive")
        velocity_before = passive_state["root_velocity"][:, 2].copy()
        backend.reset_entities(
            SceneResetRequest(
                (2, 4),
                (
                    EntityStatePatch(
                        "passive",
                        root_pose=passive_state["root_pose"][[2, 4]].copy(),
                        root_velocity=passive_state["root_velocity"][[2, 4]].copy(),
                    ),
                ),
            )
        )
        pending = backend._portable_pending_body_forces[int(passive_body[0])]
        np.testing.assert_allclose(pending[[2, 4], 2], 0.0, atol=0)
        np.testing.assert_allclose(pending[[0, 1, 3], 2], 8.0, atol=0)

        backend._host_step(np.zeros((5, 1), dtype=np.float32))
        velocity_after_reset = backend.get_entity_state("passive")["root_velocity"][:, 2]
        delta = velocity_after_reset - velocity_before
        assert np.all(delta[[2, 4]] < np.max(delta[[0, 1, 3]]) - 0.002)
    finally:
        backend.close()


def test_portable_body_torque_maps_world_frame_and_interval_parity(tmp_path: Path):
    torch = pytest.importorskip("torch")
    backend = MotrixBackend(_scene(tmp_path), 2, 0.002, base_name="robot/base")
    try:
        capabilities = backend.get_dr_capabilities()
        assert capabilities.supported_interval_terms == frozenset(
            {INTERVAL_TERM_BODY_FORCE, INTERVAL_TERM_BODY_TORQUE, INTERVAL_TERM_PUSH}
        )

        object_state = backend.get_entity_state("object")
        pose = object_state["root_pose"].copy()
        # z/2 rotation makes world-x and local-x torque vectors distinct.
        pose[:, 3:] = (0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5))
        backend.reset_entities(
            SceneResetRequest(
                (0, 1),
                (EntityStatePatch("object", root_pose=pose),),
            )
        )
        angular_before = backend.get_entity_state("object")["root_velocity"][:, 3:].copy()

        object_body = np.asarray(
            [backend.get_scene_layout().get_entity("object").body_ids[0]], dtype=np.int32
        )
        zero_force = np.zeros((2, 1, 3), dtype=np.float32)
        direct_torque = np.zeros_like(zero_force)
        direct_torque[0, 0, 0] = 0.2
        backend.apply_body_force(object_body, zero_force, torque=direct_torque)

        interval_torque = torch.zeros((2, 1, 3))
        interval_torque[1, 0, 0] = 0.2
        backend.apply_interval_randomization(
            IntervalRandomizationPlan(
                ops=(
                    IntervalTermOp(
                        INTERVAL_TERM_BODY_TORQUE,
                        interval_torque,
                        body_ids=torch.as_tensor(object_body),
                    ),
                )
            )
        )
        pending = backend._portable_pending_body_torques[int(object_body[0])]
        np.testing.assert_allclose(pending[:, 0], 0.2, atol=0)

        backend._host_step(np.zeros((2, 1), dtype=np.float32))
        angular_after = backend.get_entity_state("object")["root_velocity"][:, 3:]
        delta = angular_after - angular_before
        assert np.all(delta[:, 0] > 0.0)
        np.testing.assert_allclose(delta[:, 1], 0.0, atol=2e-7)
        np.testing.assert_allclose(delta[0], delta[1], rtol=2e-3, atol=2e-7)
        assert np.all(backend._portable_pending_body_torques[int(object_body[0])] == 0.0)

        backend._host_step(np.zeros((2, 1), dtype=np.float32))
        np.testing.assert_allclose(
            backend.get_entity_state("object")["root_velocity"][:, 3:],
            angular_after,
            rtol=2e-5,
            atol=2e-7,
        )

        with pytest.raises(ValueError, match="body torque must have shape"):
            backend.apply_body_force(object_body, zero_force, torque=np.zeros((2, 2, 3)))
        with pytest.raises(ValueError, match="body torque contains NaN or Inf"):
            backend.apply_body_force(
                object_body, zero_force, torque=np.full_like(zero_force, np.nan)
            )
        backend._supports_external_torque = False
        with pytest.raises(NotImplementedError, match="external-torque API"):
            backend.apply_body_force(object_body, zero_force, torque=direct_torque)
    finally:
        backend.close()


def test_fixed_variant_body_torque_reset_cancellation_is_scoped(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        assert backend.get_dr_capabilities().supports_interval_term(INTERVAL_TERM_BODY_TORQUE)
        passive_body = np.asarray(
            [backend.get_scene_layout().get_entity("passive").body_ids[0]], dtype=np.int32
        )
        force = np.zeros((5, 1, 3), dtype=np.float32)
        torque = np.zeros_like(force)
        torque[:, 0, 0] = 0.15
        backend.apply_body_force(passive_body, force, torque=torque)
        backend.apply_body_force(passive_body, force, torque=torque)

        object_state = backend.get_entity_state("object")
        backend.reset_entities(
            SceneResetRequest(
                (0, 3),
                (
                    EntityStatePatch(
                        "object",
                        root_pose=object_state["root_pose"][[0, 3]].copy(),
                    ),
                ),
            )
        )
        pending = backend._portable_pending_body_torques[int(passive_body[0])]
        np.testing.assert_allclose(pending[:, 0], 0.3, atol=0)

        passive_state = backend.get_entity_state("passive")
        backend.reset_entities(
            SceneResetRequest(
                (2, 4),
                (
                    EntityStatePatch(
                        "passive",
                        root_pose=passive_state["root_pose"][[2, 4]].copy(),
                    ),
                ),
            )
        )
        np.testing.assert_allclose(pending[[2, 4], 0], 0.0, atol=0)
        np.testing.assert_allclose(pending[[0, 1, 3], 0], 0.3, atol=0)
    finally:
        backend.close()


def test_no_variant_body_force_is_consumed_by_next_step(tmp_path: Path):
    backend = MotrixBackend(_scene(tmp_path), 2, 0.002, base_name="robot/base")
    try:
        assert backend.get_dr_capabilities().supports_interval_term(INTERVAL_TERM_BODY_FORCE)
        object_body = np.asarray(
            [backend.get_scene_layout().get_entity("object").body_ids[0]], dtype=np.int32
        )
        force = np.zeros((2, 1, 3), dtype=np.float32)
        force[:, 0, 2] = 6.0
        velocity_before = backend.get_entity_state("object")["root_velocity"][:, 2].copy()

        backend.apply_body_force(object_body, force)
        backend._host_step(np.zeros((2, 1), dtype=np.float32))
        velocity_with_force = backend.get_entity_state("object")["root_velocity"][:, 2]
        assert np.all(velocity_with_force > velocity_before)
        assert np.all(backend._portable_pending_body_forces[int(object_body[0])] == 0.0)

        backend._host_step(np.zeros((2, 1), dtype=np.float32))
        velocity_after = backend.get_entity_state("object")["root_velocity"][:, 2]
        assert np.all(velocity_after < velocity_with_force)
    finally:
        backend.close()


def test_selected_default_controls_restore_only_impacted_native_rows(tmp_path: Path):
    scene = _scene(tmp_path)
    robot = next(entity for entity in scene.entity_assets if entity.name == "robot")
    passive = next(entity for entity in scene.entity_assets if entity.name == "passive")
    robot = replace(robot, source=_robot_with_control_default(tmp_path))
    scene.entity_assets = tuple(
        robot if entity.name == "robot" else entity for entity in scene.entity_assets
    )
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([1, 1, 0, 1, 0], dtype=np.int32),
            (passive.source, _heavy_passive(tmp_path)),
        ),
    )
    scene.default_keyframe_name = "home"
    backend = MotrixBackend(scene, 5, 0.002, base_name="robot/base")
    try:
        robot = backend.get_scene_layout().get_entity("robot")
        qpos_indices = np.asarray(robot.joints[0].qpos_indices, dtype=np.intp)
        qvel_indices = np.asarray(robot.joints[0].qvel_indices, dtype=np.intp)
        for runtime in backend._portable_runtimes:
            key = next(key for key in runtime.model.keyframes if str(key.name) == "home")
            np.testing.assert_allclose(key.ctrl, [0.8], atol=0)
            np.testing.assert_allclose(key.dof_pos[qpos_indices], [0.45], atol=0)
            np.testing.assert_allclose(key.dof_vel[qvel_indices], [1.2], atol=0)
            np.testing.assert_allclose(
                runtime.data.dof_pos[:, qpos_indices], [[0.45]] * len(runtime.rows), atol=0
            )
            np.testing.assert_allclose(
                runtime.data.dof_vel[:, qvel_indices], [[1.2]] * len(runtime.rows), atol=0
            )
        np.testing.assert_allclose(backend._portable_default_controls(), [[0.4]] * 5)
        np.testing.assert_allclose(backend.get_keyframe_qpos("home")[:, qpos_indices], 0.45)
        np.testing.assert_allclose(backend.get_default_qpos()[qpos_indices], 0.45)
        np.testing.assert_allclose(backend.get_init_qvel()[qvel_indices], 1.2)
        default_robot = backend.get_entity_default_state("robot", env_ids=(0, 4))
        np.testing.assert_allclose(default_robot["joint_positions"], [[0.45], [0.45]])
        np.testing.assert_allclose(default_robot["joint_velocities"], [[1.2], [1.2]])

        controls = np.asarray([[0.1], [0.2], [0.3], [0.4], [0.5]], dtype=np.float32)
        backend._host_step(controls, nsteps=2)
        backend.reset_entities(
            SceneResetRequest(
                (0, 3),
                (
                    EntityStatePatch(
                        "robot",
                        joint_positions=np.asarray([[0.4], [0.4]], dtype=np.float32),
                    ),
                ),
                restore_default_controls=True,
            )
        )
        np.testing.assert_allclose(
            backend._portable_current_controls(),
            [[0.4], [0.2], [0.3], [0.4], [0.5]],
            atol=0,
        )

        pose = np.asarray([(2.4, 0.2, 2.2, 1, 0, 0, 0)], dtype=np.float32)
        velocity = np.asarray([(0.2, 0, 0, 0, 0, 0)], dtype=np.float32)
        backend.reset_entities(
            SceneResetRequest(
                (4,),
                (EntityStatePatch("object", root_pose=pose, root_velocity=velocity),),
                restore_default_controls=True,
            )
        )
        np.testing.assert_allclose(
            backend._portable_current_controls(),
            [[0.4], [0.2], [0.3], [0.4], [0.5]],
            atol=0,
        )

        unrelated_qpos_before = backend._portable_state_qpos()[1, qpos_indices].copy()
        unrelated_qvel_before = backend._portable_state_qvel()[1, qvel_indices].copy()
        backend._host_reset((0, 4))
        np.testing.assert_allclose(
            backend._portable_current_controls(),
            [[0.4], [0.2], [0.3], [0.4], [0.4]],
            atol=0,
        )
        state_qpos = backend._portable_state_qpos()
        state_qvel = backend._portable_state_qvel()
        np.testing.assert_allclose(state_qpos[[0, 4]][:, qpos_indices], [[0.45], [0.45]])
        np.testing.assert_allclose(state_qpos[1, qpos_indices], unrelated_qpos_before)
        np.testing.assert_allclose(state_qvel[[0, 4]][:, qvel_indices], [[1.2], [1.2]])
        np.testing.assert_allclose(state_qvel[1, qvel_indices], unrelated_qvel_before)
        default_object = backend.get_entity_default_state("object", env_ids=(4,))
        np.testing.assert_allclose(
            backend.get_entity_state("object")["root_pose"][4],
            default_object["root_pose"][0],
        )

        backend._host_step(backend._portable_current_controls())
        assert backend.get_entity_state("object")["root_pose"][4, :3].tolist() != pose[0].tolist()
    finally:
        backend.close()


def test_portable_actuator_activation_state_fails_closed(tmp_path: Path):
    scene = _scene(tmp_path)
    robot = next(entity for entity in scene.entity_assets if entity.name == "robot")
    robot = replace(robot, source=_robot_with_activation_default(tmp_path))
    scene.entity_assets = tuple(
        robot if entity.name == "robot" else entity for entity in scene.entity_assets
    )
    scene.default_keyframe_name = "home"
    with pytest.raises(NotImplementedError, match="actuator activation state"):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")


def test_uniform_public_layout_without_mesh_slots_uses_one_shared_runtime(tmp_path: Path):
    scene = _scene(tmp_path)
    object_entity = next(entity for entity in scene.entity_assets if entity.name == "object")
    scene.entity_variant = EntityVariantBinding(
        "object",
        FixedVariantPlan(
            np.array([0, 1], dtype=np.int32),
            (object_entity.source, object_entity.source),
            FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
        ),
    )
    backend = MotrixBackend(scene, 2, 0.002, base_name="object/base")
    try:
        assert len(backend._portable_runtimes) == 1
        assert backend.get_dr_capabilities().supported_fixed_variant_layouts == frozenset(
            {FixedVariantLayout.SAME_LAYOUT, FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT}
        )
    finally:
        backend.close()


def test_fixed_variant_nonuniform_joint_limits_fail_closed(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([0, 1], dtype=np.int32),
            (passive_entity.source, _heavy_passive_with_joint_range(tmp_path)),
        ),
    )
    with pytest.raises(NotImplementedError, match="differing public control/joint limits"):
        MotrixBackend(scene, 2, 0.002)


def test_fixed_variant_nonuniform_public_geometry_size_fails_closed(tmp_path: Path):
    scene = _scene(tmp_path)
    passive_entity = next(entity for entity in scene.entity_assets if entity.name == "passive")
    scene.entity_variant = EntityVariantBinding(
        "passive",
        FixedVariantPlan(
            np.array([0, 1], dtype=np.int32),
            (passive_entity.source, _heavy_passive(tmp_path)),
        ),
    )
    backend = MotrixBackend(scene, 2, 0.002, base_name="robot/base")
    try:
        with pytest.raises(NotImplementedError, match="non-uniform public geometry sizes"):
            backend.get_geom_size("passive/base_geom")
    finally:
        backend.close()


def test_unsupported_portable_profiles_fail_closed(tmp_path: Path):
    scene = _scene(tmp_path)
    with pytest.raises(ValueError, match="matched 4 public bodies"):
        MotrixBackend(scene, 2, 0.002, base_name="base", add_body_sensors=True)

    table = next(entity for entity in scene.entity_assets if entity.name == "table")
    physical_kinematic = replace(table, name="mover", root_mode="kinematic")
    scene.entity_assets = scene.entity_assets + (physical_kinematic,)
    with pytest.raises(NotImplementedError, match="physical kinematic entities"):
        MotrixBackend(scene, 2, 0.002)

    scene = _scene(tmp_path / "source-sensors")
    robot = next(entity for entity in scene.entity_assets if entity.name == "robot")
    robot = replace(robot, source=_robot_with_joint_sensor(tmp_path / "source-sensors"))
    scene.entity_assets = tuple(
        robot if entity.name == "robot" else entity for entity in scene.entity_assets
    )
    with pytest.raises(
        NotImplementedError,
        match="world-referenced body/site FramePos/FrameQuat sensors",
    ):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")

    scene = _scene(tmp_path / "source-body-motion")
    robot = next(entity for entity in scene.entity_assets if entity.name == "robot")
    robot = replace(
        robot,
        source=_robot_with_source_body_motion_sensor(tmp_path / "source-body-motion"),
    )
    scene.entity_assets = tuple(
        robot if entity.name == "robot" else entity for entity in scene.entity_assets
    )
    with pytest.raises(
        NotImplementedError,
        match="frame-motion sensors support scene-level fragments only",
    ):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")

    scene = _scene(tmp_path / "source-site-frame-motion")
    passive = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive = replace(
        passive,
        source=_passive_with_source_site_frame_motion_sensor(tmp_path / "source-site-frame-motion"),
    )
    scene.entity_assets = tuple(
        passive if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    with pytest.raises(
        NotImplementedError,
        match="frame-motion sensors support scene-level fragments only",
    ):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")

    scene = _scene(tmp_path / "site-accelerometer")
    passive = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive = replace(
        passive,
        source=_passive_with_site_accelerometer(tmp_path / "site-accelerometer"),
    )
    scene.entity_assets = tuple(
        passive if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    with pytest.raises(
        NotImplementedError,
        match="world-referenced body/site FramePos/FrameQuat sensors, scene-level",
    ):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")

    scene = _scene(tmp_path / "site-reference")
    passive = next(entity for entity in scene.entity_assets if entity.name == "passive")
    passive = replace(
        passive, source=_passive_with_referenced_site_sensor(tmp_path / "site-reference")
    )
    scene.entity_assets = tuple(
        passive if entity.name == "passive" else entity for entity in scene.entity_assets
    )
    with pytest.raises(
        NotImplementedError, match="world-referenced body/site FramePos/FrameQuat sensors"
    ):
        MotrixBackend(scene, 2, 0.002, base_name="robot/base")
