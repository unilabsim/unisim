"""Portable ``SceneCfg.deformable_meshes`` mapping onto native EnJade FEM assets."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.enjade.sources import portable_meshes, resolve_source
from unisim.scene import SceneCfg
from unisim.scene.config import require_scene_composition_support
from unisim.scene.deformables import DeformableMesh

_ARM = Path(__file__).resolve().parents[2] / "contract/fixtures/enjade_arm.urdf"


@pytest.fixture
def arm():
    return str(_ARM)


def _sdk() -> SimpleNamespace:
    """Record constructor kwargs so the mapping can be asserted without EnJade."""

    class _Record:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.__dict__.update(kwargs)

    return SimpleNamespace(
        TriangleMeshCfg=lambda **kw: _Record(**kw),
        ClothCfg=lambda **kw: _Record(**kw),
        SolidCfg=_Record,
        SolidMaterial=_Record,
        ShellMaterial=lambda **kw: _Record(**kw),
        URDFCfg=lambda **kw: _Record(**kw),
        SceneCfg=lambda **kw: _Record(**kw),
    )


def _square_shell() -> DeformableMesh:
    return DeformableMesh(
        "cloth",
        np.array([[0.0, 0.0, 0.1], [0.1, 0.0, 0.1], [0.1, 0.1, 0.1], [0.0, 0.1, 0.1]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        youngs_modulus=5.0e3,
        poisson_ratio=0.2,
        density=300.0,
        thickness=0.002,
    )


def test_shell_mesh_becomes_a_native_triangle_shell_with_si_material():
    sdk = _sdk()
    cloth = portable_meshes(sdk, (_square_shell(),), None)["cloth"]
    assert set(cloth) == {"cloth"}
    cfg = cloth["cloth"].kwargs
    np.testing.assert_array_equal(cfg["geometry"].kwargs["vertices"], _square_shell().vertices)
    np.testing.assert_array_equal(cfg["geometry"].kwargs["faces"], _square_shell().elements)
    material = cfg["material"].kwargs
    assert material == {
        "young": 5.0e3,
        "poisson": 0.2,
        "thickness": 0.002,
        "density": 300.0,
    }


def test_native_cloth_entries_are_preserved_and_name_clashes_fail():
    sdk = _sdk()
    native = {"towel": object()}
    merged = portable_meshes(sdk, (_square_shell(),), native)["cloth"]
    assert merged["towel"] is native["towel"] and set(merged) == {"towel", "cloth"}
    with pytest.raises(ValueError, match="collides"):
        portable_meshes(sdk, (_square_shell(),), {"cloth": object()})


def _tet() -> DeformableMesh:
    return DeformableMesh(
        "ball",
        np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
        np.array([[0, 1, 2, 3]]),
    )


def test_urdf_scene_forwards_density_and_connectivity_to_native_solid(arm):
    sdk = _sdk()
    mesh = _tet()
    scene = SceneCfg(model_file=arm, deformable_meshes=(mesh, _square_shell()))
    source, _, _ = resolve_source(sdk, scene, None, None, None, None, None)
    solid = source.solids["ball"]
    assert set(source.cloth) == {"cloth"}
    assert solid.material.kwargs == {
        "density": mesh.density,
        "young": mesh.youngs_modulus,
        "poisson": mesh.poisson_ratio,
    }
    np.testing.assert_array_equal(solid.tets, mesh.elements)
    np.testing.assert_array_equal(solid.vertices, mesh.vertices)


def test_urdf_scene_merges_portable_shells_into_native_cloth(arm):
    sdk = _sdk()
    scene = SceneCfg(model_file=str(arm), deformable_meshes=(_square_shell(),))
    source, path, root = resolve_source(sdk, scene, None, None, None, None, None)
    assert path == str(Path(arm).resolve()) and root is None
    cloth = source.kwargs["cloth"]
    assert set(cloth) == {"cloth"} and "faces" in cloth["cloth"].kwargs["geometry"].kwargs


@pytest.mark.parametrize("from_file", [True, False])
@pytest.mark.parametrize("fixed", [True, False])
def test_compiled_root_rejects_conflicting_fixed_base(tmp_path, from_file, fixed):
    class Model:
        length_unit = "m"
        mpm = None
        bodies = [
            SimpleNamespace(name="base", mode="fixed" if fixed else "dynamic"),
            SimpleNamespace(name="link", mode="dynamic"),
        ]
        joint_names = ["hinge"]
        joints = [SimpleNamespace(child=1, parent=0, kind="revolute")]

        @classmethod
        def load(cls, path):
            return cls()

    sdk = SimpleNamespace(Model=Model, SceneCfg=type("NativeScene", (), {}))
    path = tmp_path / "robot.npz"
    path.touch()
    scene = SceneCfg(model_file=str(path)) if from_file else Model()
    _, _, root = resolve_source(sdk, scene, fixed, None, None, None, None)
    assert (root is None) is fixed
    with pytest.raises(ValueError, match="enjade_fixed_base conflicts"):
        resolve_source(sdk, scene, not fixed, None, None, None, None)


def test_npz_scene_rejects_duplicate_portable_meshes(tmp_path):
    model = tmp_path / "robot.npz"
    model.write_bytes(b"")
    scene = SceneCfg(model_file=str(model), deformable_meshes=(_square_shell(),))
    with pytest.raises(ValueError, match="duplicate"):
        resolve_source(_sdk(), scene, None, None, None, None, None)


def test_composition_guard_accepts_enjade_for_portable_meshes():
    require_scene_composition_support(
        SceneCfg(model_file="robot.urdf", deformable_meshes=(_square_shell(),)), "enjade"
    )
    with pytest.raises(NotImplementedError, match="does not support coupled"):
        require_scene_composition_support(
            SceneCfg(model_file="robot.urdf", deformable_meshes=(_square_shell(),)), "drake"
        )


def _arm_mjcf(environment="", actuator='<position joint="finger" kp="120" kv="4"/>'):
    mujoco = pytest.importorskip("mujoco")
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
        <worldbody>
            {environment}
            <body name="mount" pos="0 0 .4">
                <body name="hand">
                    <joint type="slide" name="finger" damping="2"/>
                    <geom type="sphere" size=".01"/>
                    <site name="tip" pos="0 0 .01"/>
                </body>
            </body>
        </worldbody>
        <sensor><framepos name="tip_world" objtype="site" objname="tip"/></sensor>
        <actuator>{actuator}</actuator>
    </mujoco>""")


def test_mjcf_pose_framepos_alias_and_servo_mapping():
    from unisim.backend.enjade.sources import (
        mjcf_drives,
        mjcf_environment,
        mjcf_root,
        mjcf_site_sensors,
        mjcf_static_poses,
    )

    model = _arm_mjcf()
    assert mjcf_environment(model, mjcf_root(model)) == ([], [])
    poses = mjcf_static_poses(model)
    np.testing.assert_allclose(poses["mount"], [0, 0, 0.4, 1, 0, 0, 0])
    assert "hand" not in poses
    sensors = mjcf_site_sensors(model, None)
    assert sensors["tip_world"] == sensors["tip"]
    assert sensors["tip_world"]["link"] == "hand"
    np.testing.assert_allclose(sensors["tip_world"]["offset"], [0, 0, 0.01])
    joint = SimpleNamespace(name="finger", kp=0.0, kd=2.0)
    mjcf_drives(model, SimpleNamespace(joints=[joint]))
    assert (joint.kp, joint.kd) == (120.0, 6.0)


def test_mjcf_static_shapes_preserve_world_pose_and_extent():
    from unisim.backend.enjade.sources import mjcf_environment, mjcf_root

    model = _arm_mjcf("""
        <geom type="plane" size="0 0 .1" pos="0 .3 0" zaxis="0 1 0"/>
        <body pos=".1 .2 .3">
            <geom type="box" size=".2 .4 .01" pos="0 0 -.01"/>
            <geom type="sphere" size=".001" contype="0" conaffinity="0"/>
        </body>""")
    planes, boxes = mjcf_environment(model, mjcf_root(model))
    np.testing.assert_allclose(planes, [[0, 1, 0, 0.3]], atol=1e-7)
    ((_, center, rotation, size),) = boxes
    np.testing.assert_allclose(center, [0.1, 0.2, 0.29])
    np.testing.assert_allclose(rotation, np.eye(3))
    np.testing.assert_allclose(size, [0.2, 0.4, 0.01])


def test_mjcf_rejects_unmapped_shapes_and_non_position_drives():
    from unisim.backend.enjade.sources import mjcf_drives, mjcf_environment, mjcf_root

    model = _arm_mjcf('<geom type="sphere" size=".01"/>', '<motor joint="finger"/>')
    with pytest.raises(NotImplementedError, match="environment geom"):
        mjcf_environment(model, mjcf_root(model))
    with pytest.raises(NotImplementedError, match="position servo"):
        mjcf_drives(model, SimpleNamespace(joints=[]))


def test_collision_settings_are_optional_and_preserve_explicit_false(arm):
    scene = SceneCfg(model_file=arm)
    source, _, _ = resolve_source(_sdk(), scene, None, None, None, None, None)
    assert "analytic" not in source.robot.kwargs
    assert "self_collision" not in source.robot.kwargs
    source, _, _ = resolve_source(
        _sdk(), scene, None, None, None, None, None, analytic=True, self_collision=False
    )
    assert source.robot.analytic is True and source.robot.self_collision is False
