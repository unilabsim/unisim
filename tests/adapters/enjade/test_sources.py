"""Portable ``SceneCfg.deformable_meshes`` mapping onto native EnJade cloth entries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.enjade.sources import portable_cloth, resolve_source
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
    cloth = portable_cloth(sdk, (_square_shell(),), None)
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
    merged = portable_cloth(sdk, (_square_shell(),), native)
    assert merged["towel"] is native["towel"] and set(merged) == {"towel", "cloth"}
    with pytest.raises(ValueError, match="collides"):
        portable_cloth(sdk, (_square_shell(),), {"cloth": object()})


def _tet() -> DeformableMesh:
    return DeformableMesh(
        "ball",
        np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
        np.array([[0, 1, 2, 3]]),
    )


def test_tetrahedral_meshes_are_refused_with_the_native_model_hint():
    with pytest.raises(NotImplementedError, match=r"\.npz"):
        portable_cloth(_sdk(), (_tet(),), None)


def test_urdf_scene_merges_portable_shells_into_native_cloth(arm):
    sdk = _sdk()
    scene = SceneCfg(model_file=str(arm), deformable_meshes=(_square_shell(),))
    source, path, root = resolve_source(sdk, scene, None, None, None, None, None)
    assert path == str(Path(arm).resolve()) and root is None
    cloth = source.kwargs["cloth"]
    assert set(cloth) == {"cloth"} and "faces" in cloth["cloth"].kwargs["geometry"].kwargs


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
            SceneCfg(model_file="robot.urdf", deformable_meshes=(_square_shell(),)), "mujoco"
        )
