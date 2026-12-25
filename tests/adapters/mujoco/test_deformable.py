"""MuJoCo flex injection: declared meshes become flex objects behind the contract."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.backend.mujoco.deformable import FlexInjectionError, _vertex_masses, inject_deformables
from unisim.scene import SceneCfg
from unisim.scene.config import require_scene_composition_support
from unisim.scene.deformables import DeformableMesh

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")


def _tet() -> DeformableMesh:
    return DeformableMesh(
        "ball",
        np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
        np.array([[0, 1, 2, 3]]),
        youngs_modulus=1.0e4,
        density=500.0,
    )


def _sheet() -> DeformableMesh:
    return DeformableMesh(
        "cloth",
        np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.3], [0.1, 0.1, 0.3], [0.0, 0.1, 0.3]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        youngs_modulus=5.0e3,
        density=300.0,
        thickness=0.002,
    )


_FLOOR = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="anchor" pos="0 0 5"><geom type="sphere" size="0.001"/></body>
  </worldbody>
</mujoco>
"""


def test_vertex_masses_lump_density_over_element_volumes():
    # tet volume = 0.03*0.03*0.06/6 = 9e-6 m^3; mass = 500 * 9e-6 = 4.5e-3
    np.testing.assert_allclose(_vertex_masses(_tet()).sum(), 4.5e-3, rtol=1e-6)
    np.testing.assert_allclose(_vertex_masses(_tet()), 4.5e-3 / 4, rtol=1e-6)
    # sheet area = 0.01 m^2 * thickness 0.002 = 2e-5 m^3; mass = 300 * 2e-5 = 6e-3
    np.testing.assert_allclose(_vertex_masses(_sheet()).sum(), 6e-3, rtol=1e-6)


def test_injection_adds_one_flex_per_mesh_and_forces_discrete_integrator():
    spec = mujoco.MjSpec.from_string(_FLOOR)
    assert spec.option.integrator != mujoco.mjtIntegrator.mjINT_DISCRETE
    bodies = inject_deformables(spec, (_tet(), _sheet()))
    model = spec.compile()
    assert model.nflex == 2 and model.nflexvert == 8
    assert model.flex_dim.tolist() == [3, 2]
    assert spec.option.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE
    assert set(bodies) == {"ball", "cloth"}
    for name, names in bodies.items():
        for index, body in enumerate(names):
            assert body == f"{name}__v{index}"
            assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, body) >= 0
    # Material and elasticity reach the compiled flex: each mesh contributes a
    # stiffness entry and the vertex masses follow the declared density.
    assert model.nflexstiffness >= 2
    body_id = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)  # noqa: E731
    np.testing.assert_allclose(
        [model.body_mass[body_id(f"ball__v{i}")] for i in range(4)], 4.5e-3 / 4, rtol=1e-6
    )


def test_empty_meshes_leave_the_spec_untouched():
    spec = mujoco.MjSpec.from_string(_FLOOR)
    before = spec.option.integrator
    assert inject_deformables(spec, ()) == {}
    assert spec.option.integrator == before


def test_injected_tet_falls_and_settles_on_the_floor():
    spec = mujoco.MjSpec.from_string(_FLOOR)
    spec.option.timestep = 0.002
    inject_deformables(spec, (_tet(),))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rest = data.flexvert_xpos.copy()
    for _ in range(200):
        mujoco.mj_step(model, data)
    settled = data.flexvert_xpos
    assert settled[:, 2].mean() < rest[:, 2].mean() - 0.05
    assert settled[:, 2].min() > -0.01
    assert np.isfinite(data.qacc).all()
    # The elastic constraint keeps the tet shape: edge lengths stay near rest.
    edges = np.linalg.norm(settled[[1, 2, 3]] - settled[0], axis=1)
    np.testing.assert_allclose(edges, np.linalg.norm(rest[[1, 2, 3]] - rest[0], axis=1), atol=0.01)


def test_nodal_force_on_a_vertex_body_lifts_the_whole_tet():
    spec = mujoco.MjSpec.from_string(_FLOOR)
    spec.option.timestep = 0.002
    inject_deformables(spec, (_tet(),))
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(200):
        mujoco.mj_step(model, data)
    before = data.flexvert_xpos[:, 2].copy()
    apex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball__v3")
    data.xfrc_applied[apex, 2] = 2.0
    for _ in range(25):
        mujoco.mj_step(model, data)
    assert (data.flexvert_xpos[:, 2] - before).min() > 0.05


def test_degenerate_mesh_fails_closed():
    # DeformableMesh already rejects zero-volume tetrahedra, so the injector
    # can only see a degenerate mass through a negative density it does not
    # guard itself; construct one by bypassing the dataclass check.
    flat = DeformableMesh(
        "flat",
        np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.03]]),
        np.array([[0, 1, 2, 3]]),
        density=100.0,
    )
    object.__setattr__(flat, "vertices", flat.vertices * np.array([1.0, 1.0, 0.0]))
    with pytest.raises(FlexInjectionError, match="non-positive mass"):
        _vertex_masses(flat)


def test_composition_guard_accepts_mujoco_for_portable_meshes():
    require_scene_composition_support(
        SceneCfg(model_file="x.urdf", deformable_meshes=(_tet(),)), "mujoco"
    )
