"""Regression oracles for fixed-variant static frames and pooled mesh collision."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from unisim import MjwarpBackend
from unisim.backend.mjwarp import variants
from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor
from unisim.scene import SceneCfg


def _plan(paths: tuple[Path, Path]) -> FixedVariantPlan:
    return FixedVariantPlan(
        assignment=np.array([0, 1], dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(str(path)) for path in paths),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )


def _require_cuda():
    warp = pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("torch")
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("fixed-variant physics regression requires an active CUDA Warp device")
    return warp


def _write_static_variant(
    path: Path,
    *,
    geom_pos: str,
    geom_quat: str,
    site_pos: str,
    site_quat: str,
) -> None:
    path.write_text(
        f"""<mujoco model='fixed-static-frames'>
  <worldbody>
    <geom name='table' type='box' size='0.4 0.3 0.05' pos='{geom_pos}'
          quat='{geom_quat}' contype='0' conaffinity='0'/>
    <site name='table_site' pos='{site_pos}' quat='{site_quat}'/>
    <body name='tool' pos='0 0 1'>
      <freejoint name='root'/>
      <geom name='tool_geom' type='sphere' size='0.05' mass='1'
            contype='0' conaffinity='0'/>
    </body>
  </worldbody>
  <sensor>
    <framepos name='site_position' objtype='site' objname='table_site'/>
    <framequat name='site_orientation' objtype='site' objname='table_site'/>
  </sensor>
</mujoco>"""
    )


def _static_sources(tmp_path: Path) -> tuple[Path, Path]:
    canonical = tmp_path / "static_canonical.xml"
    variant = tmp_path / "static_variant.xml"
    _write_static_variant(
        canonical,
        geom_pos="0 0 0.2",
        geom_quat="1 0 0 0",
        site_pos="0.1 0 0.3",
        site_quat="1 0 0 0",
    )
    _write_static_variant(
        variant,
        geom_pos="0.3 -0.1 0.5",
        geom_quat="0.7071067812 0 0 0.7071067812",
        site_pos="-0.2 0.15 0.6",
        site_quat="0.9238795325 0 0.3826834324 0",
    )
    return canonical, variant


def _quat_matrices(quaternions: np.ndarray) -> np.ndarray:
    matrices = np.empty(quaternions.shape[:-1] + (9,), dtype=np.float64)
    for index in np.ndindex(quaternions.shape[:-1]):
        mujoco.mju_quat2Mat(matrices[index], quaternions[index].astype(np.float64))
    return matrices


def _assert_static_frames(backend: MjwarpBackend, paths: tuple[Path, Path]) -> None:
    data = backend._device_data
    geom_positions = data.geom_xpos.numpy()
    geom_matrices = _quat_matrices(data.geom_xquat.numpy())
    site_positions = data.site_xpos.numpy()
    site_matrices = _quat_matrices(data.site_xquat.numpy())
    geom_id = backend.get_geom_id("table")
    site_id = mujoco.mj_name2id(
        backend._cpu_model, mujoco.mjtObj.mjOBJ_SITE, "table_site"
    )
    for world, path in enumerate(paths):
        model = mujoco.MjModel.from_xml_path(str(path))
        reference = mujoco.MjData(model)
        mujoco.mj_kinematics(model, reference)
        np.testing.assert_allclose(
            geom_positions[world, geom_id], reference.geom_xpos[geom_id], atol=2e-6
        )
        np.testing.assert_allclose(
            geom_matrices[world, geom_id],
            reference.geom_xmat[geom_id],
            rtol=2e-6,
            atol=2e-6,
        )
        np.testing.assert_allclose(
            site_positions[world, site_id], reference.site_xpos[site_id], atol=2e-6
        )
        np.testing.assert_allclose(
            site_matrices[world, site_id],
            reference.site_xmat[site_id],
            rtol=2e-6,
            atol=2e-6,
        )


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "cuda-graph"])
def test_static_geom_and_site_follow_variant_rows_and_set_const(
    tmp_path: Path, graphs: bool
) -> None:
    warp = _require_cuda()
    paths = _static_sources(tmp_path)
    backend = MjwarpBackend(
        SceneCfg(model_file=str(paths[0]), fixed_variant_plan=_plan(paths)),
        num_envs=2,
        sim_dt=0.005,
    )
    try:
        if graphs and not backend._cuda_graph_enabled:
            pytest.fail(f"required CUDA graphs unavailable: {backend._cuda_graph_disable_reason}")
        if not graphs:
            backend._cuda_graph_enabled = False
        assert backend.get_geom_names() == ("table", "tool_geom")
        assert backend.get_sensor_names() == ("site_orientation", "site_position")
        _assert_static_frames(backend, paths)

        backend._device_data.geom_xpos.assign(np.zeros_like(backend._device_data.geom_xpos.numpy()))
        backend._device_data.geom_xquat.assign(
            np.zeros_like(backend._device_data.geom_xquat.numpy())
        )
        backend._device_data.site_xpos.assign(np.zeros_like(backend._device_data.site_xpos.numpy()))
        backend._device_data.site_xquat.assign(
            np.zeros_like(backend._device_data.site_xquat.numpy())
        )
        backend._refresh_derived_constants(2, restore=False)
        warp.synchronize()
        _assert_static_frames(backend, paths)
    finally:
        backend.close()


def _add_mesh(spec: mujoco.MjSpec, name: str, vertices, faces) -> None:
    mesh = spec.add_mesh(name=name)
    mesh.uservert = np.asarray(vertices, dtype=np.float64).reshape(-1)
    mesh.userface = np.asarray(faces, dtype=np.int32).reshape(-1)


def _box(extent: tuple[float, float, float]):
    x, y, z = extent
    vertices = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    faces = [
        0,
        2,
        1,
        0,
        3,
        2,
        4,
        5,
        6,
        4,
        6,
        7,
        0,
        1,
        5,
        0,
        5,
        4,
        1,
        2,
        6,
        1,
        6,
        5,
        2,
        3,
        7,
        2,
        7,
        6,
        3,
        0,
        4,
        3,
        4,
        7,
    ]
    return vertices, faces


def _write_mesh_contact_variant(path: Path, *, scale: float) -> None:
    spec = mujoco.MjSpec()
    surface_vertices, surface_faces = _box((0.8 * scale, 0.7, 0.05 * scale))
    _add_mesh(spec, "surface_mesh", surface_vertices, surface_faces)
    object_vertices = np.array(
        [(-0.2, -0.2, -0.02), (0.2, -0.2, -0.02), (0, 0.2, -0.02), (0, 0, 0.2)]
    )
    object_vertices *= scale
    object_faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    _add_mesh(spec, "object_mesh", object_vertices, object_faces)
    spec.worldbody.add_geom(
        name="surface",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="surface_mesh",
    )
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="root")
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="object_mesh",
    )
    spec.compile()
    spec.to_file(str(path))


def _mesh_sources(tmp_path: Path) -> tuple[Path, Path]:
    canonical = tmp_path / "mesh_canonical.xml"
    variant = tmp_path / "mesh_variant.xml"
    _write_mesh_contact_variant(canonical, scale=1.0)
    _write_mesh_contact_variant(variant, scale=1.3)
    return canonical, variant


def _absent_mesh_slot_sources(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "cube.obj").write_text(
        "".join(
            f"v {x} {y} {z}\n"
            for x in (-0.01, 0.01)
            for y in (-0.01, 0.01)
            for z in (-0.01, 0.01)
        )
    )

    def geoms(prefix: str, count: int) -> str:
        return "".join(
            f'<geom name="{prefix}_{index}" type="mesh" mesh="cube" '
            f'pos="{0.03 * (index % 5)} {0.03 * (index // 5)} 0"/>'
            for index in range(count)
        )

    def scene(object_geoms: int) -> str:
        return f"""<mujoco>
  <asset><mesh name="cube" file="{tmp_path / "cube.obj"}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="other" pos="-1 0 0.5"><freejoint/>{geoms("other", 30)}</body>
    <body name="obj" pos="1 0 0.0095"><freejoint/>{geoms("obj", object_geoms)}</body>
  </worldbody>
</mujoco>"""

    paths = (tmp_path / "canonical.xml", tmp_path / "variant.xml")
    paths[0].write_text(scene(30))
    paths[1].write_text(scene(2))
    return paths


def _write_nonconvex_mesh_variant(
    path: Path, *, scale: float, maxhullvert: int
) -> None:
    spec = mujoco.MjSpec()
    vertices: list[tuple[float, float, float]] = []
    faces: list[int] = []
    for center, extent in (
        ((0.0, 0.0, 0.0), (0.2, 0.08, 0.05)),
        ((0.3, 0.1, 0.02), (0.06, 0.2, 0.04)),
    ):
        box_vertices, box_faces = _box(extent)
        offset = len(vertices)
        vertices.extend(
            tuple(scale * (np.asarray(vertex) + np.asarray(center)))
            for vertex in box_vertices
        )
        faces.extend(index + offset for index in box_faces)
    _add_mesh(spec, "object_mesh", vertices, faces)
    spec.mesh("object_mesh").maxhullvert = maxhullvert
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="root")
    body.add_geom(
        name="object_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="object_mesh",
    )
    spec.compile()
    spec.to_file(str(path))


def _assert_cpu_mesh_contact(path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    surface = model.geom("surface").id
    obj = model.geom("object_geom").id
    assert any(
        {int(contact.geom1), int(contact.geom2)} == {surface, obj}
        for contact in data.contact[: data.ncon]
    )


@pytest.mark.parametrize("num_envs", [1, 2])
def test_absent_mesh_slots_do_not_inflate_broadphase(tmp_path: Path, num_envs: int) -> None:
    warp = _require_cuda()
    import torch

    paths = _absent_mesh_slot_sources(tmp_path)
    plan = FixedVariantPlan(
        assignment=np.ones(num_envs, dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(str(path)) for path in paths),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    backend = MjwarpBackend(
        SceneCfg(model_file=str(paths[0]), fixed_variant_plan=plan),
        num_envs=num_envs,
        sim_dt=0.002,
        nconmax=512,
    )
    try:
        assert backend._device_model.geom_dataid.shape[0] == max(num_envs, 2)
        backend.step_tensor(
            torch.zeros((num_envs, 0), dtype=torch.float32, device="cuda"), nsteps=1
        )
        warp.synchronize()
        data = backend._device_data
        assert np.all(data.ncollision.numpy() <= 4)
        assert np.all(data.nacon.numpy() > 0)
        np.testing.assert_array_equal(data.overflow.numpy(), np.zeros(num_envs, dtype=np.int32))
    finally:
        backend.close()


def test_pooled_meshes_have_hulls_without_public_layout_changes(tmp_path: Path) -> None:
    paths = _mesh_sources(tmp_path)
    for path in paths:
        _assert_cpu_mesh_contact(path)

    realization = variants.prepare_fixed_variants(_plan(paths), sim_dt=0.005)

    canonical = realization.canonical_model
    assert canonical.ngeom == 2
    assert canonical.nmesh == 4
    assert tuple(canonical.geom(index).name for index in range(canonical.ngeom)) == (
        "surface",
        "object_geom",
    )
    assert not np.array_equal(realization.geom_dataid[0], realization.geom_dataid[1])
    for row in range(2):
        for mesh_id in realization.geom_dataid[row]:
            assert canonical.mesh_graphadr[mesh_id] >= 0
            assert canonical.mesh_polynum[mesh_id] > 0
            assert canonical.mesh_polyadr[mesh_id] >= 0


@pytest.mark.parametrize("maxhullvert", [-1, 8], ids=["full-hull", "maxhullvert"])
def test_pooled_nonconvex_mesh_hull_matches_independent_compile(
    tmp_path: Path, maxhullvert: int
) -> None:
    paths = (tmp_path / "nonconvex_a.xml", tmp_path / "nonconvex_b.xml")
    for path, scale in zip(paths, (1.0, 1.3), strict=True):
        _write_nonconvex_mesh_variant(path, scale=scale, maxhullvert=maxhullvert)

    realization = variants.prepare_fixed_variants(_plan(paths), sim_dt=0.005)

    canonical = realization.canonical_model
    geom_id = canonical.geom("object_geom").id
    pooled_mesh_id = int(realization.geom_dataid[1, geom_id])
    reference = mujoco.MjModel.from_xml_path(str(paths[1]))
    assert canonical.mesh_polynum[pooled_mesh_id] == reference.mesh_polynum[0]
    for field in ("mesh_polynormal", "mesh_polyvert"):
        expected_start = int(reference.mesh_polyadr[0])
        expected_stop = expected_start + int(reference.mesh_polynum[0])
        actual_start = int(canonical.mesh_polyadr[pooled_mesh_id])
        actual_stop = actual_start + int(canonical.mesh_polynum[pooled_mesh_id])
        if field == "mesh_polynormal":
            expected = reference.mesh_polynormal[expected_start:expected_stop]
            actual = canonical.mesh_polynormal[actual_start:actual_stop]
        else:
            expected_vertex_start = int(reference.mesh_polyvertadr[expected_start])
            expected_vertex_stop = int(reference.mesh_polyvertadr[expected_stop - 1]) + int(
                reference.mesh_polyvertnum[expected_stop - 1]
            )
            actual_vertex_start = int(canonical.mesh_polyvertadr[actual_start])
            actual_vertex_stop = int(canonical.mesh_polyvertadr[actual_stop - 1]) + int(
                canonical.mesh_polyvertnum[actual_stop - 1]
            )
            expected = reference.mesh_polyvert[expected_vertex_start:expected_vertex_stop]
            actual = canonical.mesh_polyvert[actual_vertex_start:actual_vertex_stop]
        np.testing.assert_array_equal(actual, expected)


def test_visual_only_shell_mesh_does_not_request_a_hull(tmp_path: Path) -> None:
    source = """<mujoco model="decal">
  <asset>
    <mesh name="decal" inertia="shell"
          vertex="0 0 0  0.1 0 0  0.1 0.1 0  0 0.1 0" face="0 1 2  0 2 3"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <geom name="decal_geom" type="mesh" mesh="decal" contype="0" conaffinity="0"/>
    <body name="box" pos="0 0 0.2">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="box" size="0.05 0.05 0.05" mass="{mass}"/>
    </body>
  </worldbody>
</mujoco>
"""
    paths = (tmp_path / "decal_a.xml", tmp_path / "decal_b.xml")
    for path, mass in zip(paths, (0.3, 0.5), strict=True):
        path.write_text(source.format(mass=mass))

    realization = variants.prepare_fixed_variants(_plan(paths), sim_dt=0.005)

    decal = realization.canonical_model.mesh("decal").id
    assert realization.canonical_model.mesh_graphadr[decal] == -1
    assert realization.canonical_model.mesh_polynum[decal] == 0

    collision_paths = _mesh_sources(tmp_path)
    for path in collision_paths:
        text = path.read_text()
        text = text.replace(
            "</asset>",
            '<mesh name="decal" inertia="shell" vertex="0 0 0  0.1 0 0  0.1 0.1 0  0 0.1 0" '
            'face="0 1 2  0 2 3"/></asset>',
        )
        text = text.replace(
            "</worldbody>",
            '<geom name="decal_geom" type="mesh" mesh="decal" contype="0" conaffinity="0"/>'
            "</worldbody>",
        )
        path.write_text(text)
    realization = variants.prepare_fixed_variants(_plan(collision_paths), sim_dt=0.005)
    decal = realization.canonical_model.mesh("decal").id
    assert realization.canonical_model.mesh_graphadr[decal] == -1
    assert realization.canonical_model.mesh_polynum[decal] == 0


def test_missing_pooled_mesh_hull_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _mesh_sources(tmp_path)
    monkeypatch.setattr(variants, "_ensure_mesh_hulls", lambda _spec, model, _mesh_ids: model)

    with pytest.raises(ValueError, match="fixed variant 1.*without valid convex-hull data"):
        variants.prepare_fixed_variants(_plan(paths), sim_dt=0.005)


def test_noncanonical_variant_row_has_mesh_mesh_contact(tmp_path: Path) -> None:
    warp = _require_cuda()
    paths = _mesh_sources(tmp_path)
    backend = MjwarpBackend(
        SceneCfg(model_file=str(paths[0]), fixed_variant_plan=_plan(paths)),
        num_envs=2,
        sim_dt=0.005,
        nconmax=32,
        njmax=64,
    )
    reference = MjwarpBackend(
        SceneCfg(model_file=str(paths[1])),
        num_envs=1,
        sim_dt=0.005,
        nconmax=32,
        njmax=64,
    )

    def pair_distances(owner: MjwarpBackend, world: int) -> np.ndarray:
        count = int(owner._device_data.nacon.numpy()[0])
        worlds = owner._device_data.contact.worldid.numpy()[:count]
        geoms = owner._device_data.contact.geom.numpy()[:count]
        distances = owner._device_data.contact.dist.numpy()[:count]
        surface = owner.get_geom_id("surface")
        obj = owner.get_geom_id("object_geom")
        selected = [
            float(distances[index])
            for index, pair in enumerate(geoms)
            if int(worlds[index]) == world
            and {int(pair[0]), int(pair[1])} == {surface, obj}
        ]
        return np.asarray(sorted(selected))

    try:
        warp.synchronize()
        actual = pair_distances(backend, 1)
        expected = pair_distances(reference, 0)
        assert expected.size > 0
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
        assert backend.get_geom_names() == ("surface", "object_geom")
    finally:
        reference.close()
        backend.close()


def test_variant_friction_matches_independent_backends_on_a_slope(tmp_path: Path) -> None:
    warp = _require_cuda()
    import torch

    source = """<mujoco model="variant-slope">
  <option timestep="0.002"/>
  <worldbody>
    <geom name="ramp" type="plane" size="4 4 0.1" quat="0.984807753 0 0.173648178 0"
          friction="0.01 0.005 0.0001"/>
    <body name="slider" pos="0 0 0.15">
      <freejoint name="root"/>
      <geom name="slider_geom" type="box" size="0.05 0.05 0.05" mass="0.5"
            friction="{friction} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
"""
    paths = (tmp_path / "slope_low.xml", tmp_path / "slope_high.xml")
    for path, friction in zip(paths, (0.05, 1.0), strict=True):
        path.write_text(source.format(friction=friction))
    backend = MjwarpBackend(
        SceneCfg(model_file=str(paths[0]), fixed_variant_plan=_plan(paths)),
        num_envs=2,
        sim_dt=0.002,
        nconmax=32,
        njmax=64,
    )
    references = [
        MjwarpBackend(
            SceneCfg(
                model_file=str(path),
                fixed_variant_plan=FixedVariantPlan(
                    assignment=np.array([0], dtype=np.int32),
                    variants=(ModelSourceDescriptor(str(path)), ModelSourceDescriptor(str(path))),
                    layout=FixedVariantLayout.SAME_LAYOUT,
                ),
            ),
            num_envs=1,
            sim_dt=0.002,
            nconmax=32,
            njmax=64,
        )
        for path in paths
    ]
    try:
        initial = backend.get_state_views(("qpos",))["qpos"][:, :3].clone()
        for _ in range(110):
            backend.step_tensor(torch.zeros(2, 0, device="cuda"), nsteps=1)
            for reference in references:
                reference.step_tensor(torch.zeros(1, 0, device="cuda"), nsteps=1)
        warp.synchronize()
        views = backend.get_state_views(("qpos", "qvel"))
        positions = views["qpos"][:, :3]
        distances = torch.linalg.vector_norm(positions - initial, dim=1)
        assert float(distances[0] / distances[1]) >= 1.1
        for world, reference in enumerate(references):
            expected = reference.get_state_views(("qpos", "qvel"))
            torch.testing.assert_close(views["qpos"][world], expected["qpos"][0], atol=1e-4, rtol=0)
            torch.testing.assert_close(views["qvel"][world], expected["qvel"][0], atol=1e-4, rtol=0)
    finally:
        for reference in references:
            reference.close()
        backend.close()
