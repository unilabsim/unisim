"""Fixed-variant realization tests for the independent MJWarp backend."""

from __future__ import annotations

import gc
import hashlib
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import mujoco
import numpy as np
import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("warp")

import mujoco_warp  # noqa: E402
import warp  # noqa: E402

from unisim import MjwarpBackend
from unisim.backend.mjwarp import variants as _variants
from unisim.backend.mjwarp.randomization import expand_model_fields
from unisim.backend.mjwarp.variants import (
    VARIANT_FIELDS,
    FixedVariantRealization,
    install_fixed_variant_fields,
    prepare_fixed_variants,
)
from unisim.dr.types import (
    FixedVariantLayout,
    FixedVariantPlan,
    ModelSourceDescriptor,
    TensorResetRandomizationPayload,
)
from unisim.scene import SceneCfg

_INERT_SLOT_INTEGRATORS = (
    mujoco.mjtIntegrator.mjINT_EULER,
    mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    mujoco.mjtIntegrator.mjINT_IMPLICIT,
    mujoco.mjtIntegrator.mjINT_RK4,
)


def _write_variant(
    path: Path,
    shape: str,
    *,
    extra_mesh: bool = False,
    rgba: str = "1 0 0 1",
    mass: float = 1.0,
    friction: float = 0.9,
    solref: tuple[float, float] | None = None,
    solimp: tuple[float, float, float, float, float] | None = None,
    margin: float | None = None,
    gap: float | None = None,
    condim: int | None = None,
) -> str:
    spec = mujoco.MjSpec()
    mesh = spec.add_mesh(name="primary")
    if shape == "sphere":
        mesh.make_sphere(2)
    else:
        mesh.make_cone(8, 0.1)
    material = spec.add_material(name="tool_material")
    material.rgba[:] = np.asarray([float(value) for value in rgba.split()])

    floor = spec.worldbody.add_body(name="world_floor")
    floor.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(1, 1, 0.1))
    tool = spec.worldbody.add_body(name="tool")
    tool.add_freejoint()
    geom = tool.add_geom(
        name="tool_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="primary",
    )
    geom.material = "tool_material"
    geom.mass = mass
    geom.friction = (friction, 0.005, 0.0001)
    if solref is not None:
        geom.solref = solref
    if solimp is not None:
        geom.solimp = solimp
    if margin is not None:
        geom.margin = margin
    if gap is not None:
        geom.gap = gap
    if condim is not None:
        geom.condim = condim
    if extra_mesh:
        extra = spec.add_mesh(name="secondary")
        extra.make_sphere(1)
        extra_geom = tool.add_geom(
            name="tool_collision_extra",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="secondary",
        )
        extra_geom.mass = 0.1

    spec.compile()
    spec.to_file(str(path))
    return str(path)


def _plan(paths: tuple[str, str], layout: FixedVariantLayout) -> FixedVariantPlan:
    return FixedVariantPlan(
        assignment=np.array([0, 1, 0], dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(path) for path in paths),
        layout=layout,
    )


def _write_joint_variant(
    path: Path,
    variant: int,
    *,
    limited: bool = True,
    contype: int = 1,
    conaffinity: int = 1,
    iterations: int = 100,
) -> str:
    if variant == 0:
        axis, anchor = "0 0 1", "0 0 0"
        joint_range = "-0.4 0.5"
        stiffness, springref = "2.0", "0.1"
        solref, solimp = "0.02 1.5", "0.8 0.9 0.95 0.001 0.5"
        solimpfriction = "0.9 0.95 0.001 0.5 2"
        damping, armature, frictionloss = "0.2", "0.01", "0.05"
        gravcomp = ("0.1", "0.2")
    else:
        axis, anchor = "0 1 0", "0.01 0.02 0"
        joint_range = "-0.2 0.7"
        stiffness, springref = "3.0", "-0.1"
        solref, solimp = "0.04 1.2", "0.85 0.95 0.9 0.002 2"
        solimpfriction = "0.95 0.999 0.002 0.5 2"
        damping, armature, frictionloss = "0.3", "0.02", "0.08"
        gravcomp = ("0.3", "0.4")
    path.write_text(
        f"""
        <mujoco>
          <option timestep="0.002" iterations="{iterations}"/>
          <worldbody>
            <body name="object" pos="0 0 1" gravcomp="{gravcomp[0]}">
              <freejoint name="root"/>
              <geom name="object_collision" type="box" size="0.05 0.05 0.05"
                    mass="1" contype="{contype}" conaffinity="{conaffinity}"/>
              <body name="flap" gravcomp="{gravcomp[1]}">
                <joint name="flap_hinge" type="hinge" axis="{axis}" pos="{anchor}"
                       limited="{str(limited).lower()}" range="{joint_range}"
                       stiffness="{stiffness}" springref="{springref}"
                       solreflimit="{solref}" solimplimit="{solimp}"
                       solimpfriction="{solimpfriction}" damping="{damping}"
                       armature="{armature}" frictionloss="{frictionloss}"/>
                <geom name="flap_collision" type="box" size="0.04 0.02 0.01"
                      pos="0.05 0 0" mass="0.2"/>
              </body>
            </body>
          </worldbody>
          <contact><exclude body1="object" body2="flap"/></contact>
          <actuator><motor name="flap_motor" joint="flap_hinge" gear="2"/></actuator>
        </mujoco>
        """
    )
    return str(path)


def _write_superset_variant(
    path: Path,
    *,
    full: bool,
    rooted_dummy: bool = False,
    integrator: mujoco.mjtIntegrator = mujoco.mjtIntegrator.mjINT_EULER,
) -> str:
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = integrator
    floor = spec.worldbody.add_body(name="world_floor")
    floor.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(20, 20, 0.1))

    robot_mesh = spec.add_mesh(name="robot_mesh")
    robot_mesh.make_sphere(2)
    robot = spec.worldbody.add_body(name="robot", pos=(-4, 0, 1))
    robot.add_geom(name="robot_collision", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="robot_mesh")

    object_a = spec.worldbody.add_body(name="object_a", pos=(0, 0, 2))
    object_a.add_freejoint(name="object_a_root")
    main_mesh = spec.add_mesh(name="object_a_main_mesh")
    main_mesh.make_sphere(2)
    main = object_a.add_geom(
        name="object_a_main",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="object_a_main_mesh",
    )
    main.mass = 1.0
    if full:
        optional_mesh = spec.add_mesh(name="object_a_optional_mesh")
        optional_mesh.make_sphere(1)
        optional = object_a.add_geom(
            name="object_a_optional",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="object_a_optional_mesh",
        )
        optional.mass = 0.1

    object_b = spec.worldbody.add_body(name="object_b", pos=(4, 0, 2))
    object_b.add_freejoint(name="object_b_root")
    object_b.explicitinertial = True
    object_b.ipos = (0, 0, 0)
    object_b.mass = 0.8
    object_b.inertia = (0.1, 0.1, 0.1)
    if rooted_dummy:
        root_mesh = spec.add_mesh(name="object_b_root_mesh")
        root_mesh.make_sphere(1)
        object_b.add_geom(
            name="object_b_root_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="object_b_root_mesh",
        )
    part = object_b.add_body(name="object_b_part")
    hinge = part.add_joint(
        name="object_b_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=(0, 0, 1),
        limited=True,
        range=(-0.5, 0.6),
    )
    hinge.stiffness = (0.4, 0.0, 0.0)
    hinge.springref = 0.1
    hinge.damping = (0.02, 0.0, 0.0)
    hinge.armature = 0.002
    hinge.frictionloss = 0.01
    part.explicitinertial = True
    part.ipos = (0, 0, 0)
    part.mass = 0.2
    part.inertia = (0.01, 0.01, 0.01)
    if full:
        part_mesh = spec.add_mesh(name="object_b_part_mesh")
        part_mesh.make_sphere(1)
        part.add_geom(
            name="object_b_part_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="object_b_part_mesh",
        )

    spec.add_sensor(
        name="object_a_position",
        type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname="object_a",
    )
    spec.compile()
    spec.to_file(str(path))
    return str(path)


def test_joint_and_dof_variant_fields_match_independent_compile_oracle(
    tmp_path: Path,
) -> None:
    sources = tuple(
        _write_joint_variant(tmp_path / f"joint_{variant}.xml", variant)
        for variant in range(2)
    )
    realization = prepare_fixed_variants(
        _plan(sources, FixedVariantLayout.SAME_LAYOUT), sim_dt=0.002
    )

    for row, source in enumerate(sources):
        oracle = mujoco.MjModel.from_xml_path(source)
        for field in VARIANT_FIELDS:
            actual = realization.fields[field][row]
            expected = np.asarray(getattr(oracle, field), dtype=np.float32)
            if field == "geom_aabb":
                expected = expected.reshape(int(oracle.ngeom), 2, 3)
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        assert realization.fields["jnt_range"][row, 1, 0] == pytest.approx(
            oracle.jnt_range[1, 0]
        )


def test_joint_variant_install_survives_set_const_on_cuda(tmp_path: Path) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp fixed-variant runtime tests require CUDA")
    sources = tuple(
        _write_joint_variant(tmp_path / f"device_joint_{variant}.xml", variant)
        for variant in range(2)
    )
    plan = FixedVariantPlan(
        assignment=np.asarray([0, 1, 0], dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(source) for source in sources),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )
    realization = prepare_fixed_variants(plan, sim_dt=0.002)
    device_model = mujoco_warp.put_model(realization.canonical_model)
    expand_model_fields(warp, device_model, 3)
    install_fixed_variant_fields(warp, device_model, realization, plan.assignment)
    data = mujoco_warp.make_data(realization.canonical_model, nworld=3, njmax=64)
    variant_invweight0 = warp.clone(device_model.dof_invweight0)
    mujoco_warp.set_const(device_model, data)
    warp.copy(device_model.dof_invweight0, variant_invweight0)
    warp.synchronize()

    rows = realization.executor_rows(plan.assignment)
    for field in VARIANT_FIELDS:
        np.testing.assert_allclose(
            getattr(device_model, field).numpy(),
            realization.fields[field][rows],
            rtol=3e-5,
            atol=3e-5,
        )
    np.testing.assert_array_equal(
        device_model.dof_invweight0.numpy(), realization.fields["dof_invweight0"][rows]
    )
    oracles = [mujoco.MjModel.from_xml_path(source) for source in sources]
    source_rows = np.asarray(plan.assignment, dtype=np.intp)
    np.testing.assert_allclose(
        device_model.actuator_lengthrange.numpy(),
        np.stack([oracle.actuator_lengthrange for oracle in oracles])[source_rows],
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        device_model.actuator_acc0.numpy(),
        np.stack([oracle.actuator_acc0 for oracle in oracles])[source_rows],
        rtol=3e-5,
        atol=3e-5,
    )


@pytest.mark.parametrize("num_envs", [1, 2, 3])
def test_dataid_installation_preserves_missing_mesh_batch_specialization(
    monkeypatch: pytest.MonkeyPatch, num_envs: int
) -> None:
    monkeypatch.setattr(_variants, "VARIANT_FIELDS", ())
    dataids = np.asarray([[0, -1, 0]], dtype=np.int32)
    matids = np.asarray([[0, -1, -1]], dtype=np.int32)
    realization = FixedVariantRealization(
        canonical_model=SimpleNamespace(ngeom=3),
        source_indices=(0,),
        fields={},
        geom_dataid=dataids,
        geom_matid=matids,
        playback_model_files=("variant",),
    )
    device_model = SimpleNamespace(
        geom_dataid=warp.array(np.zeros((1, 3), dtype=np.int32), device="cpu"),
        geom_matid=warp.array(np.zeros((1, 3), dtype=np.int32), device="cpu"),
    )

    install_fixed_variant_fields(
        warp, device_model, realization, np.zeros(num_envs, dtype=np.int32)
    )

    expected_dataid_rows = max(num_envs, 2)
    assert device_model.geom_dataid.shape == (expected_dataid_rows, 3)
    assert device_model.geom_dataid.is_contiguous
    assert device_model.geom_dataid.strides == (3 * np.int32().itemsize, np.int32().itemsize)
    np.testing.assert_array_equal(
        device_model.geom_dataid.numpy(), np.repeat(dataids, expected_dataid_rows, axis=0)
    )
    assert device_model.geom_matid.shape == (num_envs, 3)
    np.testing.assert_array_equal(
        device_model.geom_matid.numpy(), np.repeat(matids, num_envs, axis=0)
    )


def test_every_derived_refresh_restores_fixed_variant_invweight() -> None:
    expected = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    expected_body = np.asarray([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    model = SimpleNamespace(
        dof_invweight0=np.zeros_like(expected),
        body_invweight0=np.zeros_like(expected_body),
    )
    calls: list[tuple[int, bool]] = []

    def set_const(
        model: Any,
        data: Any,
        *,
        groups: int,
        restore: bool,
    ) -> None:
        del data
        calls.append((groups, restore))
        model.dof_invweight0.fill(-1.0)
        model.body_invweight0.fill(-1.0)

    class FakeWarp:
        @staticmethod
        def copy(destination: np.ndarray, source: np.ndarray) -> None:
            destination[...] = source

    backend = MjwarpBackend.__new__(MjwarpBackend)
    backend._device_model = model
    backend._device_data = object()
    backend._mujoco_warp = SimpleNamespace(
        SetConstGroup=SimpleNamespace(ALL=7, KIN0=1, INERT0=2),
        set_const=set_const,
    )
    backend._warp = FakeWarp()
    backend._fixed_variant_dof_invweight0 = expected
    backend._fixed_variant_body_invweight0 = expected_body

    for restore in (False, True):
        backend._refresh_derived_constants(2, restore=restore)
        np.testing.assert_array_equal(model.dof_invweight0, expected)
        np.testing.assert_array_equal(model.body_invweight0, expected_body)
    assert calls == [(7, False), (7, True)]


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"limited": False}, "changes shared field jnt_limited"),
        ({"contype": 2}, "changes shared field geom_contype"),
        ({"conaffinity": 2}, "changes shared field geom_conaffinity"),
        ({"iterations": 99}, "changes option iterations"),
    ],
)
def test_joint_variants_still_reject_shared_layout_and_options(
    tmp_path: Path,
    overrides: dict[str, Any],
    match: str,
) -> None:
    first = _write_joint_variant(tmp_path / "shared_first.xml", 0)
    second = _write_joint_variant(tmp_path / "shared_second.xml", 0, **overrides)
    with pytest.raises(ValueError, match=match):
        prepare_fixed_variants(
            _plan((first, second), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.002
        )


@pytest.mark.parametrize("field", ["qpos0", "exclude_signature"])
def test_shared_validator_rejects_qpos0_and_exclusion_changes(
    tmp_path: Path,
    field: str,
) -> None:
    source = _write_joint_variant(tmp_path / f"shared_{field}.xml", 0)
    canonical = mujoco.MjModel.from_xml_path(source)
    reference = mujoco.MjModel.from_xml_path(source)
    getattr(reference, field)[...] += 1
    with pytest.raises(ValueError, match=f"changes shared field {field}"):
        _variants._validate_shared_model_parameters(
            1, reference, canonical, np.arange(canonical.ngeom, dtype=np.int32)
        )


@pytest.mark.parametrize(
    ("rewrite", "match"),
    [
        (
            lambda xml: xml.replace("flap_hinge", "renamed_hinge"),
            "changes joint names or order",
        ),
        (
            lambda xml: xml.replace(
                "</worldbody>", '<body name="extra_static"/></worldbody>'
            ),
            "changes public layout field nbody",
        ),
    ],
)
def test_variant_public_names_order_and_scalars_fail_closed(
    tmp_path: Path,
    rewrite: Any,
    match: str,
) -> None:
    first = _write_joint_variant(tmp_path / "public_first.xml", 0)
    second_path = tmp_path / "public_second.xml"
    _write_joint_variant(second_path, 0)
    second_path.write_text(rewrite(second_path.read_text()))
    with pytest.raises(ValueError, match=match):
        prepare_fixed_variants(
            _plan((first, str(second_path)), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.002
        )


@pytest.mark.parametrize("integrator", _INERT_SLOT_INTEGRATORS)
def test_uniform_public_layout_makes_only_fully_absent_subtrees_inert(
    tmp_path: Path,
    integrator: mujoco.mjtIntegrator,
) -> None:
    short = _write_superset_variant(
        tmp_path / "short_superset.xml", full=False, integrator=integrator
    )
    full = _write_superset_variant(
        tmp_path / "full_superset.xml", full=True, integrator=integrator
    )
    realization = prepare_fixed_variants(
        _plan((short, full), FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT), sim_dt=0.002
    )
    canonical = realization.canonical_model
    assert canonical.opt.integrator == integrator

    def body_id(name: str) -> int:
        return int(canonical.body(name).id)

    object_a = body_id("object_a")
    absent_bodies = np.asarray([body_id("object_b"), body_id("object_b_part")])
    epsilon = _variants._INERT_SLOT_EPSILON

    short_oracle = mujoco.MjModel.from_xml_path(short)
    assert realization.fields["body_mass"][0, object_a] == pytest.approx(
        short_oracle.body_mass[short_oracle.body("object_a").id]
    )
    assert realization.fields["body_gravcomp"][0, object_a] == 0.0
    np.testing.assert_allclose(
        realization.fields["body_mass"][0, absent_bodies], epsilon, rtol=0, atol=0
    )
    np.testing.assert_allclose(
        realization.fields["body_inertia"][0, absent_bodies], epsilon, rtol=0, atol=0
    )
    np.testing.assert_allclose(
        realization.fields["body_gravcomp"][0, absent_bodies], 1.0, rtol=0, atol=0
    )
    assert realization.fields["body_subtreemass"][0, body_id("object_b")] == pytest.approx(
        2 * epsilon
    )
    hinge = canonical.joint("object_b_hinge").id
    np.testing.assert_array_equal(
        realization.fields["jnt_range"][0, hinge], [-epsilon, epsilon]
    )
    inverse_epsilon = 1.0 / epsilon
    np.testing.assert_allclose(
        realization.fields["body_invweight0"][0, absent_bodies], inverse_epsilon
    )
    absent_dofs = np.isin(canonical.dof_bodyid, absent_bodies)
    np.testing.assert_allclose(
        realization.fields["dof_invweight0"][0, absent_dofs], inverse_epsilon
    )
    for field in ("dof_armature", "dof_frictionloss"):
        np.testing.assert_array_equal(realization.fields[field][0, absent_dofs], 0.0)
    expected_damping = (
        0.0 if integrator == mujoco.mjtIntegrator.mjINT_RK4 else inverse_epsilon
    )
    np.testing.assert_allclose(
        realization.fields["dof_damping"][0, absent_dofs], expected_damping
    )
    assert realization.fields["jnt_stiffness"][0, hinge] == 0.0
    hinge_qposadr = int(canonical.jnt_qposadr[hinge])
    assert realization.fields["qpos_spring"][0, hinge_qposadr] == canonical.qpos0[hinge_qposadr]
    dynamic_bodies = np.asarray([object_a, *absent_bodies])
    assert np.all(realization.fields["body_mass"][0, dynamic_bodies] > 0)

    for geom_name in ("object_a_optional", "object_b_part_collision"):
        geom = canonical.geom(geom_name).id
        assert realization.geom_dataid[0, geom] == -1
        assert np.all(realization.fields["geom_size"][0, geom] == 0.0)
        assert realization.fields["geom_rbound"][0, geom] == 0.0
    assert set(canonical.sensor(i).name for i in range(canonical.nsensor)) == {
        "object_a_position"
    }
    assert np.all(canonical.sensor_objid == object_a)


def test_uniform_public_dummy_slots_stay_parked_without_contacts_on_cuda(
    tmp_path: Path,
) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp dummy-slot runtime tests require CUDA")
    short = _write_superset_variant(tmp_path / "parked_short.xml", full=False)
    full = _write_superset_variant(tmp_path / "parked_full.xml", full=True)
    plan = FixedVariantPlan(
        assignment=np.asarray([0], dtype=np.int32),
        variants=(ModelSourceDescriptor(short), ModelSourceDescriptor(full)),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    realization = prepare_fixed_variants(plan, sim_dt=0.002)
    canonical = realization.canonical_model
    device_model = mujoco_warp.put_model(canonical)
    expand_model_fields(warp, device_model, 1)
    install_fixed_variant_fields(warp, device_model, realization, plan.assignment)
    data = mujoco_warp.make_data(canonical, nworld=1, nconmax=64, njmax=128)
    variant_invweight0 = warp.clone(device_model.dof_invweight0)
    mujoco_warp.set_const(device_model, data)
    warp.copy(device_model.dof_invweight0, variant_invweight0)

    qpos = np.asarray(canonical.qpos0, dtype=np.float32)[None].copy()
    root = canonical.joint("object_b_root")
    hinge = canonical.joint("object_b_hinge")
    root_qposadr = int(canonical.jnt_qposadr[root.id])
    hinge_qposadr = int(canonical.jnt_qposadr[hinge.id])
    parked = np.concatenate(
        [np.arange(root_qposadr, root_qposadr + 7), [hinge_qposadr]]
    )
    qpos[0, root_qposadr : root_qposadr + 3] = (20, 20, 20)
    data.qpos.assign(qpos)
    data.qvel.zero_()
    for _ in range(240):
        mujoco_warp.step(device_model, data)
    warp.synchronize()

    np.testing.assert_allclose(data.qpos.numpy()[0, parked], qpos[0, parked], atol=1e-5)
    assert np.isfinite(data.qpos.numpy()).all()
    assert np.isfinite(data.sensordata.numpy()).all()
    contact_count = int(data.nacon.numpy()[0])
    contact_geoms = data.contact.geom.numpy()[:contact_count]
    absent_bodies = {canonical.body("object_b").id, canonical.body("object_b_part").id}
    dummy_geoms = [
        geom
        for geom in range(canonical.ngeom)
        if canonical.geom_bodyid[geom] in absent_bodies
    ]
    assert not np.isin(contact_geoms, dummy_geoms).any()


@pytest.mark.parametrize("integrator", _INERT_SLOT_INTEGRATORS)
def test_uniform_public_inert_row_matches_independent_model_on_cuda(
    tmp_path: Path,
    integrator: mujoco.mjtIntegrator,
) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp dummy-slot runtime tests require CUDA")
    short = _write_superset_variant(
        tmp_path / "independent_short.xml", full=False, integrator=integrator
    )
    full = _write_superset_variant(
        tmp_path / "independent_full.xml", full=True, integrator=integrator
    )
    plan = FixedVariantPlan(
        assignment=np.asarray([0], dtype=np.int32),
        variants=(ModelSourceDescriptor(short), ModelSourceDescriptor(full)),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    realization = prepare_fixed_variants(plan, sim_dt=0.002)
    canonical = realization.canonical_model
    assert canonical.opt.integrator == integrator
    device_model = mujoco_warp.put_model(canonical)
    expand_model_fields(warp, device_model, 1)
    install_fixed_variant_fields(warp, device_model, realization, plan.assignment)
    data = mujoco_warp.make_data(canonical, nworld=1, nconmax=64, njmax=128)
    variant_invweight0 = warp.clone(device_model.dof_invweight0)
    mujoco_warp.set_const(device_model, data)
    warp.copy(device_model.dof_invweight0, variant_invweight0)
    data.qpos.assign(np.asarray(canonical.qpos0, dtype=np.float32)[None])
    data.qvel.zero_()

    reference_model = mujoco.MjModel.from_xml_path(short)
    reference_device_model = mujoco_warp.put_model(reference_model)
    reference_data = mujoco_warp.make_data(
        reference_model, nworld=1, nconmax=64, njmax=128
    )
    reference_data.qpos.assign(np.asarray(reference_model.qpos0, dtype=np.float32)[None])
    reference_data.qvel.zero_()
    for _ in range(960):
        mujoco_warp.step(device_model, data)
        mujoco_warp.step(reference_device_model, reference_data)
    warp.synchronize()

    qpos = data.qpos.numpy()[0]
    qvel = data.qvel.numpy()[0]
    reference_qpos = reference_data.qpos.numpy()[0]
    root = canonical.joint("object_a_root")
    reference_root = reference_model.joint("object_a_root")
    root_qposadr = int(canonical.jnt_qposadr[root.id])
    reference_qposadr = int(reference_model.jnt_qposadr[reference_root.id])
    error = np.max(
        np.abs(
            qpos[root_qposadr : root_qposadr + 7]
            - reference_qpos[reference_qposadr : reference_qposadr + 7]
        )
    )
    hinge = canonical.joint("object_b_hinge")
    hinge_qposadr = int(canonical.jnt_qposadr[hinge.id])
    absent_bodies = (canonical.body("object_b").id, canonical.body("object_b_part").id)
    absent_dofs = np.isin(canonical.dof_bodyid, absent_bodies)
    assert error <= 1e-5
    assert abs(qpos[hinge_qposadr] - canonical.qpos0[hinge_qposadr]) <= 1e-5
    assert np.max(np.abs(qvel[absent_dofs])) <= 1e-5
    assert np.isfinite(qpos).all()
    assert np.isfinite(qvel).all()


def test_absent_hinge_stays_parked_behind_a_colliding_parent_on_cuda(tmp_path: Path) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp dummy-slot runtime tests require CUDA")
    short = _write_superset_variant(tmp_path / "rooted_short.xml", full=False, rooted_dummy=True)
    full = _write_superset_variant(tmp_path / "rooted_full.xml", full=True, rooted_dummy=True)
    plan = FixedVariantPlan(
        assignment=np.asarray([0, 0], dtype=np.int32),
        variants=(ModelSourceDescriptor(short), ModelSourceDescriptor(full)),
        layout=FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT,
    )
    realization = prepare_fixed_variants(plan, sim_dt=0.002)
    canonical = realization.canonical_model
    device_model = mujoco_warp.put_model(canonical)
    expand_model_fields(warp, device_model, 2)
    install_fixed_variant_fields(warp, device_model, realization, plan.assignment)
    data = mujoco_warp.make_data(canonical, nworld=2, nconmax=64, njmax=128)
    mujoco_warp.set_const(device_model, data)
    data.qpos.assign(np.tile(canonical.qpos0, (2, 1)).astype(np.float32))
    data.qvel.zero_()
    hinge = canonical.joint("object_b_hinge")
    qposadr = int(canonical.jnt_qposadr[hinge.id])
    dofadr = int(canonical.jnt_dofadr[hinge.id])
    for _ in range(240):
        mujoco_warp.step(device_model, data)
    warp.synchronize()

    np.testing.assert_allclose(data.qpos.numpy()[:, qposadr], 0.0, atol=1e-5)
    np.testing.assert_allclose(data.qvel.numpy()[:, dofadr], 0.0, atol=1e-5)
    assert int(data.nacon.numpy()[0]) > 0


def test_same_layout_preparation_matches_independent_compile_oracle(tmp_path: Path) -> None:
    sphere = _write_variant(tmp_path / "sphere.xml", "sphere", rgba="1 0 0 1")
    cone = _write_variant(tmp_path / "cone.xml", "cone", rgba="0 0 1 1", mass=2.0)
    realization = prepare_fixed_variants(
        _plan((sphere, cone), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.01
    )

    assert realization.canonical_model.nmesh == 2
    assert realization.canonical_model.nmat == 2
    assert not np.array_equal(realization.geom_dataid[0], realization.geom_dataid[1])
    assert not np.array_equal(realization.geom_matid[0], realization.geom_matid[1])
    for variant, source in enumerate((sphere, cone)):
        oracle = mujoco.MjModel.from_xml_path(source)
        for field in VARIANT_FIELDS:
            actual = realization.fields[field][variant]
            expected = np.asarray(getattr(oracle, field), dtype=np.float32)
            if field == "geom_aabb":
                expected = expected.reshape(int(oracle.ngeom), 2, 3)
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


def test_uniform_public_layout_uses_stable_optional_mesh_slots(tmp_path: Path) -> None:
    short = _write_variant(tmp_path / "short.xml", "sphere", rgba="1 0 0 1")
    long = _write_variant(tmp_path / "long.xml", "cone", extra_mesh=True, rgba="0 0 1 1")
    realization = prepare_fixed_variants(
        _plan((short, long), FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT), sim_dt=0.01
    )

    short_oracle = mujoco.MjModel.from_xml_path(short)
    long_oracle = mujoco.MjModel.from_xml_path(long)
    for variant, oracle in enumerate((short_oracle, long_oracle)):
        np.testing.assert_allclose(
            realization.fields["body_mass"][variant],
            oracle.body_mass,
            rtol=2e-6,
            atol=2e-6,
        )
    optional = mujoco.mj_name2id(
        realization.canonical_model, mujoco.mjtObj.mjOBJ_GEOM, "tool_collision_extra"
    )
    assert realization.geom_dataid[0, optional] == -1
    assert realization.geom_dataid[1, optional] >= 0
    assert np.all(realization.fields["geom_size"][0, optional] == 0.0)
    assert np.all(realization.fields["geom_rbound"][0, optional] == 0.0)


def test_uniform_public_layout_allows_optional_slots_to_change_body_simple(
    tmp_path: Path,
) -> None:
    def write_tool(path: Path, *, headed: bool) -> str:
        spec = mujoco.MjSpec()
        handle = spec.add_mesh(name="handle")
        handle.make_sphere(2)
        tool = spec.worldbody.add_body(name="tool", pos=(0, 0, 0))
        tool.add_freejoint(name="root")
        tool.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="handle")
        tool.explicitinertial = True
        if headed:
            head = spec.add_mesh(name="head")
            head.make_sphere(1)
            tool.add_geom(
                name="head",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="head",
                pos=(0.056, 0.0, 0.0),
            )
            tool.ipos = (0.0288, 0.0, 0.0)
            tool.mass = 0.0577
            tool.inertia = (2.7e-05, 6.9e-05, 6.3e-05)
        else:
            # The inertial position must be set: MjSpec leaves it at its NaN
            # "unspecified" sentinel, and MuJoCo 4.0's to_file() then drops the
            # whole <inertial> element, so the reloaded source would derive a
            # mesh inertia instead of this origin-centred diagonal one.
            tool.ipos = (0.0, 0.0, 0.0)
            tool.mass = 0.0371
            tool.inertia = (4.7e-06, 4.3e-05, 4.1e-05)
        spec.compile()
        spec.to_file(str(path))
        return str(path)

    headed = write_tool(tmp_path / "headed.xml", headed=True)
    headless = write_tool(tmp_path / "headless.xml", headed=False)
    for path, mass in ((headed, 0.0577), (headless, 0.0371)):
        source = mujoco.MjModel.from_xml_path(path)
        assert source.body_mass[source.body("tool").id] == pytest.approx(mass)
    realization = prepare_fixed_variants(
        _plan((headed, headless), FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT), sim_dt=0.01
    )

    canonical = realization.canonical_model
    tool_body = mujoco.mj_name2id(canonical, mujoco.mjtObj.mjOBJ_BODY, "tool")
    headless_oracle = mujoco.MjModel.from_xml_path(headless)
    assert int(canonical.body_simple[tool_body]) == 0
    assert int(headless_oracle.body_simple[headless_oracle.body("tool").id]) == 1


def test_same_layout_rejects_different_geom_counts(tmp_path: Path) -> None:
    short = _write_variant(tmp_path / "short.xml", "sphere")
    long = _write_variant(tmp_path / "long.xml", "cone", extra_mesh=True)

    with pytest.raises(ValueError, match="changes geom layout"):
        prepare_fixed_variants(_plan((short, long), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.01)


def test_same_layout_rejects_unnamed_variant_geoms_with_packaging_diagnostic(
    tmp_path: Path,
) -> None:
    named = _write_variant(tmp_path / "named.xml", "sphere")
    unnamed_path = tmp_path / "unnamed.xml"
    unnamed = _write_variant(unnamed_path, "cone")
    unnamed_path.write_text(unnamed_path.read_text().replace('name="tool_collision" ', ""))

    with pytest.raises(ValueError, match="fixed variant 1 geoms must have unique, non-empty names"):
        prepare_fixed_variants(_plan((named, unnamed), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.01)


def test_contact_parameters_match_independent_compile_oracle(tmp_path: Path) -> None:
    sphere = _write_variant(tmp_path / "sphere.xml", "sphere")
    slippery = _write_variant(
        tmp_path / "slippery.xml",
        "sphere",
        friction=0.1,
        solref=(0.03, 1.4),
        solimp=(0.8, 0.9, 0.95, 0.001, 0.5),
        margin=0.002,
        gap=0.001,
    )

    realization = prepare_fixed_variants(
        _plan((sphere, slippery), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.01
    )

    for row, source in enumerate((sphere, slippery)):
        oracle = mujoco.MjModel.from_xml_path(source)
        for field in ("geom_friction", "geom_solref", "geom_solimp", "geom_margin", "geom_gap"):
            np.testing.assert_allclose(
                realization.fields[field][row], getattr(oracle, field), rtol=2e-6, atol=2e-6
            )


@pytest.mark.parametrize("field", ["geom_condim", "geom_priority"])
def test_shared_contact_topology_fields_fail_closed(tmp_path: Path, field: str) -> None:
    source = _write_variant(tmp_path / f"shared_{field}.xml", "sphere")
    canonical = mujoco.MjModel.from_xml_path(source)
    reference = mujoco.MjModel.from_xml_path(source)
    getattr(reference, field)[...] += 1
    with pytest.raises(ValueError, match=f"changes shared field {field}"):
        _variants._validate_shared_model_parameters(
            1, reference, canonical, np.arange(canonical.ngeom, dtype=np.int32)
        )


def test_texture_backed_materials_are_pooled_per_variant(tmp_path: Path) -> None:
    sources: list[str] = []
    for name, rgb1 in (("red", "1 0 0"), ("blue", "0 0 1")):
        path = tmp_path / f"{name}.xml"
        path.write_text(
            f"""
            <mujoco>
              <asset>
                <texture name="tex" type="skybox" builtin="gradient" width="16"
                         rgb1="{rgb1}" rgb2="0 0 0"/>
                <material name="tool_material" texture="tex"/>
              </asset>
              <worldbody>
                <body name="tool"><freejoint/>
                  <geom name="tool_collision" type="sphere" size="0.1"
                        material="tool_material"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        sources.append(str(path))

    realization = prepare_fixed_variants(
        _plan((sources[0], sources[1]), FixedVariantLayout.SAME_LAYOUT), sim_dt=0.01
    )
    assert realization.canonical_model.ntex == 2
    assert realization.canonical_model.nmat == 2
    assert realization.geom_matid[0, -1] != realization.geom_matid[1, -1]


def test_mjwarp_fixed_variant_backend_defaults_playback_and_graph_safe_step(
    tmp_path: Path,
) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp fixed-variant runtime tests require CUDA")
    torch = pytest.importorskip("torch")

    sphere = _write_variant(tmp_path / "sphere.xml", "sphere", rgba="1 0 0 1")
    cone = _write_variant(tmp_path / "cone.xml", "cone", rgba="0 0 1 1", mass=2.0)
    plan = _plan((sphere, cone), FixedVariantLayout.SAME_LAYOUT)
    backend = MjwarpBackend(
        SceneCfg(model_file=sphere, fixed_variant_plan=plan),
        num_envs=3,
        sim_dt=0.01,
        base_name="tool",
        add_body_sensors=True,
    )

    capabilities = backend.get_dr_capabilities()
    assert capabilities.fixed_variant_rejections(plan) == ()
    assert capabilities.supports_per_env_playback
    with pytest.raises(ValueError, match="explicit env_index"):
        backend.get_playback_model()
    assert backend.get_playback_model(0) == sphere
    assert backend.get_playback_model(1) == cone
    assert backend.get_playback_model(2) == sphere

    mass_default = backend.get_reset_term_default("body_mass")
    size_default = backend.get_reset_term_default("geom_size")
    assert mass_default.shape == (3, backend.model.body_mass.shape[1])
    assert size_default.shape == (3, *backend._dr_geom_size.shape[1:])
    assert not mass_default.flags.writeable
    assert not size_default.flags.writeable
    assert not np.allclose(mass_default[0], mass_default[1])

    expected_invweight0 = np.stack(
        [
            np.asarray(mujoco.MjModel.from_xml_path(source).dof_invweight0, dtype=np.float32)
            for source in (sphere, cone)
        ]
    )[np.asarray(plan.assignment, dtype=np.intp)]
    for field in ("dof_invweight0", "actuator_acc0"):
        oracle = np.stack(
            [
                np.asarray(getattr(mujoco.MjModel.from_xml_path(source), field))
                for source in (sphere, cone)
            ]
        )
        device_values = np.asarray(getattr(backend.model, field).numpy())
        np.testing.assert_allclose(
            device_values,
            oracle[np.asarray(plan.assignment, dtype=np.intp)],
            rtol=2e-6,
            atol=2e-6,
        )

    rows = np.array([0, 1, 2], dtype=np.int32)
    qpos = np.tile(backend.get_default_qpos(), (3, 1))
    qvel = np.zeros((3, backend.get_init_qvel().size), dtype=np.float32)
    backend._host_set_state(
        rows,
        qpos,
        qvel,
    )
    original_mass = backend.model.body_mass.numpy().copy()
    requested_mass = backend.get_reset_term_default("body_mass")[1].copy()
    requested_mass[-1] *= 1.25
    backend._host_step(np.zeros((3, backend.num_actuators), dtype=np.float32), nsteps=2)
    backend._host_set_state(
        np.array([1], dtype=np.int32),
        qpos[1:2],
        qvel[1:2],
        randomization=TensorResetRandomizationPayload(
            body_mass=torch.as_tensor(requested_mass[None])
        ),
    )
    committed_mass = backend.model.body_mass.numpy()
    np.testing.assert_allclose(committed_mass[0], original_mass[0], rtol=2e-6)
    np.testing.assert_allclose(committed_mass[1, -1], requested_mass[-1], rtol=2e-6)
    np.testing.assert_allclose(committed_mass[2], original_mass[2], rtol=2e-6)
    np.testing.assert_array_equal(backend.model.dof_invweight0.numpy(), expected_invweight0)
    backend._host_step(np.zeros((3, backend.num_actuators), dtype=np.float32), nsteps=2)
    assert np.isfinite(backend.get_physics_state()).all()
    assert backend._cuda_graph_enabled


def test_canonical_reset_term_default_has_model_tail(tmp_path: Path) -> None:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp canonical default test requires CUDA")
    source = _write_variant(tmp_path / "canonical.xml", "sphere")
    backend = MjwarpBackend(SceneCfg(model_file=source), num_envs=2, sim_dt=0.01)

    values = backend.get_reset_term_default("body_mass")
    assert values.shape == (int(backend.model.body_mass.shape[1]),)
    assert not values.flags.writeable


def _pool_assets_retained(
    canonical_spec: Any,
    specs: Mapping[int, Any],
    references: Mapping[int, Any],
    source_indices: tuple[int, ...],
    canonical_index: int,
) -> tuple[dict[int, dict[int, int]], dict[int, dict[int, int]]]:
    """Pre-streaming asset pooling, kept verbatim as a bit-identity oracle."""

    mesh_pool: dict[tuple[Any, ...], str] = {}
    material_pool: dict[tuple[Any, ...], str] = {}
    texture_pool: dict[tuple[Any, ...], str] = {}
    for mesh in canonical_spec.meshes:
        mesh_pool[_variants._mesh_key(canonical_spec, mesh)] = mesh.name
    for material in canonical_spec.materials:
        material_pool[_variants._material_key(canonical_spec, material, ())] = material.name

    mesh_names_by_variant: list[dict[str, str]] = []
    material_names_by_variant: list[dict[str, str]] = []
    for source_index in source_indices:
        spec = specs[source_index]
        variant = source_index
        mesh_names: dict[str, str] = {}
        for mesh in spec.meshes:
            if variant == canonical_index:
                pooled_name = mesh.name
            else:
                key = _variants._mesh_key(spec, mesh)
                pooled_name = mesh_pool.get(key)
                if pooled_name is None:
                    pooled_name = _variants._copy_mesh(canonical_spec, spec, mesh, variant)
                    mesh_pool[key] = pooled_name
            if mesh.name in mesh_names:
                raise ValueError(f"fixed variant {variant} has duplicate mesh name {mesh.name!r}")
            mesh_names[mesh.name] = pooled_name
        mesh_names_by_variant.append(mesh_names)

        material_names: dict[str, str] = {}
        for material in spec.materials:
            if variant == canonical_index:
                pooled_name = material.name
            else:
                pooled_textures = tuple(
                    _variants._pool_texture(canonical_spec, spec, texture, texture_pool)
                    if texture
                    else ""
                    for texture in _variants._material_texture_names(material)
                )
                key = _variants._material_key(spec, material, pooled_textures)
                pooled_name = material_pool.get(key)
                if pooled_name is None:
                    pooled_name = _variants._copy_material(
                        canonical_spec,
                        spec,
                        material,
                        variant,
                        pooled_textures,
                    )
                    material_pool[key] = pooled_name
            if material.name in material_names:
                raise ValueError(
                    f"fixed variant {variant} has duplicate material name {material.name!r}"
                )
            material_names[material.name] = pooled_name
        material_names_by_variant.append(material_names)

    canonical = canonical_spec.compile()
    mesh_maps: dict[int, dict[int, int]] = {}
    material_maps: dict[int, dict[int, int]] = {}
    for source_index, reference, mesh_names, material_names in zip(
        source_indices,
        [references[source] for source in source_indices],
        mesh_names_by_variant,
        material_names_by_variant,
        strict=True,
    ):
        mesh_map = {
            int(reference.mesh(name).id): int(canonical.mesh(pooled_name).id)
            for name, pooled_name in mesh_names.items()
        }
        material_map = {
            int(reference.material(name).id): int(canonical.material(pooled_name).id)
            for name, pooled_name in material_names.items()
        }
        mesh_maps[source_index] = mesh_map
        material_maps[source_index] = material_map
    return mesh_maps, material_maps


def _prepare_fixed_variants_retained(
    plan: FixedVariantPlan,
    *,
    sim_dt: float,
    sensor_body_names: tuple[str, ...] = (),
) -> FixedVariantRealization:
    """Retained-memory realization oracle for the current variant contract."""

    assigned_indices = {int(source) for source in plan.assignment}
    retained_specs: dict[int, Any] = {}
    retained_references: dict[int, Any] = {}
    canonical_index = 0
    canonical_ngeom = -1

    def compile_source(index: int, descriptor: Any) -> tuple[Any, Any]:
        path = Path(descriptor.model_file)
        if not path.is_file():
            raise ValueError(f"fixed variant {index} model source does not exist: {path}")
        try:
            spec = _variants._load_spec(path)
            _variants._inject_tracking_sensors(spec, sensor_body_names)
            reference = spec.copy().compile()
        except Exception as exc:
            raise ValueError(
                f"fixed variant {index} model source could not be loaded or compiled: {path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return spec, reference

    for index, descriptor in enumerate(plan.variants):
        spec, reference = compile_source(index, descriptor)
        if int(reference.ngeom) > canonical_ngeom:
            previous_canonical = canonical_index
            canonical_index = index
            canonical_ngeom = int(reference.ngeom)
            if previous_canonical not in assigned_indices:
                retained_specs.pop(previous_canonical, None)
                retained_references.pop(previous_canonical, None)
        if index in assigned_indices or index == canonical_index:
            retained_specs[index] = spec
            retained_references[index] = reference
        else:
            del spec, reference

    selected_indices = tuple(sorted(assigned_indices | {canonical_index}))
    canonical_spec = retained_specs[canonical_index].copy()
    mesh_maps, material_maps = _pool_assets_retained(
        canonical_spec,
        retained_specs,
        retained_references,
        selected_indices,
        canonical_index,
    )
    canonical = canonical_spec.compile()

    selected_geom_maps: dict[int, np.ndarray] = {}
    for index, descriptor in enumerate(plan.variants):
        _spec, reference = compile_source(index, descriptor)
        geom_map = _variants._validate_layout(plan.layout.value, index, reference, canonical)
        _variants._validate_shared_model_parameters(index, reference, canonical, geom_map)
        _variants._validate_shared_options(index, reference, canonical)
        if index in retained_references:
            selected_geom_maps[index] = geom_map
        del _spec, reference

    field_values = {
        name: np.broadcast_to(
            _variants._canonical_field(canonical, name),
            (len(selected_indices), *_variants._canonical_field(canonical, name).shape),
        ).copy()
        for name in VARIANT_FIELDS
    }
    dataids = np.full((len(selected_indices), int(canonical.ngeom)), -1, dtype=np.int32)
    matids = np.full((len(selected_indices), int(canonical.ngeom)), -1, dtype=np.int32)
    geom_present = np.zeros((len(selected_indices), int(canonical.ngeom)), dtype=bool)
    for row, source_index in enumerate(selected_indices):
        geom_map = selected_geom_maps[source_index]
        geom_present[row, geom_map] = True
        for name in _variants._GEOM_FIELDS:
            field_values[name][row, ~geom_present[row]] = 0.0

    for row, source_index in enumerate(selected_indices):
        reference = retained_references[source_index]
        geom_map = selected_geom_maps[source_index]
        for name in VARIANT_FIELDS:
            values = np.asarray(getattr(reference, name), dtype=np.float32)
            if name == "geom_aabb":
                values = values.reshape(int(reference.ngeom), 2, 3)
            if name in _variants._GEOM_FIELDS:
                field_values[name][row, geom_map] = values
            elif name in _variants._ALIGNED_VARIANT_FIELDS:
                if values.shape != field_values[name].shape[1:]:
                    raise ValueError(
                        f"fixed variant {source_index} changes aligned layout field {name}: "
                        f"{values.shape} != {field_values[name].shape[1:]}"
                    )
                field_values[name][row] = values
            else:
                raise AssertionError(name)

        source_dataids = np.asarray(reference.geom_dataid, dtype=np.int32)
        source_matids = np.asarray(reference.geom_matid, dtype=np.int32)
        for source_geom, canonical_geom in enumerate(geom_map):
            source_dataid = int(source_dataids[source_geom])
            if source_dataid >= 0:
                fallback = (
                    source_dataid
                    if _variants._same_non_mesh_asset(
                        reference, canonical, source_geom, canonical_geom
                    )
                    else -1
                )
                dataids[row, canonical_geom] = mesh_maps[source_index].get(source_dataid, fallback)
            source_matid = int(source_matids[source_geom])
            if source_matid >= 0:
                matids[row, canonical_geom] = material_maps[source_index][source_matid]

    if plan.layout.value == "uniform_public_layout":
        for row, source_index in enumerate(selected_indices):
            absent_bodies = _variants._absent_body_slots(
                canonical, selected_geom_maps[source_index]
            )
            _variants._make_absent_slots_inert(field_values, canonical, row, absent_bodies)
    required_hulls = _variants._required_collision_mesh_ids(canonical, geom_present, dataids)
    canonical = _variants._ensure_mesh_hulls(canonical_spec, canonical, required_hulls)
    canonical.opt.timestep = float(sim_dt)
    _variants._validate_collision_mesh_hulls(canonical, selected_indices, geom_present, dataids)

    for values in field_values.values():
        values.setflags(write=False)
    dataids.setflags(write=False)
    matids.setflags(write=False)
    return FixedVariantRealization(
        canonical_model=canonical,
        source_indices=selected_indices,
        fields=dict(field_values),
        geom_dataid=dataids,
        geom_matid=matids,
        playback_model_files=tuple(
            str(Path(plan.variants[source].model_file)) for source in selected_indices
        ),
        report_requested=tuple(
            _variants.mujoco_model_configuration(retained_references[source], mujoco)
            for source in selected_indices
        ),
    )


def _realization_digest(realization: FixedVariantRealization, path: Path) -> dict[str, Any]:
    """Hash every output of a realization, including the canonical model."""

    mujoco.mj_saveModel(realization.canonical_model, str(path))
    return {
        "canonical_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_indices": realization.source_indices,
        "fields": {
            name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for name, value in sorted(realization.fields.items())
        },
        "geom_dataid_sha256": hashlib.sha256(realization.geom_dataid.tobytes()).hexdigest(),
        "geom_matid_sha256": hashlib.sha256(realization.geom_matid.tobytes()).hexdigest(),
        "playback_model_files": realization.playback_model_files,
        "report_requested": realization.report_requested,
    }


def _texture_backed_sources(tmp_path: Path) -> tuple[str, str]:
    sources: list[str] = []
    for name, rgb1 in (("red", "1 0 0"), ("blue", "0 0 1")):
        path = tmp_path / f"{name}.xml"
        path.write_text(
            f"""
            <mujoco>
              <asset>
                <texture name="tex" type="skybox" builtin="gradient" width="16"
                         rgb1="{rgb1}" rgb2="0 0 0"/>
                <material name="tool_material" texture="tex"/>
              </asset>
              <worldbody>
                <body name="tool"><freejoint/>
                  <geom name="tool_collision" type="sphere" size="0.1"
                        material="tool_material"/>
                </body>
              </worldbody>
            </mujoco>
            """
        )
        sources.append(str(path))
    return sources[0], sources[1]


@pytest.mark.parametrize(
    ("catalog", "layout", "assignment"),
    [
        ("same_layout", FixedVariantLayout.SAME_LAYOUT, [0, 1, 0]),
        ("joint_variant", FixedVariantLayout.SAME_LAYOUT, [0, 1, 0]),
        ("uniform_public", FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT, [0, 1, 0]),
        ("uniform_public_unassigned_canonical", FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT, [0]),
        ("uniform_public_inert", FixedVariantLayout.UNIFORM_PUBLIC_LAYOUT, [0]),
        ("texture_backed", FixedVariantLayout.SAME_LAYOUT, [0, 1, 1]),
    ],
)
def test_streaming_preparation_is_bit_identical_to_retained_oracle(
    tmp_path: Path,
    catalog: str,
    layout: FixedVariantLayout,
    assignment: list[int],
) -> None:
    """Streaming construction must reproduce the retained build bit-for-bit."""
    if catalog == "same_layout":
        paths = (
            _write_variant(tmp_path / "sphere.xml", "sphere", rgba="1 0 0 1"),
            _write_variant(tmp_path / "cone.xml", "cone", rgba="0 0 1 1", mass=2.0),
        )
    elif catalog == "joint_variant":
        paths = tuple(
            _write_joint_variant(tmp_path / f"oracle_joint_{variant}.xml", variant)
            for variant in range(2)
        )
    elif catalog == "uniform_public_inert":
        paths = (
            _write_superset_variant(tmp_path / "oracle_short.xml", full=False),
            _write_superset_variant(tmp_path / "oracle_full.xml", full=True),
        )
    elif catalog.startswith("uniform_public"):
        paths = (
            _write_variant(tmp_path / "short.xml", "sphere", rgba="1 0 0 1"),
            _write_variant(tmp_path / "long.xml", "cone", extra_mesh=True, rgba="0 0 1 1"),
        )
    else:
        paths = _texture_backed_sources(tmp_path)
    plan = FixedVariantPlan(
        assignment=np.asarray(assignment, dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(path) for path in paths),
        layout=layout,
    )

    expected = _realization_digest(
        _prepare_fixed_variants_retained(plan, sim_dt=0.01), tmp_path / "oracle.bin"
    )
    actual = _realization_digest(
        prepare_fixed_variants(plan, sim_dt=0.01), tmp_path / "streaming.bin"
    )
    assert actual == expected


@pytest.mark.parametrize(
    "fault",
    ["missing_source", "geom_layout", "shared_field"],
)
def test_streaming_faults_match_retained_oracle(tmp_path: Path, fault: str) -> None:
    """Fault injection: error type, message, and ordering must not change."""
    named = _write_variant(tmp_path / "named.xml", "sphere")
    if fault == "missing_source":
        other = str(tmp_path / "missing.xml")
        layout = FixedVariantLayout.SAME_LAYOUT
    elif fault == "geom_layout":
        other = _write_variant(tmp_path / "long.xml", "cone", extra_mesh=True)
        layout = FixedVariantLayout.SAME_LAYOUT
    else:
        other = _write_variant(tmp_path / "condim.xml", "sphere", condim=4)
        layout = FixedVariantLayout.SAME_LAYOUT
    plan = FixedVariantPlan(
        assignment=np.asarray([0], dtype=np.int32),
        variants=(ModelSourceDescriptor(named), ModelSourceDescriptor(other)),
        layout=layout,
    )

    with pytest.raises(ValueError) as oracle_exc:
        _prepare_fixed_variants_retained(plan, sim_dt=0.01)
    with pytest.raises(ValueError) as streaming_exc:
        prepare_fixed_variants(plan, sim_dt=0.01)
    assert str(streaming_exc.value) == str(oracle_exc.value)


def test_streaming_build_releases_variant_specs_and_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Variant pool construction must not retain one spec/model per variant.

    A compiled MjSpec embeds the full mesh payload, so retaining one per
    assigned variant OOMed large catalogs on the MJWarp backend, mirroring
    unilabsim/unisim#280 on the CPU path.  The streaming build keeps only the
    canonical model plus small per-variant snapshot rows.
    """
    paths = tuple(
        _write_variant(tmp_path / f"variant_{index}.xml", "sphere", mass=1.0 + index * 0.1)
        for index in range(6)
    )
    plan = FixedVariantPlan(
        assignment=np.arange(6, dtype=np.int32),
        variants=tuple(ModelSourceDescriptor(path) for path in paths),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )

    original_from_file = mujoco.MjSpec.from_file
    original_compile = mujoco.MjSpec.compile
    spec_refs: list[weakref.ref[mujoco.MjSpec]] = []
    model_refs: list[weakref.ref[mujoco.MjModel]] = []

    def tracked_from_file(*args: object, **kwargs: object) -> mujoco.MjSpec:
        spec = original_from_file(*args, **kwargs)
        spec_refs.append(weakref.ref(spec))
        return spec

    def tracked_compile(self: mujoco.MjSpec, *args: object, **kwargs: object) -> mujoco.MjModel:
        model = original_compile(self, *args, **kwargs)
        model_refs.append(weakref.ref(model))
        return model

    monkeypatch.setattr(mujoco.MjSpec, "from_file", staticmethod(tracked_from_file))
    monkeypatch.setattr(mujoco.MjSpec, "compile", tracked_compile)
    realization = prepare_fixed_variants(plan, sim_dt=0.01)
    gc.collect()
    alive_specs = sum(ref() is not None for ref in spec_refs)
    alive_models = sum(ref() is not None for ref in model_refs)
    assert alive_specs == 0
    # Only the canonical model stays; the per-variant realizations are gone.
    assert alive_models == 1
    assert realization.canonical_model.ngeom > 0
