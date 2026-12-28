"""EnJade contract, CUDA transfer and native parity tests."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unisim import (
    CapabilityCondition,
    DeformableMesh,
    SemanticRequirements,
    SupportLevel,
    create_backend,
    get_adapter_capabilities,
)
from unisim.backend.enjade import EnJadeBackend, EnJadeDependencyError, dependencies
from unisim.backend.enjade.tensor_io import TensorIO
from unisim.conformance import assert_backend_conformance
from unisim.dr.types import ModelSourceDescriptor
from unisim.errors import BackendCapability, BackendError
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec


def test_inventory():
    report = get_adapter_capabilities("enjade")
    for feature in (
        "asset.urdf",
        "tensor.stepping",
        "tensor.state_views",
        "tensor.selected_reset",
        "reset.state",
        "contact.query",
    ):
        assert report.get(feature).support is SupportLevel.EXACT
    assert (
        report.get("root.free", configuration={"enjade_fixed_base": "false"}).support
        is SupportLevel.EXACT
    )
    assert report.get("asset.mjcf").support is SupportLevel.EXACT
    assert report.get("entity.multiple").support is SupportLevel.UNKNOWN
    config = {
        "entity.asset_format": "mjcf",
        "entity.variant": "none",
        "entity.topology": "mounted_articulation",
    }
    assert report.get("entity.multiple", configuration=config).support is SupportLevel.EXACT


@pytest.mark.parametrize("requested", [False, True])
def test_composed_self_collision_reaches_source_loader(tmp_path, monkeypatch, requested):
    pytest.importorskip("mujoco")
    path = tmp_path / "arm.xml"
    path.write_text(
        '<mujoco><worldbody><body name="base"><geom size=".01"/>'
        '<body name="link" pos="0 0 .1"><joint name="hinge"/><geom size=".01"/>'
        "</body></body></worldbody><actuator>"
        '<position name="drive" joint="hinge" kp="20"/></actuator></mujoco>'
    )
    arm = SceneEntitySpec(
        "arm", ModelSourceDescriptor(str(path)), root_mode="fixed", self_collision=requested
    )
    scene = SceneCfg(entity_assets=(arm,))
    if requested:
        with pytest.raises(ValueError, match="enjade_self_collision conflicts"):
            EnJadeBackend(scene, enjade_self_collision=False)

    # Compile the actual MJCF, stopping at the SDK boundary without a GPU.
    torch = SimpleNamespace(
        cuda=SimpleNamespace(device=nullcontext), inference_mode=nullcontext, no_grad=nullcontext
    )
    monkeypatch.setattr(dependencies, "load_runtime", lambda **kwargs: (None, torch))
    monkeypatch.setattr("unisim.backend.enjade.backend.simulation_config", lambda *args: None)

    def inspect_source(*args, **kwargs):
        assert kwargs["mjcf"].njnt == 1
        assert kwargs["self_collision"] is (True if requested else None)
        raise EnJadeDependencyError("reached native loader")

    monkeypatch.setattr("unisim.backend.enjade.backend.resolve_source", inspect_source)
    backend = object.__new__(EnJadeBackend)
    try:
        with pytest.raises(EnJadeDependencyError, match="reached native loader"):
            backend.__init__(scene)
    finally:
        if backend._composed_scene is not None:
            backend._composed_scene.close()


def test_missing_sdk(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(dependencies.importlib, "import_module", missing)
    with pytest.raises(EnJadeDependencyError, match="CUDA Torch"):
        create_backend("enjade", SceneCfg(model_file="missing.urdf"))


@pytest.mark.parametrize(
    "options",
    [
        {"enjade_control_mode": "velocity"},
        {"enjade_kp": -1},
        {"enjade_kd": np.nan},
        {"num_envs": 0},
        {"sim_dt": np.inf},
        {"enjade_device": "cpu"},
        {"enjade_sweeps": False},
    ],
)
def test_invalid_setup(options):
    with pytest.raises(ValueError):
        create_backend("enjade", SceneCfg(model_file="robot.urdf"), **options)


def test_unsupported_scene():
    with pytest.raises(ValueError, match="urdf"):
        create_backend("enjade", SceneCfg(model_file="robot.stl"))
    # MJCF scenes are bridged through URDF export, but only for fixed bases.
    with pytest.raises(NotImplementedError, match="fixed-base"):
        create_backend("enjade", SceneCfg(model_file="robot.xml"), enjade_fixed_base=False)
    with pytest.raises(NotImplementedError):
        create_backend(
            "enjade",
            SceneCfg(model_file="robot.urdf"),
            enjade_fixed_base=False,
            enjade_joint_io=False,
        )


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.version.cuda or not torch.cuda.is_available():
        pytest.skip("requires CUDA Torch")
    return torch


@pytest.mark.parametrize("column", [0, 2])
def test_cuda_graph_transfers(cuda, column):
    torch = cuda
    model = SimpleNamespace(
        joints=["a", "b"], shell_names=["sheet"], vertex_slice=lambda name: slice(1, 4)
    )
    worlds = [
        SimpleNamespace(
            model=model,
            joint_state=torch.randn(2, 3, device="cuda"),
            joint_control=torch.ones(2, 5, device="cuda"),
            position_data=torch.randn(5, 3, device="cuda"),
            velocity=torch.randn(5, 3, device="cuda"),
        )
        for _ in range(2)
    ]
    run = SimpleNamespace(reset_mask=torch.zeros(2, device="cuda", dtype=torch.bool))
    io = TensorIO(torch, SimpleNamespace(worlds=worlds), run, column, 20, 1)
    ctrl = torch.tensor([[0.3, 0.1], [-0.3, 0.2]], device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        io.upload(ctrl)
        worlds[1].joint_state.add_(1)
        io.refresh()
    for i, w in enumerate(worlds):
        expected = torch.zeros_like(w.joint_control)
        expected[:, column] = ctrl[i]
        if column == 0:
            expected[:, 3] = 20
            expected[:, 4] = 1
        torch.testing.assert_close(w.joint_control, expected)
        torch.testing.assert_close(io.views["qpos"][i], w.joint_state[:, 0])
        torch.testing.assert_close(io.views["qvel"][i], w.joint_state[:, 2])
        torch.testing.assert_close(io.cloth["sheet"]["positions"][i], w.position_data[1:4])
    for bad in (ctrl.t(), ctrl.cpu(), ctrl.double(), ctrl * torch.nan, ctrl[0]):
        with pytest.raises(ValueError):
            io.upload(bad)


@pytest.fixture
def arm():
    return str(Path(__file__).resolve().parents[2] / "contract/fixtures/enjade_arm.urdf")


@pytest.mark.parametrize("mode", ["position", "effort"])
@pytest.mark.parametrize("joint_io", [False, True])
def test_native_rollout_and_reset(arm, cuda, mode, joint_io):
    torch = cuda
    sdk = pytest.importorskip("enjade")
    cloth = {"sheet": sdk.ClothCfg(position=(0.3, 0, 0.15))}
    planes = {"floor": sdk.PlaneCfg()}
    backend = create_backend(
        "enjade",
        SceneCfg(model_file=arm),
        num_envs=2,
        sim_dt=1 / 120,
        enjade_control_mode=mode,
        **({} if joint_io else {"enjade_joint_io": False}),
        enjade_sweeps=5,
        enjade_solver_inner=10,
        enjade_cloth=cloth,
        enjade_planes=planes,
    )
    assert_backend_conformance(backend)
    backend.reset_default()
    assert (BackendCapability.STATE_WRITE in backend.capability_flags) is joint_io
    assert backend.get_tensor_capabilities().selected_reset is joint_io
    assert backend.get_tensor_capabilities().stepping
    capabilities = backend.get_capabilities()
    for feature in (
        "deformable.reset.packed",
        "tensor.tracked_body_views",
        "tensor.sensor_views",
        "tensor.selected_reset",
        "tensor.selected_reset_publication",
        "tensor.reset_randomization",
        "tensor.device_reset_randomization",
    ):
        assert capabilities.get(feature).support is (
            SupportLevel.EXACT if joint_io else SupportLevel.UNSUPPORTED
        )
    assert backend.get_actuator_names() == ("shoulder",)
    state = backend.get_state_views()
    report = {item.field: item.effective for item in backend.get_import_report().fields}
    assert report["enjade_joint_io"] is joint_io
    if joint_io:
        buffers = backend._run.joint_io
        for name, buf in (("qpos", buffers.qpos), ("qvel", buffers.qvel), ("ctrl", buffers.action)):
            assert state[name].is_contiguous() and state[name].data_ptr() == buf.data_ptr()
        assert backend._io.write is None
    sheet = backend.get_deformable_views("sheet")
    initial = {k: v.clone() for k, v in {**state, **sheet}.items()}
    cfg = sdk.SimulationCfg(dt=1 / 120, sweeps=5)
    cfg.solver.inner = 10
    native = sdk.Simulation(
        sdk.SceneCfg(robot=sdk.URDFCfg(path=arm), planes=planes, cloth=cloth), cfg=cfg, num_envs=2
    )
    targets = [-0.3, 0.3]
    if mode == "position":
        native.set_joint_control("shoulder", target=targets, kp=20, kd=1)
    else:
        native.set_joint_control("shoulder", effort=targets, kp=0, kd=0)
    ctrl = torch.tensor(targets, device="cuda").view(2, 1)
    backend.step_tensor(ctrl, nsteps=4)
    for _ in range(4):
        native.step()
    assert state["qpos"][0, 0] < state["qpos"][1, 0]
    torch.testing.assert_close(state["ctrl"], ctrl)
    np.testing.assert_allclose(
        state["qpos"][:, 0].cpu(), native.joint_positions("shoulder"), atol=1e-5
    )
    np.testing.assert_allclose(sheet["positions"].cpu(), native.positions("sheet"), atol=1e-5)
    after = {k: v.clone() for k, v in {**state, **sheet}.items()}
    backend.reset_default(mask=torch.tensor([True, False], device="cuda"))
    for k, v in {**backend.get_state_views(), **backend.get_deformable_views("sheet")}.items():
        assert v.data_ptr() == {**state, **sheet}[k].data_ptr()
        torch.testing.assert_close(v[0], initial[k][0])
        torch.testing.assert_close(v[1], after[k][1])
    backend.reset_default([1])
    for _ in range(4):
        backend.step_tensor(ctrl)
    for k, v in {**state, **sheet}.items():
        torch.testing.assert_close(v, after[k], atol=1e-5, rtol=1e-5)
    backend.close()
    backend.close()
    with pytest.raises(BackendError):
        backend.get_state_views()


def test_native_single_world_and_strict_control(arm, cuda):
    torch = cuda
    pytest.importorskip("enjade")
    requirements = SemanticRequirements(
        features=("asset.urdf", "actuator.motor", "tensor.stepping"),
        configuration=(CapabilityCondition("actuator_mapping", "effort"),),
    )
    backend = create_backend(
        "enjade",
        SceneCfg(model_file=arm),
        enjade_control_mode="effort",
        semantic_requirements=requirements,
    )
    try:
        state = backend.get_state_views()
        assert backend._io.read is None and backend._io.write is None
        assert state["ctrl"].data_ptr() == backend._run.joint_io.action.data_ptr()
        start = state["qpos"].clone()
        assert state["qpos"].shape == (1, 1)
        with pytest.raises(NotImplementedError):
            backend.get_state_views("time")
        with pytest.raises(ValueError):
            backend.get_state_views(device="cpu")
        with pytest.raises(ValueError):
            backend.reset_default([1])
        with pytest.raises(ValueError):
            backend.reset_default(mask=torch.ones(1, dtype=torch.bool))
        with pytest.raises(NotImplementedError):
            backend.set_pre_step_control(lambda _, ctrl: ctrl)
        with pytest.raises(ValueError):
            backend.set_state_tensor(None, None, None)
        with torch.cuda.stream(torch.cuda.Stream()):
            backend.step_tensor(torch.ones_like(start))
            assert not torch.equal(state["qpos"], start)
            backend.reset_default()
            torch.testing.assert_close(state["qpos"], start)
    finally:
        backend.close()


def test_old_sdk_requires_explicit_per_world_transfers(monkeypatch):
    from contextlib import nullcontext

    sdk = SimpleNamespace(
        Simulation=SimpleNamespace(capture_run=lambda: None),
        SceneCfg=object,
        SimulationCfg=object,
        URDFCfg=object,
    )
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="13"),
        cuda=SimpleNamespace(is_available=lambda: True, device=lambda _: nullcontext()),
    )
    modules = {
        "enjade": sdk,
        "torch": torch,
        "yourdfpy": object(),
        "enjade.aot.dispatch": SimpleNamespace(
            programs=lambda: SimpleNamespace(model=SimpleNamespace(joint=object()))
        ),
    }
    monkeypatch.setattr(dependencies.sys, "platform", "linux")
    monkeypatch.setattr(dependencies.importlib, "import_module", modules.__getitem__)
    with pytest.raises(EnJadeDependencyError, match="enjade_joint_io=False"):
        create_backend("enjade", SceneCfg(model_file="robot.urdf"))
    assert dependencies.load_runtime(joint_io=False) == (sdk, torch)


@pytest.fixture
def floating(arm, cuda):
    sdk = pytest.importorskip("enjade")
    backend = create_backend(
        "enjade",
        SceneCfg(model_file=str(Path(arm).with_name("enjade_slider.urdf"))),
        num_envs=2,
        sim_dt=1 / 240,
        enjade_fixed_base=False,
        enjade_base_position=(0, 0, 0.5),
        body_state_required=True,
        tracked_body_names=("tip", "base"),
        enjade_planes={"floor": sdk.PlaneCfg()},
    )
    try:
        yield backend
    finally:
        backend.close()


def test_named_joint_layout_and_packed_reset(floating, cuda):
    b, t = floating, cuda
    plan = b.resolve_play_render_plan(play_render_mode="auto", play_steps=50, output_video=None)
    assert plan.mode == "none" and plan.headless and plan.num_steps == 50
    with pytest.raises(NotImplementedError, match="headless"):
        b.resolve_play_render_plan(play_render_mode="record", play_steps=50, output_video=None)
    names = ("slide",)
    np.testing.assert_array_equal(b.get_joint_dof_pos_indices(names), [0])
    np.testing.assert_array_equal(b.get_joint_dof_vel_indices(names), [0])
    np.testing.assert_array_equal(b.get_joint_dof_indices(names), [6])
    np.testing.assert_array_equal(b.get_joint_state_qpos_indices(names), [7])
    np.testing.assert_array_equal(b.get_joint_state_qvel_indices(names), [6])
    with pytest.raises(ValueError):
        b.get_joint_state_qpos_indices(("missing",))
    transaction = b.bind_packed_reset(device="cuda:0")
    state = b.get_state_views()
    transaction.set_state_default(state["qpos"][0].clone(), state["qvel"][0].clone())
    mask = t.tensor([False, True], device="cuda")
    transaction.begin_state_mask(mask)
    pos, vel = transaction.state_views()
    pos[:, 7] = 0.03
    vel[:, 6] = -0.1
    transaction.write_model_field(
        "kp", t.tensor([1], device="cuda"), t.tensor([[25.0]], device="cuda")
    )
    transaction.commit_mask(mask)
    t.testing.assert_close(state["qpos"][:, 7], t.tensor([0.0, 0.03], device="cuda"))
    t.testing.assert_close(state["qvel"][:, 6], t.tensor([0.0, -0.1], device="cuda"))
    np.testing.assert_allclose(b.get_reset_term_default("kp"), [20.0])
    np.testing.assert_allclose(b._art.current["kp"].cpu().numpy(), [[20.0], [25.0]])


def test_native_model_file_link_sensors_and_plane_contact(arm, cuda, tmp_path):
    sdk = pytest.importorskip("enjade")
    source = Path(arm).with_name("enjade_slider.urdf")
    robot = tmp_path / "slider.urdf"
    robot.write_text(
        source.read_text().replace('<box size="0.2 0.2 0.1"/>', '<sphere radius="0.05"/>')
    )
    scene = sdk.SceneCfg(
        robot=sdk.URDFCfg(path=robot, fixed_base=False, position=(0, 0, 0.055), analytic=True),
        planes={"floor": sdk.PlaneCfg()},
    )
    path = tmp_path / "slider.npz"
    scene.to_model().save(path)
    sensors = {
        "position": dict(kind="position", link="base", offset=(0.1, 0, 0)),
        "up": dict(kind="upvector", link="base"),
        "orientation": dict(kind="quaternion", link="base"),
        "gyro": dict(kind="gyro", link="base", cutoff=1.0),
        "speed": dict(kind="velocimeter", link="base", offset=(0.1, 0, 0)),
        "foot": dict(kind="plane_contact", link="base", primitive=0),
    }
    b = create_backend(
        "enjade",
        SceneCfg(model_file=str(path)),
        num_envs=2,
        sim_dt=1 / 240,
        enjade_sensors=sensors,
        enjade_kp=20,
        enjade_kd=1,
    )
    try:
        view = b.bind_sensor_data(tuple(sensors))
        assert view.dimensions == (3, 3, 4, 3, 3, 1)
        foot = b.get_sensor_view("foot")
        b.step_tensor(cuda.zeros((2, 1), device="cuda"), nsteps=16)
        assert foot.bool().all()
        state = b.get_state_views()
        pos, vel = state["qpos"][:1].clone(), state["qvel"][:1].clone()
        pos[0, :7] = cuda.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], device="cuda")
        vel.zero_()
        vel[0, 5] = 2.0
        b.set_state_tensor(cuda.tensor([1], device="cuda"), pos, vel)
        np.testing.assert_allclose(
            view.read()[1], [0.1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0.2, 0, 0], atol=1e-5
        )
        assert foot[:, 0].tolist() == [1, 0]
    finally:
        b.close()


def test_floating_root_and_merged_link_velocities(floating, cuda):
    b, t = floating, cuda
    state = b.get_state_views()
    assert b.get_root_state_layout("base").qvel_indices == tuple(range(6))
    assert b.get_public_state_widths().nq == 8
    assert b.get_default_qpos()[2] == pytest.approx(0.5)
    assert b.get_public_state_widths().nv == 7
    assert b.get_default_dof_pos().shape == (1,)
    assert b.get_body_id("tip") == b.get_body_id("carriage")
    assert b.get_capabilities().get("root.free").support is SupportLevel.EXACT
    assert b.get_capabilities().get("root.fixed").support is SupportLevel.UNSUPPORTED
    links = b.get_tracked_body_views()
    assert links.body_names == ("tip", "base")
    tip_vel = b.get_sensor_view("track_linvel_w_tip")
    unit = 2**-0.5
    q = t.tensor([[1.0, 2.0, 3.0, unit, 0.0, 0.0, unit, 0.04]], device="cuda")
    v = t.tensor([[0.1, 0.2, 0.3, 1.0, 0.0, 2.0, 0.5]], device="cuda")
    other = {k: x[0].clone() for k, x in state.items()}
    b.set_state_tensor(t.tensor([1], device="cuda"), q, v)
    t.testing.assert_close(state["qpos"][1], q[0])
    t.testing.assert_close(state["qvel"][1], v[0])
    for k, x in state.items():
        assert t.equal(x[0], other[k])
    t.testing.assert_close(links.ang_vel_w[1, 1], t.tensor([0.0, 1.0, 2.0], device="cuda"))
    t.testing.assert_close(links.pos_w[1, 0], t.tensor([1.0, 2.14, 3.1], device="cuda"))
    # v_tip = v_base + omega_world x (tip-base) + R_base * [slide_speed,0,0].
    t.testing.assert_close(tip_vel[1], t.tensor([-0.08, 0.7, 0.3], device="cuda"))
    assert abs(links.quat_w[1, 0, 3].item()) == pytest.approx(1.0)
    b.step_tensor(t.zeros_like(state["ctrl"]))
    assert t.isfinite(state["qpos"]).all()
    assert abs(state["qpos"][1, 2].item() - 3.0) < 0.01


def test_masked_randomization_and_reset_isolation(floating, cuda):
    from unisim.dr.types import TensorResetRandomizationPayload as ResetPayload

    b, t = floating, cuda
    state = b.get_state_views()
    q = state["qpos"].clone()
    v = state["qvel"].clone()
    q[:, 2] = 1.0
    both = t.ones(2, dtype=t.bool, device="cuda")
    b.set_state_tensor_mask(both, q, v)
    mask = t.tensor([True, False], device="cuda")
    payload = ResetPayload(
        gravity=t.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, 0.0]], device="cuda"),
        body_mass=t.tensor([[2.0, 0.3], [1.0, 0.2]], device="cuda"),
        kp=t.tensor([[5.0], [6.0]], device="cuda"),
        kd=t.tensor([[0.1], [0.2]], device="cuda"),
        kd_mask=t.tensor([False], device="cuda"),
    )
    b.set_state_tensor_mask(mask, q, v, payload, full_refresh=True)
    np.testing.assert_allclose(b.get_reset_term_default("kp"), [20.0])
    np.testing.assert_allclose(b._art.current["kp"].cpu().numpy(), [[5.0], [20.0]])
    np.testing.assert_allclose(b.get_reset_term_default("kd"), [1.0])
    np.testing.assert_allclose(b.get_body_mass(), [[2.0, 0.3], [1.0, 0.2]])
    np.testing.assert_allclose(
        b._sim.runtime_batches[0].rigid_data.params.numpy()[0, :, 0], [2.0, 0.3]
    )
    np.testing.assert_allclose(b._sim.worlds[0].joint_control.numpy()[0, 3:], [5.0, 1.0])
    b.step_tensor(t.zeros_like(state["ctrl"]), 2)
    np.testing.assert_allclose(
        state["qvel"][:, 2].cpu(), np.array([-2.0, -9.81]) * 2 / 240, atol=1e-4
    )
    prev = {k: x[1].clone() for k, x in state.items()}
    b.reset_default(mask=mask)
    np.testing.assert_allclose(b.get_gravity(), [0, 0, -9.81])
    np.testing.assert_allclose(b.get_body_mass(), [1.0, 0.2])
    np.testing.assert_allclose(
        b._sim.runtime_batches[0].rigid_data.params.numpy()[0, :, 0], [1.0, 0.2]
    )
    for k, x in state.items():
        assert t.equal(x[1], prev[k])


def test_contact_force_torque_and_partial_reset(floating, cuda):
    b, t = floating, cuda
    state = b.get_state_views()
    q = state["qpos"].clone()
    q[:, 2] = 0.08
    b.set_state_tensor(t.arange(2, device="cuda"), q, t.zeros_like(state["qvel"]))
    contacts = b.get_contact_wrench_views(b.get_geom_body_ids())
    assert not contacts.count.any()
    b.step_tensor(t.zeros_like(state["ctrl"]), 40)
    assert contacts.count[:, 0].tolist() == [4, 4]
    raw = b._sim.worlds[0].contact_snapshot(device="cuda", forces_only=True)
    active = t.from_dlpack(raw["plane_active"]).bool()
    plane = t.from_dlpack(raw["plane_state"])
    assert plane.data_ptr() == raw["plane_state"].data_ptr()
    t.testing.assert_close(plane[active][:, :3].sum(0), contacts.wrench_w[0, 0, :3])
    w = contacts.wrench_w[0, 0]
    assert w[2].item() == pytest.approx(1.2 * 9.81, abs=0.02)
    assert w[4].item() == pytest.approx(-0.03 * 9.81, abs=0.003)
    assert contacts.position_w[0, 0, 0].item() == pytest.approx(0.03, abs=1e-4)
    other = contacts.wrench_w[1].clone()
    b.set_state_tensor(t.tensor([0], device="cuda"), q[:1], t.zeros_like(state["qvel"][:1]))
    assert not contacts.count[0].any() and not contacts.wrench_w[0].any()
    assert not contacts.position_w[0].any()
    assert t.equal(contacts.wrench_w[1], other)
    with pytest.raises(ValueError, match="already bound"):
        b.get_contact_wrench_views([-1, 1])


def test_invalid_reset_fails_before_mutation(floating, cuda):
    from unisim.dr.types import TensorResetRandomizationPayload as ResetPayload

    b, t = floating, cuda
    state = b.get_state_views()
    q = state["qpos"].clone()
    q[:, 2] = 1.0
    v = t.zeros_like(state["qvel"])
    ids = t.arange(2, device="cuda")
    initial = state["qpos"].clone()
    with pytest.raises(ValueError, match="unique"):
        b.set_state_tensor(ids * 0, q, v)
    with pytest.raises(ValueError, match="quaternion"):
        b.set_state_tensor(ids, q * 0, v)
    with pytest.raises(ValueError, match="positive"):
        b.set_state_tensor(ids, q, v, ResetPayload(body_mass=t.zeros((2, 2), device="cuda")))
    with pytest.raises(ValueError, match="not allowed"):
        b.set_state_tensor(ids, q, v, ResetPayload(geom_friction=t.ones((2, 2), device="cuda")))
    with pytest.raises(ValueError, match="Nonfinite"):
        b.set_state_tensor(ids, q, v * t.nan)
    assert t.equal(initial, state["qpos"])


def test_urdf_mixed_fem_density_and_selected_reset(arm, cuda):
    pytest.importorskip("enjade")
    solid = DeformableMesh(
        "solid",
        np.array([[0, 0, 0.2], [0.06, 0, 0.2], [0, 0.06, 0.2], [0, 0, 0.26]]),
        np.array([[0, 1, 2, 3]]),
        density=500.0,
    )
    sheet = DeformableMesh(
        "sheet",
        np.array([[0.3, 0, 0.2], [0.4, 0, 0.2], [0.3, 0.1, 0.2]]),
        np.array([[0, 1, 2]]),
        thickness=0.001,
    )
    scene = SceneCfg(model_file=arm, deformable_meshes=(sheet, solid))
    with create_backend("enjade", scene, num_envs=2, sim_dt=0.005) as backend:
        assert backend.get_deformable_names() == ("sheet", "solid")
        assert backend.get_capabilities().get("deformable.volume").support is SupportLevel.EXACT
        model = backend.model
        mass = model.data.particle_mass.numpy()[model.vertex_slice("solid")]
        np.testing.assert_allclose(mass, 500 * 0.06**3 / 24, rtol=1e-6)
        nodes = backend.get_deformable_views("solid")["positions"]
        initial = nodes.clone()
        backend.step_tensor(cuda.zeros((2, 1), device="cuda"), 4)
        assert (nodes[:, :, 2] < initial[:, :, 2]).all()
        before = nodes.clone()
        backend.reset_default([0])
        cuda.testing.assert_close(nodes[0], initial[0])
        cuda.testing.assert_close(nodes[1], before[1])


def test_cloth_contact_and_revolute_fk(arm, cuda):
    sdk = pytest.importorskip("enjade")
    t = cuda
    b = create_backend(
        "enjade",
        SceneCfg(model_file=arm),
        sim_dt=1 / 120,
        enjade_cloth={"sheet": sdk.ClothCfg(position=(0.1, 0, 0.89))},
        enjade_sensors={
            "sheet_state": {"kind": "deformable", "object": "sheet"},
            "sheet_copy": {"kind": "deformable", "object": "sheet"},
            "edge": {"kind": "vertex_position", "object": "sheet", "vertex": 2},
        },
        enjade_kp=500.0,
        enjade_kd=6.0,
    )
    try:
        view = b.get_contact_wrench_views()
        cloth = b.get_deformable_views("sheet")["positions"]
        sheet = b.get_sensor_view("sheet_state")
        assert b.get_sensor_view("sheet_copy") is sheet
        assert b.get_sensor_view("deformable:sheet") is sheet
        edge = b.get_sensor_view("edge")
        assert b.get_sensor_view("vertex:sheet:2").data_ptr() == edge.data_ptr()
        assert edge.data_ptr() == cloth[:, 2].data_ptr()
        initial = cloth.clone()
        assert not view.count.any()
        b.step_tensor(t.zeros((1, 1), device="cuda"), 14)
        velocity = b.get_deformable_views("sheet")["velocities"]
        t.testing.assert_close(sheet[:, :3], cloth.mean(1))
        t.testing.assert_close(sheet[:, 3:6], velocity.mean(1))
        t.testing.assert_close(sheet[:, 6:9], cloth.amin(1))
        t.testing.assert_close(sheet[:, 9:], cloth.amax(1))
        raw = b._sim.world.contact_snapshot(device="cuda", forces_only=True)
        rec = b._sim.world.contact_snapshot(forces_only=True)
        live = {k: t.from_dlpack(raw[k]) for k in ("control", "rows", "keys", "lam")}
        assert live["lam"].data_ptr() == raw["state"].data_ptr()
        slots = live["rows"][: live["control"][1].item()]
        slots = slots[slots >= 0].long()
        keys = live["keys"][:, slots].T.cpu().numpy()
        order = np.lexsort(keys.T[::-1])
        np.testing.assert_array_equal(keys[order], rec["keys"])
        np.testing.assert_allclose(live["lam"][slots].cpu().numpy()[order], rec["lam"])
        owners = b.model.data.vertex_body.numpy()
        weights = rec["weights"] * ((rec["ids"] >= 0) & (owners[rec["ids"]] == 0))
        expected = (weights.sum(axis=1)[:, None] * rec["lam"]).sum(axis=0)
        assert np.linalg.norm(expected) > 1e-4
        assert view.count.item() == np.count_nonzero((weights != 0).any(axis=1))
        np.testing.assert_allclose(view.wrench_w[0, 0, :3].cpu(), expected, atol=1e-5)
        q = t.tensor([[0.5]], device="cuda")
        b.set_state_tensor(t.tensor([0], device="cuda"), q, q * 2)
        link = b.get_tracked_body_views(("upper",))
        np.testing.assert_allclose(
            link.quat_w[0, 0].cpu(), [np.cos(0.25), 0, np.sin(0.25), 0], atol=1e-6
        )
        np.testing.assert_allclose(link.ang_vel_w[0, 0].cpu(), [0.0, 1.0, 0.0], atol=1e-6)
        assert t.equal(initial, cloth) and not view.count.any()
        t.testing.assert_close(sheet[:, :3], initial.mean(1))
    finally:
        b.close()


def test_inference_bindings_survive_normal_steps_and_resets(arm, cuda):
    t = cuda
    with t.inference_mode():
        b = create_backend(
            "enjade",
            SceneCfg(model_file=str(Path(arm).with_name("enjade_slider.urdf"))),
            num_envs=2,
            sim_dt=1 / 240,
            enjade_fixed_base=False,
            enjade_base_position=(0, 0, 1),
        )
    try:
        state = b.get_state_views()
        q, v = state["qpos"].clone(), state["qvel"].clone()
        mask = t.tensor([True, False], device="cuda")
        with t.inference_mode():
            tip = b.get_tracked_body_views(("tip",))
            contacts = b.get_contact_wrench_views()
            b.set_state_tensor_mask(mask, q, v)
        initial = tip.pos_w.clone()
        for inference in (False, True, False):
            with t.inference_mode(inference):
                b.step_tensor(t.zeros_like(state["ctrl"]), 2)
                assert (tip.pos_w[:, 0, 2] < initial[:, 0, 2]).all()
                assert not contacts.count.any()
                b.set_state_tensor_mask(mask, q, v)
                t.testing.assert_close(tip.pos_w[0], initial[0])
                assert tip.pos_w[1, 0, 2] < initial[1, 0, 2]
                b.reset_default()
                t.testing.assert_close(tip.pos_w, initial)
    finally:
        b.close()


@pytest.mark.parametrize("source", ["numpy", "torch", "default"])
def test_contact_assignment_is_bound_by_value(floating, cuda, source):
    b = floating
    ids = b.get_geom_body_ids()
    arg = cuda.as_tensor(ids, device="cuda") if source == "torch" else ids
    views = b.get_contact_wrench_views(None if source == "default" else arg)
    assert b.get_contact_wrench_views(b.get_geom_body_ids()) is views
    assert b.get_contact_wrench_views([0, 1]) is views
    arg[0] = -1
    with pytest.raises(ValueError, match="already bound"):
        b.get_contact_wrench_views(arg)
    with pytest.raises(ValueError):
        b.get_contact_wrench_views([0.0, 1.0])
    assert b.get_contact_wrench_views() is views
    assert b.get_contact_wrench_views([0, 1]) is views


@pytest.mark.parametrize("compiled", [False, True])
def test_native_source(arm, cuda, compiled):
    sdk = pytest.importorskip("enjade")
    scene = sdk.SceneCfg(
        robot=sdk.URDFCfg(
            path=Path(arm).with_name("enjade_slider.urdf"),
            fixed_base=False,
            position=(0, 0, 0.6),
            joint_positions={"slide": 0.035},
            self_collision=False,
            analytic=True,
        )
    )
    cfg = sdk.SimulationCfg(dt=1 / 240, sweeps=5, gravity=(0, 0, -3.0))
    cfg.solver.inner = 10
    source = scene.to_model() if compiled else scene
    options = dict(sim_dt=0.01, enjade_solver_inner=9) if compiled else {}
    b = create_backend("enjade", source, num_envs=2, enjade_simulation_cfg=cfg, **options)
    try:
        assert b.get_scene_model_file() == (None if compiled else str(scene.robot.path))
        assert b.model.analytic_collision
        np.testing.assert_array_equal(b.model.data.excluded_body_pairs, [[0, 1]])
        assert b.get_capabilities().get("contact.query").support is SupportLevel.UNSUPPORTED
        assert cfg.solver.inner == 10 and cfg.dt == 1 / 240
        assert b._sim.dt == pytest.approx(0.01 if compiled else cfg.dt)
        np.testing.assert_allclose(b.get_gravity(), cfg.gravity)
        state = b.get_state_views()
        start = state["qpos"].clone()
        assert start.shape == (2, 8)
        assert start[0, -1].item() == pytest.approx(0.035)
        b.step_tensor(cuda.zeros_like(state["ctrl"]))
        assert state["qpos"][0, 2] < start[0, 2]
        b.reset_default()
        cuda.testing.assert_close(state["qpos"], start)
    finally:
        b.close()


def test_native_conflicts(arm, cuda):
    sdk = pytest.importorskip("enjade")
    scene = sdk.SceneCfg(robot=sdk.URDFCfg(path=arm))
    with pytest.raises(ValueError, match="conflicts"):
        create_backend("enjade", scene, enjade_fixed_base=False)
    with pytest.raises(ValueError, match="native"):
        create_backend("enjade", scene, enjade_planes={})
    with pytest.raises(TypeError, match="SimulationCfg"):
        create_backend("enjade", scene, enjade_simulation_cfg={})
    with pytest.raises(ValueError, match="robot"):
        create_backend("enjade", sdk.SceneCfg())


@pytest.mark.parametrize("joint_io", [True, False])
def test_compiled_gains(arm, cuda, joint_io):
    sdk = pytest.importorskip("enjade")
    model = sdk.SceneCfg(robot=sdk.URDFCfg(path=arm)).to_model()
    joint = model.joints[0]
    joint.kp, joint.kd = 7.0, 0.5
    b = create_backend("enjade", model, enjade_kd=0.75, enjade_joint_io=joint_io)
    try:
        b.reset_default()
        b.step_tensor(cuda.zeros_like(b.get_state_views()["ctrl"]))
        control = cuda.from_dlpack(b._sim.worlds[0].joint_control)
        assert control[0, 3:].tolist() == [7.0, 0.75]
        assert joint.kd == 0.5
    finally:
        b.close()


def test_bound_trajectory_owns_commands(arm, cuda):
    pytest.importorskip("enjade")
    from enjade.model.trajectory import IndependentJointTrajectories, RecordedJointTrajectory

    tracks = [
        RecordedJointTrajectory(np.array([[0], [x], [x]], dtype=np.float32)) for x in (0.1, -0.1)
    ]
    b = create_backend(
        "enjade",
        SceneCfg(model_file=arm),
        num_envs=2,
        enjade_joint_io=False,
        enjade_controller=IndependentJointTrajectories(tracks),
        enjade_record_frames=2,
    )
    try:
        assert not b.get_tensor_capabilities().stepping
        with pytest.raises(BackendError, match="controller"):
            b.step_tensor(cuda.zeros(2, 1, device="cuda"))
        with pytest.raises(BackendError, match="controller"):
            b.step_joint_commands(cuda.zeros(2, 1, 5, device="cuda"))
        assert b.step_trajectory(1, active=[True, False]) is None
        assert b.step_trajectory(1) is None
        records = b.get_trajectory_records()
        assert len(records) == 2
        assert records[0].controls[2].numpy()[0, 0] == pytest.approx(0.1)
        assert records[1].controls[1].numpy()[0, 0] == pytest.approx(-0.1)
        assert [w["completed"] for w in b._run.result()["worlds"]] == [2, 1]
    finally:
        b.close()


def test_native_commands_preserve_parked_world(arm, cuda):
    sdk = pytest.importorskip("enjade")
    model = sdk.SceneCfg(robot=sdk.URDFCfg(path=arm)).to_model()
    original = model.joints[0].kp

    def tune(index, clone):
        clone.joints[0].kp = 20.0 + index

    b = create_backend(
        "enjade",
        model,
        num_envs=2,
        enjade_joint_io=False,
        enjade_model_variant=tune,
    )
    try:
        assert original == model.joints[0].kp
        b.reset_default()
        initial = b.get_native_state()
        before = cuda.from_dlpack(b._sim.worlds[1].joint_control).clone()
        assert before[0, 3] == 21
        ctrl = cuda.tensor([[[0.2, 0.1, 0.0, 30.0, 1.0]]], device="cuda").repeat(2, 1, 1)
        with pytest.raises(ValueError, match="shape"):
            b.step_joint_commands(ctrl[:, :, 0])
        assert b.step_joint_commands(ctrl, active=[True, False]) is None
        after = b.get_native_state()
        for key, tensor in initial.items():
            cuda.testing.assert_close(after[key][1], tensor[1])
        assert not cuda.equal(after["joint_state"][0], initial["joint_state"][0])
        cuda.testing.assert_close(cuda.from_dlpack(b._sim.worlds[1].joint_control), before)
        cuda.testing.assert_close(cuda.from_dlpack(b._sim.worlds[0].joint_control), ctrl[0])
    finally:
        b.close()


def test_compiled_without_link_frames(arm, cuda):
    sdk = pytest.importorskip("enjade")
    model = sdk.SceneCfg(
        robot=sdk.URDFCfg(path=Path(arm).with_name("enjade_slider.urdf"), fixed_base=False)
    ).to_model()
    model.link_frames.clear()
    with pytest.warns(RuntimeWarning, match="COM"):
        b = create_backend("enjade", model)
    try:
        pose = cuda.from_dlpack(b._sim.worlds[0].body_pose)
        cuda.testing.assert_close(b.get_state_views()["qpos"][0, :7], pose[0])
    finally:
        b.close()
