"""SDK-free deformable mesh and lifecycle contract tests."""

import pickle
import sys
from dataclasses import fields, replace

import numpy as np
import pytest

from unisim import (
    ADAPTER_SPECS,
    DeformableMesh,
    SemanticRequirements,
    SemanticValidationError,
    SimBackend,
    SupportLevel,
    create_backend,
    get_adapter_capabilities,
)
from unisim.backend.newton.backend import NewtonBackend
from unisim.capabilities.inspection import ImportReport
from unisim.scene import SceneCfg
from unisim.scene.deformables import common_flex_radius


@pytest.fixture
def tet() -> DeformableMesh:
    return DeformableMesh(
        "tet",
        np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
        np.array([[0, 1, 2, 3]]),
    )


def test_mesh_freezes_inputs_validates_orientation_and_shell_thickness(tet):
    vertices = tet.vertices.copy()
    mesh = DeformableMesh("copy", vertices, tet.elements)
    vertices.fill(0)
    np.testing.assert_array_equal(mesh.vertices, tet.vertices)
    with pytest.raises(ValueError):
        mesh.vertices.setflags(write=True)
    restored = pickle.loads(pickle.dumps(mesh))
    assert not restored.vertices.flags.writeable
    np.testing.assert_array_equal(restored.vertices, mesh.vertices)
    with pytest.raises(ValueError, match="positive signed volume"):
        DeformableMesh("inverted", tet.vertices, np.array([[0, 2, 1, 3]]))
    with pytest.raises(ValueError, match="thickness"):
        DeformableMesh("shell", tet.vertices[:3], np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="poisson_ratio"):
        DeformableMesh("bad", tet.vertices, tet.elements, poisson_ratio=0.5)
    with pytest.raises(ValueError, match="unique"):
        SceneCfg(deformable_meshes=(tet, tet))


def test_base_does_not_own_nodal_lifecycle():
    from unisim.backend.fake import FakeBackend

    for name in (
        "_host_nodes",
        "_bind_host_nodes",
        "_require_host_nodes",
        "_read_nodes",
        "_write_nodes",
        "_advance_nodes",
        "_close_native",
    ):
        assert name not in vars(SimBackend)
    with FakeBackend() as backend:
        assert backend.get_deformable_names() == ()
        with pytest.raises(NotImplementedError):
            backend.get_deformable_views("missing")
        with pytest.raises(NotImplementedError):
            backend.reset_deformables_tensor()


def test_scene_requires_native_source(tet):
    with pytest.raises(NotImplementedError, match="model_file or entity_assets"):
        SceneCfg(deformable_meshes=(tet,))
    assert [field.name for field in fields(ADAPTER_SPECS[0])] == ["name", "extra", "status"]
    scene = SceneCfg(model_file="robot.xml", deformable_meshes=(tet,))
    assert scene.capability_profile == "coupled"
    with pytest.raises(NotImplementedError, match="coupled SceneCfg"):
        create_backend("superdex", scene)


def test_superdex_factory_does_not_overwrite_direct_options():
    scene = SceneCfg(model_file="robot.xml")
    with pytest.raises(ValueError, match="num_workers"):
        create_backend("superdex", scene, num_workers=-10)
    with pytest.raises(TypeError, match="superdex_num_workers"):
        create_backend("superdex", scene, num_workers=1, superdex_num_workers=2)


@pytest.mark.parametrize("engine", ["enjade", "libuipc"])
def test_coupled_variant_limit_uses_capability_report(engine, tet):
    from unisim.dr.types import FixedVariantPlan, ModelSourceDescriptor
    from unisim.scene import require_scene_composition_support

    report = get_adapter_capabilities(engine, profile="coupled")
    assert report.get("variant.fixed").support == SupportLevel.UNSUPPORTED
    source = ModelSourceDescriptor("arm.xml")
    shell = DeformableMesh("sheet", tet.vertices[:3], np.array([[0, 1, 2]]), thickness=0.01)
    scene = SceneCfg(
        model_file=source.model_file,
        fixed_variant_plan=FixedVariantPlan(np.array([0]), (source,)),
        deformable_meshes=(shell,),
    )
    with pytest.raises(NotImplementedError, match="fixed variants"):
        require_scene_composition_support(scene, engine)


def test_global_contact_radius(tet):
    assert common_flex_radius([tet], "engine") is None
    thin = replace(tet, flex_radius=0.0005)
    assert common_flex_radius([thin], "engine") == 0.0005
    with pytest.raises(NotImplementedError, match="one common flex_radius"):
        common_flex_radius([thin, tet], "engine")
    with pytest.raises(ValueError, match="flex_radius"):
        replace(tet, flex_radius=0.0)


@pytest.mark.parametrize("engine", ["mujoco", "mjwarp"])
def test_density_based_mesh_rejected_before_sdk_load(tet, engine):
    report = get_adapter_capabilities(engine, profile="coupled")
    assert report.get("deformable.volume").support == SupportLevel.UNSUPPORTED
    assert report.get("deformable.articulation.volume_feedback").support == SupportLevel.UNSUPPORTED
    scene = SceneCfg(model_file="absent.xml", deformable_meshes=(tet,))
    with pytest.raises(NotImplementedError, match="volume|coupled"):
        create_backend(engine, scene)
    shell = replace(tet, elements=np.array([[0, 1, 2], [1, 2, 3]]), thickness=0.001)
    assert report.get("deformable.surface").support == SupportLevel.UNSUPPORTED
    with pytest.raises(NotImplementedError, match="coupled"):
        create_backend(engine, replace(scene, deformable_meshes=(shell,)))


def test_coupled_scene_contract_and_preflight(tet):
    for engine in ("newton", "libuipc", "enjade"):
        report = get_adapter_capabilities(engine, profile="coupled")
        assert report.get("deformable.scene").support == SupportLevel.EXACT
        assert report.get("deformable.volume").support == SupportLevel.EXACT
        assert report.get("deformable.state.tensor").support == SupportLevel.EXACT
        alias = SupportLevel.EXACT if engine == "newton" else SupportLevel.UNSUPPORTED
        assert report.get("deformable.state.alias").support == alias
        assert report.get("deformable.reset.selected").support == SupportLevel.EXACT
        independent = SupportLevel.UNSUPPORTED if engine == "enjade" else SupportLevel.EXACT
        assert report.get("deformable.reset.independent").support == independent
    with pytest.raises(ValueError, match="unique"):
        SceneCfg(model_file="robot.xml", deformable_meshes=(tet, tet))
    scene = SceneCfg(model_file="robot.xml", deformable_meshes=(tet,))
    # Drake has no finite-element solver, so the composition guard refuses it
    # before any runtime loads; fake never supports deformables.
    for name in ("fake", "drake"):
        with pytest.raises(NotImplementedError, match="coupled SceneCfg"):
            create_backend(name, scene)
    newton = get_adapter_capabilities("newton", profile="coupled")
    isaac = get_adapter_capabilities("isaacsim", profile="coupled")
    assert newton.get("deformable.state.alias").support == SupportLevel.EXACT
    assert newton.get("deformable.force.tensor").support == SupportLevel.EXACT
    assert newton.get("deformable.articulation.surface_feedback").support == SupportLevel.EXACT
    assert isaac.get("deformable.state.tensor").support == SupportLevel.EXACT
    assert isaac.get("deformable.state.alias").support == SupportLevel.UNSUPPORTED
    assert isaac.get("deformable.force.tensor").support == SupportLevel.UNSUPPORTED
    assert isaac.get("deformable.articulation.volume_feedback").support == SupportLevel.EXACT
    assert isaac.get("deformable.articulation.surface_feedback").support == SupportLevel.UNKNOWN
    with pytest.raises(SemanticValidationError, match="deformable.force.tensor"):
        create_backend(
            "isaacsim",
            scene,
            semantic_requirements=SemanticRequirements(features=("deformable.force.tensor",)),
        )


@pytest.mark.parametrize("profile", ["default", "coupled"])
def test_coupled_profile_keeps_tensor_contract(tet, profile, monkeypatch):
    from unisim.backend.base import (
        TensorDataPlane,
        TensorExecution,
        TensorLifecycleCapabilities,
        TensorProcessTopology,
    )
    from unisim.backend.fake import FakeBackend

    class Coupled(FakeBackend):
        backend_type = "newton"

        def get_tensor_capabilities(self):
            return TensorLifecycleCapabilities(
                execution=TensorExecution.HOST_BRIDGE,
                process_topology=TensorProcessTopology.IN_PROCESS,
                data_plane=TensorDataPlane.HOST_BRIDGE,
                stream_event_ownership="Synchronous test backend",
                stepping=True,
                torch_devices=("cpu",),
            )

    backend = Coupled()
    backend._deformable_meshes = (tet,)
    backend._import_report = ImportReport.unknown("newton", profile="coupled")
    monkeypatch.setattr("unisim.factory._create_backend", lambda *args: backend)
    scene = SceneCfg(model_file="robot.xml", deformable_meshes=(tet,))
    requirements = SemanticRequirements(
        profile=profile, features=("tensor.stepping", "deformable.volume")
    )
    with create_backend("newton", scene, semantic_requirements=requirements) as bound:
        assert bound.get_deformable_rest_positions("tet") is tet.vertices
        assert bound.get_import_report().profile == "coupled"
        assert bound.get_capabilities().scope.profile == "coupled"
        assert bound.get_capabilities().get("deformable.reset.packed").support == (
            SupportLevel.UNSUPPORTED
        )


def test_coupled_profile_requires_live_coupled_meshes(tet):
    from unisim.backend.fake import FakeBackend

    class Rigid(FakeBackend):
        backend_type = "mujoco"

    backend = Rigid()
    assert backend.get_import_report().profile == "default"
    assert (
        backend.get_capabilities(profile="coupled").get("deformable.volume").support
        == SupportLevel.UNKNOWN
    )


def test_missing_libuipc_reports_optional_dependency(tet, monkeypatch):
    from unisim.errors import OptionalDependencyError

    monkeypatch.setitem(sys.modules, "uipc", None)
    with pytest.raises(OptionalDependencyError, match="libuipc requires"):
        create_backend("libuipc", SceneCfg(model_file="arm.xml", deformable_meshes=(tet,)))


def test_device_selection_checks_only_explicit_row_values():
    torch = pytest.importorskip("torch")
    from unisim.backend.deformable import deformable_tensor_rows

    checks = []

    def select(selector):
        return deformable_tensor_rows(
            selector, 3, torch.device("cpu"), validate_indices=checks.append
        )

    assert select(None).tolist() == [0, 1, 2]
    assert select(torch.tensor([False, True, True])).tolist() == [1, 2]
    assert not select(torch.zeros(3, dtype=torch.bool)).numel()
    assert not checks
    indices = torch.tensor([2, 0])
    assert select(indices) is indices
    assert checks == [indices]
    with pytest.raises(ValueError, match="mask"):
        select(torch.tensor([True]))
    with pytest.raises(TypeError, match="int64"):
        select(torch.tensor([0.5]))
    with pytest.raises(ValueError, match="contiguous"):
        select(torch.arange(4)[::2])


def test_tensor_preflight_rechecks_materialized_lifecycle(tet, monkeypatch):
    from unittest.mock import Mock

    from unisim.backend.fake import FakeBackend
    from unisim.backend.libuipc import backend as libuipc

    class NoStepping(FakeBackend):
        backend_type = "libuipc"

    scene = SceneCfg(model_file="arm.xml", deformable_meshes=(tet,))
    backend = NoStepping(num_envs=2)
    backend._deformable_meshes = (tet,)
    backend._import_report = ImportReport.unknown("libuipc", profile="coupled")
    close = Mock()
    monkeypatch.setattr(backend, "close", close)
    monkeypatch.setattr(libuipc, "LibuipcBackend", lambda *args, **kwargs: backend)
    with pytest.raises(SemanticValidationError, match="tensor.stepping"):
        create_backend(
            "libuipc",
            scene,
            num_envs=2,
            semantic_requirements=SemanticRequirements(features=("tensor.stepping",)),
        )
    close.assert_called_once()


def test_included_joint_class_inherits_parent_width(tmp_path):
    from unisim.backend.mjcf_layout import extract_mjcf_joint_layout

    (tmp_path / "defs.xml").write_text(
        '<mujocoinclude><default><default class="rot"><joint type="ball"/>'
        '<default class="child"/></default></default></mujocoinclude>'
    )
    path = tmp_path / "scene.xml"
    path.write_text(
        '<mujoco><include file="defs.xml"/><worldbody><body childclass="child">'
        '<body><joint name="a"/></body><body><joint type="slide" name="b"/></body>'
        "</body></worldbody></mujoco>"
    )
    a, b = extract_mjcf_joint_layout(str(path))
    assert a.kind == "ball"
    assert (b.qpos_address, b.qvel_address) == (4, 3)


def test_mesh_factory_rejects_conflicting_device_arguments(tet):
    with pytest.raises(TypeError, match="newton_device"):
        create_backend(
            "newton",
            SceneCfg(model_file="arm.xml", deformable_meshes=(tet,)),
            newton_device="cuda:1",
            device="cuda:0",
        )


def test_newton_nonfinite_forces_leave_persistent_load_unchanged(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    backend = object.__new__(NewtonBackend)
    backend._device = "cpu"
    monkeypatch.setattr(backend, "_require_state", lambda operation: None)
    force = torch.ones((2, 4, 3))
    backend._coupled_deformables = SimpleNamespace(forces={"tet": force})
    for invalid in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            backend.set_deformable_force_tensor("tet", torch.full_like(force, invalid))
        assert torch.all(force == 1)
    backend.set_deformable_force_tensor("tet", torch.full_like(force, 2.0))
    assert torch.all(force == 2)


def test_preflight_checks_input_format_and_mesh_count(tet):
    shell = DeformableMesh("a", tet.vertices[:3], np.array([[0, 1, 2]]), thickness=0.01)
    scene = SceneCfg(model_file="missing.xml", deformable_meshes=(shell, replace(shell, name="b")))
    with pytest.raises(NotImplementedError, match="one deformable mesh"):
        create_backend("enjade", scene)
    with pytest.raises(NotImplementedError, match="mapped entity_assets"):
        create_backend("isaacsim", scene, isaacsim_tensor_cuda_ipc=True)


@pytest.mark.parametrize("flag", ["_closed", "_entity_faulted"])
def test_newton_bound_sensor_refuses_unavailable_state(tet, flag):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    backend = object.__new__(NewtonBackend)
    backend._model = object()
    backend._device = "cpu"
    backend._closed = backend._entity_faulted = False
    backend._deformable_meshes = (tet,)
    backend._coupled_deformables = SimpleNamespace(
        views={"tet": {"positions": torch.ones(1, 4, 3), "velocities": torch.zeros(1, 4, 3)}}
    )
    backend.get_sensor_view("deformable:tet")
    setattr(backend, flag, True)
    for name in ("vertex:tet:0", "deformable:tet"):
        with pytest.raises(RuntimeError, match="closed|faulted"):
            backend.get_sensor_view(name)


@pytest.mark.parametrize("engine", ["newton", "isaacsim"])
def test_incomplete_snapshot_cannot_restore_coupled_state(engine, tet):
    from unisim.backend.isaacsim.backend import IsaacSimBackend

    cls = NewtonBackend if engine == "newton" else IsaacSimBackend
    backend = object.__new__(cls)
    backend._deformable_meshes = (tet,)
    backend._tensor_cuda_ipc_requested = True
    backend._entity_scene = object()
    assert not backend.get_play_capabilities().supports_physics_state_playback
    for read in (backend.get_physics_state, backend.get_physics_state_layout):
        with pytest.raises(NotImplementedError):
            read()
    with pytest.raises(NotImplementedError):
        backend.set_physics_state(np.zeros((1, 3)))
