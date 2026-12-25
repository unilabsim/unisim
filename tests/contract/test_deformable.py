"""SDK-free deformable mesh and lifecycle contract tests."""

import pickle
import sys
from collections.abc import Mapping

import numpy as np
import pytest

import unisim
from unisim import (
    DEFORMABLE_BACKEND_SPECS,
    DeformableBackend,
    DeformableMesh,
    DeformableSceneCfg,
    DeformableState,
    SemanticRequirements,
    SemanticValidationError,
    SupportLevel,
    assert_deformable_backend_conformance,
    create_backend,
    create_deformable_backend,
    get_deformable_capabilities,
)
from unisim.scene import SceneCfg


@pytest.fixture
def tet() -> DeformableMesh:
    return DeformableMesh(
        "tet",
        np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
        np.array([[0, 1, 2, 3]]),
    )


class _MemoryBackend(DeformableBackend):
    """In-memory test double exercising the common validation and lifecycle."""

    backend_type = "newton"

    def __init__(self, scene, num_envs, sim_dt):
        super().__init__(scene, num_envs, sim_dt)
        self.states = {
            mesh.name: DeformableState(
                np.broadcast_to(mesh.vertices, (num_envs, *mesh.vertices.shape)).copy(),
                np.zeros((num_envs, len(mesh.vertices), 3), dtype=np.float32),
            )
            for mesh in scene.meshes
        }
        self.fail = False

    def _read_state(self, name):
        return self.states[name]

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]):
        for name, state in states.items():
            self.states[name].positions[rows] = state.positions
            self.states[name].velocities[rows] = state.velocities
            if self.fail:
                raise RuntimeError("native failure")

    def _advance(self, nsteps):
        for state in self.states.values():
            state.positions[..., 2] += self.sim_dt * nsteps

    def _close_native(self):
        self.states.clear()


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
        DeformableSceneCfg((tet, tet))


def test_common_lifecycle_and_validation_are_transactional(tet):
    with _MemoryBackend(DeformableSceneCfg((tet,)), 2, 0.01) as backend:
        assert_deformable_backend_conformance(backend)
        before = backend.get_deformable_state("tet")
        patch = DeformableState(before.positions[:1] + 1, before.velocities[:1])
        with pytest.raises(KeyError):
            backend.set_deformable_state({"tet": patch, "missing": patch}, [0])
        np.testing.assert_array_equal(
            backend.get_deformable_state("tet").positions, before.positions
        )
        with pytest.raises(ValueError, match="unique"):
            backend.reset([0, 0])
        with pytest.raises(ValueError, match="positive integer"):
            backend.step(0)
        backend.fail = True
        with pytest.raises(RuntimeError, match="native failure"):
            backend.set_deformable_state({"tet": patch}, [0])
        with pytest.raises(RuntimeError, match="faulted"):
            backend.get_deformable_state("tet")
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.step()


def test_capability_manifest(tet):
    classes = {
        "newton": "NewtonDeformableBackend",
        "isaacsim": "IsaacSimDeformableBackend",
        "libuipc": "LibuipcDeformableBackend",
        "superdex": "SuperdexDeformableBackend",
    }
    for spec in DEFORMABLE_BACKEND_SPECS:
        assert issubclass(getattr(unisim, classes[spec.name]), DeformableBackend)
        report = get_deformable_capabilities(spec.name)
        assert report.scope.profile == "deformable"
        assert report.get("deformable.volume").support == SupportLevel.EXACT
        assert report.get("deformable.state.tensor").support == SupportLevel.UNSUPPORTED
        assert not any(item.runtime_verified(report.scope) for item in report.declarations)
    with pytest.raises(ValueError, match="unknown UniSim deformable backend"):
        create_deformable_backend("mujoco", DeformableSceneCfg((tet,)))


def test_coupled_scene_contract_and_preflight(tet):
    with pytest.raises(ValueError, match="require model_file or entity_assets"):
        SceneCfg(deformable_meshes=(tet,))
    with pytest.raises(ValueError, match="unique"):
        SceneCfg(model_file="robot.xml", deformable_meshes=(tet, tet))
    scene = SceneCfg(model_file="robot.xml", deformable_meshes=(tet,))
    # Drake has no finite-element solver, so the composition guard refuses it
    # before any runtime loads; fake never supports deformables.
    for name in ("fake", "drake"):
        with pytest.raises(NotImplementedError, match="coupled SceneCfg"):
            create_backend(name, scene)
    newton = get_deformable_capabilities("newton", profile="coupled")
    isaac = get_deformable_capabilities("isaacsim", profile="coupled")
    assert newton.get("deformable.state.alias").support == SupportLevel.EXACT
    assert newton.get("deformable.force.tensor").support == SupportLevel.EXACT
    assert newton.get("deformable.articulation.surface_feedback").support == SupportLevel.EXACT
    assert isaac.get("deformable.state.tensor").support == SupportLevel.EXACT
    assert isaac.get("deformable.state.alias").support == SupportLevel.UNSUPPORTED
    assert isaac.get("deformable.force.tensor").support == SupportLevel.UNSUPPORTED
    assert isaac.get("deformable.articulation.volume_feedback").support == SupportLevel.EXACT
    assert isaac.get("deformable.articulation.surface_feedback").support == SupportLevel.UNKNOWN
    libuipc = get_deformable_capabilities("libuipc")
    assert libuipc.get("deformable.state.tensor_snapshot").support == SupportLevel.EXACT
    assert libuipc.get("deformable.force.host").support == SupportLevel.EXACT
    assert libuipc.get("deformable.state.alias").support == SupportLevel.UNSUPPORTED
    with pytest.raises(SemanticValidationError, match="deformable.force.tensor"):
        create_backend(
            "isaacsim",
            scene,
            semantic_requirements=SemanticRequirements(features=("deformable.force.tensor",)),
        )


def test_missing_libuipc_reports_optional_dependency(tet, monkeypatch):
    from unisim.errors import OptionalDependencyError

    monkeypatch.setitem(sys.modules, "uipc", None)
    with pytest.raises(OptionalDependencyError, match="libuipc requires"):
        create_deformable_backend("libuipc", DeformableSceneCfg((tet,)))


def test_standard_factory_routes_deformable_scene_and_negotiates_before_import(tet, monkeypatch):
    from unisim.backend.libuipc import deformable

    def make_backend(scene, num_envs, sim_dt, **kwargs):
        assert not kwargs
        return _MemoryBackend(scene, num_envs, sim_dt)

    monkeypatch.setattr(deformable, "LibuipcDeformableBackend", make_backend)
    scene = DeformableSceneCfg((tet,))
    with pytest.raises(SemanticValidationError, match="deformable.state.tensor"):
        create_backend(
            "libuipc",
            scene,
            semantic_requirements=SemanticRequirements(
                profile="deformable",
                features=("deformable.state.tensor",),
            ),
        )
    with create_backend("libuipc", scene, num_envs=2, sim_dt=0.005) as backend:
        assert backend.num_envs == 2
        assert backend.sim_dt == 0.005
        assert backend.get_deformable_names() == ("tet",)
