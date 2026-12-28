"""Real CUDA coupled rigid/soft lifecycle and native parent-state alias."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unisim import DeformableMesh, SemanticRequirements, create_backend
from unisim.backend.newton.backend import NewtonBackend
from unisim.backend.newton.dependencies import newton_dependencies_available
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec


@pytest.mark.parametrize("graph", [False, True])
def test_host_step_publishes_final_nodal_summary(graph: bool) -> None:
    from unittest.mock import Mock

    from unisim.backend.deformable import DerivedDeformableSensors

    torch = pytest.importorskip("torch")
    backend = object.__new__(NewtonBackend)
    positions = torch.zeros(1, 3, 3)
    fields = {"positions": positions, "velocities": torch.zeros_like(positions)}
    sensors = DerivedDeformableSensors({"sheet": fields}, positions.device)
    backend._derived_deformable_sensors = sensors
    summary = sensors.resolve("deformable:sheet")
    backend._num_envs = 1
    backend._metadata = SimpleNamespace(actuator_names=("motor",))
    backend._require_state = Mock()
    backend._cuda_graph_enabled = graph
    backend._pre_step_control_fn = None
    backend._set_control = Mock()
    backend._apply_pre_step_control = lambda ctrl: ctrl
    backend._physics_substep = lambda ctrl: positions.add_(1)
    backend._replay_cuda_graph_substep = lambda: positions.add_(1)
    backend._deps = SimpleNamespace(warp=Mock())
    backend._device = "cpu"
    backend._sim_dt = 0.01
    backend._read_solver_counts = lambda: (0, 0)
    backend._nconmax = backend._njmax = 10
    backend._refresh_host_cache = Mock()
    backend._time_cache = np.zeros(1)
    backend._tensor_tracked_body_views = {}
    backend._tensor_bound_contact_plans = {}
    for steps in (1, 3):
        backend._host_step(np.zeros((1, 1)), nsteps=steps)
        torch.testing.assert_close(summary[:, :3], positions.mean(dim=1))


def test_inventory_needs_only_declared_topology():
    backend = object.__new__(NewtonBackend)
    backend._metadata = SimpleNamespace(sensor_plans=(SimpleNamespace(name="speed", dim=1),))
    backend._body_ids = {"link": 0}
    mesh = SimpleNamespace(name="sheet", vertices=np.zeros((3, 3)))
    backend._deformable_meshes = (mesh,)
    widths = {sensor.name: sensor.width for sensor in backend.get_sensor_inventory()}
    assert backend.get_sensor_names() == tuple(widths)
    assert widths == {
        "speed": 1,
        "track_pos_w_link": 3,
        "track_quat_w_link": 4,
        "track_linvel_w_link": 3,
        "track_angvel_w_link": 3,
        "deformable:sheet": 12,
        "vertex:sheet:0": 3,
        "vertex:sheet:1": 3,
        "vertex:sheet:2": 3,
    }


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_newton_coupled_device_state_force_and_reset(tmp_path: Path, use_cuda_graph: bool) -> None:
    if not newton_dependencies_available():
        pytest.skip("Newton runtime unavailable")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    robot = tmp_path / "plate.xml"
    robot.write_text(
        '<mujoco><option gravity="0 0 0"/><worldbody><body name="base">'
        '<geom name="base_collision" size=".01" pos="0 0 -.2" mass="1"/>'
        '<body name="tip"><joint name="slide" type="slide" axis="0 0 1" '
        'limited="true" range="-.3 .3" damping="0"/>'
        '<geom name="plate_collision" type="box" size=".2 .2 .02" mass=".1"/>'
        "</body></body></worldbody><actuator>"
        '<position name="drive" joint="slide" kp="1" kv=".01"/>'
        "</actuator></mujoco>",
        encoding="utf-8",
    )
    solid = DeformableMesh(
        "solid",
        np.array([[0, 0, 0.08], [0.06, 0, 0.08], [0, 0.06, 0.08], [0, 0, 0.14]]),
        np.array([[0, 1, 2, 3]]),
    )
    shell = DeformableMesh(
        "shell",
        np.array([[0.4, 0, 0.08], [0.46, 0, 0.08], [0.46, 0.06, 0.08], [0.4, 0.06, 0.08]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        thickness=0.002,
    )
    scene = SceneCfg(
        entity_assets=(
            SceneEntitySpec("robot", ModelSourceDescriptor(str(robot)), root_mode="fixed"),
        ),
        deformable_meshes=(solid, shell),
    )
    backend = create_backend(
        "newton",
        scene,
        2,
        0.002,
        newton_device="cuda:0",
        newton_use_cuda_graph=use_cuda_graph,
        semantic_requirements=SemanticRequirements(
            profile="coupled" if use_cuda_graph else "default",
            features=(
                "tensor.stepping",
                "deformable.state.alias",
                "deformable.force.tensor",
                "deformable.articulation.volume_feedback",
            )
        ),
    )
    try:
        assert backend.get_import_report().profile == "coupled"
        assert backend.get_capabilities(profile="coupled").scope.profile == "coupled"
        rigid = backend.get_state_views()
        state = backend.get_deformable_views("solid")
        sheet = backend.get_deformable_views("shell")
        device = state["positions"].device
        rows = torch.tensor([1], dtype=torch.int64, device=device)
        ctrl = torch.zeros((2, backend.num_actuators), dtype=torch.float32, device=device)
        rest = torch.tensor(solid.vertices.copy(), device=device)
        rest_shell = torch.tensor(shell.vertices.copy(), device=device)
        torch.testing.assert_close(state["positions"], rest.expand(2, -1, -1))
        pointer = state["positions"].data_ptr()
        assert backend._state.particle_q.ptr == pointer
        vel = torch.zeros_like(rest)[None]
        vel[..., 2] = -1.0
        backend.set_deformable_state_tensor("solid", rows, rest[None].contiguous(), vel)
        backend.step_tensor(ctrl, 50)
        assert state["positions"].data_ptr() == pointer == backend._state.particle_q.ptr
        assert torch.isfinite(state["positions"]).all()
        # Contact must transfer impulse from the soft solid to the actuated joint.
        assert abs(float(rigid["qvel"][1, -1] - rigid["qvel"][0, -1])) > 1e-3
        before = state["positions"][0].clone()
        backend.set_state_tensor(
            rows, rigid["qpos"][rows].contiguous(), rigid["qvel"][rows].contiguous()
        )
        torch.testing.assert_close(state["positions"][1], rest)
        torch.testing.assert_close(state["positions"][0], before)
        torch.testing.assert_close(state["velocities"][1], torch.zeros_like(rest))
        # A persistent nodal force is applied only to the commanded environment.
        forces = torch.zeros_like(sheet["positions"]).contiguous()
        forces[1, :, 0] = 0.01
        backend.set_deformable_force_tensor("shell", forces)
        backend.reset_deformables_tensor(rows)
        torch.testing.assert_close(sheet["positions"][1], rest_shell)
        backend.step_tensor(ctrl, 2)
        assert float(sheet["velocities"][1, :, 0].mean()) > 1e-4
        torch.testing.assert_close(
            sheet["velocities"][0], torch.zeros_like(rest_shell), atol=1e-4, rtol=0
        )
        backend.set_deformable_force_tensor("shell", torch.zeros_like(forces))
        mask = torch.tensor([False, True], dtype=torch.bool, device=device)
        backend.set_state_tensor_mask(
            mask, rigid["qpos"].clone().contiguous(), rigid["qvel"].clone().contiguous()
        )
        torch.testing.assert_close(sheet["positions"][1], rest_shell)
        torch.testing.assert_close(sheet["velocities"][1], torch.zeros_like(rest_shell))
        # Exercise reciprocal shell contact independently of the solid.
        qpos = torch.zeros_like(rigid["qpos"]).contiguous()
        qvel = torch.zeros_like(rigid["qvel"]).contiguous()
        backend.set_state_tensor(torch.arange(2, device=device), qpos, qvel)
        offset = torch.tensor([0.4, 0.0, 0.0], device=device)
        backend.set_deformable_state_tensor(
            "solid", rows, (rest[None] + offset).contiguous(), torch.zeros_like(vel)
        )
        backend.set_deformable_state_tensor("shell", rows, (rest_shell[None] - offset), vel)
        # The proxy solver harvests contact forces at the end of each substep.
        # Maintain a load on the thin shell so this checks sustained coupling,
        # in addition to the earlier transient volume-impact test.
        forces.zero_()
        forces[1, :, 2] = -0.02
        backend.set_deformable_force_tensor("shell", forces)
        max_feedback = 0.0
        for _ in range(6):
            backend.step_tensor(ctrl, 5)
            max_feedback = max(
                max_feedback, abs(float(rigid["qvel"][1, -1] - rigid["qvel"][0, -1]))
            )
        assert max_feedback > 1e-3, (sheet["positions"], sheet["velocities"], rigid["qpos"])
        backend.set_deformable_force_tensor("shell", torch.zeros_like(forces))
    finally:
        backend.close()
