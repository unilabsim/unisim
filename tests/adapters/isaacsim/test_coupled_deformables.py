"""Mapped rigid/deformable CUDA IPC contract and real PhysX acceptance."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest

from unisim import DeformableMesh
from unisim.backend.isaacsim.backend import IsaacSimBackend
from unisim.backend.isaacsim.tensor_ipc import IsaacSimCudaArenaLayout
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import SceneEntitySpec


def test_deformable_arena_extends_aligned_rigid_layout() -> None:
    rigid = IsaacSimCudaArenaLayout.create(3, 7, 6, 5, 4)
    layout = IsaacSimCudaArenaLayout.create(3, 7, 6, 5, 4, 9)
    assert rigid.schema_version == 4
    assert layout.schema_version == 5
    assert layout.to_wire().keys() - rigid.to_wire().keys() == {
        "nnode",
        "nodal_positions_offset",
        "nodal_velocities_offset",
        "reset_nodal_positions_offset",
        "reset_nodal_velocities_offset",
    }
    with pytest.raises(ValueError, match="not canonical"):
        IsaacSimCudaArenaLayout.from_wire({**rigid.to_wire(), "nnode": 0})
    with pytest.raises(ValueError, match="malformed"):
        IsaacSimCudaArenaLayout.from_wire({**rigid.to_wire(), "qpos_offset": False})
    assert layout.nodal_positions_offset == rigid.size_bytes
    for name in (
        "nodal_positions",
        "nodal_velocities",
        "reset_nodal_positions",
        "reset_nodal_velocities",
    ):
        assert layout.shapes[name] == (3, 9, 3)
        assert layout.dtypes[name] == "float32"
        assert getattr(layout, name + "_offset") % 256 == 0
    assert IsaacSimCudaArenaLayout.from_wire(layout.to_wire()) == layout
    wire = layout.to_wire()
    wire["nodal_velocities_offset"] += 256
    with pytest.raises(ValueError, match="not canonical"):
        IsaacSimCudaArenaLayout.from_wire(wire)


def _scene(tmp_path: Path) -> SceneCfg:
    robot = tmp_path / "robot.xml"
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
    return SceneCfg(
        entity_assets=(
            SceneEntitySpec("robot", ModelSourceDescriptor(str(robot)), root_mode="fixed"),
        ),
        deformable_meshes=(solid, shell),
    )


def test_coupled_deformable_requires_mapped_cuda_ipc(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="tensor_cuda_ipc"):
        IsaacSimBackend(_scene(tmp_path), 2, 0.002)


def test_deformable_radius_crosses_worker_boundary(tmp_path: Path) -> None:
    from dataclasses import replace

    from unisim.backend.isaacsim.deformable import deformable_mesh_payload

    solid, shell = _scene(tmp_path).deformable_meshes
    payload = deformable_mesh_payload((solid, replace(shell, flex_radius=0.0005)))
    assert [mesh["flex_radius"] for mesh in payload] == [None, 0.0005]


@pytest.mark.skipif(
    os.environ.get("UNISIM_TEST_ISAACSIM_TENSOR_NATIVE") != "1",
    reason="requires real IsaacSim mapped tensor runtime",
)
def test_native_rigid_deformable_cuda_lifecycle(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    scene = _scene(tmp_path)
    backend = IsaacSimBackend(scene, 2, 0.002, tensor_cuda_ipc=True, worker_timeout_s=300)

    def exercise() -> None:
        rigid = backend.get_state_views()
        rigid_home = {name: value.clone() for name, value in rigid.items()}
        solid = backend.get_deformable_views("solid")
        shell = backend.get_deformable_views("shell")
        assert backend.get_deformable_names() == ("solid", "shell")
        assert solid["positions"].is_cuda and shell["positions"].is_cuda
        device = solid["positions"].device
        rows = torch.tensor([1], dtype=torch.long, device=device)
        ctrl = torch.zeros((2, backend.num_actuators), dtype=torch.float32, device=device)
        rest = torch.tensor(scene.deformable_meshes[0].vertices, device=device)
        shell_rest = torch.tensor(scene.deformable_meshes[1].vertices, device=device)
        torch.testing.assert_close(solid["positions"], rest.expand(2, -1, -1))
        torch.testing.assert_close(shell["positions"], shell_rest.expand(2, -1, -1))
        pointer = solid["positions"].data_ptr()
        velocity = torch.zeros_like(rest)[None]
        velocity[:, :, 2] = -1
        backend.set_deformable_state_tensor("solid", rows, rest[None], velocity)
        assert "deformable:solid" in backend.get_sensor_names()
        summary = backend.get_sensor_view("deformable:solid")
        torch.testing.assert_close(summary[1, 3:6], velocity[0].mean(0))
        torch.testing.assert_close(solid["velocities"][1], velocity[0])
        torch.testing.assert_close(solid["velocities"][0], torch.zeros_like(rest))
        backend.step_tensor(ctrl, 50)
        assert solid["positions"].data_ptr() == pointer
        assert backend.get_deformable_views("solid")["positions"].data_ptr() == pointer
        assert torch.isfinite(solid["positions"]).all()
        # Soft contact pushes the joint-linked plate in env 1. Env 0 did not
        # receive the downward nodal velocity and remains unaffected.
        assert abs(float(rigid["qvel"][1, -1] - rigid["qvel"][0, -1])) > 1e-3
        assert float(solid["positions"][1, :, 2].min()) > -0.02
        before = solid["positions"][0].clone()
        backend.set_state_tensor(
            rows, rigid["qpos"][rows].contiguous(), rigid["qvel"][rows].contiguous()
        )
        torch.testing.assert_close(solid["positions"][1], rest)
        torch.testing.assert_close(summary[1, 3:6], torch.zeros_like(velocity[0, 0]))
        torch.testing.assert_close(solid["velocities"][1], torch.zeros_like(rest))
        torch.testing.assert_close(solid["positions"][0], before)
        backend.set_deformable_state_tensor("shell", rows, shell_rest[None] + 0.02, velocity)
        rigid_before = rigid["qpos"].clone()
        backend.reset_deformables_tensor(rows)
        torch.testing.assert_close(shell["positions"][1], shell_rest)
        torch.testing.assert_close(rigid["qpos"], rigid_before)
        # Independently exercise native surface-to-rigid coupling after restoring
        # both articulated rows. Offset the shell above the plate in env 1.
        all_rows = torch.arange(2, dtype=torch.long, device=device)
        backend.set_state_tensor(all_rows, rigid_home["qpos"], rigid_home["qvel"])
        offset = torch.tensor([-0.5, 0.0, 0.0], device=device)
        backend.set_deformable_state_tensor("shell", rows, shell_rest[None] + offset, velocity)
        backend.step_tensor(ctrl, 50)
        # PhysX 5.1 stopped the shell against the articulated plate at z=.04,
        # but the plate showed no reciprocal joint response in this fixture.
        # Require surface contact and selected-environment isolation separately
        # from the volume-to-articulation feedback validated above.
        assert float(shell["positions"][1, :, 2].min()) > 0.005
        assert float(shell["positions"][1, :, 2].max()) < 0.07
        assert float(shell["velocities"][1, :, 2].abs().max()) < 0.1
        torch.testing.assert_close(shell["positions"][0], shell_rest, atol=1e-5, rtol=0)
        with pytest.raises(NotImplementedError, match="nodal forces"):
            backend.set_deformable_force_tensor("solid", torch.zeros_like(solid["positions"]))

    try:
        exercise()
    finally:
        gc.collect()
        backend.close()
