"""Nodal publication through the mapped Isaac Sim worker."""

from types import SimpleNamespace

import pytest


def test_native_view_mapping_handles_permuted_rows_and_clone_origins():
    torch = pytest.importorskip("torch")
    from unisim.backend.isaacsim.scene_worker import SceneWorkerContext

    class View:
        def __init__(self):
            self.positions = torch.tensor([[[10.1, 0.0, 0.0]], [[0.2, 0.0, 0.0]]])
            self.velocities = torch.zeros_like(self.positions)

        def get_simulation_nodal_positions(self):
            return self.positions

        def get_simulation_nodal_velocities(self):
            return self.velocities

        def set_simulation_nodal_positions(self, values, rows):
            self.positions[rows.long()] = values[rows.long()]

        def set_simulation_nodal_velocities(self, values, rows):
            self.velocities[rows.long()] = values[rows.long()]

    view = View()
    worker = SceneWorkerContext(None, None)
    worker.torch = torch
    worker.device = "cpu"
    worker._deformable_origins = torch.tensor([[[0.0, 0.0, 0.0]], [[10.0, 0.0, 0.0]]])
    rest = torch.tensor([[0.2, 0.0, 0.0]])
    worker._deformable_views = {"mesh": (view, torch.tensor([1, 0]), slice(0, 1), rest)}
    arena = worker._cuda_ipc = SimpleNamespace(
        nodal_positions=torch.empty(2, 1, 3),
        nodal_velocities=torch.empty(2, 1, 3),
        reset_nodal_positions=torch.tensor([[[0.3, 0.4, 0.5]]]),
        reset_nodal_velocities=torch.tensor([[[1.0, 2.0, 3.0]]]),
    )
    worker._publish_cuda_deformables()
    torch.testing.assert_close(arena.nodal_positions[:, 0, 0], torch.tensor([0.2, 0.1]))
    rows = torch.tensor([1])
    worker._write_deformable_rows(rows, "mesh")
    worker._publish_cuda_deformables(rows)
    torch.testing.assert_close(arena.nodal_positions[0], rest)
    torch.testing.assert_close(arena.nodal_positions[1:], arena.reset_nodal_positions)
    torch.testing.assert_close(arena.nodal_velocities[1:], arena.reset_nodal_velocities)
    worker._write_deformable_rows(rows)
    worker._publish_cuda_deformables(rows)
    torch.testing.assert_close(arena.nodal_positions[1], rest)
    assert not arena.nodal_velocities.any()
