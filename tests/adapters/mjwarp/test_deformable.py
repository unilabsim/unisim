"""Portable FEM meshes on the mjwarp adapter: MuJoCo flex on the device-resident path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unisim.backend.mjwarp.backend import MjwarpBackend
from unisim.scene import SceneCfg
from unisim.scene.deformables import DeformableMesh

warp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")
torch = pytest.importorskip("torch")

_TET = DeformableMesh(
    "ball",
    np.array([[0.0, 0.0, 0.1], [0.03, 0.0, 0.1], [0.0, 0.03, 0.1], [0.0, 0.0, 0.16]]),
    np.array([[0, 1, 2, 3]]),
    youngs_modulus=1.0e4,
    density=500.0,
)

_SCENE = """<mujoco model="flex-floor">
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="anchor" pos="0 0 5"><geom type="sphere" size="0.001"/></body>
  </worldbody>
</mujoco>
"""


def _make(tmp_path: Path, meshes: tuple[DeformableMesh, ...]) -> MjwarpBackend:
    warp.init()
    if not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp runtime tests require an active CUDA Warp device")
    model_path = tmp_path / "flex_scene.xml"
    model_path.write_text(_SCENE)
    return MjwarpBackend(
        SceneCfg(model_file=str(model_path), deformable_meshes=meshes),
        num_envs=2,
        sim_dt=0.005,
    )


def test_mjwarp_compiles_declared_flex_on_device(tmp_path: Path) -> None:
    backend = _make(tmp_path, (_TET,))
    try:
        assert backend.get_deformable_names() == ("ball",)
        assert backend._cpu_model.nflex == 1 and backend._cpu_model.nflexvert == 4
        views = backend.get_deformable_views("ball")
        assert views["positions"].shape == (2, 4, 3)
        assert views["positions"].is_cuda and views["velocities"].is_cuda
        np.testing.assert_allclose(views["positions"][0].cpu().numpy(), _TET.vertices, atol=1e-5)
    finally:
        backend.close()


def test_mjwarp_flex_falls_and_publishes_live_positions(tmp_path: Path) -> None:
    backend = _make(tmp_path, (_TET,))
    try:
        views = backend.get_deformable_views("ball")
        address = views["positions"].data_ptr()
        rest_z = views["positions"][0, :, 2].cpu().numpy().copy()
        ctrl = torch.zeros((2, backend.num_actuators), device=views["positions"].device)
        for _ in range(40):
            backend.step_tensor(ctrl)
        after = backend.get_deformable_views("ball")
        assert after["positions"].data_ptr() == address, "positions must alias stable storage"
        z = after["positions"][0, :, 2].cpu().numpy()
        assert z.mean() < rest_z.mean() - 0.05
        assert torch.isfinite(after["velocities"]).all()
    finally:
        backend.close()


def test_mjwarp_selected_commit_and_force(tmp_path: Path) -> None:
    backend = _make(tmp_path, (_TET,))
    try:
        device = backend.get_deformable_views("ball")["positions"].device
        lift = torch.tensor([0.0, 0.0, 0.2], device=device)
        lifted = torch.tensor(_TET.vertices, dtype=torch.float32, device=device) + lift
        rows = torch.tensor([1], device=device)
        backend.set_deformable_state_tensor(
            "ball",
            rows,
            lifted.unsqueeze(0).expand(1, 4, 3).contiguous(),
            torch.zeros((1, 4, 3), device=device),
        )
        positions = backend.get_deformable_views("ball")["positions"]
        np.testing.assert_allclose(positions[1].cpu().numpy(), lifted.cpu().numpy(), atol=1e-4)
        np.testing.assert_allclose(positions[0].cpu().numpy(), _TET.vertices, atol=1e-4)
        forces = torch.zeros((2, 4, 3), device=device)
        backend.set_deformable_force_tensor("ball", forces)
        backend.reset_deformables_tensor(rows)
        np.testing.assert_allclose(
            backend.get_deformable_views("ball")["positions"][1].cpu().numpy(),
            _TET.vertices,
            atol=1e-4,
        )
    finally:
        backend.close()


def test_mjwarp_derived_deformable_sensor_is_served(tmp_path: Path) -> None:
    backend = _make(tmp_path, (_TET,))
    try:
        assert "deformable:ball" in backend.get_sensor_names()
        summary = backend.get_sensor_view("deformable:ball")
        assert summary.shape == (2, 12) and summary.is_cuda
        vertex = backend.get_sensor_view("vertex:ball:3")
        assert vertex.shape == (2, 3)
    finally:
        backend.close()
