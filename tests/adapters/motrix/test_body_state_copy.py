"""Motrix fused selected-body state copy (``copy_body_state_w``) contract.

MotrixSim 0.10.1 exposes ``SceneModel.get_link_states`` — one native call
returning pos/wxyz-quat/linvel/angvel for selected links with optional
caller-owned float32 outputs. These tests pin the adapter's parity between
the fused paths (``copy_body_state_w`` and the allocating
``get_body_state_w``, which shares the same read) and the independent
cache-based per-channel getters, for both whole-MJCF and portable entity
scenes, plus the dtype-agnostic fallback for non-float32 caller buffers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("motrixsim")

from unisim.backend.motrix.backend import MotrixBackend
from unisim.dr.types import ModelSourceDescriptor
from unisim.scene import SceneCfg
from unisim.scene.entities import EntityInitialState, SceneEntitySpec

ROBOT = """<mujoco model='unisim-test'>
  <compiler angle="radian"/>
  <option gravity='0 0 -9.81' timestep='0.01'/>
  <worldbody><body name='base' pos='0 0 1'>
    <inertial pos='0 0 0' mass='1' diaginertia='.1 .1 .1'/>
    <geom name='base_geom' type='sphere' size='.1'/>
    <body name='link' pos='0 0 .3'>
      <joint name='drive' type='hinge' axis='0 1 0' ref='0.1'/>
      <inertial pos='0 0 0' mass='.2' diaginertia='.03 .03 .03'/>
      <geom name='link_geom' type='sphere' size='.05'/>
    </body>
  </body></worldbody>
  <actuator><motor name='drive' joint='drive' ctrlrange='-1 1'/></actuator>
</mujoco>"""


def _write(tmp_path: Path, name: str, xml: str) -> ModelSourceDescriptor:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{name}.xml"
    path.write_text(xml, encoding="utf-8")
    return ModelSourceDescriptor(str(path))


def _alloc(num_envs: int, num_bodies: int, dtype=np.float32):
    return (
        np.zeros((num_envs, num_bodies, 3), dtype=dtype),
        np.zeros((num_envs, num_bodies, 4), dtype=dtype),
        np.zeros((num_envs, num_bodies, 3), dtype=dtype),
        np.zeros((num_envs, num_bodies, 3), dtype=dtype),
    )


def _assert_copy_parity(backend: MotrixBackend, body_ids: np.ndarray, dtype=np.float32) -> None:
    outs = _alloc(backend.num_envs, len(body_ids), dtype=dtype)
    result = backend._host_copy_body_state_w(body_ids, *outs)
    assert result[0] is outs[0] and result[1] is outs[1]
    assert result[2] is outs[2] and result[3] is outs[3]
    # A second call through the same buffers pins the repeated-reuse contract:
    # the outputs are overwritten in place, never swapped or reallocated.
    again = backend._host_copy_body_state_w(body_ids, *outs)
    assert again[0] is outs[0] and again[1] is outs[1]
    assert again[2] is outs[2] and again[3] is outs[3]
    pos = backend._host_get_body_pos_w(body_ids)
    quat = backend._host_get_body_quat_w(body_ids)
    lin_vel = backend._host_get_body_lin_vel_w(body_ids)
    ang_vel = backend._host_get_body_ang_vel_w(body_ids)
    np.testing.assert_allclose(outs[0], pos, atol=1e-5)
    np.testing.assert_allclose(outs[1], quat, atol=1e-5)
    np.testing.assert_allclose(outs[2], lin_vel, atol=1e-4)
    np.testing.assert_allclose(outs[3], ang_vel, atol=1e-4)
    # The allocating getter shares the fused read and must agree too.
    g_pos, g_quat, g_lin_vel, g_ang_vel = backend._host_get_body_state_w(body_ids)
    np.testing.assert_allclose(g_pos, pos, atol=1e-5)
    np.testing.assert_allclose(g_quat, quat, atol=1e-5)
    np.testing.assert_allclose(g_lin_vel, lin_vel, atol=1e-4)
    np.testing.assert_allclose(g_ang_vel, ang_vel, atol=1e-4)


def _whole_mjcf_scene(tmp_path: Path) -> SceneCfg:
    return SceneCfg(model_file=_write(tmp_path, "robot", ROBOT).model_file)


def _portable_scene(tmp_path: Path) -> SceneCfg:
    return SceneCfg(
        entity_assets=(
            SceneEntitySpec(
                "robot",
                _write(tmp_path / "portable", "robot", ROBOT),
                root_mode="fixed",
                initial_state=EntityInitialState((0.0, 0.0, 1.0)),
            ),
        )
    )


def _drive(backend: MotrixBackend, steps: int = 4) -> None:
    rng = np.random.default_rng(0)
    for _ in range(steps):
        backend._host_step(rng.uniform(-1, 1, size=(backend.num_envs, 1)).astype(np.float32))


def test_whole_mjcf_copy_parity_across_steps(tmp_path: Path) -> None:
    backend = MotrixBackend(_whole_mjcf_scene(tmp_path), num_envs=3, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(("base", "link"))
        _drive(backend)
        _assert_copy_parity(backend, ids)
        _drive(backend)
        _assert_copy_parity(backend, ids)
        # A permuted selection must reorder columns, not just re-copy them.
        _assert_copy_parity(backend, ids[::-1].copy())
    finally:
        backend.close()


def test_whole_mjcf_copy_supports_float64_buffers(tmp_path: Path) -> None:
    backend = MotrixBackend(_whole_mjcf_scene(tmp_path), num_envs=2, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(("base", "link"))
        _drive(backend)
        _assert_copy_parity(backend, ids, dtype=np.float64)
    finally:
        backend.close()


def test_portable_copy_parity_across_steps(tmp_path: Path) -> None:
    backend = MotrixBackend(_portable_scene(tmp_path), num_envs=4, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(("robot/base", "robot/link"))
        _drive(backend)
        _assert_copy_parity(backend, ids)
        _drive(backend)
        _assert_copy_parity(backend, ids)
        # A permuted selection must reorder columns on portable runtimes too.
        _assert_copy_parity(backend, ids[::-1].copy())
    finally:
        backend.close()


def test_portable_copy_supports_float64_buffers(tmp_path: Path) -> None:
    backend = MotrixBackend(_portable_scene(tmp_path), num_envs=2, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(("robot/base", "robot/link"))
        _drive(backend)
        _assert_copy_parity(backend, ids, dtype=np.float64)
    finally:
        backend.close()


def test_pose_getters_fresh_after_step_then_mask_reset(tmp_path: Path) -> None:
    """Step dirties the pose cache; a mask reset on top must still publish the
    committed rows through the pose getters (lazily, on first read)."""
    import torch

    backend = MotrixBackend(_whole_mjcf_scene(tmp_path), num_envs=3, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(("base", "link"))
        _drive(backend)
        state = backend._host_get_state()
        qpos = torch.tensor(state["qpos"], dtype=torch.float32)
        qvel = torch.tensor(state["qvel"], dtype=torch.float32)
        qpos[1, -1] = 0.5  # distinct hinge angle on the reset row
        qvel[1] = 0.0
        mask = torch.tensor([False, True, False])
        backend.set_state_tensor_mask(mask, qpos, qvel)
        fused = backend._host_get_body_state_w(ids)
        pos = backend._host_get_body_pos_w(ids)
        quat = backend._host_get_body_quat_w(ids)
        np.testing.assert_allclose(pos, fused[0], atol=1e-5)
        np.testing.assert_allclose(quat, fused[1], atol=1e-5)
    finally:
        backend.close()
