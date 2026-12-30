"""Comprehensive tests for Wave 1 MDP-compiler optimizations across UniSim backends.

Covers:
- MJWarp ``DisableBit.SENSOR`` intermediate-substep skip parity (eager, graph, external capture).
- MJWarp direct native ``xpos``/``xquat``/``cvel``/``subtree_com`` views + ``get_body_root_ids()``
  bit-exactness against ``mjSENS_FRAME*`` without injecting XML tracking sensors.
- Cold-path ``active_sensor_names`` XML sensor pruning (eliminating unused ``<contact>`` sensors).
- ``MaskedSetConstRunner`` + ``wp.capture_if`` numerical parity vs full ``mujoco_warp.set_const``
  across ``k_done = 0, 1, partial, all`` both eagerly and inside ``torch.cuda.graph``.
- ``publish_tensor_views()`` static pointer freshness and zero-replay clean reads.
- MotrixGpu persistent views, FrameQuat publication, vectorized friction, and device velocity kicks.
- MuJoCo ``HOST_BRIDGE`` persistent views, ``ctrl``/``time`` fields, body velocity packing,
  ``active_sensor_names`` pruning, ``get_body_root_ids()``, and mask-reset plan publication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from unisim import MjwarpBackend, MuJoCoBackend, create_backend
from unisim.backend.base import TensorIOSpec
from unisim.dr.interval import IntervalTermOp
from unisim.dr.types import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    TensorResetRandomizationPayload,
)
from unisim.scene import SceneCfg

MULTI_BODY_WITH_CONTACTS_AND_FRAME_SENSORS = """<mujoco model='mdp-compiler-test'>
  <option timestep='0.005' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='floor' type='plane' size='5 5 0.1'/>
    <body name='pelvis' pos='0 0 0.6'>
      <freejoint name='root'/>
      <geom name='pelvis_geom' type='box' size='0.1 0.08 0.06' mass='4.0'/>
      <site name='imu' pos='0 0 0.02'/>
      <body name='left_thigh' pos='0 0.1 -0.1'>
        <joint name='left_hip' type='hinge' axis='0 1 0' damping='0.2' armature='0.01'/>
        <geom name='left_thigh_geom' type='capsule' fromto='0 0 0 0 0 -0.25'
              size='0.04' mass='1.5'/>
        <body name='left_foot' pos='0 0 -0.25'>
          <joint name='left_knee' type='hinge' axis='0 1 0' damping='0.1' armature='0.01'/>
          <geom name='left_foot_geom' type='box' size='0.08 0.04 0.02' mass='0.6'/>
        </body>
      </body>
      <body name='right_thigh' pos='0 -0.1 -0.1'>
        <joint name='right_hip' type='hinge' axis='0 1 0' damping='0.2' armature='0.01'/>
        <geom name='right_thigh_geom' type='capsule' fromto='0 0 0 0 0 -0.25'
              size='0.04' mass='1.5'/>
        <body name='right_foot' pos='0 0 -0.25'>
          <joint name='right_knee' type='hinge' axis='0 1 0' damping='0.1' armature='0.01'/>
          <geom name='right_foot_geom' type='box' size='0.08 0.04 0.02' mass='0.6'/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name='left_hip_act' joint='left_hip' kp='40' kv='2' ctrlrange='-1 1'/>
    <position name='left_knee_act' joint='left_knee' kp='30' kv='1.5' ctrlrange='-1 1'/>
    <position name='right_hip_act' joint='right_hip' kp='40' kv='2' ctrlrange='-1 1'/>
    <position name='right_knee_act' joint='right_knee' kp='30' kv='1.5' ctrlrange='-1 1'/>
  </actuator>
  <sensor>
    <gyro name='imu_gyro' site='imu'/>
    <framepos name='ref_pos_pelvis' objtype='body' objname='pelvis'/>
    <framequat name='ref_quat_pelvis' objtype='body' objname='pelvis'/>
    <framelinvel name='ref_linvel_pelvis' objtype='body' objname='pelvis'/>
    <frameangvel name='ref_angvel_pelvis' objtype='body' objname='pelvis'/>
    <framepos name='ref_pos_left_foot' objtype='body' objname='left_foot'/>
    <framequat name='ref_quat_left_foot' objtype='body' objname='left_foot'/>
    <framelinvel name='ref_linvel_left_foot' objtype='body' objname='left_foot'/>
    <frameangvel name='ref_angvel_left_foot' objtype='body' objname='left_foot'/>
    <contact name='left_foot_contact' geom1='left_foot_geom' geom2='floor'
             data='found force pos' num='1'/>
    <contact name='right_foot_contact' geom1='right_foot_geom' geom2='floor'
             data='found force pos' num='1'/>
  </sensor>
</mujoco>"""


def _write_model(tmp_path: Path, name: str = "model.xml") -> Path:
    path = tmp_path / name
    path.write_text(MULTI_BODY_WITH_CONTACTS_AND_FRAME_SENSORS, encoding="utf-8")
    return path


def _require_mjwarp_cuda():
    pytest.importorskip("mujoco_warp")
    warp = pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    warp.init()
    if not bool(warp.get_device().is_cuda) or not torch.cuda.is_available():
        pytest.skip("requires CUDA Warp + Torch")
    return warp, torch


# --------------------------------------------------------------------------- #
# W1-B: MJWarp optimizations                                                   #
# --------------------------------------------------------------------------- #


def test_mjwarp_direct_kinematics_match_mj_frame_sensors_and_inject_zero_xml_sensors(
    tmp_path: Path,
) -> None:
    _, torch = _require_mjwarp_cuda()
    model_path = _write_model(tmp_path, "kin_exact.xml")
    tracked = ("pelvis", "left_thigh", "left_foot", "right_thigh", "right_foot")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=8,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=tracked,
    )
    try:
        # No track_*_w_* XML sensors were injected into the compiled MjModel.
        assert int(backend._cpu_model.nsensor) == 11
        assert "track_pos_w_pelvis" not in backend._sensor_slots
        assert "track_pos_w_pelvis" in backend.get_sensor_names()

        ctrl = torch.linspace(-0.5, 0.5, 8 * 4, dtype=torch.float32, device="cuda").reshape(8, 4)
        for _ in range(5):
            backend.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()

        backend.publish_tensor_views()
        views = backend.get_tracked_body_views(tracked)
        state = backend.get_state_views(("xpos", "xquat", "cvel", "subtree_com", "time"))
        root_ids = backend.get_body_root_ids()
        body_ids = backend.get_body_ids(tracked)

        # Native state views have expected shapes and live on CUDA.
        nbody = int(backend._cpu_model.nbody)
        assert state["xpos"].shape == (8, nbody, 3)
        assert state["xquat"].shape == (8, nbody, 4)
        assert state["cvel"].shape == (8, nbody, 6)
        assert state["subtree_com"].shape == (8, nbody, 3)
        assert state["time"].shape == (8,)
        assert root_ids.dtype == np.int32 and root_ids.shape == (nbody,)

        # Bit-exact / near-zero match between direct tracked views and MuJoCo mjSENS_FRAME*.
        for slot, name in ((0, "pelvis"), (2, "left_foot")):
            torch.testing.assert_close(
                views.pos_w[:, slot], backend.get_sensor_view(f"ref_pos_{name}"), rtol=0, atol=0
            )
            torch.testing.assert_close(
                views.quat_w[:, slot], backend.get_sensor_view(f"ref_quat_{name}"), rtol=0, atol=0
            )
            torch.testing.assert_close(
                views.ang_vel_w[:, slot],
                backend.get_sensor_view(f"ref_angvel_{name}"),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                views.lin_vel_w[:, slot],
                backend.get_sensor_view(f"ref_linvel_{name}"),
                rtol=1e-6,
                atol=1e-6,
            )
            # Virtual track_*_w_* sensor aliases the exact same persistent tracked buffer.
            assert (
                backend.get_sensor_view(f"track_pos_w_{name}").data_ptr()
                == views.pos_w[:, slot].data_ptr()
            )

        # Verify pure-Torch link-origin velocity recovery from raw state views + root IDs.
        ids_t = torch.as_tensor(body_ids, dtype=torch.int64, device="cuda")
        roots_t = torch.as_tensor(root_ids[body_ids], dtype=torch.int64, device="cuda")
        pos = state["xpos"][:, ids_t]
        ang = state["cvel"][:, ids_t, :3]
        lin_com = state["cvel"][:, ids_t, 3:6]
        offset = pos - state["subtree_com"][:, roots_t]
        lin_origin = lin_com - torch.linalg.cross(offset, ang, dim=-1)
        torch.testing.assert_close(lin_origin, views.lin_vel_w, rtol=1e-6, atol=1e-6)
    finally:
        backend.close()


def test_mjwarp_active_sensor_pruning_eliminates_contact_sensors_and_sensor_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, torch = _require_mjwarp_cuda()
    model_path = _write_model(tmp_path, "prune.xml")

    # Prune ALL authored sensors (including both <contact> sensors).
    pruned = create_backend(
        "mjwarp",
        scene=SceneCfg(model_file=str(model_path)),
        num_envs=4,
        sim_dt=0.005,
        base_name="pelvis",
        body_state_required=True,
        tracked_body_names=("pelvis", "left_foot"),
        active_sensor_names=(),
    )
    assert isinstance(pruned, MjwarpBackend)
    try:
        assert int(pruned._cpu_model.nsensor) == 0
        assert int(pruned._device_model.sensor_contact_acc_adr.size) == 0
        assert int(pruned._device_model.sensor_contact_pos_adr.size) == 0
        assert pruned._kinematic_sensor_names == set()
        assert pruned._contact_record_guard is None
        # Virtual tracked sensors remain available with zero XML sensors.
        assert "track_pos_w_pelvis" in pruned.get_sensor_names()

        # Verify _launch_final_state_refresh never calls sensor_pos or sensor_vel.
        pruned._cuda_graph_enabled = False
        called: list[str] = []
        orig_sensor_pos = pruned._mujoco_warp.sensor_pos
        orig_sensor_vel = pruned._mujoco_warp.sensor_vel
        monkeypatch.setattr(
            pruned._mujoco_warp,
            "sensor_pos",
            lambda *a, **k: (called.append("sensor_pos"), orig_sensor_pos(*a, **k))[1],
        )
        monkeypatch.setattr(
            pruned._mujoco_warp,
            "sensor_vel",
            lambda *a, **k: (called.append("sensor_vel"), orig_sensor_vel(*a, **k))[1],
        )
        ctrl = torch.zeros((4, 4), dtype=torch.float32, device="cuda")
        pruned.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()
        pruned.publish_tensor_views()
        assert called == []
    finally:
        pruned.close()

    # Keep only imu_gyro (pruning both <contact> and all ref_frame* sensors).
    gyro_only = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=4,
        sim_dt=0.005,
        base_name="pelvis",
        active_sensor_names=("imu_gyro",),
    )
    try:
        assert int(gyro_only._cpu_model.nsensor) == 1
        assert gyro_only.get_sensor_names() == ("imu_gyro",)
        assert int(gyro_only._device_model.sensor_contact_acc_adr.size) == 0
        assert int(gyro_only._device_model.sensor_contact_pos_adr.size) == 0
    finally:
        gyro_only.close()


def test_mjwarp_disable_bit_sensor_substep_skip_matches_full_step_inside_cuda_graph(
    tmp_path: Path,
) -> None:
    _, torch = _require_mjwarp_cuda()
    model_path = _write_model(tmp_path, "nosens_parity.xml")
    fast = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=8,
        sim_dt=0.005,
        base_name="pelvis",
        skip_intermediate_sensors=True,
    )
    ref = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=8,
        sim_dt=0.005,
        base_name="pelvis",
        skip_intermediate_sensors=False,
    )
    try:
        assert fast._skip_intermediate_sensors is True
        assert fast._device_model_nosens is not None
        ctrl = torch.linspace(-0.4, 0.4, 8 * 4, dtype=torch.float32, device="cuda").reshape(8, 4)
        # Warmup eager once before capturing.
        fast.step_tensor(ctrl, nsteps=4)["completion"].wait_before_read()
        ref.step_tensor(ctrl, nsteps=4)["completion"].wait_before_read()
        torch.cuda.synchronize()

        g_fast = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fast), fast.torch_graph_capture_scope() as cap_fast:
            fast.step_tensor(ctrl, nsteps=4)
        for step in range(4):
            ctrl.fill_(0.15 * (step - 1.5))
            g_fast.replay()
            cap_fast.replay_host_transitions()
            ref.step_tensor(ctrl, nsteps=4)["completion"].wait_before_read()
        torch.cuda.synchronize()

        for field in ("qpos", "qvel", "sensordata"):
            np.testing.assert_array_equal(
                getattr(fast._device_data, field).numpy(),
                getattr(ref._device_data, field).numpy(),
            )
    finally:
        fast.close()
        ref.close()


@pytest.mark.parametrize("k_done", [0, 1, 4, 16], ids=["k0", "k1", "k4", "kall"])
def test_mjwarp_masked_set_const_and_capture_if_match_full_set_const_in_cuda_graph(
    tmp_path: Path, k_done: int
) -> None:
    _, torch = _require_mjwarp_cuda()
    n_envs = 16
    model_path = _write_model(tmp_path, f"masked_sc_{k_done}.xml")
    fast = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=n_envs,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "left_foot"),
        active_sensor_names=(),
        defer_tensor_validation=True,
    )
    ref = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=n_envs,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "left_foot"),
        active_sensor_names=(),
        defer_tensor_validation=True,
    )
    try:
        # Force ref to run full unmasked mujoco_warp.set_const.
        ref._masked_set_const = None
        ref._cuda_graph_enabled = False

        ctrl = torch.linspace(-0.3, 0.3, n_envs * 4, dtype=torch.float32, device="cuda").reshape(
            n_envs, 4
        )
        mask = torch.zeros((n_envs,), dtype=torch.bool, device="cuda")
        qpos_buf = fast.get_state_views("qpos")["qpos"].clone()
        qvel_buf = fast.get_state_views("qvel")["qvel"].clone()
        com_delta = torch.zeros((n_envs, 3), dtype=torch.float32, device="cuda")
        mass_delta = torch.zeros((n_envs,), dtype=torch.float32, device="cuda")
        payload = TensorResetRandomizationPayload(
            base_com_offset=com_delta, base_mass_delta=mass_delta
        )

        # Warmup eager once (with 1 row reset so all kernels/views are initialized).
        mask[0] = True
        com_delta[0] = torch.tensor([0.02, -0.01, 0.015], device="cuda")
        mass_delta[0] = 0.5
        for b in (fast, ref):
            b.step_tensor(ctrl, nsteps=2)["completion"].wait_before_read()
            b.publish_tensor_views()
            b.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
            b.publish_tensor_views()
        torch.cuda.synchronize()

        # Capture full step -> publish -> masked reset -> publish in torch.cuda.graph.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), fast.torch_graph_capture_scope() as capture:
            fast.step_tensor(ctrl, nsteps=2)
            fast.publish_tensor_views()
            fast.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
            fast.publish_tensor_views()
        torch.cuda.synchronize()

        # Replay with the parameterized k_done count (0, 1, 4, or all 16 worlds).
        mask.zero_()
        if k_done > 0:
            mask[:k_done] = True
        com_delta.copy_(
            torch.linspace(-0.03, 0.03, n_envs * 3, dtype=torch.float32, device="cuda").reshape(
                n_envs, 3
            )
        )
        mass_delta.copy_(torch.linspace(-0.2, 0.8, n_envs, dtype=torch.float32, device="cuda"))
        qpos_buf[:, 2] = 0.65
        qvel_buf.zero_()

        g.replay()
        capture.replay_host_transitions()
        fast.flush_tensor_validation()

        ref.step_tensor(ctrl, nsteps=2)["completion"].wait_before_read()
        ref.publish_tensor_views()
        ref.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
        ref.publish_tensor_views()
        ref.flush_tensor_validation()
        torch.cuda.synchronize()

        for field in (
            "body_mass",
            "body_ipos",
            "body_subtreemass",
            "dof_invweight0",
            "body_invweight0",
            "actuator_acc0",
        ):
            np.testing.assert_allclose(
                getattr(fast._device_model, field).numpy(),
                getattr(ref._device_model, field).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
        for field in ("qpos", "qvel", "xpos", "xquat"):
            np.testing.assert_allclose(
                getattr(fast._device_data, field).numpy(),
                getattr(ref._device_data, field).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
    finally:
        fast.close()
        ref.close()


def _build_mixed_block_layout_xml() -> str:
    """Build a multi-tree model exercising compact, scalar, small-tiled, dense-tiled, and sparse."""
    # 1. Compact 6-DoF floating box (freejoint -> diagonal mass block, Q_LD_BLOCK_COMPACT = -2).
    # 2. Scalar 2-DoF serial pendulum (size=2, triangular -> scalar dense Cholesky).
    # 3. Branched 3-DoF tree (size=3, non-compact & non-triangular -> small gather tile).
    # 4. Dense 12-DoF branched tree (size=12 -> shared-memory tiled Cholesky).
    # 5. Oversized 72-DoF branched tree (size=72 > 64 -> sparse L^T D L, Q_LD_BLOCK_SPARSE = -1).
    #    1 root freejoint (6 DoF) + 11 branches of 6 hinges each (66 DoF) -> well-conditioned.
    dense_branches = []
    for b in range(2):
        sign = 1 if b == 0 else -1
        dense_branches.append(
            f"""
        <body name='dt_b{b}_0' pos='{0.15 * sign} 0 -0.1'>
          <joint name='dt_j{b}_0' type='hinge' axis='0 1 0' damping='0.1' armature='0.02'/>
          <geom type='capsule' fromto='0 0 0 0 0 -0.15' size='0.02' mass='0.5'/>
          <body name='dt_b{b}_1' pos='0 0 -0.15'>
            <joint name='dt_j{b}_1' type='hinge' axis='1 0 0' damping='0.1' armature='0.02'/>
            <geom type='capsule' fromto='0 0 0 0 0 -0.15' size='0.02' mass='0.4'/>
            <body name='dt_b{b}_2' pos='0 0 -0.15'>
              <joint name='dt_j{b}_2' type='hinge' axis='0 1 0' damping='0.1' armature='0.02'/>
              <geom type='box' size='0.03 0.03 0.02' mass='0.3'/>
            </body>
          </body>
        </body>"""
        )

    sparse_branches = []
    for b in range(11):
        ang = 2.0 * np.pi * b / 11.0
        bx, by = 0.25 * np.cos(ang), 0.25 * np.sin(ang)
        inner = ""
        for k in reversed(range(6)):
            axis = "0 1 0" if k % 2 == 0 else "1 0 0"
            pos = f"{bx:.3f} {by:.3f} -0.05" if k == 0 else "0 0 -0.12"
            inner = f"""
          <body name='sp_b{b}_{k}' pos='{pos}'>
            <joint name='sp_j{b}_{k}' type='hinge' axis='{axis}' damping='0.1' armature='0.05'/>
            <geom type='capsule' fromto='0 0 0 0 0 -0.12' size='0.015' mass='0.35'/>
            {inner}
          </body>"""
        sparse_branches.append(inner)

    return f"""<mujoco model='mixed-minv-layouts'>
  <option timestep='0.005' gravity='0 0 -9.81'/>
  <worldbody>
    <body name='compact_box' pos='-2 0 1.0'>
      <freejoint name='compact_free'/>
      <geom type='box' size='0.1 0.1 0.1' mass='2.0'/>
    </body>
    <body name='scalar_root' pos='-1 0 1.0'>
      <joint name='sc_j0' type='hinge' axis='0 1 0' armature='0.02'/>
      <geom type='capsule' fromto='0 0 0 0 0 -0.2' size='0.02' mass='1.0'/>
      <body name='scalar_child' pos='0 0 -0.2'>
        <joint name='sc_j1' type='hinge' axis='0 1 0' armature='0.02'/>
        <geom type='capsule' fromto='0 0 0 0 0 -0.2' size='0.02' mass='0.8'/>
      </body>
    </body>
    <body name='small_tile_root' pos='0 0 1.0'>
      <joint name='st_j0' type='hinge' axis='0 1 0' armature='0.02'/>
      <geom type='box' size='0.05 0.05 0.05' mass='1.0'/>
      <body name='small_tile_a' pos='0.1 0 0'>
        <joint name='st_ja' type='hinge' axis='1 0 0' armature='0.02'/>
        <geom type='box' size='0.03 0.03 0.03' mass='0.4'/>
      </body>
      <body name='small_tile_b' pos='-0.1 0 0'>
        <joint name='st_jb' type='hinge' axis='1 0 0' armature='0.02'/>
        <geom type='box' size='0.03 0.03 0.03' mass='0.4'/>
      </body>
    </body>
    <body name='dense_tile_base' pos='1 0 1.0'>
      <freejoint name='dt_free'/>
      <geom type='box' size='0.12 0.08 0.06' mass='3.5'/>
      {"".join(dense_branches)}
    </body>
    <body name='sparse_base' pos='3 0 1.5'>
      <freejoint name='sp_free'/>
      <geom type='sphere' size='0.15' mass='6.0'/>
      {"".join(sparse_branches)}
    </body>
  </worldbody>
  <actuator>
    <motor name='act_sc' joint='sc_j0' gear='10'/>
    <motor name='act_st' joint='st_ja' gear='10'/>
    <motor name='act_dt' joint='dt_j0_0' gear='10'/>
    <motor name='act_sp' joint='sp_j0_0' gear='10'/>
  </actuator>
</mujoco>"""


def test_mjwarp_fused_minv_all_four_block_layouts_in_cuda_graph(tmp_path: Path) -> None:
    """Verify fused tiled + compact + scalar + sparse M^{-1} parity inside torch.cuda.graph."""
    _, torch = _require_mjwarp_cuda()
    from mujoco_warp._src import types as mjw_types

    n_envs = 8
    model_path = tmp_path / "mixed_minv.xml"
    model_path.write_text(_build_mixed_block_layout_xml(), encoding="utf-8")

    # Test randomizing base_com / base_mass on BOTH the dense-tiled tree and the sparse tree.
    for base_name in ("dense_tile_base", "sparse_base"):
        fast = MjwarpBackend(
            SceneCfg(model_file=str(model_path)),
            num_envs=n_envs,
            sim_dt=0.005,
            base_name=base_name,
            active_sensor_names=(),
            defer_tensor_validation=True,
        )
        ref = MjwarpBackend(
            SceneCfg(model_file=str(model_path)),
            num_envs=n_envs,
            sim_dt=0.005,
            base_name=base_name,
            active_sensor_names=(),
            defer_tensor_validation=True,
        )
        try:
            # Confirm all 4 block layouts are genuinely active in this model.
            qld_adr = fast._device_model.qLD_block_adr.numpy()
            assert int(mjw_types.Q_LD_BLOCK_COMPACT) in qld_adr
            assert int(mjw_types.Q_LD_BLOCK_SPARSE) in qld_adr
            assert np.any(qld_adr >= 0)
            runner = fast._masked_set_const
            assert runner is not None
            tiled_sizes = {spec[0] for spec in runner._tiled_minv_specs}
            assert {3, 12}.issubset(tiled_sizes)
            assert runner._has_nontiled_blocks is True

            ref._masked_set_const = None
            ref._cuda_graph_enabled = False

            mask = torch.zeros((n_envs,), dtype=torch.bool, device="cuda")
            qpos_buf = fast.get_state_views("qpos")["qpos"].clone()
            qvel_buf = fast.get_state_views("qvel")["qvel"].clone()
            com_delta = torch.zeros((n_envs, 3), dtype=torch.float32, device="cuda")
            mass_delta = torch.zeros((n_envs,), dtype=torch.float32, device="cuda")
            payload = TensorResetRandomizationPayload(
                base_com_offset=com_delta, base_mass_delta=mass_delta
            )

            # Warmup once eagerly before graph capture.
            mask[0] = True
            com_delta[0] = torch.tensor([0.02, -0.015, 0.01], device="cuda")
            mass_delta[0] = 0.6
            for b in (fast, ref):
                b.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
                b.publish_tensor_views()
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), fast.torch_graph_capture_scope() as capture:
                fast.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
                fast.publish_tensor_views()
            torch.cuda.synchronize()

            for k_done in (0, 1, 3, n_envs):
                mask.zero_()
                if k_done > 0:
                    mask[:k_done] = True
                com_delta.copy_(
                    torch.linspace(
                        -0.025, 0.025, n_envs * 3, dtype=torch.float32, device="cuda"
                    ).reshape(n_envs, 3)
                )
                mass_delta.copy_(
                    torch.linspace(-0.2, 0.9, n_envs, dtype=torch.float32, device="cuda")
                )
                g.replay()
                capture.replay_host_transitions()
                fast.flush_tensor_validation()

                ref.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
                ref.publish_tensor_views()
                ref.flush_tensor_validation()
                torch.cuda.synchronize()

                for field in (
                    "body_mass",
                    "body_ipos",
                    "body_subtreemass",
                    "dof_invweight0",
                    "body_invweight0",
                    "actuator_acc0",
                ):
                    np.testing.assert_allclose(
                        getattr(fast._device_model, field).numpy(),
                        getattr(ref._device_model, field).numpy(),
                        rtol=1e-5,
                        atol=1e-5,
                    )
        finally:
            fast.close()
            ref.close()


def test_mjwarp_publish_tensor_views_keeps_static_pointers_fresh_and_clean_reads_skip_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, torch = _require_mjwarp_cuda()
    model_path = _write_model(tmp_path, "static_ptrs.xml")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=4,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "left_foot", "right_foot"),
        active_sensor_names=(),
    )
    try:
        # Cold-bind all views once.
        state = backend.get_state_views(("qpos", "qvel", "xpos", "xquat", "cvel", "subtree_com"))
        tracked_all = backend.get_tracked_body_views()
        tracked_sub = backend.get_tracked_body_views(("right_foot", "pelvis"))
        ptrs = (
            state["xpos"].data_ptr(),
            tracked_all.pos_w.data_ptr(),
            tracked_sub.pos_w.data_ptr(),
        )
        initial_pos = tracked_sub.pos_w.clone()

        launches: list[Any] = []
        orig_launch = backend._warp.capture_launch
        monkeypatch.setattr(
            backend._warp,
            "capture_launch",
            lambda g, *a, **k: (launches.append(g), orig_launch(g, *a, **k))[1],
        )

        # Clean reads / publish must perform ZERO _refresh_graph launches!
        backend.publish_tensor_views()
        backend.get_tracked_body_views()
        backend.get_tracked_body_views(("right_foot", "pelvis"))
        assert backend._refresh_graph not in launches

        # Step -> publish updates the exact same static pointers in place.
        ctrl = torch.full((4, 4), 0.3, dtype=torch.float32, device="cuda")
        backend.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()
        backend.publish_tensor_views()
        assert launches.count(backend._refresh_graph) == 1
        assert not torch.allclose(tracked_sub.pos_w, initial_pos)
        assert (
            backend.get_state_views("xpos")["xpos"].data_ptr(),
            backend.get_tracked_body_views().pos_w.data_ptr(),
            backend.get_tracked_body_views(("right_foot", "pelvis")).pos_w.data_ptr(),
        ) == ptrs

        # Subsequent clean reads still replay ZERO _refresh_graph!
        launches.clear()
        backend.publish_tensor_views()
        backend.get_tracked_body_views()
        assert backend._refresh_graph not in launches
    finally:
        backend.close()


# --------------------------------------------------------------------------- #
# W1-C: MotrixGpu constructor-free CUDA unit tests                             #
# --------------------------------------------------------------------------- #


def test_motrix_gpu_persistent_views_framequat_publish_friction_and_velocity_delta() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from unisim.backend.graph_capture import DeviceVerdicts
    from unisim.backend.motrix_gpu.backend import MotrixGpuBackend

    device = torch.device("cuda:0")
    backend = MotrixGpuBackend.__new__(MotrixGpuBackend)
    backend._closed = False
    backend._num_envs = 4
    backend._num_links = 3
    backend._num_geoms = 2
    backend._device = device
    backend._external_capture = None
    backend._reset_verdicts = DeviceVerdicts()
    backend._time = torch.zeros(4, dtype=torch.float32, device=device)
    backend._state_torch_views = {
        "qpos": torch.tensor(
            [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]] * 4, dtype=torch.float32, device=device
        ),
        "qvel": torch.zeros((4, 6), dtype=torch.float32, device=device),
        "ctrl": torch.zeros((4, 1), dtype=torch.float32, device=device),
    }
    backend._qpos_public = torch.empty_like(backend._state_torch_views["qpos"])
    backend._quat_columns = (3, 4, 5, 6)
    backend._quat_public_sources = (6, 3, 4, 5)
    backend._quat_engine_sources = (4, 5, 6, 3)
    backend._public_column_index = None
    backend._public_source_index = None
    backend._engine_source_index = None
    backend._tracked_body_names = ("pelvis", "left_foot", "right_foot")
    backend._tracked_body_slots = {"pelvis": 0, "left_foot": 1, "right_foot": 2}
    backend._tracked_buffers = {
        "pos_w": torch.arange(4 * 3 * 3, dtype=torch.float32, device=device).reshape(4, 3, 3),
        "quat_w": torch.zeros((4, 3, 4), dtype=torch.float32, device=device),
        "lin_vel_w": torch.zeros((4, 3, 3), dtype=torch.float32, device=device),
        "ang_vel_w": torch.zeros((4, 3, 3), dtype=torch.float32, device=device),
    }
    backend._tracked_buffers["quat_w"][..., 0] = 1.0
    backend._tracked_subset_buffers = {}
    backend._tracked_body_column_cache = {}
    backend._frame_quat_sensor_names = frozenset({"foot_quat"})
    backend._frame_quat_raw_views = {}
    backend._frame_quat_public_views = {}
    backend._frame_quat_permutations = {}
    backend._override_views = {
        "geom_friction": torch.ones((4, 2, 3), dtype=torch.float32, device=device)
    }
    backend._root_body_id = 0
    backend._root_qpos_start = 0
    backend._root_qvel_start = 0
    backend._refresh_high_level = lambda: None
    backend._refresh_tracked_sensors = backend._refresh_tracked_subset_buffers

    # 1. Persistent tracked-body views: identity is zero-copy, subset keeps fixed address.
    full = backend.get_tracked_body_views()
    assert full.pos_w.data_ptr() == backend._tracked_buffers["pos_w"].data_ptr()
    sub = backend.get_tracked_body_views(("right_foot", "pelvis"))
    sub_ptr = sub.pos_w.data_ptr()
    backend._tracked_buffers["pos_w"][:, 2, :] = 99.0
    backend.publish_tensor_views()
    assert backend.get_tracked_body_views(("right_foot", "pelvis")).pos_w.data_ptr() == sub_ptr
    torch.testing.assert_close(sub.pos_w[:, 0], torch.full((4, 3), 99.0, device=device))

    # 2. Direct state_fields ("time", "xpos", "xquat", "lin_vel_w", "ang_vel_w") + root_ids.
    views = backend.get_state_views(("time", "xpos", "xquat", "lin_vel_w", "ang_vel_w"))
    assert views["time"].data_ptr() == backend._time.data_ptr()
    assert views["xpos"].data_ptr() == backend._tracked_buffers["pos_w"].data_ptr()
    np.testing.assert_array_equal(backend.get_body_root_ids(), np.zeros(3, dtype=np.int32))

    # 3. FrameQuat public view updates via publish_tensor_views() without re-binding.
    raw_fq = torch.tensor([[0.1, 0.2, 0.3, 0.9]] * 4, dtype=torch.float32, device=device)
    pub_fq = backend._public_native_sensor_view("foot_quat", raw_fq)
    torch.testing.assert_close(pub_fq[0], torch.tensor([0.9, 0.1, 0.2, 0.3], device=device))
    raw_fq.copy_(torch.tensor([[0.4, 0.5, 0.6, 0.7]] * 4, dtype=torch.float32, device=device))
    backend.publish_tensor_views()
    torch.testing.assert_close(pub_fq[0], torch.tensor([0.7, 0.4, 0.5, 0.6], device=device))

    # 4. Both masked and indexed writes update the per-geom friction table.
    mask = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    fric = torch.full((4, 2, 3), 0.42, dtype=torch.float32, device=device)
    fric[:, 1, :] = 0.75
    backend._apply_geom_friction_override(mask, fric, torch)
    cf = backend._override_views["geom_friction"]
    torch.testing.assert_close(cf[0, 0], torch.full((3,), 0.42, device=device))
    torch.testing.assert_close(cf[0, 1], torch.full((3,), 0.75, device=device))
    torch.testing.assert_close(cf[1], torch.ones((2, 3), device=device))
    fric[1, 0, 2] = -1
    backend._apply_geom_friction_override(torch.tensor([1], device=device), fric[1:2], torch)
    torch.testing.assert_close(cf[1, 0], torch.ones(3, device=device))
    torch.testing.assert_close(cf[1, 1], fric[1, 1])

    # 5. Device-resident interval linear & angular velocity kicks (zero host sync).
    lin_op = IntervalTermOp(
        term=INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
        payload=torch.full((4, 1, 3), 1.5, dtype=torch.float32, device=device),
        body_ids=torch.tensor([0], dtype=torch.int64, device=device),
    )
    ang_op = IntervalTermOp(
        term=INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
        payload=torch.tensor([[[0.2, -0.3, 0.4]]] * 4, dtype=torch.float32, device=device),
        body_ids=torch.tensor([0], dtype=torch.int64, device=device),
    )
    backend._apply_root_linear_velocity_delta(lin_op)
    backend._apply_root_angular_velocity_delta(ang_op)
    torch.testing.assert_close(
        backend._state_torch_views["qvel"][:, :3], torch.full((4, 3), 1.5, device=device)
    )
    torch.testing.assert_close(
        backend._state_torch_views["qvel"][:, 3:6],
        torch.tensor([[0.2, -0.3, 0.4]] * 4, device=device),
    )


# --------------------------------------------------------------------------- #
# W1-D: MuJoCo HOST_BRIDGE cleanups                                            #
# --------------------------------------------------------------------------- #


def test_mujoco_host_bridge_persistent_views_ctrl_time_body_vel_pruning_and_mask_reset(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    model_path = _write_model(tmp_path, "mj_bridge.xml")
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=4,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "left_foot"),
        active_sensor_names=("imu_gyro",),
    )
    try:
        backend.materialize()
        # Authored unused sensors (including both <contact> sensors) were pruned.
        assert "left_foot_contact" not in backend.get_sensor_names()
        assert "imu_gyro" in backend.get_sensor_names()
        root_ids = backend.get_body_root_ids()
        assert root_ids.dtype == np.int32 and root_ids.shape == (int(backend._model.nbody),)

        plan = backend.bind_host_bridge_io(
            TensorIOSpec(
                state_fields=("qpos", "qvel", "ctrl", "time"),
                sensor_names=("imu_gyro",),
                body_names=("pelvis", "left_foot"),
                body_fields=("pos_w", "quat_w", "lin_vel_w", "ang_vel_w"),
                device="cpu",
            )
        )
        ctrl = torch.full((4, 4), 0.25, dtype=torch.float32)
        plan.write_control(ctrl)
        plan.step(nsteps=3)
        views1 = plan.read_state_sensors()
        body_views = plan.get_body_pose_views()
        assert body_views.lin_vel_w is not None and body_views.ang_vel_w is not None
        assert body_views.lin_vel_w.shape == (4, 2, 3)
        assert body_views.ang_vel_w.shape == (4, 2, 3)
        torch.testing.assert_close(views1["ctrl"], ctrl)
        torch.testing.assert_close(views1["time"], torch.full((4, 1), 0.015, dtype=torch.float32))

        # Persistent view tensor identity across steps.
        plan.write_control(ctrl)
        plan.step(nsteps=2)
        views2 = plan.read_state_sensors()
        for key in ("qpos", "qvel", "ctrl", "time", "imu_gyro"):
            assert views2[key] is views1[key]
            assert views2[key].data_ptr() == views1[key].data_ptr()

        # Verify body velocities match direct host getters.
        ids = backend.get_body_ids(("pelvis", "left_foot"))
        expected_pos, expected_quat, expected_lin, expected_ang = backend._host_get_body_state_w(
            ids
        )
        np.testing.assert_allclose(body_views.pos_w.numpy(), expected_pos, atol=1e-6)
        np.testing.assert_allclose(body_views.quat_w.numpy(), expected_quat, atol=1e-6)
        np.testing.assert_allclose(body_views.lin_vel_w.numpy(), expected_lin, atol=1e-6)
        np.testing.assert_allclose(body_views.ang_vel_w.numpy(), expected_ang, atol=1e-6)

        # set_state_tensor_mask publishes selected rows to bound plans.
        mask = torch.tensor([False, True, False, True], dtype=torch.bool)
        qpos_reset = views2["qpos"].clone()
        qvel_reset = torch.zeros_like(views2["qvel"])
        qpos_reset[mask, 2] = 0.72
        backend.set_state_tensor_mask(mask, qpos_reset, qvel_reset)
        views3 = plan.read_selected_state_sensors()
        assert views3["qpos"] is views1["qpos"]
        torch.testing.assert_close(views3["qpos"][mask, 2], torch.full((2,), 0.72))
        torch.testing.assert_close(views3["time"][mask, 0], torch.zeros(2))
        plan.close()
    finally:
        backend.close()


# --------------------------------------------------------------------------- #
# Wave 2: P0-8 + P1-6 regressions                                              #
# --------------------------------------------------------------------------- #

DYNAMIC_SENSORS_MODEL = """<mujoco model='dynamic-sensors-test'>
  <option timestep='0.005' gravity='0 0 -9.81'/>
  <worldbody>
    <geom name='floor' type='plane' size='5 5 0.1'/>
    <body name='pelvis' pos='0 0 0.12'>
      <freejoint name='root'/>
      <geom name='pelvis_geom' type='box' size='0.1 0.1 0.1' mass='4.0'/>
      <site name='imu' pos='0 0 0.02'/>
      <body name='arm' pos='0.12 0 0'>
        <joint name='shoulder' type='hinge' axis='0 1 0' damping='0.2' armature='0.02'/>
        <site name='ft_site' pos='0 0 0'/>
        <geom name='arm_geom' type='box' size='0.04 0.04 0.04' mass='1.0'/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name='shoulder_act' joint='shoulder' kp='30' kv='1.5' ctrlrange='-1 1'/>
  </actuator>
  <sensor>
    <gyro name='imu_gyro' site='imu'/>
    <accelerometer name='imu_acc' site='imu'/>
    <force name='arm_force' site='ft_site'/>
    <torque name='arm_torque' site='ft_site'/>
    <contact name='pelvis_contact_acc' geom1='pelvis_geom' geom2='floor'
             data='found force pos' num='1'/>
    <contact name='pelvis_contact_pos' geom1='pelvis_geom' geom2='floor'
             data='found pos' num='1'/>
  </sensor>
</mujoco>"""


def test_mjwarp_mask_reset_full_refresh_false_clears_dynamic_and_contact_sensors(
    tmp_path: Path,
) -> None:
    """P0-8: Dynamic (acc/force/contact) sensors clear on reset rows when full_refresh=False."""
    _, torch = _require_mjwarp_cuda()
    model_path = tmp_path / "dyn_sensors.xml"
    model_path.write_text(DYNAMIC_SENSORS_MODEL, encoding="utf-8")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=8,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "arm"),
        defer_tensor_validation=True,
    )
    try:
        ctrl = torch.full((8, 1), 0.4, dtype=torch.float32, device="cuda")
        # Step enough substeps so pelvis lands on floor and generates non-zero acc/force/contact.
        for _ in range(15):
            backend.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()
        backend.publish_tensor_views()
        torch.cuda.synchronize()

        acc_before = backend.get_sensor_view("imu_acc").clone()
        force_before = backend.get_sensor_view("arm_force").clone()
        contact_acc_before = backend.get_sensor_view("pelvis_contact_acc").clone()
        contact_pos_before = backend.get_sensor_view("pelvis_contact_pos").clone()
        assert torch.linalg.norm(acc_before, dim=-1).min().item() > 1.0
        assert torch.linalg.norm(force_before, dim=-1).min().item() > 0.5
        assert contact_acc_before[:, 0].min().item() > 0.0
        assert contact_pos_before[:, 0].min().item() > 0.0

        mask = torch.tensor(
            [True, False, True, False, True, False, False, False],
            dtype=torch.bool,
            device="cuda",
        )
        qpos_reset = backend.get_state_views("qpos")["qpos"].clone()
        qpos_reset[:, 2] = 0.5
        qvel_reset = torch.zeros_like(backend.get_state_views("qvel")["qvel"])

        # Eager full_refresh=False followed by publish_tensor_views().
        backend.set_state_tensor_mask(mask, qpos_reset, qvel_reset, full_refresh=False)
        backend.publish_tensor_views()
        torch.cuda.synchronize()

        for name, before in (
            ("imu_acc", acc_before),
            ("arm_force", force_before),
            ("pelvis_contact_acc", contact_acc_before),
            ("pelvis_contact_pos", contact_pos_before),
        ):
            after = backend.get_sensor_view(name)
            torch.testing.assert_close(after[mask], torch.zeros_like(after[mask]), rtol=0, atol=0)
            torch.testing.assert_close(after[~mask], before[~mask], rtol=0, atol=0)

        # Also verify inside torch.cuda.graph + wp.capture_if with full_refresh=False.
        for _ in range(15):
            backend.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()
        backend.publish_tensor_views()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), backend.torch_graph_capture_scope() as capture:
            backend.set_state_tensor_mask(mask, qpos_reset, qvel_reset, full_refresh=False)
            backend.publish_tensor_views()
        torch.cuda.synchronize()

        for _ in range(15):
            backend.step_tensor(ctrl, nsteps=3)["completion"].wait_before_read()
        backend.publish_tensor_views()
        torch.cuda.synchronize()
        acc_pre = backend.get_sensor_view("imu_acc").clone()
        contact_acc_pre = backend.get_sensor_view("pelvis_contact_acc").clone()
        mask.copy_(
            torch.tensor(
                [False, True, False, True, False, False, True, False],
                dtype=torch.bool,
                device="cuda",
            )
        )
        g.replay()
        capture.replay_host_transitions()
        backend.flush_tensor_validation()
        torch.cuda.synchronize()

        acc_post = backend.get_sensor_view("imu_acc")
        contact_acc_post = backend.get_sensor_view("pelvis_contact_acc")
        torch.testing.assert_close(acc_post[mask], torch.zeros_like(acc_post[mask]), rtol=0, atol=0)
        torch.testing.assert_close(acc_post[~mask], acc_pre[~mask], rtol=0, atol=0)
        torch.testing.assert_close(
            contact_acc_post[mask], torch.zeros_like(contact_acc_post[mask]), rtol=0, atol=0
        )
        torch.testing.assert_close(contact_acc_post[~mask], contact_acc_pre[~mask], rtol=0, atol=0)
    finally:
        backend.close()


def test_mjwarp_fast_kernels_try_finally_restores_tree_awake_and_qpos_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-8: Eager exceptions inside masked smooth passes still restore tree_awake and qpos."""
    wp, torch = _require_mjwarp_cuda()
    from mujoco_warp._src import smooth as mjw_smooth

    from unisim.backend.mjwarp.fast_kernels import launch_masked_kinematics_refresh

    model_path = _write_model(tmp_path, "try_finally.xml")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=4,
        sim_dt=0.005,
        base_name="pelvis",
        active_sensor_names=(),
    )
    try:
        runner = backend._masked_set_const
        assert runner is not None
        mask_wp = wp.array([True, False, False, False], dtype=bool, device="cuda")
        qpos_orig = backend._device_data.qpos.numpy().copy()
        qpos_orig[0, 2] = 1.234
        backend._device_data.qpos.assign(qpos_orig)
        torch.cuda.synchronize()

        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("synthetic smooth failure")

        # 1. MaskedSetConstRunner.run_masked restores qpos & tree_awake even if restore_qpos=False.
        monkeypatch.setattr(mjw_smooth, "crb", _boom)
        with pytest.raises(RuntimeError, match="synthetic smooth failure"):
            runner.run_masked(mask_wp, level=2, restore_qpos=False)
        torch.cuda.synchronize()
        np.testing.assert_array_equal(backend._device_data.qpos.numpy(), qpos_orig)
        assert np.all(backend._device_data.tree_awake.numpy() == 1)
        assert np.all(backend._device_data.ntree_awake.numpy() == int(backend._device_model.ntree))

        # 2. launch_masked_kinematics_refresh restores tree_awake on exception.
        monkeypatch.setattr(mjw_smooth, "com_vel", _boom)
        with pytest.raises(RuntimeError, match="synthetic smooth failure"):
            launch_masked_kinematics_refresh(
                runner.sleep_model,
                backend._device_data,
                mask_wp,
                ntree=int(backend._device_model.ntree),
                device=backend._device_data.qpos.device,
            )
        torch.cuda.synchronize()
        assert np.all(backend._device_data.tree_awake.numpy() == 1)
        assert np.all(backend._device_data.ntree_awake.numpy() == int(backend._device_model.ntree))
    finally:
        backend.close()


def test_mjwarp_mask_reset_warp_validation_and_pure_warp_dr_commit_parity(
    tmp_path: Path,
) -> None:
    """Verify zero-alloc Warp validation & pure-Warp DR commit (base_com/mass/friction/kp/kd)."""
    _, torch = _require_mjwarp_cuda()
    n_envs = 8
    model_path = _write_model(tmp_path, "warp_dr_commit.xml")
    fast = MjwarpBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=n_envs,
        sim_dt=0.005,
        base_name="pelvis",
        add_body_sensors=True,
        tracked_body_names=("pelvis", "left_foot", "right_foot"),
        active_sensor_names=(),
        defer_tensor_validation=True,
    )
    try:
        sub_views = fast.get_tracked_body_views(("right_foot", "pelvis"))
        sub_ptr = sub_views.pos_w.data_ptr()
        ngeom = int(fast._cpu_model.ngeom)
        mask = torch.zeros((n_envs,), dtype=torch.bool, device="cuda")
        qpos_buf = fast.get_state_views("qpos")["qpos"].clone()
        qvel_buf = torch.zeros_like(fast.get_state_views("qvel")["qvel"])
        com_delta = torch.zeros((n_envs, 3), dtype=torch.float32, device="cuda")
        mass_delta = torch.zeros((n_envs,), dtype=torch.float32, device="cuda")
        fric = torch.full((n_envs, ngeom, 3), 0.75, dtype=torch.float32, device="cuda")
        kp = torch.full((n_envs, 4), 55.0, dtype=torch.float32, device="cuda")
        kd = torch.full((n_envs, 4), 3.0, dtype=torch.float32, device="cuda")
        payload = TensorResetRandomizationPayload(
            base_com_offset=com_delta,
            base_mass_delta=mass_delta,
            geom_friction=fric,
            kp=kp,
            kd=kd,
        )

        # Warmup eager + capture in torch.cuda.graph (pure Warp inside wp.capture_if).
        mask[0] = True
        com_delta[0] = torch.tensor([0.01, -0.02, 0.015], device="cuda")
        mass_delta[0] = 0.5
        fast.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
        fast.publish_tensor_views()
        fast.flush_tensor_validation()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), fast.torch_graph_capture_scope() as capture:
            fast.set_state_tensor_mask(mask, qpos_buf, qvel_buf, payload)
            fast.publish_tensor_views()
        torch.cuda.synchronize()

        # Replay on rows [1, 3] and verify DR fields + subset view updated in place.
        mask.zero_()
        mask[[1, 3]] = True
        qpos_buf[1, 2] = 0.88
        qpos_buf[3, 2] = 0.99
        fric[1, :, 0] = 0.42
        kp[3, :] = 62.0
        kd[3, :] = 4.5
        g.replay()
        capture.replay_host_transitions()
        fast.flush_tensor_validation()
        torch.cuda.synchronize()

        assert fast.get_tracked_body_views(("right_foot", "pelvis")).pos_w.data_ptr() == sub_ptr
        assert float(sub_views.pos_w[1, 1, 2].item()) == pytest.approx(0.88, abs=1e-5)
        assert float(sub_views.pos_w[3, 1, 2].item()) == pytest.approx(0.99, abs=1e-5)
        assert float(fast._device_model.geom_friction.numpy()[1, 0, 0]) == pytest.approx(0.42)
        assert float(fast._device_model.actuator_gainprm.numpy()[3, 0, 0]) == pytest.approx(62.0)
        assert float(fast._device_model.actuator_biasprm.numpy()[3, 0, 2]) == pytest.approx(-4.5)

        # Verify deferred Warp validation catches negative base_mass_delta on reset rows.
        mass_delta[1] = -999.0
        g.replay()
        capture.replay_host_transitions()
        with pytest.raises(ValueError, match="base_mass_delta must be non-negative"):
            fast.flush_tensor_validation()
    finally:
        fast.close()


def test_mujoco_fixed_variant_plan_rejects_active_sensor_names(tmp_path: Path) -> None:
    """P1-6: MuJoCoBackend fails closed when active_sensor_names is used with fixed variants."""
    from unisim.dr.types import FixedVariantLayout, FixedVariantPlan, ModelSourceDescriptor

    model_path = _write_model(tmp_path, "fv_sensor_prune.xml")
    plan = FixedVariantPlan(
        variants=(ModelSourceDescriptor(model_file=str(model_path)),),
        assignment=(0, 0),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )
    with pytest.raises(NotImplementedError, match="active_sensor_names"):
        MuJoCoBackend(
            SceneCfg(model_file=str(model_path), fixed_variant_plan=plan),
            num_envs=2,
            sim_dt=0.005,
            base_name="pelvis",
            active_sensor_names=(),
        )
