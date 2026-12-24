"""Graph-safe, zero-allocation Warp kernels for MJWarp fast reset, kinematics, and masked set_const.

Every kernel here avoids host synchronization and dynamic device allocations so
it can be recorded directly into an external Torch CUDA graph
(``torch.cuda.graph`` + ``wp.ScopedCapture(external=True)``) and skipped on
all-False reset masks via ``wp.capture_if``.
"""
# pyright: reportIndexIssue=false, reportAssignmentType=false, reportGeneralTypeIssues=false
# pyright: reportArgumentType=false, reportCallIssue=false, reportAttributeAccessIssue=false
# pyright: reportOperatorIssue=false

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import numpy as np
import warp as wp
from mujoco_warp._src import set_const as mjw_set_const
from mujoco_warp._src import smooth as mjw_smooth
from mujoco_warp._src import types as mjw_types

# Upper bound for shared-memory tiled M^{-1} inversion (2 * 64^2 * 4B = 32 KB smem).
_TILED_MINV_MAX_SIZE = min(int(mjw_types.M_BLOCK_DENSE_MAX), 64)
_TILED_MINV_BLOCK_DIM = 32


@wp.kernel(enable_backward=False)
def _any_true_mask(mask: wp.array[bool], out_flag: wp.array[int]):
    worldid = wp.tid()
    if mask[worldid]:
        out_flag[0] = 1


@wp.kernel(enable_backward=False)
def _copy_mask_and_any_true(
    src_mask: wp.array[bool],
    dst_mask: wp.array[bool],
    out_flag: wp.array[int],
):
    worldid = wp.tid()
    val = src_mask[worldid]
    dst_mask[worldid] = val
    if val:
        out_flag[0] = 1


# --------------------------------------------------------------------------- #
# Zero-allocation Warp validation kernels                                      #
# --------------------------------------------------------------------------- #


@wp.kernel(enable_backward=False)
def _validate_flat_f32_into_flag(
    arr: wp.array[float],
    require_nonneg: int,
    out_flag: wp.array[bool],
):
    idx = wp.tid()
    v = arr[idx]
    if not wp.isfinite(v) or (require_nonneg != 0 and v < 0.0):
        out_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_qpos_qvel_into_flags(
    qpos_flat: wp.array[float],
    qvel_flat: wp.array[float],
    n_qpos: int,
    n_qvel: int,
    qpos_flag: wp.array[bool],
    qvel_flag: wp.array[bool],
):
    idx = wp.tid()
    if idx < n_qpos and not wp.isfinite(qpos_flat[idx]):
        qpos_flag[0] = False
    if idx < n_qvel and not wp.isfinite(qvel_flat[idx]):
        qvel_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_base_delta_into_flags(
    mask: wp.array[bool],
    baseline_flat: wp.array[float],
    delta_flat: wp.array[float],
    row_width: int,
    require_nonneg: int,
    delta_flag: wp.array[bool],
    merged_flag: wp.array[bool],
):
    idx = wp.tid()
    d = delta_flat[idx]
    if not wp.isfinite(d):
        delta_flag[0] = False
        return
    if mask[idx // row_width]:
        merged = baseline_flat[idx] + d
        if not wp.isfinite(merged):
            delta_flag[0] = False
        elif require_nonneg != 0 and merged < 0.0:
            merged_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_solref_into_flag(arr: wp.array2d[float], out_flag: wp.array[bool]):
    i = wp.tid()
    a = arr[i, 0]
    b = arr[i, 1]
    if not (wp.isfinite(a) and wp.isfinite(b)):
        out_flag[0] = False
        return
    if not ((a > 0.0 and b > 0.0) or (a <= 0.0 and b <= 0.0)):
        out_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_solimp_into_flag(arr: wp.array2d[float], out_flag: wp.array[bool]):
    i = wp.tid()
    d0 = arr[i, 0]
    d1 = arr[i, 1]
    w = arr[i, 2]
    m = arr[i, 3]
    p = arr[i, 4]
    if not (
        wp.isfinite(d0) and wp.isfinite(d1) and wp.isfinite(w) and wp.isfinite(m) and wp.isfinite(p)
    ):
        out_flag[0] = False
        return
    if not (
        d0 >= 0.0
        and d0 <= 1.0
        and d1 >= 0.0
        and d1 <= 1.0
        and w > 0.0
        and m > 0.0
        and m < 1.0
        and p >= 1.0
    ):
        out_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_unit_quat_into_flag(arr: wp.array2d[float], out_flag: wp.array[bool]):
    i = wp.tid()
    w = arr[i, 0]
    x = arr[i, 1]
    y = arr[i, 2]
    z = arr[i, 3]
    if not (wp.isfinite(w) and wp.isfinite(x) and wp.isfinite(y) and wp.isfinite(z)):
        out_flag[0] = False
        return
    n = wp.sqrt(w * w + x * x + y * y + z * z)
    if not wp.isfinite(n) or wp.abs(n - 1.0) > 1.0e-5:
        out_flag[0] = False


@wp.kernel(enable_backward=False)
def _validate_actuator_mask_into_flag(
    selection: wp.array[bool],
    allowed: wp.array[bool],
    out_flag: wp.array[bool],
):
    i = wp.tid()
    if selection[i] and not allowed[i]:
        out_flag[0] = False


# --------------------------------------------------------------------------- #
# Pure zero-allocation masked DR commit & reset-row clearing kernels           #
# --------------------------------------------------------------------------- #


@wp.kernel(enable_backward=False)
def _copy_masked_rows_2d(
    mask: wp.array[bool],
    src: wp.array2d[float],
    dst: wp.array2d[float],
):
    worldid, col = wp.tid()
    if mask[worldid]:
        dst[worldid, col] = src[worldid, col]


@wp.kernel(enable_backward=False)
def _zero_masked_rows_2d(
    mask: wp.array[bool],
    arr: wp.array2d[float],
):
    worldid, col = wp.tid()
    if mask[worldid]:
        arr[worldid, col] = 0.0


@wp.kernel(enable_backward=False)
def _commit_masked_base_delta_1d(
    mask: wp.array[bool],
    base_id: int,
    baseline: wp.array[float],
    delta: wp.array[float],
    dst: wp.array2d[float],
):
    worldid = wp.tid()
    if mask[worldid]:
        dst[worldid, base_id] = baseline[worldid] + delta[worldid]


@wp.kernel(enable_backward=False)
def _commit_masked_base_delta_vec3(
    mask: wp.array[bool],
    base_id: int,
    baseline: wp.array2d[float],
    delta: wp.array2d[float],
    dst: wp.array3d[float],
):
    worldid, axis = wp.tid()
    if mask[worldid]:
        dst[worldid, base_id, axis] = baseline[worldid, axis] + delta[worldid, axis]


@wp.kernel(enable_backward=False)
def _commit_masked_kp_kd(
    mask: wp.array[bool],
    has_kp: int,
    has_kd: int,
    kp_targets: wp.array[bool],
    kd_targets: wp.array[bool],
    kd_vel_targets: wp.array[bool],
    kp: wp.array2d[float],
    kd: wp.array2d[float],
    gainprm: wp.array3d[float],
    biasprm: wp.array3d[float],
):
    worldid, act = wp.tid()
    if not mask[worldid]:
        return
    if has_kp != 0 and kp_targets[act]:
        v_kp = kp[worldid, act]
        gainprm[worldid, act, 0] = v_kp
        biasprm[worldid, act, 1] = -v_kp
    if has_kd != 0:
        v_kd = kd[worldid, act]
        if kd_vel_targets[act]:
            gainprm[worldid, act, 0] = v_kd
        if kd_targets[act]:
            biasprm[worldid, act, 2] = -v_kd


@wp.kernel(enable_backward=False)
def _clear_bool_where_mask(mask: wp.array[bool], target: wp.array[bool]):
    worldid = wp.tid()
    if mask[worldid]:
        target[worldid] = False


@wp.kernel(enable_backward=False)
def _clear_dynamic_sensors_masked(
    mask: wp.array[bool],
    col_mask: wp.array[bool],
    sensordata: wp.array2d[float],
):
    worldid, col = wp.tid()
    if mask[worldid] and col_mask[col]:
        sensordata[worldid, col] = 0.0


@wp.kernel(enable_backward=False)
def _clear_contact_wrench_masked(
    mask: wp.array[bool],
    wrench: wp.array3d[float],
    count: wp.array2d[int],
    pos: wp.array3d[float],
):
    worldid, slot = wp.tid()
    if not mask[worldid]:
        return
    count[worldid, slot] = 0
    for k in range(6):
        wrench[worldid, slot, k] = 0.0
    for k in range(3):
        pos[worldid, slot, k] = 0.0


@wp.kernel(enable_backward=False)
def _clear_body_pair_contact_view_masked(
    mask: wp.array[bool],
    active: wp.array[bool],
    count: wp.array[int],
    pos: wp.array2d[float],
    force: wp.array2d[float],
):
    worldid = wp.tid()
    if not mask[worldid]:
        return
    active[worldid] = False
    count[worldid] = 0
    for k in range(3):
        pos[worldid, k] = 0.0
        force[worldid, k] = 0.0


@wp.kernel(enable_backward=False)
def _clear_body_pair_contact_batch_masked(
    mask: wp.array[bool],
    active: wp.array2d[bool],
    count: wp.array2d[int],
    pos: wp.array3d[float],
    force: wp.array3d[float],
):
    worldid, slot = wp.tid()
    if not mask[worldid]:
        return
    active[worldid, slot] = False
    count[worldid, slot] = 0
    for k in range(3):
        pos[worldid, slot, k] = 0.0
        force[worldid, slot, k] = 0.0


@wp.kernel(enable_backward=False)
def _gather_tracked_subset_all(
    col_ids: wp.array[int],
    src_pos: wp.array2d[wp.vec3],
    src_quat: wp.array2d[wp.quat],
    src_lin: wp.array2d[wp.vec3],
    src_ang: wp.array2d[wp.vec3],
    dst_pos: wp.array2d[wp.vec3],
    dst_quat: wp.array2d[wp.quat],
    dst_lin: wp.array2d[wp.vec3],
    dst_ang: wp.array2d[wp.vec3],
):
    worldid, out_slot = wp.tid()
    col = col_ids[out_slot]
    dst_pos[worldid, out_slot] = src_pos[worldid, col]
    dst_quat[worldid, out_slot] = src_quat[worldid, col]
    dst_lin[worldid, out_slot] = src_lin[worldid, col]
    dst_ang[worldid, out_slot] = src_ang[worldid, col]


@wp.kernel(enable_backward=False)
def _gather_tracked_subset_masked(
    mask: wp.array[bool],
    col_ids: wp.array[int],
    src_pos: wp.array2d[wp.vec3],
    src_quat: wp.array2d[wp.quat],
    src_lin: wp.array2d[wp.vec3],
    src_ang: wp.array2d[wp.vec3],
    dst_pos: wp.array2d[wp.vec3],
    dst_quat: wp.array2d[wp.quat],
    dst_lin: wp.array2d[wp.vec3],
    dst_ang: wp.array2d[wp.vec3],
):
    worldid, out_slot = wp.tid()
    if not mask[worldid]:
        return
    col = col_ids[out_slot]
    dst_pos[worldid, out_slot] = src_pos[worldid, col]
    dst_quat[worldid, out_slot] = src_quat[worldid, col]
    dst_lin[worldid, out_slot] = src_lin[worldid, col]
    dst_ang[worldid, out_slot] = src_ang[worldid, col]


@wp.kernel(enable_backward=False)
def _set_tree_awake_from_mask(
    mask: wp.array[bool],
    ntree: int,
    tree_awake_out: wp.array2d[int],
    ntree_awake_out: wp.array[int],
):
    worldid, treeid = wp.tid()
    awake = 1 if mask[worldid] else 0
    tree_awake_out[worldid, treeid] = awake
    if treeid == 0:
        ntree_awake_out[worldid] = ntree if awake != 0 else 0


@wp.kernel(enable_backward=False)
def _set_all_trees_awake(
    ntree: int,
    tree_awake_out: wp.array2d[int],
    ntree_awake_out: wp.array[int],
):
    worldid, treeid = wp.tid()
    tree_awake_out[worldid, treeid] = 1
    if treeid == 0:
        ntree_awake_out[worldid] = ntree


@wp.kernel(enable_backward=False)
def _reset_worlds_masked(
    nq: int,
    nv: int,
    nu: int,
    na: int,
    neq: int,
    nflex: int,
    nflexvert: int,
    nuserdata: int,
    nsensordata: int,
    eq_active0: wp.array[bool],
    reset_mask: wp.array[bool],
    qpos_in: wp.array2d[float],
    qvel_in: wp.array2d[float],
    solver_niter_out: wp.array[int],
    ne_out: wp.array[int],
    nf_out: wp.array[int],
    nl_out: wp.array[int],
    nefc_out: wp.array[int],
    time_out: wp.array[float],
    energy_out: wp.array[wp.vec2],
    qpos_out: wp.array2d[float],
    qvel_out: wp.array2d[float],
    act_out: wp.array2d[float],
    qacc_warmstart_out: wp.array2d[float],
    ctrl_out: wp.array2d[float],
    eq_active_out: wp.array2d[bool],
    qacc_out: wp.array2d[float],
    act_dot_out: wp.array2d[float],
    userdata_out: wp.array2d[float],
    sensordata_out: wp.array2d[float],
    flex_hessian_valid_out: wp.array2d[bool],
    flexvert_lambda_out: wp.array2d[float],
    flexvert_conage_out: wp.array2d[int],
    overflow_out: wp.array[int],
):
    """Single fused masked reset kernel.

    Directly writes caller ``qpos``/``qvel`` and clears transient solver state
    only on ``reset_mask`` worlds. Persistent ``qfrc_applied``/``xfrc_applied``
    channels are preserved untouched, and ``nacon[0]`` is never clobbered when
    world 0 resets.
    """
    worldid = wp.tid()
    if not reset_mask[worldid]:
        return

    solver_niter_out[worldid] = 0
    ne_out[worldid] = 0
    nf_out[worldid] = 0
    nl_out[worldid] = 0
    nefc_out[worldid] = 0
    time_out[worldid] = 0.0
    energy_out[worldid] = wp.vec2(0.0, 0.0)
    overflow_out[worldid] = 0

    for i in range(nq):
        qpos_out[worldid, i] = qpos_in[worldid, i]
    for i in range(nv):
        qvel_out[worldid, i] = qvel_in[worldid, i]
        qacc_warmstart_out[worldid, i] = 0.0
        qacc_out[worldid, i] = 0.0
    for i in range(nu):
        ctrl_out[worldid, i] = 0.0
    for i in range(na):
        act_out[worldid, i] = 0.0
        act_dot_out[worldid, i] = 0.0
    for i in range(neq):
        eq_active_out[worldid, i] = eq_active0[i]
    for i in range(nflex):
        flex_hessian_valid_out[worldid, i] = False
    for i in range(nflexvert):
        flexvert_lambda_out[worldid, i] = 0.0
        flexvert_conage_out[worldid, i] = 0
    for i in range(nsensordata):
        sensordata_out[worldid, i] = 0.0
    for i in range(nuserdata):
        userdata_out[worldid, i] = 0.0


@wp.kernel(enable_backward=False)
def _reset_mocap_masked(
    reset_mask: wp.array[bool],
    default_mocap_pos: wp.array[wp.vec3],
    default_mocap_quat: wp.array[wp.quat],
    mocap_pos_out: wp.array2d[wp.vec3],
    mocap_quat_out: wp.array2d[wp.quat],
):
    worldid, mocapid = wp.tid()
    if not reset_mask[worldid]:
        return
    mocap_pos_out[worldid, mocapid] = default_mocap_pos[mocapid]
    mocap_quat_out[worldid, mocapid] = default_mocap_quat[mocapid]


@wp.kernel(enable_backward=False)
def _clear_reset_contacts_masked(
    nacon_in: wp.array[int],
    reset_mask: wp.array[bool],
    contact_worldid_io: wp.array[int],
    contact_type_io: wp.array[int],
    contact_geom_io: wp.array[wp.vec2i],
):
    """Invalidate contacts of reset worlds without clobbering untouched worlds."""
    conid = wp.tid()
    if conid >= nacon_in[0]:
        return
    worldid = contact_worldid_io[conid]
    if worldid >= 0 and reset_mask[worldid]:
        contact_worldid_io[conid] = -1
        contact_type_io[conid] = 0
        contact_geom_io[conid] = wp.vec2i(-1, -1)


@wp.kernel(enable_backward=False)
def _extract_tracked_body_views_all(
    body_ids: wp.array[int],
    body_rootid: wp.array[int],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    subtree_com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    out_pos: wp.array2d[wp.vec3],
    out_quat: wp.array2d[wp.quat],
    out_lin_vel: wp.array2d[wp.vec3],
    out_ang_vel: wp.array2d[wp.vec3],
):
    """Extract world-frame link-origin kinematics directly from native Data arrays."""
    worldid, slot = wp.tid()
    bodyid = body_ids[slot]
    pos = xpos[worldid, bodyid]
    quat = xquat[worldid, bodyid]
    cv = cvel[worldid, bodyid]
    ang = wp.spatial_top(cv)
    lin_com = wp.spatial_bottom(cv)
    offset = pos - subtree_com[worldid, body_rootid[bodyid]]
    out_pos[worldid, slot] = pos
    out_quat[worldid, slot] = quat
    out_lin_vel[worldid, slot] = lin_com - wp.cross(offset, ang)
    out_ang_vel[worldid, slot] = ang


@wp.kernel(enable_backward=False)
def _extract_tracked_body_views_masked(
    mask: wp.array[bool],
    body_ids: wp.array[int],
    body_rootid: wp.array[int],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    subtree_com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    out_pos: wp.array2d[wp.vec3],
    out_quat: wp.array2d[wp.quat],
    out_lin_vel: wp.array2d[wp.vec3],
    out_ang_vel: wp.array2d[wp.vec3],
):
    """Extract tracked-body kinematics only for masked worlds."""
    worldid, slot = wp.tid()
    if not mask[worldid]:
        return
    bodyid = body_ids[slot]
    pos = xpos[worldid, bodyid]
    quat = xquat[worldid, bodyid]
    cv = cvel[worldid, bodyid]
    ang = wp.spatial_top(cv)
    lin_com = wp.spatial_bottom(cv)
    offset = pos - subtree_com[worldid, body_rootid[bodyid]]
    out_pos[worldid, slot] = pos
    out_quat[worldid, slot] = quat
    out_lin_vel[worldid, slot] = lin_com - wp.cross(offset, ang)
    out_ang_vel[worldid, slot] = ang


# --------------------------------------------------------------------------- #
# Masked, zero-allocation set_const kernels                                    #
# --------------------------------------------------------------------------- #


@wp.kernel(enable_backward=False)
def _subtreemass_masked(
    mask: wp.array[bool],
    body_subtreenum: wp.array[int],
    body_mass_in: wp.array2d[float],
    body_subtreemass_out: wp.array2d[float],
):
    worldid, bodyid = wp.tid()
    if not mask[worldid]:
        return
    body_mass_id = worldid % body_mass_in.shape[0]
    mass = float(0.0)
    for j in range(bodyid, bodyid + body_subtreenum[bodyid]):
        mass += body_mass_in[body_mass_id, j]
    body_subtreemass_out[worldid % body_subtreemass_out.shape[0], bodyid] = mass


@wp.kernel(enable_backward=False)
def _save_and_set_qpos0_masked(
    mask: wp.array[bool],
    qpos0: wp.array2d[float],
    qpos_io: wp.array2d[float],
    qpos_saved_out: wp.array2d[float],
):
    worldid, i = wp.tid()
    if not mask[worldid]:
        return
    qpos_saved_out[worldid, i] = qpos_io[worldid, i]
    qpos_io[worldid, i] = qpos0[worldid % qpos0.shape[0], i]


@wp.kernel(enable_backward=False)
def _restore_qpos_masked(
    mask: wp.array[bool],
    qpos_saved_in: wp.array2d[float],
    qpos_out: wp.array2d[float],
):
    worldid, i = wp.tid()
    if not mask[worldid]:
        return
    qpos_out[worldid, i] = qpos_saved_in[worldid, i]


@wp.kernel(enable_backward=False)
def _save_and_set_mocap0_masked(
    mask: wp.array[bool],
    body_mocapid: wp.array[int],
    body_pos: wp.array2d[wp.vec3],
    body_quat: wp.array2d[wp.quat],
    mocap_pos_io: wp.array2d[wp.vec3],
    mocap_quat_io: wp.array2d[wp.quat],
    mocap_pos_saved_out: wp.array2d[wp.vec3],
    mocap_quat_saved_out: wp.array2d[wp.quat],
):
    worldid, bodyid = wp.tid()
    if not mask[worldid]:
        return
    mocapid = body_mocapid[bodyid]
    if mocapid >= 0:
        mocap_pos_saved_out[worldid, mocapid] = mocap_pos_io[worldid, mocapid]
        mocap_quat_saved_out[worldid, mocapid] = mocap_quat_io[worldid, mocapid]
        mocap_pos_io[worldid, mocapid] = body_pos[worldid % body_pos.shape[0], bodyid]
        mocap_quat_io[worldid, mocapid] = body_quat[worldid % body_quat.shape[0], bodyid]


@wp.kernel(enable_backward=False)
def _restore_mocap_masked(
    mask: wp.array[bool],
    mocap_pos_saved_in: wp.array2d[wp.vec3],
    mocap_quat_saved_in: wp.array2d[wp.quat],
    mocap_pos_out: wp.array2d[wp.vec3],
    mocap_quat_out: wp.array2d[wp.quat],
):
    worldid, mocapid = wp.tid()
    if not mask[worldid]:
        return
    mocap_pos_out[worldid, mocapid] = mocap_pos_saved_in[worldid, mocapid]
    mocap_quat_out[worldid, mocapid] = mocap_quat_saved_in[worldid, mocapid]


@functools.lru_cache(maxsize=None)
def _make_invert_tile_cholesky_masked(block_size: int) -> Any:
    """Build a cached shared-memory tiled masked ``M^{-1}`` kernel for ``block_size``."""
    block_area = block_size * block_size

    @wp.kernel(module="unique", enable_backward=False)
    def _invert_tile_cholesky_masked(
        mask: wp.array[bool],
        qld_block_adr: wp.array[int],
        minv_block_adr: wp.array[int],
        block_dof: wp.array[int],
        eye_in: wp.array2d[float],
        qld_in: wp.array2d[float],
        minv_out: wp.array2d[float],
    ):
        worldid, blk = wp.tid()
        if not mask[worldid]:
            return
        start = block_dof[blk]
        chol = wp.tile_reshape(
            wp.tile_load(
                qld_in[worldid],
                shape=(block_area,),
                offset=(qld_block_adr[start],),
                storage="shared",
            ),
            (block_size, block_size),
        )
        rhs = wp.tile_load(
            eye_in,
            shape=(block_size, block_size),
            offset=(0, 0),
            storage="shared",
        )
        wp.tile_cholesky_solve_inplace(chol, rhs, fill_mode="upper")
        wp.tile_store(
            minv_out[worldid],
            wp.tile_reshape(rhs, (block_area,)),
            offset=(minv_block_adr[start],),
        )

    return _invert_tile_cholesky_masked


@wp.kernel(enable_backward=False)
def _invert_m_all_masked(
    mask: wp.array[bool],
    skip_dof: wp.array[bool],
    qld_width: int,
    qld_block_total: int,
    qld_block_compact: int,
    qld_block_sparse: int,
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    minv_block_adr: wp.array[int],
    qld_block_adr: wp.array[int],
    m_rowadr: wp.array[int],
    m_rownnz: wp.array[int],
    dof_parentid: wp.array[int],
    qld_in: wp.array2d[float],
    qldiaginv_in: wp.array2d[float],
    minv_out: wp.array2d[float],
):
    """Fused 1-launch masked ``M^{-1}`` inversion for non-tiled Cholesky/LDL layouts.

    One thread per ``(worldid, col_dof)`` computes column ``col = col_dof - start``
    of the kinematic tree's inverse mass matrix directly in place in ``minv_out``.
    Handles:
    - pure diagonal / compact diagonal blocks (``qld_width == 0`` or ``Q_LD_BLOCK_COMPACT``),
    - small scalar or non-tiled dense upper-triangular Cholesky blocks (``factor_adr >= 0``), and
    - sparse ``L^T D L`` oversized trees (``Q_LD_BLOCK_SPARSE``).

    DOFs already inverted by ``_invert_tile_cholesky_masked`` exit immediately via
    ``skip_dof[col_dof]``, and non-reset worlds early-return on instruction 1.
    """
    worldid, col_dof = wp.tid()
    if not mask[worldid] or skip_dof[col_dof]:
        return
    treeid = dof_treeid[col_dof]
    start = tree_dofadr[treeid]
    size = tree_dofnum[treeid]
    col = col_dof - start
    minv_adr = minv_block_adr[col_dof]
    factor_adr = qld_block_adr[col_dof]

    # Case 1: diagonal / compact block (M is diagonal, reciprocal stored in qLDiagInv).
    if qld_width == 0 or factor_adr == qld_block_compact:
        for i in range(size):
            minv_out[worldid, minv_adr + i * size + col] = wp.where(
                i == col, qldiaginv_in[worldid, col_dof], 0.0
            )
        return

    # Case 2: dense scalar or tiled Cholesky block (upper-triangular U, M = U^T U).
    if factor_adr >= 0:
        # Forward substitution: U^T y = e_col. Entries 0..col-1 are identically 0.
        for i in range(col, size):
            if i == col:
                val = float(1.0)
            else:
                val = float(0.0)
                for k in range(col, i):
                    val -= (
                        qld_in[worldid, factor_adr + k * size + i]
                        * minv_out[worldid, minv_adr + k * size + col]
                    )
            minv_out[worldid, minv_adr + i * size + col] = (
                val / qld_in[worldid, factor_adr + i * size + i]
            )

        # Backward substitution: U x = y, overwriting column col of minv_out in place.
        for rev in range(size):
            i = size - 1 - rev
            val = minv_out[worldid, minv_adr + i * size + col] if i >= col else float(0.0)
            for k in range(i + 1, size):
                val -= (
                    qld_in[worldid, factor_adr + i * size + k]
                    * minv_out[worldid, minv_adr + k * size + col]
                )
            minv_out[worldid, minv_adr + i * size + col] = (
                val / qld_in[worldid, factor_adr + i * size + i]
            )
        return

    # Case 3: sparse L^T D L block (oversized tree with size > M_BLOCK_DENSE_MAX).
    if factor_adr == qld_block_sparse:
        for i in range(size):
            minv_out[worldid, minv_adr + i * size + col] = wp.where(i == col, 1.0, 0.0)

        # Upward pass (leaves -> root): only k <= col_dof can be non-zero.
        for rev in range(col + 1):
            k = col_dof - rev
            xk = minv_out[worldid, minv_adr + (k - start) * size + col]
            if xk != 0.0:
                madr = m_rowadr[k] + m_rownnz[k] - 2
                parent = dof_parentid[k]
                while parent >= 0:
                    minv_out[worldid, minv_adr + (parent - start) * size + col] -= (
                        qld_in[worldid, qld_block_total + madr] * xk
                    )
                    parent = dof_parentid[parent]
                    madr -= 1

        # Diagonal scaling: entries i > col are still 0.
        for i in range(col + 1):
            minv_out[worldid, minv_adr + i * size + col] *= qldiaginv_in[worldid, start + i]

        # Downward pass (root -> leaves): parent < k is already finalized.
        for i in range(size):
            k = start + i
            val = minv_out[worldid, minv_adr + i * size + col]
            madr = m_rowadr[k] + m_rownnz[k] - 2
            parent = dof_parentid[k]
            while parent >= 0:
                val -= (
                    qld_in[worldid, qld_block_total + madr]
                    * minv_out[worldid, minv_adr + (parent - start) * size + col]
                )
                parent = dof_parentid[parent]
                madr -= 1
            minv_out[worldid, minv_adr + i * size + col] = val


@wp.kernel(enable_backward=False)
def _finalize_dof_invweight0_masked(
    mask: wp.array[bool],
    dof_jntid: wp.array[int],
    jnt_type: wp.array[int],
    jnt_dofadr: wp.array[int],
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    minv_block_adr: wp.array[int],
    minv_in: wp.array2d[float],
    dof_invweight0_out: wp.array2d[float],
):
    worldid, dofid = wp.tid()
    if not mask[worldid]:
        return
    jntid = dof_jntid[dofid]
    jtype = jnt_type[jntid]
    dofadr = jnt_dofadr[jntid]

    first = dofid
    num = int(1)
    if jtype == int(mjw_types.JointType.FREE.value):
        first = wp.where(dofid < dofadr + 3, dofadr, dofadr + 3)
        num = 3
    elif jtype == int(mjw_types.JointType.BALL.value):
        first = dofadr
        num = 3

    avg = float(0.0)
    for i in range(first, first + num):
        avg += mjw_set_const._minv_entry(
            dof_treeid, tree_dofadr, tree_dofnum, minv_block_adr, minv_in, worldid, i, i
        )
    dof_invweight0_out[worldid % dof_invweight0_out.shape[0], dofid] = avg / float(num)


@wp.kernel(enable_backward=False)
def _compute_body_invweight0_masked(
    mask: wp.array[bool],
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_dofnum: wp.array[int],
    body_dofadr: wp.array[int],
    dof_parentid: wp.array[int],
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    minv_block_adr: wp.array[int],
    xipos_in: wp.array2d[wp.vec3],
    subtree_com_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    minv_in: wp.array2d[float],
    body_invweight0_out: wp.array2d[wp.vec2],
):
    worldid, bodyid = wp.tid()
    if not mask[worldid]:
        return
    body_invweight0_id = worldid % body_invweight0_out.shape[0]
    weldid = body_weldid[bodyid]
    dofnum = body_dofnum[weldid]
    if dofnum == 0:
        body_invweight0_out[body_invweight0_id, bodyid] = wp.vec2(0.0, 0.0)
        return

    offset = xipos_in[worldid, bodyid] - subtree_com_in[worldid, body_rootid[bodyid]]
    last_dofid = body_dofadr[weldid] + dofnum - 1
    treeid = dof_treeid[last_dofid]
    start = tree_dofadr[treeid]
    size = tree_dofnum[treeid]
    block_adr = minv_block_adr[last_dofid]

    a_trans = wp.vec3(0.0)
    a_rot = wp.vec3(0.0)
    dofid_a = last_dofid
    while dofid_a >= 0:
        cdof_a = cdof_in[worldid, dofid_a]
        jac_rot_a = wp.spatial_top(cdof_a)
        jac_trans_a = wp.spatial_bottom(cdof_a) + wp.cross(jac_rot_a, offset)
        row_adr = block_adr + (dofid_a - start) * size
        sub_trans = wp.vec3(0.0)
        sub_rot = wp.vec3(0.0)
        dofid_b = dof_parentid[dofid_a]
        while dofid_b >= 0:
            minv = minv_in[worldid, row_adr + (dofid_b - start)]
            cdof_b = cdof_in[worldid, dofid_b]
            jac_rot_b = wp.spatial_top(cdof_b)
            jac_trans_b = wp.spatial_bottom(cdof_b) + wp.cross(jac_rot_b, offset)
            sub_trans += minv * jac_trans_b
            sub_rot += minv * jac_rot_b
            dofid_b = dof_parentid[dofid_b]
        minv_aa = minv_in[worldid, row_adr + (dofid_a - start)]
        a_trans += wp.cw_mul(jac_trans_a, minv_aa * jac_trans_a + 2.0 * sub_trans)
        a_rot += wp.cw_mul(jac_rot_a, minv_aa * jac_rot_a + 2.0 * sub_rot)
        dofid_a = dof_parentid[dofid_a]

    inv_trans = wp.static(1.0 / 3.0) * (a_trans[0] + a_trans[1] + a_trans[2])
    inv_rot = wp.static(1.0 / 3.0) * (a_rot[0] + a_rot[1] + a_rot[2])
    body_invweight0_out[body_invweight0_id, bodyid] = wp.vec2(inv_trans, inv_rot)


@wp.kernel(enable_backward=False)
def _compute_tendon_invweight0_masked(
    mask: wp.array[bool],
    ten_j_rownnz: wp.array[int],
    ten_j_rowadr: wp.array[int],
    ten_j_colind: wp.array[int],
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    minv_block_adr: wp.array[int],
    ten_j_in: wp.array2d[float],
    minv_in: wp.array2d[float],
    tendon_invweight0_out: wp.array2d[float],
):
    worldid, tenid = wp.tid()
    if not mask[worldid]:
        return
    rownnz = ten_j_rownnz[tenid]
    rowadr = ten_j_rowadr[tenid]
    value = float(0.0)
    for p in range(rownnz):
        dofid_p = ten_j_colind[rowadr + p]
        jac_p = ten_j_in[worldid, rowadr + p]
        for q in range(rownnz):
            dofid_q = ten_j_colind[rowadr + q]
            minv = mjw_set_const._minv_entry(
                dof_treeid,
                tree_dofadr,
                tree_dofnum,
                minv_block_adr,
                minv_in,
                worldid,
                dofid_p,
                dofid_q,
            )
            value += jac_p * minv * ten_j_in[worldid, rowadr + q]
    tendon_invweight0_out[worldid % tendon_invweight0_out.shape[0], tenid] = value


@wp.kernel(enable_backward=False)
def _compute_actuator_acc0_masked(
    mask: wp.array[bool],
    nv: int,
    dof_treeid: wp.array[int],
    tree_dofadr: wp.array[int],
    tree_dofnum: wp.array[int],
    minv_block_adr: wp.array[int],
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    minv_in: wp.array2d[float],
    actuator_acc0_out: wp.array2d[float],
):
    worldid, actid = wp.tid()
    if not mask[worldid]:
        return
    rownnz = moment_rownnz_in[worldid, actid]
    rowadr = moment_rowadr_in[worldid, actid]
    dofid_lo = nv
    dofid_hi = int(0)
    for q in range(rownnz):
        treeid = dof_treeid[moment_colind_in[worldid, rowadr + q]]
        dofadr = tree_dofadr[treeid]
        dofid_lo = wp.min(dofid_lo, dofadr)
        dofid_hi = wp.max(dofid_hi, dofadr + tree_dofnum[treeid])
    norm_sq = float(0.0)
    for i in range(dofid_lo, dofid_hi):
        value = float(0.0)
        for q in range(rownnz):
            sparseid = rowadr + q
            dofid = moment_colind_in[worldid, sparseid]
            minv = mjw_set_const._minv_entry(
                dof_treeid, tree_dofadr, tree_dofnum, minv_block_adr, minv_in, worldid, i, dofid
            )
            value += minv * actuator_moment_in[worldid, sparseid]
        norm_sq += value * value
    actuator_acc0_out[worldid % actuator_acc0_out.shape[0], actid] = wp.sqrt(norm_sq)


def make_nosens_model(device_model: Any) -> Any:
    """Return a zero-allocation shallow Model view with ``DisableBit.SENSOR`` set."""
    opt = dataclasses.replace(
        device_model.opt,
        disableflags=int(device_model.opt.disableflags) | int(mjw_types.DisableBit.SENSOR),
    )
    return dataclasses.replace(device_model, opt=opt)


def make_sleep_model(device_model: Any) -> Any:
    """Return a zero-allocation shallow Model view with ``EnableBit.SLEEP`` set."""
    opt = dataclasses.replace(
        device_model.opt,
        enableflags=int(device_model.opt.enableflags) | int(mjw_types.EnableBit.SLEEP),
    )
    return dataclasses.replace(device_model, opt=opt)


def reduce_any_mask(mask: wp.array, out_flag: wp.array, *, device: Any) -> None:
    """Write ``1`` into ``out_flag[0]`` iff any element of ``mask`` is True."""
    out_flag.zero_()
    wp.launch(_any_true_mask, dim=mask.shape[0], inputs=[mask], outputs=[out_flag], device=device)


def copy_mask_and_any_true(
    src_mask: wp.array,
    dst_mask: wp.array,
    out_flag: wp.array | None,
    *,
    device: Any,
) -> None:
    """Copy ``src_mask`` into ``dst_mask`` and write ``1`` to ``out_flag[0]`` iff any True."""
    if out_flag is None:
        wp.copy(dst_mask, src_mask)
        return
    out_flag.zero_()
    wp.launch(
        _copy_mask_and_any_true,
        dim=src_mask.shape[0],
        inputs=[src_mask],
        outputs=[dst_mask, out_flag],
        device=device,
    )


def launch_validate_qpos_qvel(
    qpos_flat: wp.array,
    qvel_flat: wp.array,
    qpos_flag: wp.array,
    qvel_flag: wp.array,
    *,
    device: Any,
) -> None:
    """Check finiteness of ``qpos`` and ``qvel`` in a single zero-alloc Warp launch."""
    n_qpos = int(qpos_flat.size)
    n_qvel = int(qvel_flat.size)
    dim = max(n_qpos, n_qvel)
    if dim == 0:
        return
    if n_qpos == 0:
        wp.launch(
            _validate_flat_f32_into_flag,
            dim=n_qvel,
            inputs=[qvel_flat, 0],
            outputs=[qvel_flag],
            device=device,
        )
        return
    if n_qvel == 0:
        wp.launch(
            _validate_flat_f32_into_flag,
            dim=n_qpos,
            inputs=[qpos_flat, 0],
            outputs=[qpos_flag],
            device=device,
        )
        return
    wp.launch(
        _validate_qpos_qvel_into_flags,
        dim=dim,
        inputs=[qpos_flat, qvel_flat, n_qpos, n_qvel],
        outputs=[qpos_flag, qvel_flag],
        device=device,
    )


def launch_validate_rule(
    rule: str,
    tensor: Any,
    out_flag: wp.array,
    *,
    device: Any,
) -> None:
    """Validate one contiguous float32 CUDA tensor directly into a persistent bool flag."""
    numel = int(tensor.numel())
    if numel == 0:
        return
    if rule in ("finite", "non_negative"):
        wp.launch(
            _validate_flat_f32_into_flag,
            dim=numel,
            inputs=[wp.from_torch(tensor.reshape(-1)), 1 if rule == "non_negative" else 0],
            outputs=[out_flag],
            device=device,
        )
        return
    if rule == "solref":
        view = tensor.reshape(-1, 2)
        wp.launch(
            _validate_solref_into_flag,
            dim=int(view.shape[0]),
            inputs=[wp.from_torch(view)],
            outputs=[out_flag],
            device=device,
        )
        return
    if rule == "solimp":
        view = tensor.reshape(-1, 5)
        wp.launch(
            _validate_solimp_into_flag,
            dim=int(view.shape[0]),
            inputs=[wp.from_torch(view)],
            outputs=[out_flag],
            device=device,
        )
        return
    if rule == "unit_quat":
        view = tensor.reshape(-1, 4)
        wp.launch(
            _validate_unit_quat_into_flag,
            dim=int(view.shape[0]),
            inputs=[wp.from_torch(view)],
            outputs=[out_flag],
            device=device,
        )
        return
    raise ValueError(f"unsupported Warp validation rule {rule!r}")


def launch_validate_base_delta(
    mask: wp.array,
    baseline: Any,
    delta: Any,
    *,
    require_nonneg: bool,
    delta_flag: wp.array,
    merged_flag: wp.array,
    device: Any,
) -> None:
    """Validate base delta and masked ``baseline + delta`` without allocating a merged tensor."""
    numel = int(delta.numel())
    if numel == 0:
        return
    row_width = 1 if delta.ndim == 1 else int(delta.shape[1])
    wp.launch(
        _validate_base_delta_into_flags,
        dim=numel,
        inputs=[
            mask,
            wp.from_torch(baseline.reshape(-1)),
            wp.from_torch(delta.reshape(-1)),
            row_width,
            1 if require_nonneg else 0,
        ],
        outputs=[delta_flag, merged_flag],
        device=device,
    )


def launch_validate_actuator_mask(
    selection: wp.array,
    allowed: wp.array,
    out_flag: wp.array,
    *,
    device: Any,
) -> None:
    """Validate an actuator selection mask against allowed actuator targets in 1 launch."""
    dim = int(selection.size)
    if dim == 0:
        return
    wp.launch(
        _validate_actuator_mask_into_flag,
        dim=dim,
        inputs=[selection, allowed],
        outputs=[out_flag],
        device=device,
    )


def launch_copy_masked_rows_2d(
    mask: wp.array,
    src_2d: wp.array,
    dst_2d: wp.array,
    *,
    device: Any,
) -> None:
    """Copy contiguous ``(nworld, row_elems)`` rows where ``mask`` is True."""
    nworld, cols = int(src_2d.shape[0]), int(src_2d.shape[1])
    if nworld == 0 or cols == 0:
        return
    wp.launch(
        _copy_masked_rows_2d,
        dim=(nworld, cols),
        inputs=[mask, src_2d],
        outputs=[dst_2d],
        device=device,
    )


def launch_zero_masked_rows_2d(
    mask: wp.array,
    arr_2d: wp.array,
    *,
    device: Any,
) -> None:
    """Zero contiguous ``(nworld, row_elems)`` rows where ``mask`` is True."""
    nworld, cols = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    if nworld == 0 or cols == 0:
        return
    wp.launch(
        _zero_masked_rows_2d,
        dim=(nworld, cols),
        inputs=[mask],
        outputs=[arr_2d],
        device=device,
    )


def launch_commit_masked_base_delta(
    mask: wp.array,
    base_id: int,
    baseline: Any,
    delta: Any,
    target_view: Any,
    *,
    device: Any,
) -> None:
    """Write ``baseline + delta`` into ``target_view[:, base_id]`` on masked worlds."""
    nworld = int(mask.shape[0])
    if nworld == 0:
        return
    if delta.ndim == 1:
        wp.launch(
            _commit_masked_base_delta_1d,
            dim=nworld,
            inputs=[mask, base_id, wp.from_torch(baseline), wp.from_torch(delta)],
            outputs=[wp.from_torch(target_view)],
            device=device,
        )
    else:
        wp.launch(
            _commit_masked_base_delta_vec3,
            dim=(nworld, int(delta.shape[1])),
            inputs=[mask, base_id, wp.from_torch(baseline), wp.from_torch(delta)],
            outputs=[wp.from_torch(target_view)],
            device=device,
        )


def launch_commit_masked_kp_kd(
    mask: wp.array,
    *,
    kp: Any | None,
    kd: Any | None,
    kp_targets: Any | None,
    kd_targets: Any | None,
    kd_velocity_targets: Any | None,
    gainprm: Any,
    biasprm: Any,
    device: Any,
) -> None:
    """Commit masked ``kp``/``kd`` writes into ``gainprm``/``biasprm`` with zero allocations."""
    nworld = int(mask.shape[0])
    nu = int(gainprm.shape[1])
    if nworld == 0 or nu == 0 or (kp is None and kd is None):
        return
    kp_src = kp if kp is not None else kd
    kd_src = kd if kd is not None else kp
    kp_t = kp_targets if kp_targets is not None else kd_targets
    kd_t = kd_targets if kd_targets is not None else kp_targets
    kd_v = kd_velocity_targets if kd_velocity_targets is not None else kd_t
    assert kp_src is not None and kd_src is not None
    assert kp_t is not None and kd_t is not None and kd_v is not None
    wp.launch(
        _commit_masked_kp_kd,
        dim=(nworld, nu),
        inputs=[
            mask,
            1 if kp is not None else 0,
            1 if kd is not None else 0,
            wp.from_torch(kp_t),
            wp.from_torch(kd_t),
            wp.from_torch(kd_v),
            wp.from_torch(kp_src),
            wp.from_torch(kd_src),
        ],
        outputs=[wp.from_torch(gainprm), wp.from_torch(biasprm)],
        device=device,
    )


def launch_clear_bool_where_mask(
    mask: wp.array,
    target: wp.array,
    *,
    device: Any,
) -> None:
    """Set ``target[w] = False`` where ``mask[w]`` is True."""
    wp.launch(
        _clear_bool_where_mask,
        dim=int(mask.shape[0]),
        inputs=[mask],
        outputs=[target],
        device=device,
    )


def launch_clear_dynamic_sensors_masked(
    mask: wp.array,
    col_mask: wp.array,
    sensordata: wp.array,
    *,
    device: Any,
) -> None:
    """Zero acceleration/dynamic sensor columns on masked reset worlds."""
    nworld, ncols = int(sensordata.shape[0]), int(sensordata.shape[1])
    if nworld == 0 or ncols == 0:
        return
    wp.launch(
        _clear_dynamic_sensors_masked,
        dim=(nworld, ncols),
        inputs=[mask, col_mask],
        outputs=[sensordata],
        device=device,
    )


def launch_clear_contact_wrench_masked(
    mask: wp.array,
    wrench: wp.array,
    count: wp.array,
    pos: wp.array,
    *,
    device: Any,
) -> None:
    """Clear masked worlds in contact-wrench views in one Warp launch."""
    nworld, nbody = int(count.shape[0]), int(count.shape[1])
    if nworld == 0 or nbody == 0:
        return
    wp.launch(
        _clear_contact_wrench_masked,
        dim=(nworld, nbody),
        inputs=[mask],
        outputs=[wrench, count, pos],
        device=device,
    )


def launch_clear_body_pair_contact_view_masked(
    mask: wp.array,
    view: Any,
    *,
    device: Any,
) -> None:
    """Clear masked rows of one contiguous standalone ``BodyPairContactData`` view."""
    nworld = int(mask.shape[0])
    if nworld == 0:
        return
    wp.launch(
        _clear_body_pair_contact_view_masked,
        dim=nworld,
        inputs=[mask],
        outputs=[
            wp.from_torch(view.active),
            wp.from_torch(view.count),
            wp.from_torch(view.position_w),
            wp.from_torch(view.force_w),
        ],
        device=device,
    )


def launch_clear_body_pair_contact_batch_masked(
    mask: wp.array,
    batch: Any,
    *,
    device: Any,
) -> None:
    """Clear masked rows of one contiguous ``BodyPairContactBatch``."""
    nworld, nslots = int(batch.active.shape[0]), int(batch.active.shape[1])
    if nworld == 0 or nslots == 0:
        return
    wp.launch(
        _clear_body_pair_contact_batch_masked,
        dim=(nworld, nslots),
        inputs=[mask],
        outputs=[
            wp.from_torch(batch.active),
            wp.from_torch(batch.count),
            wp.from_torch(batch.position_w),
            wp.from_torch(batch.force_w),
        ],
        device=device,
    )


def launch_gather_tracked_subset(
    col_ids: wp.array,
    *,
    src_pos: wp.array,
    src_quat: wp.array,
    src_lin: wp.array,
    src_ang: wp.array,
    dst_pos: wp.array,
    dst_quat: wp.array,
    dst_lin: wp.array,
    dst_ang: wp.array,
    mask: wp.array | None = None,
    device: Any,
) -> None:
    """Gather all 4 tracked-body subset buffers in 1 pure Warp kernel."""
    nworld = int(src_pos.shape[0])
    ncols = int(col_ids.size)
    if nworld == 0 or ncols == 0:
        return
    if mask is None:
        wp.launch(
            _gather_tracked_subset_all,
            dim=(nworld, ncols),
            inputs=[col_ids, src_pos, src_quat, src_lin, src_ang],
            outputs=[dst_pos, dst_quat, dst_lin, dst_ang],
            device=device,
        )
    else:
        wp.launch(
            _gather_tracked_subset_masked,
            dim=(nworld, ncols),
            inputs=[mask, col_ids, src_pos, src_quat, src_lin, src_ang],
            outputs=[dst_pos, dst_quat, dst_lin, dst_ang],
            device=device,
        )


def launch_masked_reset(
    model: Any,
    data: Any,
    reset_mask: wp.array,
    qpos_in: wp.array,
    qvel_in: wp.array,
    *,
    default_mocap_pos: wp.array | None = None,
    default_mocap_quat: wp.array | None = None,
    device: Any,
) -> None:
    """Run the fused masked world reset plus contact and mocap isolation."""
    wp.launch(
        _reset_worlds_masked,
        dim=data.nworld,
        inputs=[
            model.nq,
            model.nv,
            model.nu,
            model.na,
            model.neq,
            model.nflex,
            model.nflexvert,
            model.nuserdata,
            model.nsensordata,
            model.eq_active0,
            reset_mask,
            qpos_in,
            qvel_in,
        ],
        outputs=[
            data.solver_niter,
            data.ne,
            data.nf,
            data.nl,
            data.nefc,
            data.time,
            data.energy,
            data.qpos,
            data.qvel,
            data.act,
            data.qacc_warmstart,
            data.ctrl,
            data.eq_active,
            data.qacc,
            data.act_dot,
            data.userdata,
            data.sensordata,
            data.flex_hessian_valid,
            data.flexvert_lambda,
            data.flexvert_conage,
            data.overflow,
        ],
        device=device,
    )
    if data.naconmax > 0:
        wp.launch(
            _clear_reset_contacts_masked,
            dim=data.naconmax,
            inputs=[data.nacon, reset_mask],
            outputs=[data.contact.worldid, data.contact.type, data.contact.geom],
            device=device,
        )
    if model.nmocap > 0 and default_mocap_pos is not None and default_mocap_quat is not None:
        wp.launch(
            _reset_mocap_masked,
            dim=(data.nworld, model.nmocap),
            inputs=[reset_mask, default_mocap_pos, default_mocap_quat],
            outputs=[data.mocap_pos, data.mocap_quat],
            device=device,
        )


def launch_masked_kinematics_refresh(
    sleep_model: Any,
    data: Any,
    mask: wp.array,
    *,
    ntree: int,
    device: Any,
) -> None:
    """Recompute ``xpos``, ``xquat``, ``subtree_com``, and ``cvel`` only on masked worlds."""
    trees_sleeping = False
    try:
        if ntree > 0:
            wp.launch(
                _set_tree_awake_from_mask,
                dim=(data.nworld, ntree),
                inputs=[mask, ntree],
                outputs=[data.tree_awake, data.ntree_awake],
                device=device,
            )
            trees_sleeping = True
        mjw_smooth.kinematics(sleep_model, data)
        mjw_smooth.com_pos(sleep_model, data)
        mjw_smooth.com_vel(sleep_model, data)
    finally:
        if trees_sleeping:
            wp.launch(
                _set_all_trees_awake,
                dim=(data.nworld, ntree),
                inputs=[ntree],
                outputs=[data.tree_awake, data.ntree_awake],
                device=device,
            )


class MaskedSetConstRunner:
    """Preallocated, per-world-masked ``set_const`` runner for CUDA-graph DR.

    Uses ``EnableBit.SLEEP`` + ``tree_awake = reset_mask`` across MuJoCo-Warp's
    smooth/factor/solve kernels and masked Warp kernels for ``body_subtreemass``
    and inverse-weight assembly so non-reset worlds early-return on instruction
    1 with zero dynamic allocations inside graph capture.
    """

    def __init__(self, cpu_model: Any, device_model: Any, device_data: Any) -> None:
        self._model = device_model
        self._sleep_model = make_sleep_model(device_model)
        self._data = device_data
        self._device = device_data.qpos.device
        self._nworld = int(device_data.nworld)
        self._ntree = int(device_model.ntree)
        self._nq = int(device_model.nq)
        self._nv = int(device_model.nv)
        self._nbody = int(device_model.nbody)
        self._ntendon = int(device_model.ntendon)
        self._nactuator = int(device_model.nactuator)
        self._nacttrnbody = int(getattr(device_model, "nacttrnbody", 0))
        self._nmocap = int(device_model.nmocap)
        self._minv_dofmax = int(device_model.Minv_block_dofmax)
        self._model_uses_sleep = bool(
            int(device_model.opt.enableflags) & int(mjw_types.EnableBit.SLEEP)
        )

        # Preallocated persistent scratch buffers (zero hot-path allocations).
        self._qpos_saved = wp.empty_like(device_data.qpos) if self._nq > 0 else None
        self._mocap_pos_saved = wp.empty_like(device_data.mocap_pos) if self._nmocap > 0 else None
        self._mocap_quat_saved = wp.empty_like(device_data.mocap_quat) if self._nmocap > 0 else None
        self._moment_nnz = (
            wp.zeros((self._nworld,), dtype=int, device=self._device)
            if self._nactuator > 0
            else None
        )
        minv_total = int(device_model.Minv_block_total)
        if self._nv > 0 and minv_total > 0:
            self._minv = wp.empty((self._nworld, minv_total), dtype=float, device=self._device)
        else:
            self._minv = None

        # Pre-plan shared-memory tiled dense Cholesky inversion per unique tile size,
        # leaving compact / small-scalar / oversized-sparse trees to _invert_m_all_masked.
        tiled_specs: list[tuple[int, wp.array, wp.array, Any]] = []
        skip_dof_np = np.zeros((self._nv,), dtype=bool)
        if self._nv > 0 and self._minv is not None and int(device_data.qLD.shape[1]) > 0:
            for tile in getattr(device_model, "M_tiles", ()):
                tile_size = int(tile.size)
                if (
                    int(tile.elemid.size) > 0
                    and 2 <= tile_size <= _TILED_MINV_MAX_SIZE
                    and int(tile.adr.size) > 0
                ):
                    eye_wp = wp.array(
                        np.eye(tile_size, dtype=np.float32), dtype=float, device=self._device
                    )
                    tiled_specs.append(
                        (
                            tile_size,
                            tile.adr,
                            eye_wp,
                            _make_invert_tile_cholesky_masked(tile_size),
                        )
                    )
                    for start in tile.adr.numpy().tolist():
                        skip_dof_np[int(start) : int(start) + tile_size] = True
        self._tiled_minv_specs: tuple[tuple[int, wp.array, wp.array, Any], ...] = tuple(tiled_specs)
        self._has_nontiled_blocks = bool(self._nv > 0 and not np.all(skip_dof_np))
        self._nontiled_skip_dof = (
            wp.array(skip_dof_np, dtype=bool, device=self._device)
            if self._has_nontiled_blocks
            else None
        )

    @property
    def sleep_model(self) -> Any:
        """Shallow Model view with ``EnableBit.SLEEP`` enabled for masked smooth passes."""
        return self._sleep_model

    def can_run_masked(self, level: int) -> bool:
        """Return whether the model layout supports zero-alloc masked per-world ``set_const``."""
        if self._model_uses_sleep:
            return False
        # Upstream smooth.tendon and body-transmission allocate temporary Warp
        # buffers, which CUDA forbids inside wp.capture_if conditional nodes.
        if self._ntendon > 0 or self._nacttrnbody > 0:
            return False
        m = self._model
        if level == 2 and m.body_subtreemass.shape[0] != self._nworld and self._nworld > 1:
            return False
        if self._nv > 0 and m.dof_invweight0.shape[0] != self._nworld and self._nworld > 1:
            return False
        if m.body_invweight0.shape[0] != self._nworld and self._nworld > 1:
            return False
        if self._nactuator > 0 and m.actuator_acc0.shape[0] != self._nworld and self._nworld > 1:
            return False
        return True

    def run_masked(self, mask: wp.array, *, level: int, restore_qpos: bool = True) -> None:
        """Recompute derived constants only for ``mask`` worlds (zero allocations).

        ``level == 2`` recomputes ``body_subtreemass`` plus inertial qpos0
        constants (``body_mass``, ``body_ipos``, ``body_iquat``).
        ``level == 1`` recomputes inertial qpos0 constants only
        (``body_inertia``, ``dof_armature``).
        """
        m = self._model
        ms = self._sleep_model
        d = self._data
        dev = self._device

        if level == 2:
            wp.launch(
                _subtreemass_masked,
                dim=(self._nworld, self._nbody),
                inputs=[mask, m.body_subtreenum, m.body_mass],
                outputs=[m.body_subtreemass],
                device=dev,
            )

        if self._nv == 0 or self._minv is None:
            return

        succeeded = False
        trees_sleeping = False
        qpos_overwritten = False
        mocap_overwritten = False
        try:
            if self._ntree > 0:
                wp.launch(
                    _set_tree_awake_from_mask,
                    dim=(self._nworld, self._ntree),
                    inputs=[mask, self._ntree],
                    outputs=[d.tree_awake, d.ntree_awake],
                    device=dev,
                )
                trees_sleeping = True

            if self._nq > 0 and self._qpos_saved is not None:
                wp.launch(
                    _save_and_set_qpos0_masked,
                    dim=(self._nworld, self._nq),
                    inputs=[mask, m.qpos0],
                    outputs=[d.qpos, self._qpos_saved],
                    device=dev,
                )
                qpos_overwritten = True
            if (
                self._nmocap > 0
                and self._mocap_pos_saved is not None
                and self._mocap_quat_saved is not None
            ):
                wp.launch(
                    _save_and_set_mocap0_masked,
                    dim=(self._nworld, self._nbody),
                    inputs=[mask, m.body_mocapid, m.body_pos, m.body_quat],
                    outputs=[
                        d.mocap_pos,
                        d.mocap_quat,
                        self._mocap_pos_saved,
                        self._mocap_quat_saved,
                    ],
                    device=dev,
                )
                mocap_overwritten = True

            # Masked qpos0 kinematics + composite rigid body inertia + M factorization.
            mjw_smooth.kinematics(ms, d)
            mjw_smooth.com_pos(ms, d)
            mjw_smooth.crb(ms, d)
            mjw_smooth.factor_m(ms, d)
            if self._nactuator > 0 and self._moment_nnz is not None:
                self._moment_nnz.zero_()
                wp.launch(
                    mjw_smooth._transmission(
                        bool(m.opt.deterministic & mjw_types.DeterminismType.ATOMICS)
                    ),
                    dim=(self._nworld, self._nactuator),
                    inputs=[
                        m.nv,
                        m.body_parentid,
                        m.body_rootid,
                        m.body_weldid,
                        m.body_dofnum,
                        m.body_dofadr,
                        m.jnt_type,
                        m.jnt_qposadr,
                        m.jnt_dofadr,
                        m.dof_bodyid,
                        m.dof_parentid,
                        m.site_bodyid,
                        m.ten_J_rownnz,
                        m.ten_J_rowadr,
                        m.ten_J_colind,
                        m.actuator_trntype,
                        m.actuator_trnid,
                        m.actuator_cranklength,
                        m.actuator_gear,
                        m.body_isdofancestor,
                        d.qpos,
                        d.site_xpos,
                        d.site_xquat,
                        d.subtree_com,
                        d.cdof,
                        d.ten_J,
                        d.ten_length,
                        self._moment_nnz,
                    ],
                    outputs=[
                        d.actuator_length,
                        d.moment_rownnz,
                        d.moment_rowadr,
                        d.moment_colind,
                        d.actuator_moment,
                    ],
                    device=dev,
                )

            # Fused masked M^{-1} inversion: shared-memory tile solve for dense tiled blocks
            # plus 1-launch fallback for compact / small-scalar / oversized-sparse trees.
            for _tile_size, block_dof, eye_wp, tile_kernel in self._tiled_minv_specs:
                wp.launch_tiled(
                    tile_kernel,
                    dim=(self._nworld, int(block_dof.size)),
                    inputs=[
                        mask,
                        m.qLD_block_adr,
                        m.Minv_block_adr,
                        block_dof,
                        eye_wp,
                        d.qLD,
                    ],
                    outputs=[self._minv],
                    block_dim=_TILED_MINV_BLOCK_DIM,
                    device=dev,
                )
            if self._has_nontiled_blocks and self._nontiled_skip_dof is not None:
                wp.launch(
                    _invert_m_all_masked,
                    dim=(self._nworld, self._nv),
                    inputs=[
                        mask,
                        self._nontiled_skip_dof,
                        int(d.qLD.shape[1]),
                        int(m.qLD_block_total),
                        int(mjw_types.Q_LD_BLOCK_COMPACT),
                        int(mjw_types.Q_LD_BLOCK_SPARSE),
                        m.dof_treeid,
                        m.tree_dofadr,
                        m.tree_dofnum,
                        m.Minv_block_adr,
                        m.qLD_block_adr,
                        m.M_rowadr,
                        m.M_rownnz,
                        m.dof_parentid,
                        d.qLD,
                        d.qLDiagInv,
                    ],
                    outputs=[self._minv],
                    device=dev,
                )

            wp.launch(
                _finalize_dof_invweight0_masked,
                dim=(self._nworld, self._nv),
                inputs=[
                    mask,
                    m.dof_jntid,
                    m.jnt_type,
                    m.jnt_dofadr,
                    m.dof_treeid,
                    m.tree_dofadr,
                    m.tree_dofnum,
                    m.Minv_block_adr,
                    self._minv,
                ],
                outputs=[m.dof_invweight0],
                device=dev,
            )
            wp.launch(
                _compute_body_invweight0_masked,
                dim=(self._nworld, self._nbody),
                inputs=[
                    mask,
                    m.body_rootid,
                    m.body_weldid,
                    m.body_dofnum,
                    m.body_dofadr,
                    m.dof_parentid,
                    m.dof_treeid,
                    m.tree_dofadr,
                    m.tree_dofnum,
                    m.Minv_block_adr,
                    d.xipos,
                    d.subtree_com,
                    d.cdof,
                    self._minv,
                ],
                outputs=[m.body_invweight0],
                device=dev,
            )
            if self._ntendon > 0:
                wp.launch(
                    _compute_tendon_invweight0_masked,
                    dim=(self._nworld, self._ntendon),
                    inputs=[
                        mask,
                        m.ten_J_rownnz,
                        m.ten_J_rowadr,
                        m.ten_J_colind,
                        m.dof_treeid,
                        m.tree_dofadr,
                        m.tree_dofnum,
                        m.Minv_block_adr,
                        d.ten_J,
                        self._minv,
                    ],
                    outputs=[m.tendon_invweight0],
                    device=dev,
                )
            if self._nactuator > 0:
                wp.launch(
                    _compute_actuator_acc0_masked,
                    dim=(self._nworld, self._nactuator),
                    inputs=[
                        mask,
                        self._nv,
                        m.dof_treeid,
                        m.tree_dofadr,
                        m.tree_dofnum,
                        m.Minv_block_adr,
                        d.moment_rownnz,
                        d.moment_rowadr,
                        d.moment_colind,
                        d.actuator_moment,
                        self._minv,
                    ],
                    outputs=[m.actuator_acc0],
                    device=dev,
                )
            succeeded = True
        finally:
            if qpos_overwritten and (restore_qpos or not succeeded):
                assert self._qpos_saved is not None
                wp.launch(
                    _restore_qpos_masked,
                    dim=(self._nworld, self._nq),
                    inputs=[mask, self._qpos_saved],
                    outputs=[d.qpos],
                    device=dev,
                )
            if mocap_overwritten:
                assert self._mocap_pos_saved is not None and self._mocap_quat_saved is not None
                wp.launch(
                    _restore_mocap_masked,
                    dim=(self._nworld, self._nmocap),
                    inputs=[mask, self._mocap_pos_saved, self._mocap_quat_saved],
                    outputs=[d.mocap_pos, d.mocap_quat],
                    device=dev,
                )
            if trees_sleeping:
                wp.launch(
                    _set_all_trees_awake,
                    dim=(self._nworld, self._ntree),
                    inputs=[self._ntree],
                    outputs=[d.tree_awake, d.ntree_awake],
                    device=dev,
                )


__all__ = [
    "MaskedSetConstRunner",
    "_extract_tracked_body_views_all",
    "_extract_tracked_body_views_masked",
    "copy_mask_and_any_true",
    "launch_clear_body_pair_contact_batch_masked",
    "launch_clear_body_pair_contact_view_masked",
    "launch_clear_bool_where_mask",
    "launch_clear_contact_wrench_masked",
    "launch_clear_dynamic_sensors_masked",
    "launch_commit_masked_base_delta",
    "launch_commit_masked_kp_kd",
    "launch_copy_masked_rows_2d",
    "launch_gather_tracked_subset",
    "launch_masked_kinematics_refresh",
    "launch_masked_reset",
    "launch_validate_actuator_mask",
    "launch_validate_base_delta",
    "launch_validate_qpos_qvel",
    "launch_validate_rule",
    "launch_zero_masked_rows_2d",
    "make_nosens_model",
    "make_sleep_model",
    "reduce_any_mask",
]
