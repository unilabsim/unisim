"""Warp kernels for fixed-width multi-body mocap reset updates."""

# Warp's Python DSL array/vector indexing is not represented by its pyright
# stubs; the kernels are compiled and validated by Warp itself at runtime.
# pyright: reportAssignmentType=false, reportArgumentType=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import warp as wp


@wp.kernel
def validate_masked_mocap(
    poses: wp.array3d[float],
    reset_mask: wp.array1d[bool],
    invalid: wp.array1d[int],
):
    """Validate active rows of a fixed-width multi-body pose batch."""
    env, body = wp.tid()
    if not reset_mask[env]:
        return
    valid = True
    for axis in range(7):
        valid = valid and wp.isfinite(poses[env, body, axis])
    qw = poses[env, body, 3]
    qx = poses[env, body, 4]
    qy = poses[env, body, 5]
    qz = poses[env, body, 6]
    norm = wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    valid = valid and wp.isfinite(norm) and wp.abs(norm - 1.0) <= 1e-6 + 1e-5
    if not valid:
        wp.atomic_add(invalid, env, 1)


@wp.kernel
def scatter_masked_mocap(
    poses: wp.array3d[float],
    reset_mask: wp.array1d[bool],
    body_ids: wp.array1d[int],
    invalid: wp.array1d[int],
    mocap_pos: wp.array2d[wp.vec3],
    mocap_quat: wp.array2d[wp.quat],
):
    """Scatter active valid rows of a fixed-width multi-body pose batch."""
    env, body = wp.tid()
    if reset_mask[env] and invalid[env] == 0:
        mocap_id = body_ids[body]
        mocap_pos[env, mocap_id] = wp.vec3(
            poses[env, body, 0], poses[env, body, 1], poses[env, body, 2]
        )
        mocap_quat[env, mocap_id] = wp.quat(
            poses[env, body, 3],
            poses[env, body, 4],
            poses[env, body, 5],
            poses[env, body, 6],
        )
