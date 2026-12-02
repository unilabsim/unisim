"""Fixed-variant refreshes for frames MJWarp treats as construction-time constants."""

from __future__ import annotations

from typing import Any

import warp as wp
from mujoco_warp._src import math as mjw_math


@wp.kernel
def _geom_pose(
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_mocapid: wp.array[int],
    geom_bodyid: wp.array[int],
    geom_pos: wp.array2d[wp.vec3],
    geom_quat: wp.array2d[wp.quat],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
):
    world, geom = wp.tid()  # pyright: ignore[reportAssignmentType,reportGeneralTypeIssues]
    body = geom_bodyid[geom]  # pyright: ignore[reportIndexIssue]
    if body_weldid[body] != 0 or body_mocapid[body_rootid[body]] != -1:
        return
    row = world % geom_pos.shape[0]  # pyright: ignore[reportAttributeAccessIssue]
    body_quat = xquat[world, body]  # pyright: ignore[reportIndexIssue]
    local_quat = geom_quat[row, geom]  # pyright: ignore[reportIndexIssue]
    local_pos = geom_pos[row, geom]  # pyright: ignore[reportIndexIssue]
    geom_xpos[world, geom] = xpos[world, body] + mjw_math.rot_vec_quat(  # pyright: ignore[reportIndexIssue]
        local_pos, body_quat
    )
    geom_xmat[world, geom] = mjw_math.quat_to_mat(  # pyright: ignore[reportIndexIssue]
        mjw_math.mul_quat(body_quat, local_quat)
    )


@wp.kernel
def _site_pose(
    body_rootid: wp.array[int],
    body_weldid: wp.array[int],
    body_mocapid: wp.array[int],
    site_bodyid: wp.array[int],
    site_pos: wp.array2d[wp.vec3],
    site_quat: wp.array2d[wp.quat],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    site_xpos: wp.array2d[wp.vec3],
    site_xmat: wp.array2d[wp.mat33],
):
    world, site = wp.tid()  # pyright: ignore[reportAssignmentType,reportGeneralTypeIssues]
    body = site_bodyid[site]  # pyright: ignore[reportIndexIssue]
    if body_weldid[body] != 0 or body_mocapid[body_rootid[body]] != -1:
        return
    row = world % site_pos.shape[0]  # pyright: ignore[reportAttributeAccessIssue]
    body_quat = xquat[world, body]  # pyright: ignore[reportIndexIssue]
    local_quat = site_quat[row, site]  # pyright: ignore[reportIndexIssue]
    local_pos = site_pos[row, site]  # pyright: ignore[reportIndexIssue]
    site_xpos[world, site] = xpos[world, body] + mjw_math.rot_vec_quat(  # pyright: ignore[reportIndexIssue]
        local_pos, body_quat
    )
    site_xmat[world, site] = mjw_math.quat_to_mat(  # pyright: ignore[reportIndexIssue]
        mjw_math.mul_quat(body_quat, local_quat)
    )


def refresh_static_frames(model: Any, data: Any) -> None:
    """Refresh static geom and site poses from their live per-world local rows."""

    wp.launch(
        _geom_pose,
        dim=(data.nworld, model.ngeom),
        inputs=[
            model.body_rootid,
            model.body_weldid,
            model.body_mocapid,
            model.geom_bodyid,
            model.geom_pos,
            model.geom_quat,
            data.xpos,
            data.xquat,
        ],
        outputs=[data.geom_xpos, data.geom_xmat],
    )
    if model.nsite:
        wp.launch(
            _site_pose,
            dim=(data.nworld, model.nsite),
            inputs=[
                model.body_rootid,
                model.body_weldid,
                model.body_mocapid,
                model.site_bodyid,
                model.site_pos,
                model.site_quat,
                data.xpos,
                data.xquat,
            ],
            outputs=[data.site_xpos, data.site_xmat],
        )
