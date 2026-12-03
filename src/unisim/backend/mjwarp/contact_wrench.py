"""Fixed-capacity per-body contact wrench extraction for MJWarp."""

from __future__ import annotations

from typing import Any

import warp as wp


@wp.kernel
def _clear(
    wrench: wp.array3d[float],
    count: wp.array2d[int],
    position: wp.array3d[float],
):
    world, body = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    count[world, body] = 0  # pyright: ignore[reportIndexIssue]
    for axis in range(3):
        position[world, body, axis] = 0.0  # pyright: ignore[reportIndexIssue]
    for axis in range(6):
        wrench[world, body, axis] = 0.0  # pyright: ignore[reportIndexIssue]


@wp.kernel
def _accumulate(
    nacon: wp.array[int],
    worlds: wp.array[int],
    geoms: wp.array[wp.vec2i],
    contact_position: wp.array[wp.vec3],
    body_position: wp.array2d[wp.vec3],
    forces: wp.array[wp.spatial_vector],  # pyright: ignore[reportGeneralTypeIssues]
    geom_body: wp.array[int],
    num_envs: int,
    wrench: wp.array3d[float],
    count: wp.array2d[int],
    position: wp.array3d[float],
):
    contact = wp.tid()
    if contact >= nacon[0]:  # pyright: ignore[reportOperatorIssue]
        return
    world = worlds[contact]
    if world < 0 or world >= num_envs:  # pyright: ignore[reportOperatorIssue]
        return
    point = contact_position[contact]
    for side in range(2):
        geom = geoms[contact][side]  # pyright: ignore[reportIndexIssue]
        if geom < 0:  # pyright: ignore[reportOperatorIssue]
            continue
        body = geom_body[geom]
        if body < 0:  # pyright: ignore[reportOperatorIssue]
            continue
        sign = float(2 * side - 1)
        force = sign * wp.spatial_top(  # pyright: ignore[reportOperatorIssue]
            forces[contact]  # pyright: ignore[reportArgumentType]
        )
        torque = sign * wp.spatial_bottom(  # pyright: ignore[reportOperatorIssue]
            forces[contact]  # pyright: ignore[reportArgumentType]
        )
        moment = torque + wp.cross(
            point - body_position[world, body],  # pyright: ignore[reportIndexIssue]
            force,
        )
        for axis in range(3):
            wp.atomic_add(
                wrench,  # pyright: ignore[reportArgumentType]
                world,  # pyright: ignore[reportArgumentType]
                body,  # pyright: ignore[reportArgumentType]
                axis,
                force[axis],
            )
            wp.atomic_add(
                wrench,  # pyright: ignore[reportArgumentType]
                world,  # pyright: ignore[reportArgumentType]
                body,  # pyright: ignore[reportArgumentType]
                axis + 3,
                moment[axis],
            )
        other_geom = geoms[contact][1 - side]  # pyright: ignore[reportIndexIssue]
        duplicate = False
        if side == 1 and other_geom >= 0:  # pyright: ignore[reportOperatorIssue]
            duplicate = geom_body[other_geom] == body
        if not duplicate:
            wp.atomic_add(count, world, body, 1)  # pyright: ignore[reportArgumentType]
            for axis in range(3):
                wp.atomic_add(
                    position,  # pyright: ignore[reportArgumentType]
                    world,  # pyright: ignore[reportArgumentType]
                    body,  # pyright: ignore[reportArgumentType]
                    axis,
                    point[axis],  # pyright: ignore[reportIndexIssue]
                )


@wp.kernel
def _normalize(
    count: wp.array2d[int],
    position: wp.array3d[float],
):
    world, body = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    contacts = count[world, body]  # pyright: ignore[reportIndexIssue]
    if contacts > 0:  # pyright: ignore[reportOperatorIssue]
        denominator = 1.0 / float(contacts)
        for axis in range(3):
            position[world, body, axis] *= denominator  # pyright: ignore[reportIndexIssue]


def launch_contact_wrench(
    mujoco_warp: Any,
    model: Any,
    data: Any,
    contact_ids: Any,
    forces: Any,
    geom_body: Any,
    num_envs: int,
    num_bodies: int,
    wrench: Any,
    count: Any,
    position: Any,
) -> None:
    """Decode and reduce the latest native solve without host reads or allocation."""
    device = data.qpos.device
    wp.launch(_clear, (num_envs, num_bodies), inputs=[wrench, count, position], device=device)
    if contact_ids.size:
        mujoco_warp.contact_force(model, data, contact_ids, True, forces)
        wp.launch(
            _accumulate,
            contact_ids.size,
            inputs=[
                data.nacon,
                data.contact.worldid,
                data.contact.geom,
                data.contact.pos,
                data.xpos,
                forces,
                geom_body,
                num_envs,
                wrench,
                count,
                position,
            ],
            device=device,
        )
    wp.launch(_normalize, (num_envs, num_bodies), inputs=[count, position], device=device)
