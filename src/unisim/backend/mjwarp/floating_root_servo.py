"""Fixed-address MJWarp kernels for declarative floating-root SE(3) servos."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import warp as wp

from unisim.backend.floating_root_servo import (
    FLOATING_ROOT_SERVO_GAINS,
    FloatingRootServo,
    FloatingRootServoGainBatch,
    FloatingRootServoWrench,
)


@wp.kernel
def _restore_xfrc(
    baseline: wp.array2d[wp.spatial_vector],  # pyright: ignore[reportGeneralTypeIssues]
    xfrc: wp.array2d[wp.spatial_vector],  # pyright: ignore[reportGeneralTypeIssues]
):
    env, body = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    xfrc[env, body] = baseline[env, body]  # pyright: ignore[reportIndexIssue]


@wp.kernel
def _evaluate_servo(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    body_ipos: wp.array2d[wp.vec3],  # pyright: ignore[reportGeneralTypeIssues]
    qpos_ids: wp.array[int],
    qvel_ids: wp.array[int],
    target: wp.array2d[float],
    gains: wp.array2d[float],
    max_force: float,
    max_torque: float,
    body_id: int,
    applied_force: wp.array2d[float],
    applied_torque: wp.array2d[float],
    xfrc: wp.array2d[wp.spatial_vector],  # pyright: ignore[reportGeneralTypeIssues]
):
    env = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    px = qpos[env, qpos_ids[0]]  # pyright: ignore[reportIndexIssue]
    py = qpos[env, qpos_ids[1]]  # pyright: ignore[reportIndexIssue]
    pz = qpos[env, qpos_ids[2]]  # pyright: ignore[reportIndexIssue]
    qw = qpos[env, qpos_ids[3]]  # pyright: ignore[reportIndexIssue]
    qx = qpos[env, qpos_ids[4]]  # pyright: ignore[reportIndexIssue]
    qy = qpos[env, qpos_ids[5]]  # pyright: ignore[reportIndexIssue]
    qz = qpos[env, qpos_ids[6]]  # pyright: ignore[reportIndexIssue]
    qnorm = wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw = qw / qnorm  # pyright: ignore[reportOperatorIssue]
    qx = qx / qnorm  # pyright: ignore[reportOperatorIssue]
    qy = qy / qnorm  # pyright: ignore[reportOperatorIssue]
    qz = qz / qnorm  # pyright: ignore[reportOperatorIssue]

    fx = gains[env, 0] * (target[env, 0] - px) - gains[env, 1] * qvel[  # pyright: ignore[reportIndexIssue]
        env, qvel_ids[0]  # pyright: ignore[reportIndexIssue]
    ]
    fy = gains[env, 0] * (target[env, 1] - py) - gains[env, 1] * qvel[  # pyright: ignore[reportIndexIssue]
        env, qvel_ids[1]  # pyright: ignore[reportIndexIssue]
    ]
    fz = gains[env, 0] * (target[env, 2] - pz) - gains[env, 1] * qvel[  # pyright: ignore[reportIndexIssue]
        env, qvel_ids[2]  # pyright: ignore[reportIndexIssue]
    ]

    tw = target[env, 3]  # pyright: ignore[reportIndexIssue]
    tx = target[env, 4]  # pyright: ignore[reportIndexIssue]
    ty = target[env, 5]  # pyright: ignore[reportIndexIssue]
    tz = target[env, 6]  # pyright: ignore[reportIndexIssue]
    rw = qw * tw + qx * tx + qy * ty + qz * tz
    rx = qw * tx - qx * tw - qy * tz + qz * ty
    ry = qw * ty + qx * tz - qy * tw - qz * tx
    rz = qw * tz - qx * ty + qy * tx - qz * tw
    flip = rw < 0.0  # pyright: ignore[reportOperatorIssue]
    if rw == 0.0:  # pyright: ignore[reportOperatorIssue]
        if rx != 0.0:  # pyright: ignore[reportOperatorIssue]
            flip = rx < 0.0  # pyright: ignore[reportOperatorIssue]
        elif ry != 0.0:  # pyright: ignore[reportOperatorIssue]
            flip = ry < 0.0  # pyright: ignore[reportOperatorIssue]
        elif rz != 0.0:  # pyright: ignore[reportOperatorIssue]
            flip = rz < 0.0  # pyright: ignore[reportOperatorIssue]
    if flip:  # pyright: ignore[reportOperatorIssue]
        rw = -rw
        rx = -rx
        ry = -ry
        rz = -rz
    vector_norm = wp.sqrt(rx * rx + ry * ry + rz * rz)
    half_angle = wp.atan2(vector_norm, rw)
    angle = 2.0 * half_angle  # pyright: ignore[reportOperatorIssue]
    sine_ratio = 0.5
    if wp.abs(angle) >= 1.0e-6:  # pyright: ignore[reportOperatorIssue]
        sine_ratio = wp.sin(half_angle) / angle  # pyright: ignore[reportOperatorIssue]
    else:
        sine_ratio = 0.5 - angle * angle / 48.0  # pyright: ignore[reportOperatorIssue]
    ex = rx / sine_ratio  # pyright: ignore[reportOperatorIssue]
    ey = ry / sine_ratio  # pyright: ignore[reportOperatorIssue]
    ez = rz / sine_ratio  # pyright: ignore[reportOperatorIssue]
    wx = qvel[env, qvel_ids[3]]  # pyright: ignore[reportIndexIssue]
    wy = qvel[env, qvel_ids[4]]  # pyright: ignore[reportIndexIssue]
    wz = qvel[env, qvel_ids[5]]  # pyright: ignore[reportIndexIssue]
    taux = gains[env, 2] * ex - gains[env, 3] * wx  # pyright: ignore[reportIndexIssue]
    tauy = gains[env, 2] * ey - gains[env, 3] * wy  # pyright: ignore[reportIndexIssue]
    tauz = gains[env, 2] * ez - gains[env, 3] * wz  # pyright: ignore[reportIndexIssue]

    force_norm = wp.sqrt(fx * fx + fy * fy + fz * fz)
    if force_norm > max_force:  # pyright: ignore[reportOperatorIssue]
        force_scale = max_force / force_norm  # pyright: ignore[reportOperatorIssue]
        fx = fx * force_scale
        fy = fy * force_scale
        fz = fz * force_scale
    torque_norm = wp.sqrt(taux * taux + tauy * tauy + tauz * tauz)
    if torque_norm > max_torque:  # pyright: ignore[reportOperatorIssue]
        torque_scale = max_torque / torque_norm  # pyright: ignore[reportOperatorIssue]
        taux = taux * torque_scale
        tauy = tauy * torque_scale
        tauz = tauz * torque_scale

    applied_force[env, 0] = fx  # pyright: ignore[reportIndexIssue]
    applied_force[env, 1] = fy  # pyright: ignore[reportIndexIssue]
    applied_force[env, 2] = fz  # pyright: ignore[reportIndexIssue]
    applied_torque[env, 0] = taux  # pyright: ignore[reportIndexIssue]
    applied_torque[env, 1] = tauy  # pyright: ignore[reportIndexIssue]
    applied_torque[env, 2] = tauz  # pyright: ignore[reportIndexIssue]

    # Rodrigues rotation of the body-frame torque and COM offset to world.
    tx2 = 2.0 * (qy * tauz - qz * tauy)
    ty2 = 2.0 * (qz * taux - qx * tauz)
    tz2 = 2.0 * (qx * tauy - qy * taux)
    world_taux = taux + qw * tx2 + qy * tz2 - qz * ty2
    world_tauy = tauy + qw * ty2 + qz * tx2 - qx * tz2
    world_tauz = tauz + qw * tz2 + qx * ty2 - qy * tx2
    com = body_ipos[env % body_ipos.shape[0], body_id]  # pyright: ignore[reportAttributeAccessIssue,reportIndexIssue,reportOperatorIssue]
    cx2 = 2.0 * (qy * com[2] - qz * com[1])  # pyright: ignore[reportIndexIssue]
    cy2 = 2.0 * (qz * com[0] - qx * com[2])  # pyright: ignore[reportIndexIssue]
    cz2 = 2.0 * (qx * com[1] - qy * com[0])  # pyright: ignore[reportIndexIssue]
    comx = com[0] + qw * cx2 + qy * cz2 - qz * cy2  # pyright: ignore[reportIndexIssue]
    comy = com[1] + qw * cy2 + qz * cx2 - qx * cz2  # pyright: ignore[reportIndexIssue]
    comz = com[2] + qw * cz2 + qx * cy2 - qy * cx2  # pyright: ignore[reportIndexIssue]
    world_taux -= comy * fz - comz * fy
    world_tauy -= comz * fx - comx * fz
    world_tauz -= comx * fy - comy * fx

    wrench = xfrc[env, body_id]  # pyright: ignore[reportIndexIssue]
    wrench[0] += fx  # pyright: ignore[reportIndexIssue]
    wrench[1] += fy  # pyright: ignore[reportIndexIssue]
    wrench[2] += fz  # pyright: ignore[reportIndexIssue]
    wrench[3] += world_taux  # pyright: ignore[reportIndexIssue]
    wrench[4] += world_tauy  # pyright: ignore[reportIndexIssue]
    wrench[5] += world_tauz  # pyright: ignore[reportIndexIssue]
    xfrc[env, body_id] = wrench  # pyright: ignore[reportIndexIssue]


class MjwarpFloatingRootServo:
    """Host mirror plus fixed-address Torch/Warp storage for one servo."""

    def __init__(
        self,
        host: FloatingRootServo,
        *,
        device: Any,
        warp_device: Any,
        torch_view: Callable[[Any], Any],
    ) -> None:
        import torch

        self.host = host
        self.config = host.config
        self.body_name = host.body_name
        self.body_id = host.body_id
        self._target_wp = wp.zeros((host.num_envs, 7), dtype=float, device=warp_device)
        self._gains_wp = wp.zeros((host.num_envs, 4), dtype=float, device=warp_device)
        self._applied_force_wp = wp.zeros((host.num_envs, 3), dtype=float, device=warp_device)
        self._applied_torque_wp = wp.zeros((host.num_envs, 3), dtype=float, device=warp_device)
        self.target = torch_view(self._target_wp)
        self.gains = torch_view(self._gains_wp)
        self.applied_force = torch_view(self._applied_force_wp)
        self.applied_torque = torch_view(self._applied_torque_wp)
        self.target.copy_(torch.as_tensor(host.target, dtype=torch.float32, device=device))
        self.gains.copy_(torch.as_tensor(host.gains, dtype=torch.float32, device=device))
        self._random_values = torch.empty_like(self.gains)
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(
            0 if self.config.reset_randomization is None else self.config.reset_randomization.seed
        )
        self._qpos_ids = wp.array(
            np.asarray(host.qpos_indices, dtype=np.int32),
            dtype=int,
            device=warp_device,
        )
        self._qvel_ids = wp.array(
            np.asarray(host.qvel_indices, dtype=np.int32),
            dtype=int,
            device=warp_device,
        )
        self._max_force = float(
            np.inf if self.config.max_force is None else self.config.max_force
        )
        self._max_torque = float(
            np.inf if self.config.max_torque is None else self.config.max_torque
        )

    def upload_targets(self) -> None:
        import torch

        self.target.copy_(
            torch.as_tensor(self.host.target, dtype=self.target.dtype, device=self.target.device),
            non_blocking=True,
        )

    def upload_gains(self) -> None:
        import torch

        self.gains.copy_(
            torch.as_tensor(self.host.gains, dtype=self.gains.dtype, device=self.gains.device),
            non_blocking=True,
        )

    def sync_host_parameters(self) -> None:
        self.host.target[:] = self.target.detach().cpu().numpy()
        self.host.gains[:] = self.gains.detach().cpu().numpy()

    def set_target(self, rows: np.ndarray, pose: Any) -> None:
        self.sync_host_parameters()
        self.host.set_target(rows, pose)
        self.upload_targets()

    def set_gains(self, rows: np.ndarray, values: dict[str, Any]) -> None:
        self.sync_host_parameters()
        self.host.set_gains(rows, values)
        self.upload_gains()

    def randomize_host(self, rows: np.ndarray) -> None:
        if self.config.reset_randomization is None:
            return
        self.sync_host_parameters()
        self.host.randomize(rows)
        self.upload_gains()

    def randomize_device(self, rows: Any = None, reset_mask: Any = None) -> None:
        import torch

        randomization = self.config.reset_randomization
        if randomization is None:
            return
        torch.rand(
            self._random_values.shape,
            generator=self._generator,
            device=self._random_values.device,
            out=self._random_values,
        )
        for index, name in enumerate(FLOATING_ROOT_SERVO_GAINS):
            bounds = getattr(randomization, name)
            if bounds is None:
                continue
            low, high = bounds
            candidate = self._random_values[:, index] * (high - low) + low
            if rows is not None:
                self.gains[:, index].index_copy_(0, rows, candidate.index_select(0, rows))
            else:
                assert reset_mask is not None
                self.gains[:, index].copy_(
                    torch.where(reset_mask, candidate, self.gains[:, index])
                )

    def gain_batch(self) -> FloatingRootServoGainBatch:
        values = self.gains.detach().cpu().numpy()
        return FloatingRootServoGainBatch(*(values[:, index].copy() for index in range(4)))

    def wrench(self) -> FloatingRootServoWrench:
        return FloatingRootServoWrench(
            self.applied_force.detach().cpu().numpy(), self.applied_torque.detach().cpu().numpy()
        )

    def wrench_tensor(self) -> FloatingRootServoWrench:
        return FloatingRootServoWrench(self.applied_force, self.applied_torque)

    def launch(
        self,
        *,
        qpos: Any,
        qvel: Any,
        body_ipos: Any,
        xfrc: Any,
        num_envs: int,
        device: Any,
    ) -> None:
        wp.launch(
            _evaluate_servo,
            dim=num_envs,
            inputs=[
                qpos,
                qvel,
                body_ipos,
                self._qpos_ids,
                self._qvel_ids,
                self._target_wp,
                self._gains_wp,
                self._max_force,
                self._max_torque,
                self.body_id,
                self._applied_force_wp,
                self._applied_torque_wp,
                xfrc,
            ],
            device=device,
        )


def launch_floating_root_servos(
    *,
    servos: Iterable[MjwarpFloatingRootServo],
    baseline: Any,
    xfrc: Any,
    qpos: Any,
    qvel: Any,
    body_ipos: Any,
    num_envs: int,
    device: Any,
) -> None:
    """Restore the fixed baseline and add every declared servo for one substep."""
    wp.launch(
        _restore_xfrc,
        dim=(num_envs, baseline.shape[1]),
        inputs=[baseline, xfrc],
        device=device,
    )
    for servo in servos:
        servo.launch(
            qpos=qpos,
            qvel=qvel,
            body_ipos=body_ipos,
            xfrc=xfrc,
            num_envs=num_envs,
            device=device,
        )


__all__ = ["MjwarpFloatingRootServo", "launch_floating_root_servos"]
