"""Cold-path floating-root resolution shared by MuJoCo-family adapters."""

from __future__ import annotations

from typing import Any

import numpy as np


def resolve_floating_root_servo_layout(
    backend: Any, body_name: str, qpos: np.ndarray
) -> tuple[int, tuple[int, ...], tuple[int, ...], np.ndarray]:
    """Resolve public root columns and the body receiving the servo wrench."""
    body_id = int(backend.get_body_id(body_name))
    wrench_body_id = body_id
    try:
        layout = backend.get_root_state_layout(body_name)
        qpos_indices = tuple(layout.qpos_indices)
        qvel_indices = tuple(layout.qvel_indices)
        entity_layout = getattr(backend, "_entity_layout", None)
        if entity_layout is not None:
            entity_name, separator, local_name = body_name.partition("/")
            if separator:
                entity = entity_layout.get_entity(entity_name)
                if local_name == entity.root_body and entity.root_joints:
                    terminal = entity.root_joints[-1]
                    wrench_body_id = int(
                        backend.get_body_id(f"{entity_name}/{terminal.body_name}")
                    )
    except (NotImplementedError, ValueError):
        from unisim.mjcf_compiler import _composite_floating_base_joints

        model = getattr(backend, "_model", None)
        if model is None:
            model = backend._cpu_model
        joints = _composite_floating_base_joints(model, body_id)
        if not isinstance(joints, tuple):
            raise NotImplementedError(
                f"body {body_name!r} is not a free root or a canonical three-slide-plus-ball root"
            ) from None
        qpos_indices = tuple(int(model.jnt_qposadr[joint]) for joint in joints[:3]) + tuple(
            range(int(model.jnt_qposadr[joints[3]]), int(model.jnt_qposadr[joints[3]]) + 4)
        )
        qvel_indices = tuple(int(model.jnt_dofadr[joint]) for joint in joints[:3]) + tuple(
            range(int(model.jnt_dofadr[joints[3]]), int(model.jnt_dofadr[joints[3]]) + 3)
        )
        wrench_body_id = int(model.jnt_bodyid[joints[3]])
    initial_pose = np.asarray(qpos[:, qpos_indices]).copy()
    return wrench_body_id, qpos_indices, qvel_indices, initial_pose


__all__ = ["resolve_floating_root_servo_layout"]
