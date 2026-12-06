from __future__ import annotations

from typing import Any

import numpy as np


def mujoco_servo_actuator_masks(
    model: Any, *, fixed_gain: int, affine_bias: int
) -> tuple[np.ndarray, np.ndarray]:
    gain = np.asarray(model.actuator_gainprm)
    bias = np.asarray(model.actuator_biasprm)
    fixed_affine = (np.asarray(model.actuator_gaintype) == fixed_gain) & (
        np.asarray(model.actuator_biastype) == affine_bias
    )
    position = fixed_affine & (gain[:, 0] != 0.0) & (bias[:, 1] == -gain[:, 0])
    velocity = (
        fixed_affine
        & (gain[:, 0] != 0.0)
        & (bias[:, 0] == 0.0)
        & (bias[:, 1] == 0.0)
        & (bias[:, 2] == -gain[:, 0])
    )
    return position, velocity


def resolve_actuator_gain_target_mask(
    term: str,
    selection: np.ndarray | None,
    *,
    position: np.ndarray,
    velocity: np.ndarray,
) -> np.ndarray:
    if term == "kp":
        supported = position
        supported_name = "position"
    elif term == "kd":
        supported = position | velocity
        supported_name = "position or velocity"
    else:
        raise ValueError(f"unknown actuator gain term {term!r}")
    if selection is None:
        return supported.copy()
    mask = np.asarray(selection)
    if mask.shape != supported.shape:
        raise ValueError(
            f"{term}_mask must have shape {supported.shape}, got {mask.shape}"
        )
    if mask.dtype != np.bool_:
        raise TypeError(f"{term}_mask must be a boolean array")
    invalid = np.flatnonzero(mask & ~supported)
    if invalid.size:
        shown = ", ".join(str(int(index)) for index in invalid[:8])
        suffix = "" if invalid.size <= 8 else f", ... ({invalid.size} total)"
        raise ValueError(
            f"reset {term} explicitly selects actuators that are not {supported_name} "
            f"servos: {shown}{suffix}"
        )
    return mask.copy()
