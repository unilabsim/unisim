"""The Torch tensor profile shared by UniSim contracts.

Backends, ray casters, and batch renderers all declare which Torch devices
they accept and who owns stream and event ordering. The device-label grammar
and the rules that tie such a declaration together live here once. The module
never imports Torch, so SDK-free capability consumers can use it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_TENSOR_DEVICE_LABEL = re.compile(r"^(cpu|cuda)(?::([0-9]+))?$")


def tensor_device_parts(label: str) -> tuple[str, int | None]:
    """Split one Torch device label into its family and optional CUDA index."""
    if not isinstance(label, str):
        raise ValueError(f"Torch device label must be a string, got {label!r}")
    match = _TENSOR_DEVICE_LABEL.fullmatch(label.strip())
    if match is None or match.group(1) == "cpu" and match.group(2) is not None:
        raise ValueError(
            f"Torch device label must be 'cpu', 'cuda', or 'cuda:<index>'; got {label!r}"
        )
    family, raw_index = match.groups()
    return family, int(raw_index) if raw_index is not None else None


def require_device_declarations(subject: str, torch_devices: Sequence[str]) -> None:
    """Fail closed on duplicate or malformed declared Torch devices."""
    if len(set(torch_devices)) != len(torch_devices):
        raise ValueError(f"{subject} Torch devices must be unique: {torch_devices}")
    for device in torch_devices:
        try:
            tensor_device_parts(device)
        except ValueError as error:
            raise ValueError(
                f"invalid {subject} Torch device label: {device!r} ({error})"
            ) from error


def require_plugin_tensor_profile(
    subject: str,
    *,
    tensor_pose_sync: bool,
    operation_flag: bool,
    profile: str,
    device_output: bool,
    torch_devices: Sequence[str],
    stream_event_ownership: str | None,
    cuda_graph: bool = False,
    pose_sync: bool | None = None,
) -> None:
    """Enforce the tensor-profile rules shared by plugin capability declarations.

    A tensor pose transport is a transport profile of the same pose lifecycle.
    Device output needs the complete tensor profile and caller-owned stream
    ordering, Torch devices are declared exactly when there is device output,
    and CUDA graph capture needs device output.
    """
    if pose_sync is not None and tensor_pose_sync and not pose_sync:
        raise ValueError(
            "supports_tensor_pose_sync requires supports_pose_sync; tensor "
            "pose sync is a transport profile of the same pose lifecycle"
        )
    if cuda_graph and not device_output:
        raise ValueError("supports_cuda_graph requires supports_device_output")
    if device_output and not (tensor_pose_sync and operation_flag):
        raise ValueError(f"supports_device_output requires the complete tensor {profile} profile")
    if bool(torch_devices) != device_output:
        raise ValueError("torch_devices must be declared if and only if device output is declared")
    if stream_event_ownership not in (None, "caller"):
        raise ValueError(f"{subject} stream_event_ownership must be 'caller' or None")
    if device_output and stream_event_ownership is None:
        raise ValueError("device output requires caller stream_event_ownership")
    require_device_declarations(subject, torch_devices)
