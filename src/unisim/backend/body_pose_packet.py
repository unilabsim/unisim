"""Shared packed selected-body pose blocks for host-bridge transfer plans.

A host-bridge backend publishes the body-pose plane inside the one packed
packet its transfer plan already carries: state fields, sensors, and the pose
block cross the host boundary together. This module compiles the block layout,
packs selected rows from an authoritative adapter read, returns the stable
device views, and owns the pose source a backend binds over such a packet.
Torch is imported lazily: the plan that owns the packet is the Torch runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from unisim.backend.base import HostBodyPoseViews, HostBridgeTransferPlan, TensorIOSpec
from unisim.backend.body_pose import BodyPoseRows
from unisim.perception.descriptors import PoseTensorView
from unisim.perception.providers import BodyPoseSource, PoseTransfer

_BODY_FIELD_WIDTHS = {"pos_w": 3, "quat_w": 4, "lin_vel_w": 3, "ang_vel_w": 3}
_BODY_FIELD_PACKET_NAMES = {
    "pos_w": "body_pos_w",
    "quat_w": "body_quat_w",
    "lin_vel_w": "body_lin_vel_w",
    "ang_vel_w": "body_ang_vel_w",
}
_STATIC_FIELDS = {"body_pos_w": "pos", "body_quat_w": "quat"}


@dataclass(frozen=True)
class BodyPosePacketBlock:
    """Compile-time layout for one pose-only selected-body request.

    ``runtime_slots`` names the body-axis slots filled from the authoritative
    adapter read on every packed read and ``static_slots`` the slots of the
    bodies physics cannot move, filled from the ``(num_envs, S, w)`` float32
    tables of ``static_rows`` keyed by packet name. A block without constant
    rows leaves the three ``None`` and every slot is a runtime slot.
    """

    body_names: tuple[str, ...]
    body_fields: tuple[str, ...]
    packet_names: tuple[str, ...]
    offsets: Mapping[str, int]
    row_width: int
    runtime_slots: np.ndarray | None = None
    static_slots: np.ndarray | None = None
    static_rows: Mapping[str, np.ndarray] | None = None


def compile_body_pose_packet_block(
    spec: TensorIOSpec,
    *,
    owner: str,
    rows: BodyPoseRows | None = None,
    num_envs: int | None = None,
) -> BodyPosePacketBlock | None:
    """Resolve the request order/widths, failing closed before hot-path work.

    ``rows`` is the backend's resolution of the same body axis into runtime
    and constant rows; it must name the bodies of ``spec`` in the same order.
    A resolution without constant rows, or no resolution at all, compiles the
    plain block every packed read fills from the adapter.
    """
    if not spec.body_names:
        if spec.body_fields:
            raise ValueError(f"{owner} body_fields require body_names")
        return None
    if not spec.body_fields:
        raise ValueError(f"{owner} body request must name at least one body field")
    offsets: dict[str, int] = {}
    cursor = 0
    for field in spec.body_fields:
        packet_name = _BODY_FIELD_PACKET_NAMES[field]
        offsets[packet_name] = cursor
        cursor += _BODY_FIELD_WIDTHS[field] * len(spec.body_names)
    if rows is not None and tuple(spec.body_names) != rows.body_names:
        raise ValueError(
            f"{owner} body pose rows must resolve the requested body order "
            f"{tuple(spec.body_names)}, got {rows.body_names}"
        )
    if rows is None or not rows.static_poses:
        return BodyPosePacketBlock(
            body_names=tuple(spec.body_names),
            body_fields=tuple(spec.body_fields),
            packet_names=tuple(_BODY_FIELD_PACKET_NAMES[field] for field in spec.body_fields),
            offsets=offsets,
            row_width=cursor,
        )
    if num_envs is None:
        raise ValueError(f"{owner} constant body pose rows require the environment count")
    static_rows = {}
    num_static = int(rows.static_slots.size)
    for field in spec.body_fields:
        packet_name = _BODY_FIELD_PACKET_NAMES[field]
        static_key = _STATIC_FIELDS.get(packet_name)
        if static_key is not None:
            static_rows[packet_name] = rows.static_rows(static_key, num_envs)
        else:
            static_rows[packet_name] = np.zeros(
                (num_envs, num_static, _BODY_FIELD_WIDTHS[field]), dtype=np.float32
            )
    return BodyPosePacketBlock(
        body_names=tuple(spec.body_names),
        body_fields=tuple(spec.body_fields),
        packet_names=tuple(_BODY_FIELD_PACKET_NAMES[field] for field in spec.body_fields),
        offsets=offsets,
        row_width=cursor,
        runtime_slots=rows.runtime_slots,
        static_slots=rows.static_slots,
        static_rows=static_rows,
    )


def validate_known_body_names(
    requested: tuple[str, ...], available: tuple[str, ...], *, owner: str
) -> None:
    """Fail closed on missing bodies after backend-owned name resolution."""
    namespace = set(available)
    missing = [name for name in requested if name not in namespace]
    if missing:
        raise KeyError(
            f"{owner} body pose blocks request bodies missing from the tracked namespace: "
            f"{missing}; available={list(available)}"
        )


def body_pose_packet_views(
    packet: Any,
    block: BodyPosePacketBlock,
    *,
    owner: str,
    offsets: Mapping[str, int] | None = None,
) -> HostBodyPoseViews:
    """Return stable E x B x 3/4 views into one contiguous packet."""
    import torch

    if not isinstance(packet, torch.Tensor):
        raise TypeError(f"{owner} packed body pose views require a Torch packet")
    count = len(block.body_names)
    resolved_offsets = block.offsets if offsets is None else offsets
    values: dict[str, Any] = {}
    for field, name in zip(block.body_fields, block.packet_names, strict=True):
        start = resolved_offsets[name]
        width = _BODY_FIELD_WIDTHS[field] * count
        values[field] = packet[:, start : start + width].reshape(
            -1, count, _BODY_FIELD_WIDTHS[field]
        )
    return HostBodyPoseViews(
        body_names=block.body_names,
        pos_w=values.get("pos_w"),
        quat_w=values.get("quat_w"),
        lin_vel_w=values.get("lin_vel_w"),
        ang_vel_w=values.get("ang_vel_w"),
    )


def pack_body_pose_packet_block(
    destination: np.ndarray,
    block: BodyPosePacketBlock,
    read_poses: Callable[[np.ndarray | None], tuple[np.ndarray, ...]],
    rows: np.ndarray | None,
    *,
    offsets: Mapping[str, int] | None = None,
) -> None:
    """Pack selected rows from an authoritative adapter pose or kinematics read.

    ``read_poses`` returns either ``(pos, quat)`` or
    ``(pos, quat, lin_vel, ang_vel)`` for the runtime rows of the block (every
    body when the block has no constant rows and only the runtime slots
    otherwise). Constant rows are copied from the compiled tables, for the
    selected rows or for the whole batch.
    """
    raw = read_poses(rows)
    if len(raw) == 2:
        positions, quaternions = raw
        sources: dict[str, np.ndarray] = {"pos_w": positions, "quat_w": quaternions}
    elif len(raw) == 4:
        positions, quaternions, lin_vels, ang_vels = raw
        sources = {
            "pos_w": positions,
            "quat_w": quaternions,
            "lin_vel_w": lin_vels,
            "ang_vel_w": ang_vels,
        }
    else:
        raise RuntimeError(
            f"authoritative body read must return 2 or 4 arrays, got {len(raw)}"
        )
    count = len(block.body_names)
    runtime_slots = block.runtime_slots
    static_slots = block.static_slots
    static_rows = block.static_rows
    if runtime_slots is not None:
        count = int(runtime_slots.size)
    resolved_offsets = block.offsets if offsets is None else offsets
    for field, name in zip(block.body_fields, block.packet_names, strict=True):
        if field not in sources:
            raise RuntimeError(f"authoritative body read did not provide required field {field!r}")
        source = np.asarray(sources[field], dtype=np.float32)
        expected = (
            (-1, count, _BODY_FIELD_WIDTHS[field])
            if rows is None
            else (np.asarray(rows).shape[0], count, _BODY_FIELD_WIDTHS[field])
        )
        source_matches = source.ndim == 3 and source.shape[1:] == expected[1:]
        if rows is not None:
            source_matches = source_matches and source.shape[0] == expected[0]
        if not source_matches:
            received = tuple(source.shape)
            raise RuntimeError(
                f"authoritative body pose source for {field} changed shape; "
                f"expected {expected if rows is not None else ('*', *expected[1:])}, got {received}"
            )
        start = resolved_offsets[name]
        width = _BODY_FIELD_WIDTHS[field] * len(block.body_names)
        if static_slots is None or runtime_slots is None or static_rows is None:
            destination[:, start : start + width] = source.reshape(source.shape[0], -1)
            continue
        # Constant rows keep their compiled values on every row; only the
        # runtime rows come from the adapter read.
        view = destination[:, start : start + width].reshape(
            destination.shape[0], len(block.body_names), _BODY_FIELD_WIDTHS[field]
        )
        table = static_rows[name]
        view[:, static_slots] = table if rows is None else np.take(table, np.asarray(rows), axis=0)
        view[:, runtime_slots] = source


class PacketBodyPoseSource(BodyPoseSource):
    """Host-bridge pose source bound over the pose block of one packed transfer plan.

    A source that owns its packet performs one public packed read per
    ``pose_view()`` call and counts the transfer in ``transfer_stats``. A
    source bound over a caller's plan never transfers: it returns the views
    of that plan's latest published packet, so a collector shares one packet
    between state, sensors, and the pose plane.
    """

    def __init__(
        self,
        plan: HostBridgeTransferPlan,
        *,
        body_names: Sequence[str],
        num_envs: int,
        device: Any,
        reads_packet: bool,
    ) -> None:
        super().__init__(body_names, num_envs=num_envs)
        if not {"pos_w", "quat_w"}.issubset(plan.spec.body_fields):
            raise NotImplementedError(
                "a body-pose plane needs both pos_w and quat_w in the packed packet; request "
                f"body_fields containing ('pos_w', 'quat_w'), got {plan.spec.body_fields}"
            )
        self._plan = plan
        self._device = device
        self._reads_packet = reads_packet
        self._reads = 0
        self._closed = False

    @property
    def device(self) -> Any:
        """Return the Torch device of the packed packet."""
        return self._device

    @property
    def transfer(self) -> PoseTransfer:
        """Return how this source publishes its view."""
        return PoseTransfer.PACKED_PACKET

    @property
    def transfer_stats(self) -> Mapping[str, int]:
        """Return the plan's transfer counters and this source's read count."""
        return {**self._plan.transfer_stats, "publication_count": self._reads}

    def pose_view(self) -> PoseTensorView:
        """Return the pose view of the latest completed physics boundary.

        A source that owns its packet performs its one public packed read
        here; a source over a caller's plan requires that plan's latest read.
        """
        self._require_open()
        if self._reads_packet:
            self._plan.read_state_sensors()
        views = self._plan.get_body_pose_views()
        self._reads += 1
        return PoseTensorView(views.body_names, views.pos_w, views.quat_w)

    def close(self) -> None:
        """Release the source; a source that owns its packet closes the plan."""
        if self._closed:
            return
        self._closed = True
        if self._reads_packet:
            self._plan.close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("body pose source is closed")


__all__ = [
    "BodyPosePacketBlock",
    "PacketBodyPoseSource",
    "body_pose_packet_views",
    "compile_body_pose_packet_block",
    "pack_body_pose_packet_block",
    "validate_known_body_names",
]
