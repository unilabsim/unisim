"""Fixed-address solver occupancy and overflow monitoring for MJWarp."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from unisim.backend.graph_capture import CaptureSafeRelease


class MjwarpCapacityError(RuntimeError):
    """Raised when MJWarp reports a solver or collision overflow."""


@wp.kernel
def _advance_check(counter: wp.array[wp.int64], interval: int, active: wp.array[int]):
    counter[0] = counter[0] + wp.int64(1)  # pyright: ignore[reportIndexIssue,reportOperatorIssue]
    due = counter[0] % wp.int64(interval) == wp.int64(0)  # pyright: ignore[reportIndexIssue,reportOperatorIssue]
    active[0] = int(due)  # pyright: ignore[reportIndexIssue]


@wp.kernel
def _clear_contacts(active: wp.array[int], nacon: wp.array[int]):
    world = wp.tid()
    if active[0]:  # pyright: ignore[reportIndexIssue,reportOperatorIssue]
        nacon[world] = 0  # pyright: ignore[reportIndexIssue]


@wp.kernel
def _snapshot_overflow(
    active: wp.array[int], current: wp.array[int], snapshot: wp.array[int]
):
    world = wp.tid()
    if active[0]:  # pyright: ignore[reportIndexIssue,reportOperatorIssue]
        snapshot[world] = snapshot[world] | current[world]  # pyright: ignore[reportIndexIssue,reportOperatorIssue]


@wp.kernel
def _count_contacts(
    active: wp.array[int],
    total: wp.array[int],
    worlds: wp.array[int],
    nacon: wp.array[int],
):
    contact = wp.tid()
    if active[0] and contact < wp.min(total[0], worlds.shape[0]):  # pyright: ignore[reportIndexIssue,reportOperatorIssue,reportCallIssue,reportArgumentType]
        world = worlds[contact]  # pyright: ignore[reportIndexIssue]
        if world >= 0 and world < nacon.shape[0]:  # pyright: ignore[reportIndexIssue,reportOperatorIssue]
            wp.atomic_add(nacon, world, 1)  # pyright: ignore[reportArgumentType]


def validate_check_interval(value: int) -> int:
    """Validate the public control-step interval; zero disables monitoring."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"mjwarp overflow_check_interval must be an integer, got {value!r}")
    normalized = int(value)
    if normalized < 0:
        raise ValueError(
            f"mjwarp overflow_check_interval must be a non-negative integer, got {value!r}"
        )
    return normalized


def _overflow_names(bits: int, overflow_type: Any) -> str:
    names = [member.name for member in overflow_type if bits & int(member.value)]
    known = int(overflow_type.ALL)
    unknown = bits & ~known
    if unknown:
        names.append(f"UNKNOWN_{unknown:#x}")
    return "|".join(names)


class SolverCapacityMonitor:
    """Own fixed storage and host scheduling for solver capacity diagnostics."""

    def __init__(
        self,
        data: Any,
        *,
        nconmax: int,
        njmax: int,
        interval: int,
    ) -> None:
        self.data = data
        self.nconmax = nconmax
        self.njmax = njmax
        self.interval = interval
        self.pending = False
        self._host_steps = 0
        self._device_steps = wp.zeros(1, dtype=wp.int64, device=data.qpos.device)
        self._active = wp.zeros(1, dtype=wp.int32, device=data.qpos.device)
        self._always = wp.ones(1, dtype=wp.int32, device=data.qpos.device)
        self.overflow = wp.zeros(data.nworld, dtype=wp.int32, device=data.qpos.device)
        self.nacon = wp.zeros(data.nworld, dtype=wp.int32, device=data.qpos.device)
        self._pinned_storage_owners: list[CaptureSafeRelease] = []
        self._overflow_storage, self._overflow_host = self._pinned(data.overflow)
        self._current_overflow_storage, self._current_overflow_host = self._pinned(data.overflow)
        self._nacon_storage, self._nacon_host = self._pinned(self.nacon)
        self._nefc_storage, self._nefc_host = self._pinned(data.nefc)
        self._total_storage, self._total_host = self._pinned(data.nacon)

    def _pinned(self, source: Any) -> tuple[Any, np.ndarray]:
        """Allocate page-locked staging whose release stays out of a capture."""
        storage = wp.empty(source.shape, dtype=source.dtype, device="cpu", pinned=True)
        self._pinned_storage_owners.append(CaptureSafeRelease(storage))
        return storage, storage.numpy()

    @property
    def enabled(self) -> bool:
        return self.interval > 0

    def note_control_step(self) -> None:
        """Mirror the device schedule at an eager or replayed host transition."""
        if not self.enabled:
            return
        self._host_steps += 1
        if self._host_steps % self.interval == 0:
            self.pending = True

    def launch_scheduled(self) -> None:
        """Record one interval-conditioned check without reading the device."""
        if not self.enabled:
            return
        wp.launch(
            _advance_check,
            1,
            inputs=[self._device_steps, self.interval, self._active],
            device=self.data.qpos.device,
        )
        wp.launch(
            _clear_contacts,
            self.data.nworld,
            inputs=[self._active, self.nacon],
            device=self.data.qpos.device,
        )
        wp.launch(
            _snapshot_overflow,
            self.data.nworld,
            inputs=[self._active, self.data.overflow, self.overflow],
            device=self.data.qpos.device,
        )
        wp.launch(
            _count_contacts,
            self.data.naconmax,
            inputs=[self._active, self.data.nacon, self.data.contact.worldid, self.nacon],
            device=self.data.qpos.device,
        )

    def launch_occupancy(self) -> None:
        """Refresh per-world contact counts unconditionally on the device."""
        wp.launch(
            _clear_contacts,
            self.data.nworld,
            inputs=[self._always, self.nacon],
            device=self.data.qpos.device,
        )
        wp.launch(
            _count_contacts,
            self.data.naconmax,
            inputs=[self._always, self.data.nacon, self.data.contact.worldid, self.nacon],
            device=self.data.qpos.device,
        )

    def download_overflow(self) -> None:
        """Stage the pending snapshot before an existing host synchronization."""
        if self.pending:
            wp.copy(self._overflow_storage, self.overflow)

    def snapshot(self) -> dict[str, Any]:
        """Synchronously return current occupancy, native overflow bits, and limits."""
        self.launch_occupancy()
        wp.copy(self._nacon_storage, self.nacon)
        wp.copy(self._nefc_storage, self.data.nefc)
        wp.copy(self._total_storage, self.data.nacon)
        wp.copy(self._current_overflow_storage, self.data.overflow)
        wp.synchronize_device()
        return {
            "nacon": self._nacon_host.copy(),
            "nefc": self._nefc_host.copy(),
            "nacon_total": int(self._total_host[0]),
            "overflow": self._current_overflow_host.copy(),
            "nconmax": self.nconmax,
            "njmax": self.njmax,
            "naconmax": self.data.naconmax,
        }

    def raise_for_overflow(self, overflow_type: Any, *, synchronized: bool = False) -> None:
        """Publish a pending check and raise detailed diagnostics for capacity bits."""
        if not self.pending:
            return
        if not synchronized:
            self.download_overflow()
            wp.synchronize_device()
        self.pending = False
        iteration_mask = int(overflow_type.ITERATIONS) | int(overflow_type.LS_ITERATIONS)
        capacity_mask = int(overflow_type.ALL) & ~iteration_mask
        capacity = self._overflow_host & capacity_mask
        failed = np.flatnonzero(capacity)
        if not failed.size:
            self.overflow.zero_()
            return

        wp.copy(self._nacon_storage, self.nacon)
        wp.copy(self._nefc_storage, self.data.nefc)
        wp.copy(self._total_storage, self.data.nacon)
        wp.synchronize_device()
        env = int(failed[0])
        bits = int(capacity[env])
        names = _overflow_names(bits, overflow_type)
        iteration_bits = int(self._overflow_host[env]) & iteration_mask
        iteration_diagnostic = ""
        if iteration_bits:
            iteration_names = _overflow_names(iteration_bits, overflow_type)
            iteration_diagnostic = f"iteration_limits={iteration_names}({iteration_bits}), "
        raise MjwarpCapacityError(
            f"mjwarp solver overflow: env={env}, overflow={names}({bits}), "
            f"{iteration_diagnostic}"
            f"nacon={int(self._nacon_host[env])}, nconmax={self.nconmax}, "
            f"nacon_total={int(self._total_host[0])}, naconmax={self.data.naconmax}, "
            f"nefc={int(self._nefc_host[env])}, njmax={self.njmax}; "
            f"{failed.size} world(s) have overflow flags"
        )


__all__ = ["MjwarpCapacityError", "SolverCapacityMonitor", "validate_check_interval"]
