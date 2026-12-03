"""CPU-only unit tests for MJWarp solver overflow classification."""

from __future__ import annotations

import importlib
import sys
from enum import IntFlag
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


class _OverflowType(IntFlag):
    BROADPHASE = 1
    NEFC = 2
    ITERATIONS = 512
    LS_ITERATIONS = 1024
    ALL = 1539


class _Zeroable:
    zeroed = False

    def zero_(self) -> None:
        self.zeroed = True


@pytest.fixture
def solver_capacity_module() -> Any:
    def copy(destination: np.ndarray, source: np.ndarray) -> None:
        destination[...] = source

    fake_warp = SimpleNamespace(
        kernel=lambda function: function,
        copy=copy,
        synchronize_device=lambda: None,
    )
    module_name = "unisim.backend.mjwarp.solver_capacity"
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "warp", fake_warp)
        patch.delitem(sys.modules, module_name, raising=False)
        yield importlib.import_module(module_name)


def _monitor(module: Any, overflow: list[int]) -> Any:
    monitor = module.SolverCapacityMonitor.__new__(module.SolverCapacityMonitor)
    monitor.pending = True
    monitor.nconmax = 16
    monitor.njmax = 64
    monitor.overflow = _Zeroable()
    monitor._overflow_host = np.array(overflow, dtype=np.int32)
    monitor.nacon = np.array([3, 1], dtype=np.int32)
    monitor.data = SimpleNamespace(
        nacon=np.array([4], dtype=np.int32),
        nefc=np.array([5, 2], dtype=np.int32),
        overflow=np.array(overflow, dtype=np.int32),
        naconmax=32,
    )
    for name, source in (
        ("nacon", monitor.nacon),
        ("nefc", monitor.data.nefc),
        ("total", monitor.data.nacon),
        ("current_overflow", monitor.data.overflow),
    ):
        storage = np.zeros_like(source)
        setattr(monitor, f"_{name}_storage", storage)
        setattr(monitor, f"_{name}_host", storage)
    monitor.launch_occupancy = lambda: None
    return monitor


@pytest.mark.parametrize(
    "bits",
    [_OverflowType.ITERATIONS, _OverflowType.LS_ITERATIONS, 1536],
)
def test_iteration_limits_do_not_raise(solver_capacity_module: Any, bits: int) -> None:
    monitor = _monitor(solver_capacity_module, [bits, 0])

    monitor.raise_for_overflow(_OverflowType, synchronized=True)

    assert not monitor.pending
    assert monitor.overflow.zeroed


def test_capacity_overflow_keeps_detailed_error(solver_capacity_module: Any) -> None:
    monitor = _monitor(solver_capacity_module, [514, 1536])

    with pytest.raises(solver_capacity_module.MjwarpCapacityError) as caught:
        monitor.raise_for_overflow(_OverflowType, synchronized=True)

    assert str(caught.value) == (
        "mjwarp solver overflow: env=0, overflow=NEFC(2), iteration_limits=ITERATIONS(512), "
        "nacon=3, nconmax=16, nacon_total=4, naconmax=32, nefc=5, njmax=64; "
        "1 world(s) have overflow flags"
    )


def test_capacity_only_error_text_is_unchanged(solver_capacity_module: Any) -> None:
    monitor = _monitor(solver_capacity_module, [2, 0])

    with pytest.raises(solver_capacity_module.MjwarpCapacityError) as caught:
        monitor.raise_for_overflow(_OverflowType, synchronized=True)

    assert str(caught.value) == (
        "mjwarp solver overflow: env=0, overflow=NEFC(2), "
        "nacon=3, nconmax=16, nacon_total=4, naconmax=32, nefc=5, njmax=64; "
        "1 world(s) have overflow flags"
    )


def test_snapshot_exposes_current_overflow_without_replacing_pending_bits(
    solver_capacity_module: Any,
) -> None:
    monitor = _monitor(solver_capacity_module, [512, 1024])
    monitor._overflow_host[:] = [2, 0]

    snapshot = monitor.snapshot()

    np.testing.assert_array_equal(snapshot["overflow"], [512, 1024])
    np.testing.assert_array_equal(monitor._overflow_host, [2, 0])
    assert monitor.pending
