"""Derived ``deformable:<mesh>`` / ``vertex:<mesh>:<i>`` named-sensor contract.

Every coupled adapter that implements ``get_deformable_views`` serves the same
derived sensor namespace through ``get_sensor_view`` without a private sensor
kind, so downstream named-sensor consumers are backend-neutral.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from unisim.backend.deformable import (
    DEFORMABLE_SENSOR_WIDTH,
    derived_deformable_sensor_names,
    parse_derived_deformable_sensor,
)
from unisim.backend.fake import FakeBackend


def _torch():
    return pytest.importorskip("torch")


class _CoupledFake(FakeBackend):
    """The deterministic fake backend plus two Torch nodal views."""

    backend_type = "fake_coupled"

    def __init__(self, num_envs: int = 2) -> None:
        torch = _torch()
        super().__init__(num_envs=num_envs, num_actuators=1)
        self._views = {
            "cloth": {
                "positions": torch.zeros(num_envs, 3, 3),
                "velocities": torch.zeros(num_envs, 3, 3),
            },
            "ball": {
                "positions": torch.ones(num_envs, 4, 3),
                "velocities": torch.zeros(num_envs, 4, 3),
            },
        }
        self.steps = 0

    # --- contract surface under test -------------------------------------------
    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(self._views)

    def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
        return self._views[name]

    def advance(self, dz: float) -> None:
        """Stand-in step: move the cloth and mark derived summaries stale."""
        self._views["cloth"]["positions"][..., 2] += dz
        self.steps += 1
        self._mark_derived_deformable_sensors_stale()


def test_parse_rejects_malformed_and_foreign_names():
    assert parse_derived_deformable_sensor("deformable:cloth") == ("deformable", "cloth", None)
    assert parse_derived_deformable_sensor("vertex:cloth:2") == ("vertex", "cloth", 2)
    assert parse_derived_deformable_sensor("deformable:") is None
    assert parse_derived_deformable_sensor("deformable:a:b") is None
    assert parse_derived_deformable_sensor("vertex:cloth") is None
    assert parse_derived_deformable_sensor("vertex:cloth:x") is None
    assert parse_derived_deformable_sensor("track_pos_w_pelvis") is None


def test_derived_names_follow_declaration_order_then_vertices():
    names = derived_deformable_sensor_names(("cloth", "ball"), {"cloth": 3, "ball": 4})
    assert names == (
        "deformable:cloth",
        "vertex:cloth:0",
        "vertex:cloth:1",
        "vertex:cloth:2",
        "deformable:ball",
        "vertex:ball:0",
        "vertex:ball:1",
        "vertex:ball:2",
        "vertex:ball:3",
    )


def test_summary_sensor_layout_matches_enjade_deformable_order():
    torch = _torch()
    backend = _CoupledFake()
    backend._views["cloth"]["positions"][0] = torch.tensor(
        [[0.0, 0.0, 1.0], [2.0, 0.0, 3.0], [0.0, 4.0, 5.0]]
    )
    backend._views["cloth"]["velocities"][1] = torch.full((3, 3), 0.5)
    summary = backend.get_sensor_view("deformable:cloth")
    assert summary.shape == (2, DEFORMABLE_SENSOR_WIDTH)
    assert summary.dtype == torch.float32
    # centroid, mean velocity, amin, amax per environment
    torch.testing.assert_close(summary[0, 0:3], torch.tensor([2.0 / 3, 4.0 / 3, 3.0]))
    torch.testing.assert_close(summary[0, 6:9], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(summary[0, 9:12], torch.tensor([2.0, 4.0, 5.0]))
    torch.testing.assert_close(summary[1, 3:6], torch.full((3,), 0.5))


def test_vertex_sensor_aliases_nodal_buffer_and_summary_refreshes_once_per_step():
    torch = _torch()
    backend = _CoupledFake()
    vertex = backend.get_sensor_view("vertex:cloth:1")
    assert vertex.shape == (2, 3)
    assert vertex.data_ptr() == backend._views["cloth"]["positions"][:, 1].data_ptr()
    summary = backend.get_sensor_view("deformable:cloth")
    address = summary.data_ptr()
    before = summary.clone()
    backend.advance(0.25)
    # the vertex alias reflects the new state immediately
    torch.testing.assert_close(vertex[:, 2], torch.full((2,), 0.25))
    # the stale summary is republished in place on the first read after the step
    after = backend.get_sensor_view("deformable:cloth")
    torch.testing.assert_close(after[:, 2] - before[:, 2], torch.full((2,), 0.25))
    assert after.data_ptr() == address


def test_unrelated_and_unknown_names_fall_through():
    backend = _CoupledFake()
    assert backend._derived_deformable_sensor("track_pos_w_pelvis") is None
    assert backend._derived_deformable_sensor("deformable:missing") is None
    assert backend._derived_deformable_sensor("vertex:cloth:9") is None


def test_sensor_names_and_inventory_include_derived_namespace():
    backend = _CoupledFake()
    names = backend._derived_deformable_sensor_names()
    assert names[0] == "deformable:cloth" and "vertex:ball:3" in names
    backend.get_sensor_view("deformable:ball")
    assert backend._derived_deformable_sensor_names() == names


def test_backend_without_deformables_exposes_nothing_derived():
    class _RigidOnly(_CoupledFake):
        def get_deformable_names(self) -> tuple[str, ...]:
            return ()

    rigid = _RigidOnly()
    assert rigid._derived_deformable_sensor("deformable:cloth") is None
    assert rigid._derived_deformable_sensor_names() == ()


def test_numpy_views_are_rejected_with_an_actionable_error():
    _torch()
    class _NumpyViews(_CoupledFake):
        def get_deformable_views(self, name: str, device: Any | None = None) -> Mapping[str, Any]:
            return {"positions": np.zeros((2, 3, 3)), "velocities": np.zeros((2, 3, 3))}

    numpy_backend = _NumpyViews()
    with pytest.raises(TypeError, match="positions"):
        numpy_backend.get_sensor_view("deformable:cloth")
