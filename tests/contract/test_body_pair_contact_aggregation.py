"""Normalized body-pair contact records aggregate deterministically."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.backend.base import _aggregate_body_pair_contact_records


def _records(order: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    records = np.zeros((1, 3, 13), dtype=np.float64)
    records[0, :2, 0:3] = (2.0, 3.0, 4.0)
    records[0, :2, 3] = 0.1
    records[0, :2, 4:7] = ((1.0, 0.0, 0.0), (3.0, 0.0, 0.0))
    records[0, :2, 7:10] = (0.0, 0.0, 1.0)
    records[0, :2, 10:13] = (1.0, 0.0, 0.0)
    records[0, :2] = records[0, list(order)]
    return np.asarray((2.0,)), records


def test_pair_position_is_surface_witness_mean_and_order_independent() -> None:
    first = _aggregate_body_pair_contact_records(
        *_records((0, 1)),
        3,
        sensor_name="pair",
    )
    second = _aggregate_body_pair_contact_records(
        *_records((1, 0)),
        3,
        sensor_name="pair",
    )

    active, count, position, force = first
    np.testing.assert_array_equal(active, [True])
    np.testing.assert_array_equal(count, [2])
    np.testing.assert_allclose(position, [[2.0, 0.0, -0.05]])
    np.testing.assert_allclose(force, [[-6.0, -8.0, -4.0]])
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)


def test_inactive_pair_records_publish_zero_location_and_force() -> None:
    result = _aggregate_body_pair_contact_records(
        np.zeros(2, dtype=np.float64),
        np.zeros((2, 3, 13), dtype=np.float64),
        3,
        sensor_name="pair",
    )

    active, count, position, force = result
    np.testing.assert_array_equal(active, [False, False])
    np.testing.assert_array_equal(count, [0, 0])
    np.testing.assert_array_equal(position, np.zeros((2, 3), dtype=np.float32))
    np.testing.assert_array_equal(force, np.zeros((2, 3), dtype=np.float32))


def test_contact_overflow_fails_instead_of_publishing_partial_aggregate() -> None:
    with pytest.raises(RuntimeError, match="exceeding its configured num=2"):
        _aggregate_body_pair_contact_records(
            np.asarray((3.0,)),
            np.zeros((1, 2, 13), dtype=np.float64),
            2,
            sensor_name="pair",
        )
