"""Layout tests for MotrixSim packed tensor I/O."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from unisim.backend.motrix.tensor import _field_widths, set_state_tensor, set_state_tensor_mask
from unisim.dr.types import TensorResetRandomizationPayload


class _NativeStateBackend:
    _portable_mode = False
    _whole_model_variant_mode = False
    num_actuators = 3
    _model = SimpleNamespace(num_dof_pos=9, num_dof_vel=8)

    def _host_get_state(self, fields: tuple[str, ...] | str | None) -> dict[str, np.ndarray]:
        raise AssertionError("single-MJCF widths must not require a state read")


def test_field_widths_follow_single_mjcf_native_dimensions() -> None:
    assert _field_widths(_NativeStateBackend()) == {  # type: ignore[arg-type]
        "qpos": 9,
        "qvel": 8,
        "ctrl": 3,
    }


@pytest.mark.parametrize("entry", ["selected", "mask"])
@pytest.mark.parametrize("payload_kind", ["kp", "kd", "mask-only"])
def test_tensor_reset_rejects_actuator_masks_before_host_writes(
    entry: str,
    payload_kind: str,
) -> None:
    torch = pytest.importorskip("torch")
    writes = []

    def record_write(*args):
        writes.append(args)
        return {}

    backend = SimpleNamespace(
        _closed=False,
        _portable_mode=False,
        _whole_model_variant_mode=False,
        _model=SimpleNamespace(num_dof_pos=1, num_dof_vel=1),
        _host_bridge_plans=set(),
        _host_set_state=record_write,
        num_envs=2,
        num_actuators=1,
    )
    term = "kd" if payload_kind == "kd" else "kp"
    fields = {f"{term}_mask": torch.ones(1, dtype=torch.bool)}
    if payload_kind != "mask-only":
        row_count = 1 if entry == "selected" else 2
        fields[term] = torch.ones((row_count, 1), dtype=torch.float32)
    payload = TensorResetRandomizationPayload(**fields)

    with pytest.raises(ValueError, match=f"{term}_mask.*not supported"):
        if entry == "selected":
            set_state_tensor(
                backend,
                torch.tensor([1], dtype=torch.int64),
                torch.zeros((1, 1), dtype=torch.float32),
                torch.zeros((1, 1), dtype=torch.float32),
                payload,
            )
        else:
            set_state_tensor_mask(
                backend,
                torch.tensor([False, True]),
                torch.zeros((2, 1), dtype=torch.float32),
                torch.zeros((2, 1), dtype=torch.float32),
                payload,
            )
    assert writes == []
