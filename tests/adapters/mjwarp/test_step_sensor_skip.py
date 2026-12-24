"""DisableBit.SENSOR shallow-model dispatch for skipping intermediate MJWarp sensors."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from unisim import MjwarpBackend


def _dispatch_shell(
    *, graphs: bool, skip_intermediate_sensors: bool
) -> tuple[MjwarpBackend, list[Any], list[Any]]:
    backend = MjwarpBackend.__new__(MjwarpBackend)
    backend._cuda_graph_enabled = graphs
    backend._external_capture = None
    backend._skip_intermediate_sensors = skip_intermediate_sensors
    backend._step_graph = object()
    backend._step_skip_sensor_graph = object()
    backend._device_model = object()
    backend._device_model_nosens = object()
    backend._device_data = object()
    backend._floating_root_servos = {}
    backend._physics_step_tensor_views = ()
    backend._contact_record_guard = None
    backend._contact_wrench_views = None
    step_models: list[Any] = []
    graph_launches: list[Any] = []

    def step(model: object, data: object) -> None:
        assert data is backend._device_data
        step_models.append(model)

    backend._mujoco_warp = SimpleNamespace(step=step)
    backend._warp = SimpleNamespace(capture_launch=graph_launches.append)
    return backend, step_models, graph_launches


def test_eager_steps_skip_sensors_only_before_the_final_substep() -> None:
    backend, step_models, graph_launches = _dispatch_shell(
        graphs=False, skip_intermediate_sensors=True
    )

    backend._execute_device_steps(4)

    assert step_models == [backend._device_model_nosens] * 3 + [backend._device_model]
    assert graph_launches == []


def test_graph_steps_replay_the_sensor_free_graph_only_before_the_final_substep() -> None:
    backend, step_models, graph_launches = _dispatch_shell(
        graphs=True, skip_intermediate_sensors=True
    )

    backend._execute_device_steps(4)

    assert step_models == []
    assert graph_launches == [backend._step_skip_sensor_graph] * 3 + [backend._step_graph]


def test_external_capture_records_eager_sensor_free_steps() -> None:
    backend, step_models, graph_launches = _dispatch_shell(
        graphs=True, skip_intermediate_sensors=True
    )
    backend._external_capture = SimpleNamespace()

    backend._execute_device_steps(3)

    assert step_models == [backend._device_model_nosens] * 2 + [backend._device_model]
    assert graph_launches == []


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graph"])
def test_disabling_intermediate_sensor_skip_preserves_full_sensor_dispatch(graphs: bool) -> None:
    backend, step_models, graph_launches = _dispatch_shell(
        graphs=graphs, skip_intermediate_sensors=False
    )

    backend._execute_device_steps(3)

    expected_steps = [] if graphs else [backend._device_model] * 3
    expected_launches = [backend._step_graph] * 3 if graphs else []
    assert step_models == expected_steps
    assert graph_launches == expected_launches


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graph"])
def test_single_substep_always_retains_the_full_sensor_pass(graphs: bool) -> None:
    backend, step_models, graph_launches = _dispatch_shell(
        graphs=graphs, skip_intermediate_sensors=True
    )

    backend._execute_device_steps(1)

    expected_steps = [] if graphs else [backend._device_model]
    expected_launches = [backend._step_graph] if graphs else []
    assert step_models == expected_steps
    assert graph_launches == expected_launches


class _Capture:
    def __init__(self) -> None:
        self.graph = object()

    def __enter__(self) -> _Capture:
        return self

    def __exit__(self, *args: object) -> None:
        pass


def _capture_shell(skip_intermediate_sensors: bool) -> tuple[MjwarpBackend, list[Any]]:
    backend = MjwarpBackend.__new__(MjwarpBackend)
    backend._enable_internal_cuda_graphs = True
    backend._skip_intermediate_sensors = skip_intermediate_sensors
    backend._device_model = object()
    backend._device_model_nosens = object()
    backend._device_data = object()
    backend._reset_mask_device = object()
    backend._any_reset_flag = None
    backend._masked_set_const = None
    backend._floating_root_servos = {}
    backend._contact_wrench_views = None
    backend._tracked_body_names = ()
    backend._launch_final_state_refresh = lambda: None
    backend._launch_tracked_body_extract = lambda *, mask=None: None
    step_models: list[Any] = []

    def step(model: object, data: object) -> None:
        step_models.append(model)

    backend._mujoco_warp = SimpleNamespace(
        step=step,
        forward=lambda model, data: None,
        reset_data=lambda model, data, reset: None,
    )
    backend._warp = SimpleNamespace(
        ScopedDevice=lambda device: nullcontext(),
        ScopedCapture=_Capture,
    )
    return backend, step_models


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_graph_initialization_captures_sensor_free_variant_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    backend, step_models = _capture_shell(enabled)
    monkeypatch.setattr(
        "unisim.backend.mjwarp.backend._cuda_graph_eligibility",
        lambda warp, device: (True, None),
    )

    backend._initialize_cuda_graphs(object())

    expected_models = (
        [backend._device_model, backend._device_model_nosens]
        if enabled
        else [backend._device_model]
    )
    assert step_models == expected_models
    assert backend._cuda_graph_enabled
    assert backend._step_graph is not None
    assert (backend._step_skip_sensor_graph is not None) is enabled
    if enabled:
        assert backend._step_skip_sensor_graph is not backend._step_graph
