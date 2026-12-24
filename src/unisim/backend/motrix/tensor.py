"""Persistent packed tensor transfers for the MotrixSim CPU host bridge."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from unisim.backend.base import (
    HostBodyPoseViews,
    HostBridgeTransferPlan,
    SelectedResetPublication,
    TensorDataPlane,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    TensorProcessTopology,
    torch_device_matches,
)
from unisim.backend.body_pose_packet import (
    _BODY_FIELD_WIDTHS,
    body_pose_packet_views,
    compile_body_pose_packet_block,
    pack_body_pose_packet_block,
    validate_known_body_names,
)
from unisim.dr.types import TensorResetRandomizationPayload, validate_tensor_reset_payload

if TYPE_CHECKING:
    import torch

    from .backend import MotrixBackend
    from .scene import _MotrixJointActuatorForceSource

_STREAM_OWNERSHIP = "caller-stream-per-packed-boundary; stream synchronized at CPU bridge"
_SUPPORTED_STATE_FIELDS = frozenset({"qpos", "qvel", "ctrl"})
_BODY_VIEW_WIDTHS = {
    "track_pos_w_": 3,
    "track_quat_w_": 4,
    "track_linvel_w_": 3,
    "track_angvel_w_": 3,
}


def tensor_capabilities(backend: MotrixBackend) -> TensorLifecycleCapabilities:
    """Return the deliberately narrow MotrixSim tensor capability matrix."""
    from unisim.backend.packed_reset import PACKED_RESET_MODEL_FIELDS

    reset_terms = backend.get_dr_capabilities().supported_reset_terms
    packed_fields = frozenset(reset_terms & PACKED_RESET_MODEL_FIELDS)
    return TensorLifecycleCapabilities(
        execution=TensorExecution.HOST_BRIDGE,
        state_views=True,
        state_fields=_SUPPORTED_STATE_FIELDS,
        sensor_views=True,
        batched_body_pair_contacts=True,
        stepping=True,
        generalized_force_injection=backend._supports_generalized_force_injection,
        selected_reset=True,
        reset_randomization=bool(reset_terms),
        device_reset_randomization=bool(packed_fields),
        packed_reset=bool(packed_fields),
        packed_reset_fields=packed_fields,
        packed_reset_mocap=False,
        fixed_variants=backend._portable_variant_assignment is not None,
        host_pre_step_control=False,
        packed_host_bridge=True,
        process_topology=TensorProcessTopology.IN_PROCESS,
        data_plane=TensorDataPlane.HOST_BRIDGE,
        stream_event_ownership=_STREAM_OWNERSHIP,
        torch_devices=("cpu", "cuda"),
        selected_reset_publication=SelectedResetPublication.AUTHORITATIVE_VIEWS,
        mask_selected_reset=True,
    )


def require_motrix_tensor_runtime(
    backend: MotrixBackend, *, require_callback_free: bool = False
) -> None:
    """Validate the intentionally narrow MotrixSim tensor profile."""
    if backend._closed:
        raise RuntimeError("MotrixSim tensor I/O requires an open backend")
    if backend._portable_mode or getattr(backend, "_whole_model_variant_mode", False):
        backend._require_portable_healthy("tensor I/O")
    if require_callback_free and backend._pre_step_control_fn is not None:
        raise NotImplementedError(
            "MotrixSim tensor stepping does not support host pre-step control callbacks"
        )


def _field_widths(backend: MotrixBackend) -> dict[str, int]:
    if backend._portable_mode:
        layout = backend.get_scene_layout()
        return {"qpos": int(layout.nq), "qvel": int(layout.nv), "ctrl": int(backend.num_actuators)}
    if not getattr(backend, "_whole_model_variant_mode", False):
        return {
            "qpos": int(backend._model.num_dof_pos),
            "qvel": int(backend._model.num_dof_vel),
            "ctrl": int(backend.num_actuators),
        }
    public_state = _canonical_states(backend, ("qpos", "qvel"))
    return {
        "qpos": int(np.asarray(public_state["qpos"]).shape[1]),
        "qvel": int(np.asarray(public_state["qvel"]).shape[1]),
        "ctrl": int(backend.num_actuators),
    }


def _current_controls(backend: MotrixBackend, rows: np.ndarray | None = None) -> np.ndarray:
    if backend._portable_mode or getattr(backend, "_whole_model_variant_mode", False):
        values = backend._portable_current_controls()
    else:
        values = np.asarray(backend._data.actuator_ctrls)
    expected = (backend.num_envs, backend.num_actuators)
    values = np.asarray(values, dtype=np.float32).reshape(expected)
    if rows is not None:
        values = values[np.asarray(rows, dtype=np.intp)]
    return np.ascontiguousarray(values)


def _canonical_states(backend: MotrixBackend, fields: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return full public tensor state, including portable composed entities."""

    if getattr(backend, "_whole_model_variant_mode", False):
        return backend._whole_model_state(fields)
    if backend._portable_mode:
        values: dict[str, np.ndarray] = {}
        if "qpos" in fields:
            values["qpos"] = backend._portable_state_qpos()
        if "qvel" in fields:
            values["qvel"] = backend._portable_state_qvel()
        return values
    return dict(backend._host_get_state(fields))


def _normalize_device(value: Any | None, *, label: str = "tensor I/O") -> Any:
    import torch

    target = torch.device(value) if value is not None else torch.device("cpu")
    if target.type not in {"cpu", "cuda"}:
        raise ValueError(f"MotrixSim {label} device must be CPU or CUDA, got {target}")
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA MotrixSim {label} requested but CUDA is unavailable")
        if target.index is None:
            target = torch.device("cuda", index=torch.cuda.current_device())
    return target


def _synchronize_device(tensor: Any) -> None:
    import torch

    if tensor.device.type == "cuda":
        torch.cuda.current_stream(tensor.device).synchronize()


def _validate_reset_rows(rows: np.ndarray, num_envs: int, owner: str) -> None:
    """Perform the one bounded host check required after reset D2H."""

    unique_rows = np.unique(rows)
    if rows.size != unique_rows.size:
        raise ValueError(f"{owner} tensor reset env_indices must contain unique values")
    if rows.size and (unique_rows[0] < 0 or unique_rows[-1] >= num_envs):
        raise ValueError(f"{owner} tensor reset env_indices must be in [0, {num_envs})")


@dataclass(frozen=True)
class _ResolvedSensorNames:
    """Split native sensors, aggregate sensors and public body-state sensor aliases."""

    physical_widths: dict[str, int]
    body_names: tuple[str, ...]
    body_ids: np.ndarray
    body_slots: dict[str, tuple[int, str]]
    # ``<jointactuatorfrc>`` aggregates keep their public names and widths among
    # the physical sensors. Their native source sensors join the one batched
    # read, whose order is ``read_order``: public native sensors, then source
    # sensors.
    aggregate_sources: dict[str, tuple[_MotrixJointActuatorForceSource, ...]] = field(
        default_factory=dict
    )
    read_order: tuple[str, ...] = ()
    internal_widths: dict[str, int] = field(default_factory=dict)


def _resolve_sensor_names(
    backend: MotrixBackend, sensor_names: tuple[str, ...]
) -> _ResolvedSensorNames:
    """Resolve native sensors and canonical world-frame body sensor views.

    Motion-tracking consumers request stable public names such as
    ``track_pos_w_pelvis``. Motrix exposes those quantities through its public
    fused body-state API rather than native frame sensors, so the packed plan
    projects them into the same packet without exposing body-array conventions
    to task code.

    A ``<jointactuatorfrc>`` aggregate is not a native sensor. Its actuator
    source sensors are added to the one batched read so the aggregate can be
    summed from that batch's columns.
    """

    aggregates = getattr(backend, "_joint_actuator_force_sensors", {})
    physical: list[str] = []
    physical_widths: dict[str, int] = {}
    aggregate_sources: dict[str, tuple[_MotrixJointActuatorForceSource, ...]] = {}
    body_names: list[str] = []
    body_name_indices: dict[str, int] = {}
    body_slots: dict[str, tuple[int, str]] = {}
    for name in sensor_names:
        match = next(
            (
                (prefix, name[len(prefix) :])
                for prefix in _BODY_VIEW_WIDTHS
                if name.startswith(prefix)
            ),
            None,
        )
        if match is None:
            source = np.asarray(backend._host_read_sensor(name), dtype=np.float32)
            physical_widths[name] = int(source.reshape(backend.num_envs, -1).shape[1])
            physical.append(name)
            if name in aggregates:
                aggregate_sources[name] = aggregates[name]
            continue
        prefix, body_name = match
        if not body_name:
            raise KeyError(f"MotrixSim body sensor {name!r} has an empty body name")
        index = body_name_indices.get(body_name)
        if index is None:
            index = len(body_names)
            body_name_indices[body_name] = index
            body_names.append(body_name)
        body_slots[name] = (index, prefix)
    body_ids = (
        backend.get_body_ids(tuple(body_names)) if body_names else np.empty((0,), dtype=np.intp)
    )
    public = set(physical)
    internal_names = tuple(
        name
        for name in dict.fromkeys(
            source.sensor_name for sources in aggregate_sources.values() for source in sources
        )
        if name not in public
    )
    internal_widths = {
        name: int(
            np.asarray(backend._host_read_sensor(name), dtype=np.float32)
            .reshape(backend.num_envs, -1)
            .shape[1]
        )
        for name in internal_names
    }
    return _ResolvedSensorNames(
        physical_widths=physical_widths,
        body_names=tuple(body_names),
        body_ids=body_ids,
        body_slots=body_slots,
        aggregate_sources=aggregate_sources,
        read_order=tuple(name for name in physical if name not in aggregate_sources)
        + internal_names,
        internal_widths=internal_widths,
    )


def _sensor_width(resolved: _ResolvedSensorNames, name: str) -> int:
    """Return the native column width of one name in the batched read order."""
    width = resolved.physical_widths.get(name)
    if width is None:
        width = resolved.internal_widths[name]
    return width


def _batched_sensor_views(
    resolved: _ResolvedSensorNames, values: np.ndarray
) -> dict[str, np.ndarray]:
    """Split one batched sensor block into column views, adding aggregate views.

    ``values`` is the backend's block for ``resolved.read_order``. Native
    sensors are plain column views; each aggregate is summed from its source
    columns. Aggregates with one unit-width source, the usual
    one-actuator-per-joint case, share one vectorized gather-multiply.
    """

    views: dict[str, np.ndarray] = {}
    starts: dict[str, int] = {}
    cursor = 0
    for name in resolved.read_order:
        width = _sensor_width(resolved, name)
        starts[name] = cursor
        views[name] = values[:, cursor : cursor + width]
        cursor += width
    single: list[tuple[str, _MotrixJointActuatorForceSource]] = []
    for name, sources in resolved.aggregate_sources.items():
        if (
            len(sources) == 1
            and resolved.physical_widths[name] == 1
            and _sensor_width(resolved, sources[0].sensor_name) == 1
        ):
            single.append((name, sources[0]))
            continue
        first, *rest = sources
        total = views[first.sensor_name] * first.gear
        for source in rest:
            np.add(total, views[source.sensor_name] * source.gear, out=total)
        views[name] = total
    if single:
        columns = np.asarray([starts[source.sensor_name] for _, source in single], dtype=np.intp)
        gears = np.asarray([source.gear for _, source in single], dtype=values.dtype)
        block = values[:, columns]
        block *= gears
        for index, (name, _) in enumerate(single):
            views[name] = block[:, index : index + 1]
    return views


def _read_sensor_sources(
    backend: MotrixBackend,
    sensor_names: tuple[str, ...],
    resolved: _ResolvedSensorNames,
) -> dict[str, np.ndarray]:
    """Read native sensors and requested body views on the CPU side."""

    sources: dict[str, np.ndarray] = {}
    if resolved.body_names:
        positions, quaternions, linear_velocities, angular_velocities = (
            backend._host_get_body_state_w(resolved.body_ids)
        )
        arrays_by_prefix = {
            "track_pos_w_": positions,
            "track_quat_w_": quaternions,
            "track_linvel_w_": linear_velocities,
            "track_angvel_w_": angular_velocities,
        }
        for name, (body_index, prefix) in resolved.body_slots.items():
            sources[name] = np.asarray(arrays_by_prefix[prefix][:, body_index, :], dtype=np.float32)
    if resolved.read_order:
        # One batched backend read; aggregates are column sums of this block.
        values = np.asarray(
            backend._host_read_sensor_batch(resolved.read_order), dtype=np.float32
        ).reshape(backend.num_envs, -1)
        sources.update(_batched_sensor_views(resolved, values))
    return sources


def _read_selected_sensor_sources(
    backend: MotrixBackend,
    sensor_names: tuple[str, ...],
    resolved: _ResolvedSensorNames,
    rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Read selected rows directly without full-batch body-state allocation.

    Native sensors already expose a public row-local reader. World-frame body
    views use MotrixSim's fused selected-link state read for positions and
    rotations, while velocities index the backend's authoritative full-batch
    velocity cache (link velocities are not exposed row-locally). Unlike the
    full read path, this never gathers state for every environment.
    """

    selected_rows = np.asarray(rows, dtype=np.intp)
    sources: dict[str, np.ndarray] = {}
    if resolved.body_names:
        count = int(selected_rows.shape[0])
        positions = np.empty((count, len(resolved.body_names), 3), dtype=np.float32)
        quaternions = np.empty((count, len(resolved.body_names), 4), dtype=np.float32)
        if count:
            velocities = np.empty_like(positions)
            angular_velocities = np.empty_like(positions)
            backend.copy_body_state_w_rows(
                selected_rows,
                resolved.body_ids,
                positions,
                quaternions,
                velocities,
                angular_velocities,
            )
        else:
            velocities = np.empty_like(positions)
            angular_velocities = np.empty_like(positions)
        arrays_by_prefix = {
            "track_pos_w_": positions,
            "track_quat_w_": quaternions,
            "track_linvel_w_": velocities,
            "track_angvel_w_": angular_velocities,
        }
        for name, (body_index, prefix) in resolved.body_slots.items():
            sources[name] = np.asarray(arrays_by_prefix[prefix][:, body_index, :], dtype=np.float32)
    if resolved.read_order:
        # One batched selected-row read; aggregates are column sums of this block.
        values = np.asarray(
            backend._host_read_sensor_rows_batch(resolved.read_order, selected_rows),
            dtype=np.float32,
        ).reshape(int(selected_rows.shape[0]), -1)
        sources.update(_batched_sensor_views(resolved, values))
    del sensor_names
    return sources


def _read_selected_states(
    backend: MotrixBackend, fields: tuple[str, ...], rows: np.ndarray
) -> dict[str, np.ndarray]:
    """Read only selected canonical public state rows."""

    selected_rows = np.asarray(rows, dtype=np.intp)
    if getattr(backend, "_whole_model_variant_mode", False):
        return backend._whole_model_state(fields, selected_rows)
    if backend._portable_mode:
        values = _canonical_states(backend, fields)
        return {name: np.asarray(values[name])[selected_rows] for name in fields}

    output: dict[str, np.ndarray] = {}
    if "qpos" in fields:
        output["qpos"] = backend._motrix_qpos_to_mujoco(
            np.asarray(backend._data.dof_pos[selected_rows], dtype=backend._np_dtype)
        )
    if "qvel" in fields:
        output["qvel"] = np.asarray(backend._data.dof_vel[selected_rows], dtype=backend._np_dtype)
    return output


def _pack_state_sensors(
    backend: MotrixBackend,
    state_fields: tuple[str, ...],
    sensor_names: tuple[str, ...],
    destination: np.ndarray,
    offsets: Mapping[str, int],
    widths: Mapping[str, int],
    rows: np.ndarray | None = None,
    resolved: _ResolvedSensorNames | None = None,
    states: dict[str, np.ndarray] | None = None,
) -> None:
    selected = slice(None) if rows is None else rows
    canonical_fields = tuple(name for name in ("qpos", "qvel") if name in state_fields)
    if states is None:
        states = (
            _read_selected_states(backend, canonical_fields, rows)
            if rows is not None and canonical_fields
            else (_canonical_states(backend, canonical_fields) if canonical_fields else {})
        )
    if "ctrl" in state_fields:
        states["ctrl"] = _current_controls(
            backend, None if rows is None else np.asarray(rows, dtype=np.intp)
        )
    for name in state_fields:
        start = offsets[name]
        if rows is None:
            source = np.asarray(states[name], dtype=np.float32).reshape(
                backend.num_envs, widths[name]
            )
            destination[:, start : start + widths[name]] = source[selected]
        else:
            source = np.asarray(states[name], dtype=np.float32)
            destination[: source.shape[0], start : start + widths[name]] = source.reshape(
                source.shape[0], widths[name]
            )
    if not sensor_names:
        return
    resolved = resolved or _resolve_sensor_names(backend, sensor_names)
    sources = (
        _read_sensor_sources(backend, sensor_names, resolved)
        if rows is None
        else _read_selected_sensor_sources(backend, sensor_names, resolved, rows)
    )
    for name in sensor_names:
        width = widths[name]
        start = offsets[name]
        source = sources[name]
        if rows is None:
            destination[:, start : start + width] = source.reshape(backend.num_envs, width)[
                selected
            ]
        else:
            destination[: source.shape[0], start : start + width] = source.reshape(
                source.shape[0], width
            )


def state_views(
    backend: MotrixBackend, fields: tuple[str, ...] | str | None, device: Any | None
) -> dict[str, Any]:
    """Copy requested state blocks to one Torch device in one packed H2D."""
    import torch

    require_motrix_tensor_runtime(backend)
    names = (
        ("qpos", "qvel")
        if fields is None
        else ((fields,) if isinstance(fields, str) else tuple(fields))
    )
    unsupported = set(names) - _SUPPORTED_STATE_FIELDS
    if unsupported:
        raise KeyError(f"unknown MotrixSim tensor state field(s): {sorted(unsupported)}")
    target = _normalize_device(device, label="state view")
    canonical_fields = tuple(name for name in ("qpos", "qvel") if name in names)
    states = _canonical_states(backend, canonical_fields) if canonical_fields else {}
    if "ctrl" in names:
        states["ctrl"] = _current_controls(backend)
    widths = _field_widths(backend)
    offsets: dict[str, int] = {}
    cursor = 0
    for name in names:
        offsets[name] = cursor
        cursor += widths[name]
    host_packet = np.empty((backend.num_envs, cursor), dtype=np.float32)
    for name in names:
        source = np.asarray(states[name], dtype=np.float32).reshape(backend.num_envs, widths[name])
        start = offsets[name]
        host_packet[:, start : start + widths[name]] = source
    packet = torch.from_numpy(host_packet).to(target, non_blocking=bool(target.type == "cuda"))
    _synchronize_device(packet)
    return {name: packet[:, offsets[name] : offsets[name] + widths[name]] for name in names}


def sensor_view(backend: MotrixBackend, name: str, device: Any | None) -> Any:
    """Copy one authoritative CPU sensor block to a Torch device."""
    import torch

    require_motrix_tensor_runtime(backend)
    target = _normalize_device(device, label="sensor view")
    resolved = _resolve_sensor_names(backend, (name,))
    source = np.ascontiguousarray(
        _read_sensor_sources(backend, (name,), resolved)[name], dtype=np.float32
    )
    result = torch.from_numpy(source).to(target, non_blocking=bool(target.type == "cuda"))
    _synchronize_device(result)
    return result


def step_tensor(backend: MotrixBackend, ctrl: Any, nsteps: int = 1) -> dict | None:
    """Bridge control through one persistent packed direct-API plan."""
    import torch

    require_motrix_tensor_runtime(backend, require_callback_free=True)
    if not isinstance(ctrl, torch.Tensor):
        raise TypeError("MotrixSim tensor ctrl must be a torch.Tensor")
    if type(nsteps) is not int or nsteps < 1:
        raise ValueError("nsteps must be a positive integer")
    expected = (backend.num_envs, backend.num_actuators)
    if tuple(ctrl.shape) != expected:
        raise ValueError(f"MotrixSim tensor ctrl must have shape {expected}")
    if ctrl.dtype != torch.float32 or not bool(ctrl.is_contiguous()):
        raise TypeError("MotrixSim tensor ctrl must be contiguous float32")
    if ctrl.device.type not in {"cpu", "cuda"}:
        raise ValueError(f"MotrixSim tensor ctrl device must be CPU or CUDA, got {ctrl.device}")

    target = _normalize_device(ctrl.device, label="direct tensor I/O")
    plan = backend._direct_host_bridge_plan
    if plan is None or plan.device != target:
        if plan is not None:
            plan.close()
        plan = backend.bind_host_bridge_io(
            TensorIOSpec(state_fields=("qpos", "qvel"), device=target)
        )
        backend._direct_host_bridge_plan = plan
    plan.write_control(ctrl)
    result = plan.step(nsteps)
    if result is None:
        result = {}
    return result


def set_state_tensor(
    backend: MotrixBackend,
    env_indices: Any,
    qpos: Any,
    qvel: Any,
    randomization: Any | None = None,
) -> dict | None:
    """Bridge selected reset through one persistent packed direct-API plan."""
    import torch

    require_motrix_tensor_runtime(backend)
    values = {"env_indices": env_indices, "qpos": qpos, "qvel": qvel}
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"MotrixSim tensor reset {name} must be a torch.Tensor")
        if not bool(value.is_contiguous()):
            raise ValueError(f"MotrixSim tensor reset {name} must be contiguous")
    if env_indices.ndim != 1 or env_indices.dtype != torch.int64:
        raise TypeError("MotrixSim tensor reset env_indices must be a contiguous 1-D int64 tensor")
    count = int(env_indices.shape[0])
    widths = _field_widths(backend)
    if tuple(qpos.shape) != (count, widths["qpos"]):
        raise ValueError(f"MotrixSim tensor reset qpos must have shape {(count, widths['qpos'])}")
    if tuple(qvel.shape) != (count, widths["qvel"]):
        raise ValueError(f"MotrixSim tensor reset qvel must have shape {(count, widths['qvel'])}")
    if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
        raise TypeError("MotrixSim tensor reset qpos and qvel must be float32")
    source_device = env_indices.device
    if source_device.type not in {"cpu", "cuda"}:
        raise ValueError(f"MotrixSim tensor reset device must be CPU or CUDA, got {source_device}")
    if qpos.device != source_device or qvel.device != source_device:
        raise ValueError("MotrixSim tensor reset tensors must share one device")
    target = _normalize_device(source_device, label="direct tensor I/O")
    if randomization is not None:
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError(
                "MotrixSim tensor reset randomization must be a "
                "TensorResetRandomizationPayload or None"
            )
        validate_tensor_reset_payload(randomization, device=source_device)
        _synchronize_device(env_indices)
        rows = env_indices.detach().cpu().numpy()
        positions = qpos.detach().cpu().numpy()
        velocities = qvel.detach().cpu().numpy()
        if rows.size:
            sorted_rows = env_indices.sort().values
            in_range = (sorted_rows[0] >= 0) & (sorted_rows[-1] < backend.num_envs)
            unique = (sorted_rows[1:] != sorted_rows[:-1]).all()
            valid = in_range if env_indices.shape[0] < 2 else in_range & unique
            if not bool(valid.item()):
                raise ValueError(
                    "MotrixSim tensor reset env_indices must contain unique values in "
                    f"[0, {backend.num_envs})"
                )
            order = np.argsort(rows, kind="stable")
            rows = rows[order]
            positions = np.ascontiguousarray(positions[order])
            velocities = np.ascontiguousarray(velocities[order])
            # Reorder payload rows on their device to match the sorted host
            # rows; ``_host_set_state`` converts to host NumPy once at the
            # boundary.
            order_device = torch.as_tensor(order, dtype=torch.int64, device=source_device)
            randomization = TensorResetRandomizationPayload(
                **{
                    field: value.index_select(0, order_device)
                    for field in randomization.requested_terms()
                    if (value := getattr(randomization, field)) is not None
                }
            )
        return backend._host_set_state(rows, positions, velocities, randomization)
    plan = backend._direct_host_bridge_plan
    if plan is None or plan.device != target:
        if plan is not None:
            plan.close()
        plan = backend.bind_host_bridge_io(
            TensorIOSpec(state_fields=("qpos", "qvel"), device=target)
        )
        backend._direct_host_bridge_plan = plan
    result = plan.apply_reset(env_indices, qpos, qvel)
    if result is None:
        result = {}
    return result


def set_state_tensor_mask(
    backend: MotrixBackend,
    reset_mask: Any,
    qpos: Any,
    qvel: Any,
    randomization: Any | None = None,
    *,
    full_refresh: bool = False,
) -> dict | None:
    """Commit full-width reset tensors selected by a backend-owned bool mask."""
    import torch

    require_motrix_tensor_runtime(backend)
    if not isinstance(full_refresh, bool):
        raise TypeError("full_refresh must be bool")
    values = {"reset_mask": reset_mask, "qpos": qpos, "qvel": qvel}
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"MotrixSim tensor mask reset {name} must be a torch.Tensor")
        if not bool(value.is_contiguous()):
            raise ValueError(f"MotrixSim tensor mask reset {name} must be contiguous")
    if reset_mask.ndim != 1 or reset_mask.dtype != torch.bool:
        raise TypeError("MotrixSim tensor reset_mask must be a contiguous 1-D bool tensor")
    if tuple(reset_mask.shape) != (backend.num_envs,):
        raise ValueError(f"MotrixSim tensor reset_mask must have shape {(backend.num_envs,)}")
    widths = _field_widths(backend)
    if tuple(qpos.shape) != (backend.num_envs, widths["qpos"]):
        raise ValueError(
            f"MotrixSim tensor mask reset qpos must have shape {(backend.num_envs, widths['qpos'])}"
        )
    if tuple(qvel.shape) != (backend.num_envs, widths["qvel"]):
        raise ValueError(
            f"MotrixSim tensor mask reset qvel must have shape {(backend.num_envs, widths['qvel'])}"
        )
    if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
        raise TypeError("MotrixSim tensor mask reset qpos and qvel must be float32")
    source_device = reset_mask.device
    if qpos.device != source_device or qvel.device != source_device:
        raise ValueError("MotrixSim tensor mask reset tensors must share one device")
    if not bool(torch.isfinite(qpos).all()) or not bool(torch.isfinite(qvel).all()):
        raise ValueError("MotrixSim tensor mask reset qpos and qvel must contain finite values")
    target = _normalize_device(source_device, label="direct tensor I/O")
    del target
    selected_rows = torch.nonzero(reset_mask, as_tuple=False).flatten()
    # Sort once at the transaction boundary and share the host copies with
    # every bound plan; per-plan re-sorts used to repeat the device gather and
    # the D2H round trips.
    order = torch.argsort(selected_rows)
    rows_device = selected_rows.index_select(0, order)
    selected_randomization: TensorResetRandomizationPayload | None = None
    if randomization is not None:
        if not isinstance(randomization, TensorResetRandomizationPayload):
            raise TypeError(
                "MotrixSim tensor mask reset randomization must be a "
                "TensorResetRandomizationPayload or None"
            )
        validate_tensor_reset_payload(randomization, device=source_device)
        # Rows are selected on the payload's device; the host NumPy conversion
        # happens once at the _host_set_state boundary.
        selected_randomization = TensorResetRandomizationPayload(
            **{
                field: value.index_select(0, rows_device)
                for field in randomization.requested_terms()
                if (value := getattr(randomization, field)) is not None
            }
        )
    if full_refresh:
        raise NotImplementedError("MotrixSim tensor mask reset does not support full refresh")
    _synchronize_device(reset_mask)
    rows = rows_device.detach().cpu().numpy().astype(np.intp, copy=True)
    host_qpos = np.ascontiguousarray(
        qpos.index_select(0, rows_device).detach().cpu().numpy(), dtype=np.float32
    )
    host_qvel = np.ascontiguousarray(
        qvel.index_select(0, rows_device).detach().cpu().numpy(), dtype=np.float32
    )
    result = backend._host_set_state(rows, host_qpos, host_qvel, selected_randomization)
    for plan in backend._host_bridge_plans:
        if isinstance(plan, MotrixHostBridgeTransferPlan):
            plan._publish_mask_reset_rows(rows_device, rows, host_qpos, host_qvel)
    return {} if result is None else result


@dataclass
class _TransferBuffers:
    """Stable staging buffers owned by one compiled MotrixSim plan."""

    host_packet: torch.Tensor
    selected_host: torch.Tensor
    device_packet: torch.Tensor
    selected_packet: torch.Tensor
    host_ctrl: torch.Tensor
    reset_device: torch.Tensor
    reset_host: torch.Tensor


class MotrixHostBridgeTransferPlan(HostBridgeTransferPlan):
    """One stable MotrixSim layout for explicit accelerator/CPU boundaries.

    MotrixSim remains CPU-authoritative. Control, reset, and packed reads each
    cross the device boundary at most once. CUDA transfers follow and
    synchronize the caller's current Torch stream.
    """

    def __init__(self, backend: MotrixBackend, spec: TensorIOSpec) -> None:
        import torch

        self._backend = backend
        self._spec = spec
        self.last_timing: dict[str, float] = {}
        self._transfer_stats = {
            "d2h_count": 0,
            "h2d_count": 0,
            "d2h_bytes": 0,
            "h2d_bytes": 0,
            "synchronization_count": 0,
        }

        require_motrix_tensor_runtime(backend, require_callback_free=True)
        if backend.get_tensor_execution() is not TensorExecution.HOST_BRIDGE:
            raise RuntimeError("MotrixSim packed tensor I/O requires the host-bridge lifecycle")
        unsupported = set(spec.state_fields) - _SUPPORTED_STATE_FIELDS
        if unsupported or (not spec.state_fields and not spec.body_names):
            raise ValueError(
                "MotrixSim packed state I/O supports qpos, qvel, and ctrl; "
                f"got {sorted(unsupported)}"
            )
        self.device = _normalize_device(spec.device)
        self._pin = self.device.type == "cuda"
        self._resolved_sensors = _resolve_sensor_names(backend, spec.sensor_names)
        sensor_sources = _read_sensor_sources(backend, spec.sensor_names, self._resolved_sensors)
        body_block = compile_body_pose_packet_block(spec, owner="MotrixSim")
        if body_block is not None:
            # Only the runtime rows name Motrix links; the world row, when the
            # axis has one, is a constant the backend resolves.
            body_rows = backend._body_pose_rows(tuple(spec.body_names))
            body_block = compile_body_pose_packet_block(
                spec, owner="MotrixSim", rows=body_rows, num_envs=backend.num_envs
            )
            try:
                body_ids = (
                    np.asarray(backend.get_body_ids(body_rows.runtime_names), dtype=np.intp)
                    if body_rows.runtime_names
                    else np.empty((0,), dtype=np.intp)
                )
            except ValueError as error:
                raise KeyError(
                    "MotrixSim body pose blocks request bodies missing from the "
                    f"tracked namespace: {body_rows.runtime_names}"
                ) from error
            available = self._body_namespace()
            validate_known_body_names(body_rows.runtime_names, available, owner="MotrixSim")
            self._packet_body_ids = body_ids
        else:
            self._packet_body_ids = np.empty((0,), dtype=np.intp)

        self._field_widths = _field_widths(backend)
        self._sensor_widths: dict[str, int] = {}
        self._offsets: dict[str, int] = {}
        cursor = 0
        for name in spec.state_fields:
            self._offsets[name] = cursor
            cursor += self._field_widths[name]
        for name in spec.sensor_names:
            source = np.asarray(sensor_sources[name], dtype=np.float32)
            width = int(source.reshape(backend.num_envs, -1).shape[1])
            self._sensor_widths[name] = width
            self._offsets[name] = cursor
            cursor += width
        if body_block is not None:
            body_base = cursor
            self._offsets.update(
                {name: body_base + offset for name, offset in body_block.offsets.items()}
            )
            cursor += body_block.row_width
        self._row_width = cursor
        self._body_block = body_block

        num_envs = backend.num_envs
        device_packet = torch.empty((num_envs, cursor), dtype=torch.float32, device=self.device)
        reset_width = 1 + self._field_widths["qpos"] + self._field_widths["qvel"]
        buffers = _TransferBuffers(
            host_packet=torch.empty((num_envs, cursor), dtype=torch.float32, pin_memory=self._pin),
            selected_host=torch.empty(
                (num_envs, cursor), dtype=torch.float32, pin_memory=self._pin
            ),
            device_packet=device_packet,
            selected_packet=torch.empty_like(device_packet),
            host_ctrl=torch.empty(
                (num_envs, backend.num_actuators), dtype=torch.float32, pin_memory=self._pin
            ),
            reset_device=torch.empty(
                (num_envs, reset_width), dtype=torch.int32, device=self.device
            ),
            reset_host=torch.empty(
                (num_envs, reset_width), dtype=torch.int32, pin_memory=self._pin
            ),
        )
        self._buffer_slots: list[_TransferBuffers] = [buffers]
        self._control_ready = False
        self._last_reset_rows_host: np.ndarray | None = None
        self._last_reset_rows_device: torch.Tensor | None = None
        self._last_reset_qpos_host: np.ndarray | None = None
        self._last_reset_qvel_host: np.ndarray | None = None
        self._closed = False
        self._cached_views: dict[str, Any] = self._build_views()
        self._validate_layout()
        # Selected reads publish only reset rows into the full-width packet.
        # Initialize every destination row from authoritative CPU state on this
        # cold path so an early selected read cannot expose allocator contents.
        # Compile-time initialization is not one of the four hot-path semantic
        # boundaries and therefore is not included in transfer_stats.
        self._pack_host_packet(None)
        initial_buffers = self._buffers()
        initial_buffers.device_packet.copy_(initial_buffers.host_packet, non_blocking=self._pin)
        _synchronize_device(initial_buffers.device_packet)

    @property
    def spec(self) -> TensorIOSpec:
        return self._spec

    @property
    def transfer_stats(self) -> dict[str, int]:
        return dict(self._transfer_stats)

    def _check_buffer_layout(self) -> None:
        """Re-check the plan-owned buffer invariants on packed read hot paths.

        A Motrix scene layout is immutable for the lifetime of its backend,
        and ``MotrixBackend.close()`` closes every compiled plan fail closed,
        so hot reads only re-verify the staging buffer shapes. Re-reading
        sensor widths from the backend is compile-time work owned by
        ``_validate_layout``.
        """
        buffers = self._buffers()
        expected_packet = (self._backend.num_envs, self._row_width)
        if buffers.host_packet.shape != expected_packet:
            raise RuntimeError("MotrixSim packed tensor host layout changed after compilation")
        if buffers.device_packet.shape != buffers.host_packet.shape:
            raise RuntimeError("MotrixSim packed tensor device layout is inconsistent")
        if buffers.selected_host.shape != buffers.host_packet.shape:
            raise RuntimeError("MotrixSim packed tensor selected host layout is inconsistent")
        if buffers.selected_packet.shape != buffers.device_packet.shape:
            raise RuntimeError("MotrixSim packed tensor selected device layout is inconsistent")

    def _validate_layout(self) -> None:
        """Run the full layout contract check, including backend sensor re-reads.

        This is compile/open cold-path work: it re-reads every physical
        sensor to confirm its width still matches the compiled layout and
        fails closed on any drift. Hot packed reads must call
        ``_check_buffer_layout`` instead so the sensor fan-out never enters
        the step/reset loop.
        """
        self._check_buffer_layout()
        for name, width in self._sensor_widths.items():
            if name in self._resolved_sensors.body_slots:
                prefix = next(
                    candidate for candidate in _BODY_VIEW_WIDTHS if name.startswith(candidate)
                )
                if width != _BODY_VIEW_WIDTHS[prefix]:
                    raise RuntimeError(f"MotrixSim body sensor {name!r} width changed")
            else:
                source = self._backend._host_read_sensor(name)
                expected_sensor = (self._backend.num_envs, width)
                if np.asarray(source).reshape(expected_sensor[0], -1).shape != expected_sensor:
                    raise RuntimeError(
                        f"MotrixSim sensor {name!r} layout changed after compilation"
                    )

    def _buffers(self) -> _TransferBuffers:
        if not self._buffer_slots:
            raise RuntimeError("MotrixSim packed tensor I/O plan is closed")
        return self._buffer_slots[0]

    def _body_namespace(self) -> tuple[str, ...]:
        return self._backend._pose_body_names()

    def _read_packet_body_poses(self, rows: np.ndarray | None) -> tuple[np.ndarray, ...]:
        if self._body_block is None:
            raise RuntimeError("MotrixSim packed tensor I/O plan did not request body poses")
        needs_vel = bool({"lin_vel_w", "ang_vel_w"} & set(self._body_block.body_fields))
        if not self._packet_body_ids.size:
            # Every requested body is a constant row; the native read is empty.
            count = self._backend.num_envs if rows is None else int(np.asarray(rows).shape[0])
            empty_pos = np.empty((count, 0, 3), dtype=np.float32)
            empty_quat = np.empty((count, 0, 4), dtype=np.float32)
            if needs_vel:
                return empty_pos, empty_quat, empty_pos.copy(), empty_pos.copy()
            return empty_pos, empty_quat
        if rows is None:
            state = self._backend._host_get_body_state_w(self._packet_body_ids)
            return state if needs_vel else state[:2]
        body_count = len(self._body_block.body_names)
        count = int(np.asarray(rows).shape[0])
        positions = np.empty((count, body_count, 3), dtype=np.float32)
        quaternions = np.empty((count, body_count, 4), dtype=np.float32)
        velocities = np.empty_like(positions)
        angular_velocities = np.empty_like(positions)
        if count:
            self._backend.copy_body_state_w_rows(
                np.asarray(rows, dtype=np.intp),
                self._packet_body_ids,
                positions,
                quaternions,
                velocities,
                angular_velocities,
            )
        if needs_vel:
            return positions, quaternions, velocities, angular_velocities
        return positions, quaternions

    def _record(
        self,
        direction: str,
        label: str,
        byte_count: int,
        elapsed_ms: float,
        synchronized: bool,
    ) -> None:
        self._transfer_stats[f"{direction}_count"] += 1
        self._transfer_stats[f"{direction}_bytes"] += int(byte_count)
        if synchronized:
            self._transfer_stats["synchronization_count"] += 1
        prefix = f"tensor_{label}_packed_{direction}"
        self.last_timing.update(
            {
                f"{prefix}_ms": elapsed_ms,
                f"{prefix}_bytes": float(byte_count),
                f"{prefix}_count": 1.0,
            }
        )

    def _pack_host_packet(
        self, rows: np.ndarray | None = None, *, states: dict[str, np.ndarray] | None = None
    ) -> Any:
        buffers = self._buffers()
        packet = buffers.selected_host[: rows.shape[0]] if rows is not None else buffers.host_packet
        packet_np = packet.numpy()
        _pack_state_sensors(
            self._backend,
            self._spec.state_fields,
            self._spec.sensor_names,
            packet_np,
            self._offsets,
            {**self._field_widths, **self._sensor_widths},
            rows,
            self._resolved_sensors,
            states,
        )
        if self._body_block is not None:
            pack_body_pose_packet_block(
                packet_np,
                self._body_block,
                self._read_packet_body_poses,
                rows,
                offsets=self._offsets,
            )
        return packet

    def _build_views(self) -> dict[str, Any]:
        packet = self._buffers().device_packet
        views: dict[str, Any] = {}
        names = (*self._spec.state_fields, *self._spec.sensor_names)
        if self._body_block is not None:
            names = (*names, *self._body_block.packet_names)
        for name in names:
            start = self._offsets[name]
            if name in self._sensor_widths:
                width = self._sensor_widths[name]
            elif name in self._field_widths:
                width = self._field_widths[name]
            elif self._body_block is not None and name in self._body_block.packet_names:
                index = self._body_block.packet_names.index(name)
                field = self._body_block.body_fields[index]
                width = _BODY_FIELD_WIDTHS[field] * len(self._body_block.body_names)
            else:
                raise RuntimeError(f"MotrixSim packed tensor view {name!r} has no compiled width")
            views[name] = packet[:, start : start + width]
        return views

    def _views(self) -> dict[str, Any]:
        return dict(self._cached_views)

    def get_body_pose_views(self) -> HostBodyPoseViews:
        self._require_open()
        require_motrix_tensor_runtime(self._backend)
        self._check_buffer_layout()
        if self._body_block is None:
            raise RuntimeError("MotrixSim packed tensor I/O plan did not request body poses")
        return body_pose_packet_views(
            self._buffers().device_packet,
            self._body_block,
            owner="MotrixSim",
            offsets=self._offsets,
        )

    def write_control(self, ctrl: Any) -> None:
        import torch

        self._require_open()
        require_motrix_tensor_runtime(self._backend, require_callback_free=True)
        if not isinstance(ctrl, torch.Tensor):
            raise TypeError("MotrixSim packed control must be a torch.Tensor")
        expected = (self._backend.num_envs, self._backend.num_actuators)
        if tuple(ctrl.shape) != expected:
            raise ValueError(f"MotrixSim packed ctrl must have shape {expected}")
        if ctrl.dtype != torch.float32 or not bool(ctrl.is_contiguous()):
            raise TypeError("MotrixSim packed ctrl must be contiguous float32")
        if not torch_device_matches(
            (str(self.device),), ctrl.device, current_device=self.device.index
        ):
            raise ValueError(f"MotrixSim packed ctrl must live on {self.device}, got {ctrl.device}")

        self.last_timing = {}
        started = time.perf_counter()
        buffers = self._buffers()
        buffers.host_ctrl.copy_(ctrl, non_blocking=self._pin)
        _synchronize_device(ctrl)
        elapsed = (time.perf_counter() - started) * 1000.0
        self._control_ready = True
        self._record(
            "d2h",
            "control",
            buffers.host_ctrl.numel() * buffers.host_ctrl.element_size(),
            elapsed,
            self._pin,
        )

    def step(self, nsteps: int = 1) -> dict | None:
        self._require_open()
        require_motrix_tensor_runtime(self._backend, require_callback_free=True)
        if not self._control_ready:
            raise RuntimeError("write_control() must complete before packed step()")
        self._control_ready = False
        result = self._backend._host_step(self._buffers().host_ctrl.numpy(), nsteps)
        if result is None:
            result = {}
        timing = dict(result.get("timing", {}))
        timing.update(self.last_timing)
        result["timing"] = timing
        return result

    def read_state_sensors(self) -> Mapping[str, Any]:
        self._require_open()
        require_motrix_tensor_runtime(self._backend, require_callback_free=True)
        self._check_buffer_layout()
        self.last_timing = {}
        started = time.perf_counter()
        self._pack_host_packet(None)
        buffers = self._buffers()
        buffers.device_packet.copy_(buffers.host_packet, non_blocking=self._pin)
        _synchronize_device(buffers.device_packet)
        elapsed = (time.perf_counter() - started) * 1000.0
        self._record(
            "h2d",
            "state",
            buffers.host_packet.numel() * buffers.host_packet.element_size(),
            elapsed,
            self._pin,
        )
        return self._views()

    def apply_reset(
        self,
        env_indices: Any,
        qpos: Any,
        qvel: Any,
        randomization: Any | None = None,
    ) -> dict | None:
        import torch

        self._require_open()
        require_motrix_tensor_runtime(self._backend)
        self._last_reset_rows_host = None
        self._last_reset_rows_device = None
        self._last_reset_qpos_host = None
        self._last_reset_qvel_host = None
        self.last_timing = {}
        if randomization is not None:
            raise NotImplementedError("MotrixSim packed reset does not support randomization")

        values = {"env_indices": env_indices, "qpos": qpos, "qvel": qvel}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"MotrixSim packed reset {name} must be a torch.Tensor")
            if not bool(value.is_contiguous()):
                raise ValueError(f"MotrixSim packed reset {name} must be contiguous")
        if env_indices.ndim != 1 or env_indices.dtype != torch.int64:
            raise TypeError(
                "MotrixSim packed reset env_indices must be a contiguous 1-D int64 tensor"
            )
        count = int(env_indices.shape[0])
        nq = self._field_widths["qpos"]
        nv = self._field_widths["qvel"]
        if tuple(qpos.shape) != (count, nq):
            raise ValueError(f"MotrixSim packed reset qpos must have shape {(count, nq)}")
        if tuple(qvel.shape) != (count, nv):
            raise ValueError(f"MotrixSim packed reset qvel must have shape {(count, nv)}")
        if qpos.dtype != torch.float32 or qvel.dtype != torch.float32:
            raise TypeError("MotrixSim packed reset qpos and qvel must be float32")
        if any(
            not torch_device_matches(
                (str(self.device),), value.device, current_device=self.device.index
            )
            for value in (env_indices, qpos, qvel)
        ):
            raise ValueError(f"MotrixSim packed reset tensors must live on {self.device}")
        if count == 0:
            return {"timing": {}}

        qpos_offset = 1
        qvel_offset = qpos_offset + nq
        buffers = self._buffers()
        # Packing, transfer, and the bounded row check are all part of this
        # device-to-host boundary. Finiteness is intentionally producer-owned.
        started = time.perf_counter()
        packet = buffers.reset_device[:count]
        packet[:, 0] = env_indices.to(dtype=torch.int32)
        packet[:, qpos_offset:qvel_offset] = qpos.view(dtype=torch.int32)
        packet[:, qvel_offset:] = qvel.view(dtype=torch.int32)

        buffers.reset_host[:count].copy_(packet, non_blocking=self._pin)
        _synchronize_device(packet)
        host_packet = buffers.reset_host[:count].numpy()
        rows = host_packet[:, 0].astype(np.intp, copy=True)
        host_qpos = host_packet[:, qpos_offset:qvel_offset].view(np.float32)
        host_qvel = host_packet[:, qvel_offset:].view(np.float32)
        _validate_reset_rows(rows, self._backend.num_envs, "MotrixSim packed")
        elapsed = (time.perf_counter() - started) * 1000.0
        # MotrixSim's native selected-row API materializes a sorted data slice.
        # Avoid both host and device sorts when caller rows are already ordered;
        # otherwise sort once on host and reuse the sorted row IDs on device.
        if count > 1 and bool(np.any(rows[1:] < rows[:-1])):
            order = np.argsort(rows, kind="stable")
            rows = rows[order]
            host_qpos = np.ascontiguousarray(host_qpos[order])
            host_qvel = np.ascontiguousarray(host_qvel[order])
            rows_device = torch.as_tensor(rows, dtype=torch.int64, device=self.device)
        else:
            host_qpos = np.ascontiguousarray(host_qpos)
            host_qvel = np.ascontiguousarray(host_qvel)
            rows_device = env_indices.detach()

        self._backend._host_set_state(
            rows,
            host_qpos.astype(self._backend._np_dtype),
            host_qvel.astype(self._backend._np_dtype),
        )
        self._last_reset_rows_host = rows
        self._last_reset_rows_device = rows_device
        self._last_reset_qpos_host = np.ascontiguousarray(host_qpos, dtype=np.float32)
        self._last_reset_qvel_host = np.ascontiguousarray(host_qvel, dtype=np.float32)
        self._record(
            "d2h",
            "reset",
            count * buffers.reset_host.stride(0) * buffers.reset_host.element_size(),
            elapsed,
            self._pin,
        )
        return {"timing": dict(self.last_timing)}

    def _publish_mask_reset_rows(
        self,
        rows_device: Any,
        rows_host: np.ndarray,
        qpos_host: np.ndarray | None = None,
        qvel_host: np.ndarray | None = None,
    ) -> None:
        """Record one sorted mask-reset row set shared by the transaction boundary.

        The caller (``set_state_tensor_mask``) sorts once and hands every bound
        plan the same device rows and host copies; plans must not re-sort or
        re-download.
        """
        self._require_open()
        self._last_reset_rows_host = np.asarray(rows_host, dtype=np.intp)
        self._last_reset_rows_device = rows_device
        self._last_reset_qpos_host = (
            None if qpos_host is None else np.ascontiguousarray(qpos_host, dtype=np.float32)
        )
        self._last_reset_qvel_host = (
            None if qvel_host is None else np.ascontiguousarray(qvel_host, dtype=np.float32)
        )

    def read_selected_state_sensors(self) -> Mapping[str, Any]:
        self._require_open()
        require_motrix_tensor_runtime(self._backend)
        rows = self._last_reset_rows_host
        rows_device = self._last_reset_rows_device
        if rows is None or rows_device is None or rows.size == 0:
            raise RuntimeError("apply_reset() must complete before a selected packed read")
        self._check_buffer_layout()
        self.last_timing = {}
        started = time.perf_counter()
        count = int(rows.shape[0])
        states = None
        if self._last_reset_qpos_host is not None and self._last_reset_qvel_host is not None:
            # Reset randomization currently changes dynamics terms only, and the
            # qpos conversion used by `_host_set_state` is an exact quaternion
            # round-trip. The committed reset payload therefore equals a canonical
            # re-read. If state commit ever mutates qpos/qvel, publish that state
            # here instead so this cache cannot diverge from canonical state.
            states = {
                "qpos": self._last_reset_qpos_host,
                "qvel": self._last_reset_qvel_host,
            }
        selected_host = self._pack_host_packet(rows, states=states)
        buffers = self._buffers()
        buffers.selected_packet[:count].copy_(selected_host, non_blocking=self._pin)
        _synchronize_device(buffers.selected_packet)
        buffers.device_packet.index_copy_(0, rows_device, buffers.selected_packet[:count])
        elapsed = (time.perf_counter() - started) * 1000.0
        self._record(
            "h2d",
            "post_reset",
            count * selected_host.stride(0) * selected_host.element_size(),
            elapsed,
            self._pin,
        )
        return self._views()

    def close(self) -> None:
        if self._closed:
            return
        self._control_ready = False
        self._cached_views = {}
        self._last_reset_rows_host = None
        self._last_reset_rows_device = None
        self._last_reset_qpos_host = None
        self._last_reset_qvel_host = None
        self._buffer_slots.clear()
        self._packet_body_ids = np.empty((0,), dtype=np.intp)
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("MotrixSim packed tensor I/O plan is closed")


__all__ = [
    "MotrixHostBridgeTransferPlan",
    "require_motrix_tensor_runtime",
    "sensor_view",
    "set_state_tensor",
    "set_state_tensor_mask",
    "state_views",
    "step_tensor",
    "tensor_capabilities",
]
