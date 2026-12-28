"""Measured CUDA policy/native host-ingress bridge for libuipc."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from unisim.backend.base import HostBridgeTransferPlan, TensorIOSpec

if TYPE_CHECKING:
    from .backend import LibuipcBackend


class LibuipcHostBridgeTransferPlan(HostBridgeTransferPlan):
    """Public GPU state carriers and explicit measured native host writes.

    The native world runs on CUDA. The installed SDK stages its efforts and
    reset state through host APIs; native state is published by D2D snapshots.
    The plan borrows the backend's persistent GPU state buffers and exposes the
    same transfer counters for both direct tensor calls and planned calls.
    """

    def __init__(self, backend: LibuipcBackend, spec: TensorIOSpec) -> None:
        backend._require_open()
        if not {"qpos", "qvel"}.issubset(spec.state_fields) or set(spec.state_fields) - {
            "qpos",
            "qvel",
            "ctrl",
        }:
            raise ValueError("libuipc packed reads require qpos/qvel, optionally ctrl")
        if spec.body_names:
            raise NotImplementedError("libuipc packed body blocks are not yet supported")
        self._backend = backend
        self._spec = spec
        self.device = backend._require_device(spec.device)
        packet = backend._state_buffers(spec.state_fields)
        for name in spec.sensor_names:
            if name in packet:
                raise ValueError(f"libuipc sensor shadows packed state field {name!r}")
            packet[name] = backend.get_sensor_view(name, device=self.device)
        self._packet = MappingProxyType(packet)
        self.last_timing: dict[str, float] = {}
        self._closed = False
        self._initial_stats = dict(backend._stats)

    @property
    def spec(self) -> TensorIOSpec:
        return self._spec

    @property
    def transfer_stats(self) -> dict[str, int]:
        return {
            key: value - self._initial_stats[key] for key, value in self._backend._stats.items()
        }

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("libuipc host-ingress plan is closed")
        self._backend._require_open()

    def write_control(self, ctrl: Any) -> None:
        self._require_open()
        started = perf_counter()
        self._backend._stage_control(ctrl)
        self.last_timing["control_stage_ms"] = (perf_counter() - started) * 1000.0

    def step(self, nsteps: int = 1) -> dict[str, Any]:
        self._require_open()
        started = perf_counter()
        result = self._backend._advance_staged(nsteps)
        self.last_timing["physics_ms"] = (perf_counter() - started) * 1000.0
        return result

    def read_state_sensors(self) -> Mapping[str, Any]:
        self._require_open()
        return self._packet

    def apply_reset(
        self, env_indices: Any, qpos: Any, qvel: Any, randomization: Any = None
    ) -> dict[str, Any]:
        self._require_open()
        started = perf_counter()
        result = self._backend.set_state_tensor(env_indices, qpos, qvel, randomization)
        self.last_timing["reset_ms"] = (perf_counter() - started) * 1000.0
        return result

    def read_selected_state_sensors(self) -> Mapping[str, Any]:
        return self.read_state_sensors()

    def close(self) -> None:
        self._closed = True
