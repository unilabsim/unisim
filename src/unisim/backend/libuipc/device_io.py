"""Optional native D2D state and control ingress for the extended libuipc SDK."""

from __future__ import annotations

from typing import Any

import numpy as np

from .dependencies import LibuipcDependencyError


def require_device_features(sdk: Any) -> Any:
    names = (
        "AffineBodyDeviceStateFeature",
        "FiniteElementDeviceStateFeature",
        "FiniteElementForceDeviceFeature",
        "RevoluteJointEffortDeviceFeature",
        "PrismaticJointEffortDeviceFeature",
    )
    if all(hasattr(sdk.core, name) for name in names):
        return sdk.core
    try:
        import _uipc_training_device as addon
    except ImportError as exc:
        raise LibuipcDependencyError(
            "libuipc_device_io requires the native CUDA training ingress SDK"
        ) from exc
    if not all(hasattr(addon, name) for name in names):
        raise LibuipcDependencyError("libuipc native training ingress bindings are incomplete")
    return addon


class DeviceIO:
    """Native GPU state and effort writes with audited geometry-address mapping."""

    def __init__(self, features: Any, backend: Any) -> None:
        torch = backend._torch
        self.backend = backend
        self.device = backend._device
        self.torch = torch
        world = backend._world
        self.art = backend._articulation
        self.fem = backend._fem

        def find(name: str) -> Any:
            feature = world.features().find(getattr(features, name))
            if feature is None:
                raise LibuipcDependencyError(f"libuipc world lacks {name}")
            return feature

        self.rigid_state = find("AffineBodyDeviceStateFeature")
        self.nodal_state = find("FiniteElementDeviceStateFeature") if self.fem.meshes else None
        self.nodal_force = find("FiniteElementForceDeviceFeature") if self.fem.meshes else None
        self.effort_bindings = []
        joint_map = {
            binding.geometry_id: row * self.art.model.nv + joint
            for row, bindings in enumerate(self.art._joint_bindings)
            for joint, binding in enumerate(bindings)
        }
        for kind, name in (
            (self.art._slide, "PrismaticJointEffortDeviceFeature"),
            (self.art._hinge, "RevoluteJointEffortDeviceFeature"),
        ):
            if kind not in self.art._joint_types:
                continue
            feature = find(name)
            ranges = feature.ranges()
            native = np.full(sum(count for _, _, count in ranges), -1, dtype=np.int64)
            for geometry, offset, count in ranges:
                if count != 1 or geometry not in joint_map:
                    raise RuntimeError("libuipc changed the native joint effort layout")
                native[offset] = joint_map.pop(geometry)
            if np.any(native < 0):
                raise RuntimeError("libuipc joint effort layout is incomplete")
            self.effort_bindings.append((feature, torch.as_tensor(native, device=self.device)))
        if joint_map:
            raise RuntimeError("libuipc did not bind all native joint effort rows")
        self.force_values: Any = None
        self.force_indices: Any = None
        if self.nodal_force is not None:
            native_vertices = np.asarray(self.nodal_force.vertex_indices(), dtype=np.int64)
            count = self.fem.accessor.vertex_count()
            if not np.array_equal(np.sort(native_vertices), np.arange(count)):
                raise RuntimeError("libuipc did not bind every native FEM force vertex")
            self.force_indices = torch.as_tensor(native_vertices, device=self.device)
            self.force_values = torch.zeros((count, 3), dtype=torch.float64, device=self.device)
        # Cold-bind forward tables and rest positions on the training device.
        self.art.forward_tensor(backend._qpos, backend._qvel)
        self.rest = {
            name: torch.tensor(mesh.vertices.copy(), dtype=torch.float64, device=self.device)
            for name, mesh in self.fem.meshes.items()
        }

    def _buffer(self, tensor: Any) -> Any:
        from uipc.backend import BufferView

        if tensor.dtype != self.torch.float64 or not tensor.is_contiguous():
            raise ValueError("libuipc native GPU ingress requires contiguous float64 rows")
        row_bytes = tensor.numel() * tensor.element_size() // tensor.shape[0]
        self.backend._stats["d2d_count"] += 1
        self.backend._stats["d2d_bytes"] += tensor.numel() * tensor.element_size()
        return BufferView(tensor.data_ptr(), 0, tensor.shape[0], row_bytes, row_bytes, "cuda")

    def _sync(self) -> None:
        self.torch.cuda.current_stream(self.device).synchronize()
        self.backend._stats["synchronization_count"] += 1

    def efforts(self, efforts: Any) -> None:
        flat = efforts.reshape(-1)
        for feature, indices in self.effort_bindings:
            native = flat.index_select(0, indices).to(self.torch.float64).contiguous()
            self._sync()
            feature.set_efforts(self._buffer(native))

    def write_rigid(self, rows: np.ndarray, qpos: Any, qvel: Any) -> None:
        transforms, velocities = self.art.forward_tensor(qpos, qvel)
        transforms = transforms.transpose(-1, -2).contiguous()
        velocities = velocities.transpose(-1, -2).contiguous()
        self._write_ranges(
            self.rigid_state,
            self.art._indices[rows],
            transforms.reshape(-1, 4, 4),
            velocities.reshape(-1, 4, 4),
        )

    def write_nodes(self, name: str, rows: np.ndarray, positions: Any, velocities: Any) -> None:
        self._write_ranges(
            self.nodal_state,
            self.fem.indices[name][rows],
            positions.to(self.torch.float64).reshape(-1, 3).contiguous(),
            velocities.to(self.torch.float64).reshape(-1, 3).contiguous(),
        )

    def _write_ranges(self, feature: Any, addresses: np.ndarray, first: Any, second: Any) -> None:
        """Coalesce selected native rows into contiguous state-commit ranges."""
        flat = addresses.reshape(-1)
        if not len(flat):
            return
        order = np.argsort(flat)
        sorted_addresses = flat[order]
        if not np.array_equal(order, np.arange(len(flat))):
            index = self.backend._upload(order.astype(np.int64))
            first = first.index_select(0, index).contiguous()
            second = second.index_select(0, index).contiguous()
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_addresses) != 1) + 1, len(flat)]
        self._sync()
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            feature.copy_from(
                self._buffer(first[start:stop]),
                self._buffer(second[start:stop]),
                int(sorted_addresses[start]),
                int(stop - start),
            )

    def reset_nodes(self, rows: np.ndarray) -> None:
        for name, rest in self.rest.items():
            positions = rest.expand(len(rows), -1, -1)
            self.write_nodes(name, rows, positions, self.torch.zeros_like(positions))

    def force(self, name: str, forces: Any) -> None:
        assert self.nodal_force is not None
        self.force_values[self.fem.tensor_indices[name]] = forces.to(self.torch.float64)
        native = self.force_values.index_select(0, self.force_indices).contiguous()
        self._sync()
        self.nodal_force.set_forces(self._buffer(native))
