"""One native finite-element state plane shared by libuipc scene profiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from unisim.scene.deformables import DeformableMesh, common_flex_radius


@dataclass
class _StateBinding:
    geometry: Any
    positions: np.ndarray
    velocities: np.ndarray


@dataclass
class _ForceBinding:
    forces: np.ndarray
    enabled: np.ndarray


def build_fem_mesh(sdk: Any, mesh: DeformableMesh, *, enable_force: bool = False) -> Any:
    """Translate portable materials and ordered connectivity into a native mesh."""
    geo = sdk.geometry
    material = sdk.constitution
    vertices = mesh.vertices.astype(np.float64)
    if mesh.is_volume:
        native = geo.tetmesh(vertices, mesh.elements)
        geo.label_surface(native)
        geo.label_triangle_orient(native)
        material.StableNeoHookean().apply_to(
            native,
            material.ElasticModuli.youngs_poisson(mesh.youngs_modulus, mesh.poisson_ratio),
            mesh.density,
        )
    else:
        assert mesh.thickness is not None
        native = geo.trimesh(vertices, mesh.elements)
        geo.label_surface(native)
        material.NeoHookeanShell().apply_to(
            native,
            material.ElasticModuli2D.youngs_poisson(mesh.youngs_modulus, mesh.poisson_ratio),
            mesh.density,
            mesh.thickness / 2,
        )
        material.DiscreteShellBending().apply_to(native, mesh.youngs_modulus, mesh.poisson_ratio)
    material.FiniteElementExternalForce().apply_to(native, np.zeros(3), enable=enable_force)
    return native


class FemBatch:
    """Native addressed FEM ranges in a world shared with optional rigid bodies."""

    def __init__(
        self,
        sdk: Any,
        meshes: tuple[DeformableMesh, ...],
        num_envs: int,
        *,
        enable_force: bool = False,
    ) -> None:
        self.sdk = sdk
        self.meshes = {mesh.name: mesh for mesh in meshes}
        self.num_envs = num_envs
        self._templates = {
            name: build_fem_mesh(sdk, mesh, enable_force=enable_force)
            for name, mesh in self.meshes.items()
        }
        self._slots: dict[str, list[Any]] = {name: [] for name in self.meshes}
        self.accessor: Any = None
        self._patches: dict[str, list[_StateBinding]] = {}
        self._force_bindings: dict[str, list[_ForceBinding]] = {}
        self.indices: dict[str, np.ndarray] = {}
        self.tensor_indices: dict[str, Any] = {}
        self._device_views: dict[str, dict[str, Any]] = {}
        self._raw_positions: Any = None
        self._raw_velocities: Any = None
        self._position_buffer: Any = None
        self._velocity_buffer: Any = None

    def configure_contact(self, config: dict[str, Any]) -> None:
        """Use a shared explicit mesh margin as the world-wide IPC barrier distance."""
        radius = common_flex_radius(self.meshes.values(), "libuipc")
        if radius is not None:
            config["contact"]["d_hat"] = radius

    def add_world(self, scene: Any, group: Any, row: int) -> None:
        for name, template in self._templates.items():
            native = template.copy()
            group.apply_to(native)
            obj = scene.objects().create(f"env_{row}/fem/{name}")
            slot, _ = obj.geometries().create(native)
            self._slots[name].append(slot)

    def _bind_state(self, offset: int, count: int) -> _StateBinding:
        sdk = self.sdk
        state = self.accessor.create_geometry(offset, count)
        attrs = state.vertices()
        positions = attrs.create(sdk.builtin.position, np.zeros(3, dtype=np.float64))
        velocities = attrs.create(sdk.builtin.velocity, np.zeros(3, dtype=np.float64))
        return _StateBinding(
            state, sdk.view(positions).reshape(-1, 3), sdk.view(velocities).reshape(-1, 3)
        )

    def bind(self, world: Any) -> None:
        if not self.meshes:
            return
        sdk = self.sdk
        self.accessor = world.features().find(sdk.core.FiniteElementStateAccessorFeature)
        if self.accessor is None:
            raise RuntimeError("libuipc did not expose finite-element nodal state access")
        vertex_count = sum(len(mesh.vertices) for mesh in self.meshes.values()) * self.num_envs
        if self.accessor.vertex_count() != vertex_count:
            raise RuntimeError("libuipc changed the total deformable vertex count")
        initial = self._bind_state(0, vertex_count)
        self.accessor.copy_to(initial.geometry)
        for name, mesh in self.meshes.items():
            self._patches[name] = []
            self._force_bindings[name] = []
            indices = []
            for slot in self._slots[name]:
                meta = slot.geometry().meta()
                start = int(
                    np.asarray(sdk.view(meta.find(sdk.builtin.backend_fem_vertex_offset))).item()
                )
                if start < 0 or start + len(mesh.vertices) > vertex_count:
                    raise RuntimeError(
                        f"libuipc returned an invalid FEM vertex offset for {name!r}"
                    )
                part = np.arange(start, start + len(mesh.vertices), dtype=np.int64)
                if not np.allclose(initial.positions[part], mesh.vertices):
                    raise RuntimeError(f"libuipc changed the nodal ordering of {name!r}")
                indices.append(part)
                self._patches[name].append(self._bind_state(start, len(mesh.vertices)))
                attrs = slot.geometry().vertices()
                self._force_bindings[name].append(
                    _ForceBinding(
                        sdk.view(attrs.find("external_force")).reshape(-1, 3),
                        sdk.view(attrs.find("external_force/is_constrained")).reshape(-1),
                    )
                )
            self.indices[name] = np.stack(indices)
        addresses = np.concatenate([indices.ravel() for indices in self.indices.values()])
        if not np.array_equal(np.sort(addresses), np.arange(vertex_count)):
            raise RuntimeError("libuipc returned overlapping or incomplete vertex ranges")

    def bind_device(self, device: Any) -> None:
        if not self.meshes or self._raw_positions is not None:
            return
        import torch
        from uipc.backend import BufferView

        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            count = self.accessor.vertex_count()
            self._raw_positions = torch.empty((count, 3), dtype=torch.float64, device=device)
            self._raw_velocities = torch.empty_like(self._raw_positions)
            vector_bytes = 3 * self._raw_positions.element_size()
            self._position_buffer = BufferView(
                self._raw_positions.data_ptr(), 0, count, vector_bytes, vector_bytes, "cuda"
            )
            self._velocity_buffer = BufferView(
                self._raw_velocities.data_ptr(), 0, count, vector_bytes, vector_bytes, "cuda"
            )
            for name, indices in self.indices.items():
                self.tensor_indices[name] = torch.as_tensor(indices, device=device)
                shape = (self.num_envs, len(self.meshes[name].vertices), 3)
                self._device_views[name] = {
                    "positions": torch.empty(shape, dtype=torch.float32, device=device),
                    "velocities": torch.empty(shape, dtype=torch.float32, device=device),
                }

    def publish_device(self) -> None:
        """Copy native nodal arrays D2D into stable public float32 GPU buffers."""
        if not self.meshes:
            return
        import torch

        assert self._raw_positions is not None
        device = self._raw_positions.device
        with torch.cuda.device(device), torch.no_grad():
            torch.cuda.synchronize(device)
            self.accessor.copy_position_to(self._position_buffer)
            self.accessor.copy_velocity_to(self._velocity_buffer)
            torch.cuda.synchronize(device)
            for name, views in self._device_views.items():
                indices = self.tensor_indices[name]
                views["positions"].copy_(self._raw_positions[indices])
                views["velocities"].copy_(self._raw_velocities[indices])

    def device_views(self, name: str) -> Mapping[str, Any]:
        return dict(self._device_views[name])

    def set_force(self, name: str, rows: np.ndarray, forces: np.ndarray) -> None:
        for row, force in zip(rows, forces, strict=True):
            binding = self._force_bindings[name][int(row)]
            binding.forces[:] = force
            binding.enabled[:] = np.any(force != 0, axis=-1)

    def write(
        self, name: str, rows: np.ndarray, positions: np.ndarray, velocities: np.ndarray
    ) -> None:
        for index, row in enumerate(rows):
            patch = self._patches[name][int(row)]
            patch.positions[:] = positions[index]
            patch.velocities[:] = velocities[index]
            self.accessor.copy_from(patch.geometry)

    def reset(self, rows: np.ndarray) -> None:
        for name, mesh in self.meshes.items():
            shape = (len(rows), *mesh.vertices.shape)
            self.write(
                name, rows, np.broadcast_to(mesh.vertices, shape), np.zeros(shape, dtype=np.float32)
            )

    def close(self) -> None:
        self._device_views.clear()
        self.tensor_indices.clear()
        self._raw_positions = self._raw_velocities = None
        self._position_buffer = self._velocity_buffer = None
        self._patches.clear()
        self._force_bindings.clear()
        self._slots.clear()
        self.accessor = None
        self._templates.clear()
