"""Standalone FEM meshes simulated by SuperDex's implicit soft-body solver.

SuperDex authors volumetric soft actors through ``create_tet_mesh_shape`` and
``Scene.create_soft_actor``. Its ``SceneBatchExecutor`` rejects scenes holding
a soft actor (``std::bad_cast``), so this backend steps one native ``Scene``
per environment through ``Scene.step`` on the host bridge instead of the
rigid adapter's batch executor.

SuperDex exposes nodal positions but no nodal velocity query. Positions are
the actor-frame ``get_node_positions_local`` composed with the actor's root
transform, which the solver advances as the body moves. Velocities are a
backward finite difference of the published positions over the simulation
step and are declared ``APPROXIMATE``; nodal forces are unsupported because
``set_external_forces_on_dofs`` refuses volumetric soft actors.

Query results are published only after a step and are lazy on read, so the
backend serves the last committed (or rest) positions until the next advance
rather than stale solver output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from unisim.backend.deformable import DeformableBackend, DeformableState
from unisim.scene.deformables import DeformableSceneCfg

from .dependencies import SuperDexDependencyError, load_superdex_dependencies
from .runtime import acquire_runtime, release_runtime


def _quat_to_matrix(xyzw: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a SuperDex ``Quaternion.tolist()``, which is ``[x, y, z, w]``."""
    x, y, z, w = (float(value) for value in xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rest_positions(mesh: Any, num_envs: int) -> np.ndarray:
    return np.broadcast_to(mesh.vertices, (num_envs, *mesh.vertices.shape)).copy()


class SuperdexDeformableBackend(DeformableBackend):
    """One CPU ``Scene`` per environment, each holding the declared soft meshes."""

    backend_type = "superdex"

    def __init__(
        self,
        scene: DeformableSceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        material_model: str = "neo_hookean",
    ) -> None:
        super().__init__(scene, num_envs, sim_dt)
        if material_model not in {"neo_hookean", "st_venant_kirchhoff"}:
            raise ValueError("superdex material_model must be neo_hookean or st_venant_kirchhoff")
        for mesh in scene.meshes:
            if np.asarray(mesh.elements).shape[1] != 4:
                raise NotImplementedError(
                    f"superdex supports tetrahedral meshes only; {mesh.name!r} is a shell"
                )
        self._material_model = material_model
        try:
            self._p, _ = load_superdex_dependencies()
        except SuperDexDependencyError:
            self._closed = True
            raise
        acquire_runtime(self._p)
        self._held = True
        self._scenes: list[Any] = []
        self._actors: dict[str, list[Any]] = {mesh.name: [] for mesh in scene.meshes}
        rest = {mesh.name: _rest_positions(mesh, num_envs) for mesh in scene.meshes}
        # ``_published`` is what readers see; ``_baseline`` is the finite-difference
        # origin of the last advance. They diverge after a selected commit.
        self._published: dict[str, np.ndarray] = {
            name: value.copy() for name, value in rest.items()
        }
        self._baseline: dict[str, np.ndarray] = rest
        self._stepped = False
        self._advance_dt = float(sim_dt)
        try:
            for _ in range(num_envs):
                self._scenes.append(self._build_scene())
        except BaseException:
            self.close()
            raise

    def _build_scene(self) -> Any:
        p = self._p
        native = p.create_scene(f"unisim_fem_{len(self._scenes)}")
        native.set_gravity((0.0, 0.0, float(self.scene.gravity)))
        if self.scene.ground:
            native.create_rigid_actor(
                p.RigidActorParams(
                    name="ground",
                    shape=p.create_plane_shape((0.0, 0.0, 1.0), 0.0),
                    is_static=True,
                )
            )
        neo_hookean = self._material_model == "neo_hookean"
        for mesh in self.scene.meshes:
            law_kwargs = {
                "youngs_modulus": float(mesh.youngs_modulus),
                "poisson_ratio": float(mesh.poisson_ratio),
            }
            if neo_hookean:
                material = p.SoftMaterialParams(
                    type=p.SoftMaterialType.NEO_HOOKEAN,
                    neo_hookean=p.NeoHookeanMaterialParams(**law_kwargs),
                    density=float(mesh.density),
                )
            else:
                material = p.SoftMaterialParams(
                    type=p.SoftMaterialType.ST_VENANT_KIRCHHOFF,
                    st_venant_kirchhoff=p.StVenantKirchhoffMaterialParams(**law_kwargs),
                    density=float(mesh.density),
                )
            shape = p.create_tet_mesh_shape(
                np.asarray(mesh.vertices, dtype=np.float64).reshape(-1),
                np.asarray(mesh.elements, dtype=np.int32).reshape(-1),
            )
            actor = native.create_soft_actor(
                p.SoftActorParams(name=mesh.name, shape=shape, material=material)
            )
            actor.register_query(p.QueryType.NODE_POSITIONS)
            self._actors[mesh.name].append(actor)
        return native

    def _world_positions(self, name: str) -> np.ndarray:
        if not self._stepped:
            return self._published[name].copy()
        rows = []
        for actor in self._actors[name]:
            local = np.asarray(actor.get_node_positions_local(), dtype=np.float64).reshape(-1, 3)
            transform = actor.get_root_transform()
            rotation = _quat_to_matrix(transform.rotation.tolist())
            rows.append(local @ rotation.T + np.asarray(transform.translation, dtype=np.float64))
        return np.stack(rows).astype(np.float32)

    def _read_state(self, name: str) -> DeformableState:
        positions = self._world_positions(name)
        velocities = (positions - self._baseline[name]) / np.float32(self._advance_dt)
        return DeformableState(positions, velocities)

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        for name, state in states.items():
            actors = self._actors[name]
            for index, row in enumerate(rows):
                actor = actors[int(row)]
                transform = actor.get_root_transform()
                rotation = _quat_to_matrix(transform.rotation.tolist())
                translation = np.asarray(transform.translation, dtype=np.float64)
                # world = R @ local + t, so the actor-frame commit is R^T (world - t).
                local = (state.positions[index].astype(np.float64) - translation) @ rotation
                actor.set_node_positions_local(np.ascontiguousarray(local).reshape(-1))
                # Nodal velocities live in the actor frame as well.
                local_velocity = state.velocities[index].astype(np.float64) @ rotation
                actor.set_node_velocities_local(np.ascontiguousarray(local_velocity).reshape(-1))
            committed = self._published[name].copy()
            committed[rows] = state.positions
            self._published[name] = committed
            # A committed row has no finite-difference history until it advances.
            self._baseline[name] = committed.copy()
        # The lazy solver query still holds the previous frame until the next step.
        self._stepped = False

    def _advance(self, nsteps: int) -> None:
        # The finite difference spans the whole advance, so the baseline is the
        # state served before the first substep, not the one after it.
        self._baseline = {name: self._world_positions(name) for name in self._meshes}
        self._advance_dt = self.sim_dt * nsteps
        self._stepped = True
        for _ in range(nsteps):
            for native in self._scenes:
                native.step(self.sim_dt)
        self._published = {name: self._world_positions(name) for name in self._meshes}

    def _close_native(self) -> None:
        for native in self._scenes:
            self._p.destroy_scene(native)
        self._scenes.clear()
        for actors in self._actors.values():
            actors.clear()
        if self._held:
            self._held = False
            release_runtime(self._p)

    def get_deformable_nodal_force(
        self, name: str, forces: np.ndarray, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> None:
        """Refuse nodal forces: SuperDex rejects them on volumetric soft actors."""
        raise NotImplementedError(
            "superdex volumetric soft actors do not accept external nodal forces"
        )
