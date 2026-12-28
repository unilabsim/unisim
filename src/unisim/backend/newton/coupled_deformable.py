"""Native coupled MuJoCo/VBD simulation and device-resident mesh state."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from unisim.backend.deformable import deformable_slices
from unisim.scene.deformables import DeformableMesh


def add_deformable_mesh(builder: Any, wp: Any, mesh: DeformableMesh, radius: float) -> None:
    """Author one portable mesh using the native material and connectivity mapping."""
    start = builder.particle_count
    mu, lam = mesh.lame_parameters
    arguments = dict(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        scale=1.0,
        vertices=mesh.vertices.tolist(),
        indices=mesh.elements.ravel().tolist(),
        label=mesh.name,
        particle_radius=radius,
    )
    if mesh.is_volume:
        builder.add_soft_mesh(
            **arguments,
            density=mesh.density,
            k_mu=mu,
            k_lambda=lam,
        )
    else:
        assert mesh.thickness is not None
        # Plane-stress membrane moduli integrated through thickness.
        thickness = mesh.thickness
        plane_lambda = mesh.youngs_modulus * mesh.poisson_ratio / (1 - mesh.poisson_ratio**2)
        builder.add_cloth_mesh(
            **arguments,
            density=mesh.density * thickness,
            tri_ke=mu * thickness,
            tri_ka=plane_lambda * thickness,
            edge_ke=mesh.youngs_modulus * thickness**3 / (12 * (1 - mesh.poisson_ratio**2)),
        )
    end = builder.particle_count
    if end - start != len(mesh.vertices):
        raise RuntimeError(f"Newton changed the vertex count of {mesh.name!r}")


class CoupledDeformables:
    """Own the particle plane of a Newton model and its native proxy solver.

    The MuJoCo subsolver retains articulated dynamics, actuator semantics and
    rigid contacts. VBD sees the rigid shapes as collision proxies and returns
    contact impulse feedback to that subsolver. The solver's parent-model
    particle state is the public state plane.
    """

    def __init__(
        self,
        meshes: tuple[DeformableMesh, ...],
        num_envs: int,
        newton: Any,
        warp: Any,
        device: str,
        *,
        iterations: int,
        radius: float,
        margin: float,
    ) -> None:
        self.meshes = meshes
        self.num_envs = num_envs
        self.newton = newton
        self.warp = warp
        self.device = device
        self.iterations = iterations
        self.radius = radius
        self.margin = margin
        self.views: dict[str, dict[str, Any]] = {}
        self.rest: dict[str, Any] = {}
        self.forces: dict[str, Any] = {}
        self._slices, self.vertices_per_env = deformable_slices(meshes)
        self.force_storage: Any = None
        self.solver: Any = None

    def augment_template(self, builder: Any) -> None:
        if builder.particle_count:
            raise NotImplementedError("coupled Newton requires particles declared by SceneCfg")
        for mesh in self.meshes:
            add_deformable_mesh(builder, self.warp, mesh, self.radius)

    def create_solver(self, model: Any, create_rigid_solver: Callable[[Any], Any]) -> Any:
        from newton.solvers.experimental.coupled import SolverCoupledProxy

        expected = (self.num_envs, self.vertices_per_env, 3)
        vertices = model.particle_q.numpy().reshape(expected)
        for mesh in self.meshes:
            if not np.allclose(vertices[:, self._slices[mesh.name]], mesh.vertices[None]):
                raise RuntimeError(f"Newton changed the nodal order of {mesh.name!r}")
        world = model.particle_world.numpy().reshape(expected[:2])
        if not np.array_equal(
            world, np.broadcast_to(np.arange(self.num_envs)[:, None], world.shape)
        ):
            raise RuntimeError("Newton changed the deformable environment layout")
        bodies = tuple(range(model.body_count))
        joints = tuple(range(model.joint_count))
        particles = tuple(range(model.particle_count))
        self.force_storage = self.warp.zeros(
            model.particle_count, dtype=self.warp.vec3, device=self.device
        )

        def soft_collision_only(view: Any) -> None:
            # The rigid subsolver already resolves shape/shape collision. VBD
            # must only feed back interactions with its own particles.
            flags = view.shape_flags.numpy()
            flags &= ~int(self.newton.ShapeFlags.COLLIDE_SHAPES)
            view.shape_flags = self.warp.array(flags, dtype=self.warp.int32, device=self.device)

        def soft_solver(view: Any) -> Any:
            return self.newton.solvers.SolverVBD(
                view,
                iterations=self.iterations,
                particle_enable_self_contact=True,
                particle_self_contact_radius=2 * self.radius,
                particle_self_contact_margin=self.margin,
                rigid_body_particle_contact_buffer_size=max(256, self.vertices_per_env),
                rigid_contact_hard=False,
            )

        self.solver = SolverCoupledProxy(
            model,
            entries=[
                SolverCoupledProxy.Entry(
                    name="rigid", solver=create_rigid_solver, bodies=bodies, joints=joints
                ),
                SolverCoupledProxy.Entry(
                    name="soft",
                    solver=soft_solver,
                    particles=particles,
                    configure_view=soft_collision_only,
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="rigid",
                        destination="soft",
                        bodies=bodies,
                        collision_pipeline=lambda view: self.newton.CollisionPipeline(
                            view, soft_contact_margin=self.margin
                        ),
                        collide_interval=1,
                    ),
                ]
            ),
        )
        return self.solver.solver("rigid")

    def bind_state(self, state: Any, state_out: Any) -> None:
        import torch

        # SolverCoupled distributes input to private subsolver states before
        # reconciling output into the parent. Both parent buffers can therefore
        # share the particle storage, while rigid state retains ping-pong buffers.
        # Torch aliases this canonical native storage without a publication copy.
        state_out.particle_q = state.particle_q
        state_out.particle_qd = state.particle_qd
        shape = (self.num_envs, self.vertices_per_env, 3)
        with torch.inference_mode(False), torch.no_grad():
            positions = self.warp.to_torch(state.particle_q).reshape(shape)
            velocities = self.warp.to_torch(state.particle_qd).reshape(shape)
            forces = self.warp.to_torch(self.force_storage).reshape(shape)
            for mesh in self.meshes:
                part = self._slices[mesh.name]
                self.views[mesh.name] = {
                    "positions": positions[:, part],
                    "velocities": velocities[:, part],
                }
                self.forces[mesh.name] = forces[:, part]
                self.rest[mesh.name] = torch.tensor(
                    mesh.vertices.copy(), dtype=torch.float32, device=positions.device
                )

    def step(self, state: Any, state_out: Any, control: Any, dt: float) -> None:
        self.warp.copy(state.particle_f, self.force_storage)
        self.solver.step(state, state_out, control, None, dt)

    def restore_rows(self, rows: Any) -> None:
        import torch

        with torch.no_grad():
            for name, views in self.views.items():
                views["positions"][rows] = self.rest[name]
                views["velocities"][rows] = 0.0

    def write_rows(self, name: str, rows: Any, positions: Any, velocities: Any) -> None:
        import torch

        views = self.views[name]
        with torch.no_grad():
            views["positions"][rows] = positions
            views["velocities"][rows] = velocities
