"""PhysX mesh authoring and nodal shared-memory context for the Isaac Sim worker.

The host sends immutable mesh descriptors once; a packed shared-memory plane
carries the runtime positions and velocities. Kit is imported only on INIT.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def author_deformable_meshes(
    stage: Any, meshes: list[dict[str, Any]], env_paths: list[str], origins: np.ndarray
) -> None:
    """Author native PhysX deformables under each mapped environment."""
    from omni.physx.scripts import deformableUtils
    from pxr import PhysxSchema, Usd, UsdGeom, UsdShade, Vt

    for mesh in meshes:
        mesh["vertices"] = np.asarray(mesh["vertices"], dtype=np.float32)
        mesh["elements"] = np.asarray(mesh["elements"], dtype=np.int32)
    for column, mesh in enumerate(meshes):
        elements = mesh["elements"]
        volume = elements.shape[1] == 4
        material = UsdShade.Material.Define(stage, f"/World/unisim_deformable_material_{column}")
        material_prim = material.GetPrim()
        for schema in ("OmniPhysicsBaseMaterialAPI", "OmniPhysicsDeformableMaterialAPI"):
            if not material_prim.ApplyAPI(schema):
                raise RuntimeError(f"PhysX deformable beta schema is unavailable: {schema}")
        material_prim.GetAttribute("omniphysics:density").Set(mesh["density"])
        material_prim.GetAttribute("omniphysics:youngsModulus").Set(mesh["youngs_modulus"])
        material_prim.GetAttribute("omniphysics:poissonsRatio").Set(mesh["poisson_ratio"])
        if not volume:
            if not material_prim.ApplyAPI("OmniPhysicsSurfaceDeformableMaterialAPI"):
                raise RuntimeError("PhysX surface deformable material schema is unavailable")
            material_prim.GetAttribute("omniphysics:surfaceThickness").Set(mesh["thickness"])
            bending = mesh["youngs_modulus"] / (12 * (1 - mesh["poisson_ratio"] ** 2))
            material_prim.GetAttribute("omniphysics:surfaceBendStiffness").Set(bending)
        for row, env_path in enumerate(env_paths):
            path = f"{env_path}/unisim_deformable_{column}"
            world_vertices = mesh["vertices"] + origins[row]
            points = Vt.Vec3fArray.FromNumpy(world_vertices)
            if volume:
                native = UsdGeom.TetMesh.Define(stage, path)
                native.GetPointsAttr().Set(points)
                native.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray.FromNumpy(elements))
                native.GetSurfaceFaceVertexIndicesAttr().Set(
                    UsdGeom.TetMesh.ComputeSurfaceFaces(native, Usd.TimeCode.Default())
                )
                ok = deformableUtils.set_physics_volume_deformable_body(stage, native.GetPath())
            else:
                native = UsdGeom.Mesh.Define(stage, path)
                native.GetPointsAttr().Set(points)
                native.GetFaceVertexCountsAttr().Set([3] * len(elements))
                native.GetFaceVertexIndicesAttr().Set(elements.ravel().tolist())
                ok = deformableUtils.set_physics_surface_deformable_body(stage, native.GetPath())
            if not ok:
                raise RuntimeError(f"failed to author deformable body {path}")
            if mesh.get("flex_radius") is not None:
                # PhysX otherwise infers a centimetre-scale rest gap, even for
                # sub-millimetre shells. Keep a positive contact detection margin.
                radius = float(mesh["flex_radius"])
                collision = PhysxSchema.PhysxCollisionAPI.Apply(native.GetPrim())
                collision.CreateRestOffsetAttr().Set(radius)
                collision.CreateContactOffsetAttr().Set(2 * radius)
            native.SetResetXformStack(True)
            native.GetExtentAttr().Set(
                Vt.Vec3fArray.FromNumpy(
                    np.stack(
                        (
                            world_vertices.min(axis=0),
                            world_vertices.max(axis=0),
                        )
                    )
                )
            )
            UsdShade.MaterialBindingAPI.Apply(native.GetPrim()).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )


def bind_deformable_meshes(
    meshes: list[dict[str, Any]], env_paths: list[str], origins: np.ndarray
) -> tuple[Any, dict[str, tuple[Any, np.ndarray, slice]]]:
    """Audit the frozen native node/element ordering before exposing a view."""
    import omni.physics.tensors as tensors

    count = len(env_paths)
    views: dict[str, tuple[Any, np.ndarray, slice]] = {}
    sim_view = tensors.create_simulation_view("torch")
    offset = 0
    for column, mesh in enumerate(meshes):
        volume = mesh["elements"].shape[1] == 4
        pattern = f"/World/envs/env_*/unisim_deformable_{column}"
        make_view = (
            sim_view.create_volume_deformable_body_view
            if volume
            else sim_view.create_surface_deformable_body_view
        )
        view = make_view(pattern)
        paths = tuple(str(path) for path in view.prim_paths)
        expected = tuple(f"{env}/unisim_deformable_{column}" for env in env_paths)
        if len(paths) != count or set(paths) != set(expected):
            raise RuntimeError(f"PhysX did not bind the expected bodies for {mesh['name']}")
        index = np.asarray([paths.index(path) for path in expected], dtype=np.int32)
        vertices = len(mesh["vertices"])
        if view.max_simulation_nodes_per_body != vertices:
            raise RuntimeError(f"PhysX changed the vertex count of {mesh['name']}")
        rest = view.get_rest_nodal_positions().detach().cpu().numpy()[index]
        if rest.shape != (count, vertices, 3) or not np.allclose(
            rest, mesh["vertices"][None] + origins, atol=1e-6
        ):
            raise RuntimeError(f"PhysX changed the rest node ordering of {mesh['name']}")
        elements = view.get_simulation_element_indices().detach().cpu().numpy()
        expected_elements = {tuple(sorted(element)) for element in mesh["elements"]}
        if elements.shape[1:] != mesh["elements"].shape or any(
            {tuple(sorted(element)) for element in row} != expected_elements for row in elements
        ):
            raise RuntimeError(f"PhysX changed the element connectivity of {mesh['name']}")
        part = slice(offset, offset + vertices)
        views[mesh["name"]] = view, index, part
        offset += vertices
    return sim_view, views


def write_nodal_rows(view: Any, rows: Any, positions: Any, velocities: Any) -> None:
    """PhysX expects full frames with selected native int32 indices."""
    pos = view.get_simulation_nodal_positions().clone()
    vel = view.get_simulation_nodal_velocities().clone()
    pos[rows] = positions
    vel[rows] = velocities
    indices = rows.int()
    view.set_simulation_nodal_positions(pos, indices)
    view.set_simulation_nodal_velocities(vel, indices)
