"""Normalize portable and native scenes without changing caller-owned inputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from unisim.scene.config import SceneCfg
from unisim.scene.deformables import DeformableMesh


def simulation_config(
    sdk: Any, cfg: Any, dt: float | None, sweeps: int | None, inner: int | None
) -> Any:
    if cfg is None:
        cfg = sdk.SimulationCfg(dt=0.01)
    elif not isinstance(cfg, sdk.SimulationCfg):
        raise TypeError("enjade_simulation_cfg must be an enjade.SimulationCfg")
    solver = cfg.solver if inner is None else replace(cfg.solver, inner=int(inner))
    return replace(
        cfg,
        dt=cfg.dt if dt is None else float(dt),
        sweeps=cfg.sweeps if sweeps is None else int(sweeps),
        solver=solver,
    )


def portable_cloth(sdk: Any, meshes: tuple[DeformableMesh, ...], existing: Any) -> dict[str, Any]:
    """Map portable shell meshes onto native ``enjade.ClothCfg`` entries.

    Triangle meshes become ``TriangleMeshCfg`` shells carrying the declared
    SI material. Tetrahedral meshes are refused here: EnJade only authors
    volumes through ``Model.mesh(tets=...)``, which the ``SceneCfg`` compile
    path cannot merge with a URDF articulation, so they need a native
    ``.npz`` model instead. ``existing`` native cloth entries keep their names;
    a portable mesh with a clashing name is an error rather than a silent
    override.
    """
    cloth: dict[str, Any] = dict(existing or {})
    for mesh in meshes:
        if mesh.name in cloth:
            raise ValueError(f"deformable mesh {mesh.name!r} collides with native enjade_cloth")
        elements = np.asarray(mesh.elements)
        if elements.shape[1] == 4:
            raise NotImplementedError(
                f"deformable mesh {mesh.name!r} is tetrahedral; EnJade accepts volumes only "
                "through a native .npz model, not through SceneCfg.deformable_meshes"
            )
        if mesh.thickness is None:
            raise ValueError(
                f"shell mesh {mesh.name!r} declares no thickness; EnJade shells need one"
            )
        cloth[mesh.name] = sdk.ClothCfg(
            geometry=sdk.TriangleMeshCfg(vertices=np.asarray(mesh.vertices), faces=elements),
            material=sdk.ShellMaterial(
                young=float(mesh.youngs_modulus),
                poisson=float(mesh.poisson_ratio),
                thickness=float(mesh.thickness),
                density=float(mesh.density),
            ),
        )
    return cloth


def model_root(model: Any) -> int | None:
    """A world-anchored joint has parent -1 and no floating root body."""
    if model.length_unit != "m" or model.mpm is not None:
        raise NotImplementedError("EnJade requires a model in metres without MPM particles")
    names = [b.name for b in model.bodies]
    if not model.joints or len(model.joint_names) != len(model.joints):
        raise ValueError("enjade requires named moving joints")
    if (
        not all(names)
        or len(set(names)) != len(names)
        or len(set(model.joint_names)) != len(model.joints)
    ):
        raise ValueError("EnJade requires unique nonempty body and joint names")
    parents = {j.child: j.parent for j in model.joints}
    if len(parents) != len(model.joints) or any(
        j.kind not in ("revolute", "prismatic") for j in model.joints
    ):
        raise NotImplementedError("EnJade requires a tree of revolute or prismatic joints")
    roots = set(range(len(names))) - parents.keys()
    if len(roots) > 1 or (roots and -1 in parents.values()):
        raise NotImplementedError("EnJade supports one rooted articulation")
    for child in parents:
        seen: set[int] = set()
        while child in parents:
            if child in seen:
                raise NotImplementedError("EnJade does not support closed joint chains")
            seen.add(child)
            child = parents[child]
    if not roots:
        return None
    root = roots.pop()
    return root if model.bodies[root].mode == "dynamic" else None


def resolve_source(
    sdk: Any,
    scene: Any,
    fixed: bool | None,
    position: Any,
    quaternion: Any,
    cloth: Any,
    planes: Any,
) -> tuple[Any, str | None, int | None]:
    path: str | None
    if isinstance(scene, SceneCfg):
        path = str(Path(scene.model_file).resolve(strict=True))
        if Path(path).suffix.lower() == ".npz":
            if scene.deformable_meshes:
                raise ValueError(
                    "a native .npz model already carries its deformables; "
                    "SceneCfg.deformable_meshes would duplicate them"
                )
            model, _, root = resolve_source(
                sdk, sdk.Model.load(path), fixed, position, quaternion, cloth, planes
            )
            return model, path, root
        cloth = portable_cloth(sdk, scene.deformable_meshes, cloth)
        robot = sdk.URDFCfg(
            path=path,
            fixed_base=True if fixed is None else fixed,
            position=(0, 0, 0) if position is None else position,
            quaternion=(1, 0, 0, 0) if quaternion is None else quaternion,
        )
        source = sdk.SceneCfg(robot=robot, cloth=dict(cloth or {}), planes=dict(planes or {}))
        return source, path, None if robot.fixed_base else 0

    if not isinstance(scene, (sdk.SceneCfg, sdk.Model)):
        raise TypeError("Expected unisim.SceneCfg, enjade.SceneCfg or enjade.Model")
    if any(value is not None for value in (position, quaternion, cloth, planes)):
        raise ValueError("Set base pose, cloth and planes on the native EnJade scene or model")
    if isinstance(scene, sdk.Model):
        root = model_root(scene)
        path = None
    else:
        if scene.robot is None:
            raise ValueError("UniSim requires an articulated robot in enjade.SceneCfg")
        path = str(Path(scene.robot.path).resolve(strict=True))
        root = None if scene.robot.fixed_base else 0
    if fixed is not None and fixed != (root is None):
        raise ValueError("enjade_fixed_base conflicts with the native EnJade scene or model")
    return scene, path, root
