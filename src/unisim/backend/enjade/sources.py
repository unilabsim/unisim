"""Normalize portable and native scenes without changing caller-owned inputs."""

from __future__ import annotations

from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from unisim.scene.config import SceneCfg
from unisim.scene.deformables import DeformableMesh

from .mjcf import (
    MjcfTranslationError,
    collect_site_sensors,
    translate_spec_to_urdf,
    write_urdf,
)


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


def mjcf_site_sensors(path: str, sensors: Any) -> dict[str, dict[str, Any]]:
    """Translate the MJCF scene's sites into EnJade ``position`` link sensors.

    A site at ``pos`` on body ``B`` becomes ``{kind: position, link: B, offset:
    pos}`` so the fingertip sensors of the UniLab MJCF task pattern work on
    EnJade without a hand-written ``enjade_sensors`` block. User-declared
    sensors win a name clash, and a site without a name is skipped.
    """
    import mujoco

    spec = mujoco.MjSpec.from_file(path)
    sites = collect_site_sensors(spec)
    merged: dict[str, dict[str, Any]] = {
        name: dict(value) for name, value in (sensors or {}).items()
    }
    for site in sites:
        if site.name and site.name not in merged:
            merged[site.name] = {"kind": "position", "link": site.body, "offset": list(site.offset)}
    return merged


def mjcf_robot_urdf(path: str, workspace: str | PathLike[str]) -> str:
    """Translate the MJCF articulation at ``path`` into a URDF under ``workspace``.

    EnJade loads robots only through URDF. The MJCF scene is compiled with
    ``MjSpec`` so ``<include>`` and ``<default>`` are already expanded, then
    exported link by link; capsule collision geoms become trimesh meshes next
    to the URDF. The returned path is what ``sdk.URDFCfg`` consumes.
    """
    import mujoco

    source = Path(path).resolve(strict=True)
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(source))
    tree, _ = translate_spec_to_urdf(spec, asset_dir=workspace)
    urdf = write_urdf(tree, workspace / f"{source.stem}.urdf")
    return str(urdf)


def mjcf_keyframe_joint_positions(path: str, keyframe: str) -> dict[str, float]:
    """Return ``{joint_name: qpos}`` for one named MJCF keyframe.

    Scalar hinge/slide joints map one value each; any other joint type in the
    keyframe fails closed because the URDF bridge cannot carry it.
    """
    import mujoco

    model = mujoco.MjSpec.from_file(path).compile()
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
    if key_id < 0:
        raise ValueError(f"MJCF scene has no keyframe {keyframe!r}")
    qpos = np.asarray(model.key_qpos[key_id], dtype=np.float64)
    positions: dict[str, float] = {}
    for joint_id in range(model.njnt):
        kind = mujoco.mjtJoint(int(model.jnt_type[joint_id]))
        if kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise MjcfTranslationError(
                f"keyframe {keyframe!r} spans a {kind.name} joint; the URDF bridge "
                "carries only hinge and slide joints"
            )
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        positions[name] = float(qpos[model.jnt_qposadr[joint_id]])
    return positions


def resolve_source(
    sdk: Any,
    scene: Any,
    fixed: bool | None,
    position: Any,
    quaternion: Any,
    cloth: Any,
    planes: Any,
    workspace: str | PathLike[str] | None = None,
) -> tuple[Any, str | None, int | None]:
    path: str | None
    if isinstance(scene, SceneCfg):
        path = str(Path(scene.model_file).resolve(strict=True))
        if Path(path).suffix.lower() == ".xml":
            return _resolve_mjcf_scene(
                sdk, scene, fixed, position, quaternion, cloth, planes, workspace
            )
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


def _tetrahedral_model(sdk: Any, mesh: DeformableMesh) -> Any:
    """Build one native EnJade Model.mesh from the portable tet declaration."""
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    elements = np.asarray(mesh.elements, dtype=np.int32)
    corners = vertices[elements]
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0)
    masses = np.zeros(len(vertices), dtype=np.float32)
    for element, volume in zip(elements, volumes, strict=True):
        masses[element] += float(mesh.density * volume / 4.0)
    if not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError(f"tetrahedral mesh {mesh.name!r} has invalid lumped vertex mass")
    return sdk.Model.mesh(
        vertices,
        tets=elements,
        mass=masses,
        solid=(float(mesh.youngs_modulus), float(mesh.poisson_ratio), 0.0),
        planes=[(0.0, 0.0, 1.0, 0.0)],
        name=mesh.name,
    )


def _resolve_mjcf_scene(
    sdk: Any,
    scene: SceneCfg,
    fixed: bool | None,
    position: Any,
    quaternion: Any,
    cloth: Any,
    planes: Any,
    workspace: str | PathLike[str] | None,
) -> tuple[Any, str | None, int | None]:
    """Bridge a UniLab-style MJCF scene fragment onto the native EnJade SceneCfg."""
    if scene.fragment_files:
        raise NotImplementedError(
            "enjade consumes one merged MJCF model_file; expand fragment_files upstream first"
        )
    path = str(Path(scene.model_file).resolve(strict=True))
    if fixed is False:
        raise NotImplementedError("EnJade MJCF bridging supports fixed-base articulations only")
    robot_path = mjcf_robot_urdf(path, workspace or Path(path).parent / ".enjade_urdf")
    joint_positions = None
    if scene.default_keyframe_name is not None:
        joint_positions = mjcf_keyframe_joint_positions(path, scene.default_keyframe_name)
    robot = sdk.URDFCfg(
        path=robot_path,
        fixed_base=True,
        position=(0, 0, 0) if position is None else position,
        quaternion=(1, 0, 0, 0) if quaternion is None else quaternion,
        joint_positions=joint_positions,
    )
    if any(mesh.is_volume for mesh in scene.deformable_meshes):
        # EnJade's SceneCfg compiler authors shells only. Volumetric portable
        # meshes use the same native Model.mesh primitive as the prepared .npz
        # path, then merge the loaded MJCF/URDF articulation into that model.
        from enjade.model.robot import load_urdf

        if any(not mesh.is_volume for mesh in scene.deformable_meshes):
            raise NotImplementedError(
                "EnJade MJCF bridging cannot mix portable tet and shell meshes in one model"
            )
        robot_model = load_urdf(
            robot_path,
            fixed_base=True,
            position=robot.position,
            quaternion=robot.quaternion,
            joint_positions=robot.joint_positions,
            analytic=True,
            self_collision=False,
        )
        soft_model = _tetrahedral_model(sdk, scene.deformable_meshes[0])
        return robot_model.to_model(soft_model), path, None
    cloth = portable_cloth(sdk, scene.deformable_meshes, cloth)
    source = sdk.SceneCfg(robot=robot, cloth=dict(cloth or {}), planes=dict(planes or {}))
    return source, path, None
