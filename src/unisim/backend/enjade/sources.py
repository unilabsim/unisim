"""Normalize portable and native scenes without changing caller-owned inputs."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from unisim.backend.mjcf_sites import world_site_positions
from unisim.scene.config import SceneCfg
from unisim.scene.deformables import DeformableMesh


def read_mjcf(path: str) -> Any:
    """Compile only on the cold path to resolve defaults, frames and actuator metadata."""
    import mujoco

    return mujoco.MjModel.from_xml_path(path)


def mjcf_root(model: Any) -> int:
    """Find the unique top-level subtree containing the robot joints."""
    roots = set(model.body_rootid[model.jnt_bodyid].tolist())
    if len(roots) != 1:
        raise NotImplementedError("EnJade MJCF requires one articulated root")
    return int(roots.pop())


def mjcf_static_poses(model: Any) -> dict[str, np.ndarray]:
    """Return fixed world poses, including static links omitted from the native model."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return {
        model.body(i).name: np.r_[data.xpos[i], data.xquat[i]]
        for i in range(model.nbody)
        if model.body_weldid[i] == 0 and model.body(i).name
    }


def mjcf_site_sensors(model: Any, sensors: Any) -> dict[str, dict[str, Any]]:
    """Bind named sites and framepos aliases to their compiled local frames."""
    import mujoco

    merged = {name: dict(value) for name, value in (sensors or {}).items()}
    sites = world_site_positions(mujoco, model, include_sites=True, require_all=False)
    for name, (body, offset) in sites.items():
        merged.setdefault(
            name,
            {
                "kind": "position",
                "link": model.body(body).name,
                "offset": offset.tolist(),
            },
        )
    return merged


def validate_mjcf_joints(model: Any, *, ignore_armature: bool) -> None:
    """Reject passive dynamics and joint frames the native parser cannot represent."""
    import mujoco

    if np.any(model.body_jntnum > 1):
        raise NotImplementedError("EnJade MJCF supports one scalar joint per body")
    if np.any(model.jnt_pos[model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE]):
        raise NotImplementedError("EnJade MJCF requires hinge anchors at the body origin")
    if np.any(model.qpos0):
        raise NotImplementedError("EnJade MJCF does not implement nonzero joint references")
    if np.any(model.jnt_stiffness) or np.any(model.dof_frictionloss):
        raise NotImplementedError("EnJade MJCF does not implement joint springs or frictionloss")
    if np.any(model.dof_armature):
        if not ignore_armature:
            raise NotImplementedError(
                "EnJade cannot represent MJCF joint armature. "
                "Set enjade_ignore_armature=True to explicitly omit reflected inertia."
            )
        warnings.warn("EnJade omits nonzero MJCF joint armature", RuntimeWarning, stacklevel=2)


def mjcf_drives(model: Any, robot: Any, *, position_control: bool = True) -> None:
    """Map direct, unit-gear position servos by joint, not XML actuator order."""
    import mujoco

    if not model.nu:
        return
    if (
        model.nu != model.njnt
        or np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT)
        or np.any(model.actuator_gear[:, 0] != 1)
        or len(set(model.actuator_trnid[:, 0])) != model.nu
    ):
        raise NotImplementedError("EnJade MJCF requires one direct unit-gear servo per joint")
    if not position_control:
        # Effort commands are generalized joint forces, never actuator targets.
        return
    by_name = {joint.name: joint for joint in robot.joints}
    for i, joint_id in enumerate(model.actuator_trnid[:, 0]):
        name = model.joint(joint_id).name
        kp = float(model.actuator_gainprm[i, 0])
        bias = model.actuator_biasprm[i]
        if (
            model.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_FIXED
            or model.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE
            or model.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_NONE
            or bias[0] != 0
            or bias[1] != -kp
            or bias[2] > 0
        ):
            raise NotImplementedError(f"Unsupported EnJade MJCF position servo on {name!r}")
        joint = by_name[name]
        joint.kp = kp
        joint.kd += float(-bias[2])


def mjcf_environment(model: Any, root: int) -> tuple[list[Any], list[Any]]:
    """Collect collidable fixed geometry outside the articulation in world space."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_fwdPosition(model, data)
    planes: list[Any] = []
    boxes: list[Any] = []
    for i, body in enumerate(model.geom_bodyid):
        if model.body_rootid[body] == root or not (
            model.geom_contype[i] or model.geom_conaffinity[i]
        ):
            continue
        if model.body_mocapid[body] >= 0:
            raise NotImplementedError("EnJade requires static environment geometry")
        rotation = data.geom_xmat[i].reshape(3, 3)
        center = data.geom_xpos[i]
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            normal = rotation[:, 2]
            planes.append((*normal, float(normal @ center)))
        elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
            boxes.append((i, center.copy(), rotation.copy(), model.geom_size[i].copy()))
        else:
            raise NotImplementedError(
                f"Unsupported EnJade environment geom {model.geom(i).name!r}: expected plane or box"
            )
    return planes, boxes


def _attach_boxes(robot: Any, boxes: list[Any], analytic: bool) -> None:
    """Keep finite colliders finite. Robot self-filtering must not suppress terrain."""
    from enjade.model.body_model import BodyModel
    from enjade.model.primitive import Primitive

    for i, center, rotation, size in boxes:
        name = f"__environment_{i}"
        if analytic:
            primitives: tuple[Any, ...] = (Primitive.box(size, rotation=rotation),)
            points, triangles = (), ()
        else:
            import trimesh

            mesh = trimesh.creation.box(extents=2 * size)
            points, triangles = mesh.vertices @ rotation.T, mesh.faces
            primitives = ()
        robot.bodies.append(
            BodyModel(
                points,
                triangles,
                1.0,
                np.eye(3),
                mode="static",
                name=name,
                translation=center,
                primitives=primitives,
            )
        )
        robot.link_frames[name] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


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


def _material(sdk: Any, mesh: DeformableMesh) -> Any:
    params = dict(young=mesh.youngs_modulus, poisson=mesh.poisson_ratio, density=mesh.density)
    if mesh.is_volume:
        if not hasattr(sdk, "SolidMaterial"):
            from .dependencies import EnJadeDependencyError

            raise EnJadeDependencyError("Update EnJade and rebuild its solid mass kernels")
        return sdk.SolidMaterial(**params)
    return sdk.ShellMaterial(thickness=mesh.thickness, **params)


def portable_meshes(sdk: Any, meshes: tuple[DeformableMesh, ...], existing: Any) -> dict[str, Any]:
    """Keep native cloth entries and build named FEM assets in declared SI units."""
    cloth = dict(existing or {})
    solids = {}
    for mesh in meshes:
        if mesh.name in cloth or mesh.name in solids:
            raise ValueError(f"deformable mesh {mesh.name!r} collides with native enjade_cloth")
        material = _material(sdk, mesh)
        if mesh.is_volume:
            solids[mesh.name] = sdk.SolidCfg(
                vertices=mesh.vertices, tets=mesh.elements, material=material
            )
        else:
            cloth[mesh.name] = sdk.ClothCfg(
                geometry=sdk.TriangleMeshCfg(vertices=mesh.vertices, faces=mesh.elements),
                material=material,
            )
    return {"cloth": cloth, "solids": solids} if solids else {"cloth": cloth}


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


def _resolve_mjcf_scene(
    sdk: Any,
    scene: SceneCfg,
    fixed: bool | None,
    position: Any,
    quaternion: Any,
    cloth: Any,
    planes: Any,
    model: Any,
    collision: dict[str, Any],
    analytic_static_boxes: bool | None,
    position_control: bool,
    ignore_armature: bool,
) -> tuple[Any, str | None, int | None]:
    """Bridge a UniLab-style MJCF scene fragment onto the native EnJade SceneCfg."""
    if scene.fragment_files:
        raise NotImplementedError(
            "enjade consumes one merged MJCF model_file; expand fragment_files upstream first"
        )
    path = str(Path(scene.model_file).resolve(strict=True))
    if fixed is False:
        raise NotImplementedError("EnJade MJCF bridging supports fixed-base articulations only")
    from enjade.model.robot import load_mjcf

    if cloth:
        raise ValueError("Declare MJCF cloth in SceneCfg.deformable_meshes")
    validate_mjcf_joints(model, ignore_armature=ignore_armature)
    root = mjcf_root(model)
    plane_rows, boxes = mjcf_environment(model, root)
    for plane in (planes or {}).values():
        plane_rows.append((*plane.normal, plane.offset))
    keyframes = None
    if scene.default_keyframe_name is not None:
        keyframes = mjcf_keyframe_joint_positions(model, scene.default_keyframe_name)
    # A top-level joint's transform is loaded by the native parser. A fixed
    # link without a parent joint instead needs the authored mount as base pose.
    if not model.body_jntnum[root]:
        if position is None:
            position = model.body_pos[root]
        if quaternion is None:
            quaternion = model.body_quat[root]
    robot = load_mjcf(
        path,
        fixed_base=True,
        position=(0, 0, 0) if position is None else position,
        quaternion=(1, 0, 0, 0) if quaternion is None else quaternion,
        joint_positions=keyframes,
        **collision,
    )
    mjcf_drives(model, robot, position_control=position_control)
    original_count = len(robot.bodies)
    if boxes:
        use_analytic = collision.get("analytic", False)
        if analytic_static_boxes is not None:
            use_analytic = analytic_static_boxes
        _attach_boxes(robot, boxes, use_analytic)
    if scene.deformable_meshes:
        (mesh,) = scene.deformable_meshes
        native_planes = {
            f"plane_{i}": sdk.PlaneCfg(normal=tuple(row[:3]), offset=row[3])
            for i, row in enumerate(plane_rows)
        }
        soft = sdk.SceneCfg(
            name=mesh.name,
            planes=native_planes,
            **portable_meshes(sdk, scene.deformable_meshes, None),
        ).to_model()
    else:
        soft = sdk.Model.mesh([], planes=plane_rows) if plane_rows else None
    result = robot.to_model(soft)
    if boxes and not robot.self_collision:
        excluded = result.data.excluded_body_pairs
        result.data.excluded_body_pairs = excluded[(excluded < original_count).all(axis=1)]
    return result, path, None


def mjcf_keyframe_joint_positions(model: Any, keyframe: str) -> dict[str, float]:
    import mujoco

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
    if key_id < 0:
        raise ValueError(f"MJCF scene has no keyframe {keyframe!r}")
    qpos = np.asarray(model.key_qpos[key_id], dtype=np.float64)
    result: dict[str, float] = {}
    for joint_id in range(model.njnt):
        kind = mujoco.mjtJoint(int(model.jnt_type[joint_id]))
        if kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f"keyframe {keyframe!r} contains unsupported joint {kind.name}")
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        result[name] = float(qpos[model.jnt_qposadr[joint_id]])
    return result


def resolve_source(
    sdk: Any,
    scene: Any,
    fixed: bool | None,
    position: Any,
    quaternion: Any,
    cloth: Any,
    planes: Any,
    *,
    mjcf: Any = None,
    analytic: bool | None = None,
    analytic_static_boxes: bool | None = None,
    affine_stiffness: float | None = None,
    self_collision: bool | None = None,
    position_control: bool = True,
    ignore_armature: bool = False,
) -> tuple[Any, str | None, int | None]:
    collision: dict[str, Any] = {}
    if affine_stiffness is not None:
        from unisim.scene.deformables import _positive

        collision["stiffness"] = _positive(affine_stiffness, "enjade_affine_stiffness")
    if analytic_static_boxes is not None and not (
        isinstance(scene, SceneCfg) and Path(scene.model_file).suffix.lower() == ".xml"
    ):
        raise ValueError("Static box representation requires an MJCF scene")
    if analytic is not None:
        collision["analytic"] = analytic
    if self_collision is not None:
        collision["self_collision"] = self_collision
    if collision and not (
        isinstance(scene, SceneCfg) and Path(scene.model_file).suffix.lower() in {".xml", ".urdf"}
    ):
        raise ValueError("Set collision options on the native EnJade scene or model")
    if isinstance(scene, SceneCfg):
        path = str(Path(scene.model_file).resolve(strict=True))
        if Path(path).suffix.lower() == ".xml":
            return _resolve_mjcf_scene(
                sdk,
                scene,
                fixed,
                position,
                quaternion,
                cloth,
                planes,
                mjcf if mjcf is not None else read_mjcf(path),
                collision,
                analytic_static_boxes,
                position_control,
                ignore_armature,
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
        if scene.entity_assets:
            raise ValueError("EnJade entity_assets scenes must have a composed model_file")
        robot = sdk.URDFCfg(
            path=path,
            fixed_base=True if fixed is None else fixed,
            position=(0, 0, 0) if position is None else position,
            quaternion=(1, 0, 0, 0) if quaternion is None else quaternion,
            **collision,
        )
        source = sdk.SceneCfg(
            robot=robot,
            planes=dict(planes or {}),
            **portable_meshes(sdk, scene.deformable_meshes, cloth),
        )
        return source, path, None if robot.fixed_base else 0
    if not isinstance(scene, (sdk.SceneCfg, sdk.Model)):
        raise TypeError("Expected unisim.SceneCfg, enjade.SceneCfg or enjade.Model")
    if any(value is not None for value in (position, quaternion, cloth, planes)):
        raise ValueError("Set base pose, cloth and planes on the native EnJade scene or model")
    if isinstance(scene, sdk.Model):
        root = model_root(scene)
        native_path = None
    else:
        if scene.robot is None:
            raise ValueError("UniSim requires an articulated robot in enjade.SceneCfg")
        native_path = str(Path(scene.robot.path).resolve(strict=True))
        root = None if scene.robot.fixed_base else 0
    if fixed is not None and fixed != (root is None):
        raise ValueError("enjade_fixed_base conflicts with the native EnJade scene or model")
    return scene, native_path, root
