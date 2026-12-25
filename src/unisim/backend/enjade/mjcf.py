"""Translate a MuJoCo ``MjSpec`` articulation into a URDF that EnJade can load.

EnJade only loads robots from URDF (``yourdfpy``) and has no MJCF support, but
the UniLab task pattern authors robots as MJCF scene fragments. This module is
the cold-path bridge: it walks the compiled ``MjSpec`` (so ``<include>`` and
``<default>`` inheritance are already expanded) and emits one URDF ``<link>``
per body, one URDF ``<joint>`` per revolute/prismatic joint, box/sphere/
cylinder/mesh collision geometry, and the body inertia.

Scope is deliberately narrow and fails closed: EnJade supports only
revolute/prismatic joints, so ball/free joints, sites used as sensors,
capsules, planes and height fields are refused with the reason rather than
approximated. Sites are not translated into URDF; the EnJade adapter binds
them separately as ``position`` sensors through :func:`site_sensors`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


class MjcfTranslationError(ValueError):
    """The MJCF articulation uses a construct the URDF bridge does not cover."""


def _vec(values: Any) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64).reshape(-1)]


def _quat_wxyz_to_xyzw(quat: Any) -> list[float]:
    w, x, y, z = _vec(quat)
    return [x, y, z, w]


@dataclass(frozen=True)
class SiteSensor:
    """A MuJoCo site rendered as an EnJade ``position`` link sensor."""

    name: str
    body: str
    offset: tuple[float, float, float]


def _geom_to_urdf(
    geom: Any, spec: Any, mesh_dir: Path, asset_dir: Path | None
) -> ET.Element | None:
    geometry = ET.SubElement(ET.Element("dummy"), "geometry")
    kind = geom.type
    if kind.name == "mjGEOM_BOX":
        ET.SubElement(
            geometry, "box", size=" ".join(f"{v:.9g}" for v in (2.0 * np.asarray(geom.size)))
        )
    elif kind.name == "mjGEOM_SPHERE":
        ET.SubElement(geometry, "sphere", radius=f"{2.0 * float(geom.size[0]) / 2.0:.9g}")
    elif kind.name == "mjGEOM_CYLINDER":
        ET.SubElement(
            geometry,
            "cylinder",
            radius=f"{float(geom.size[0]):.9g}",
            length=f"{2.0 * float(geom.size[1]):.9g}",
        )
    elif kind.name == "mjGEOM_MESH":
        mesh = spec.mesh(geom.meshname)
        source = Path(mesh.file) if mesh.file else None
        if source is None:
            raise MjcfTranslationError(
                f"mesh geom {geom.name!r} has no file-backed asset; URDF export needs a mesh file"
            )
        ET.SubElement(geometry, "mesh", filename=str(mesh_dir / source))
    elif kind.name == "mjGEOM_CAPSULE":
        # URDF has no capsule primitive. EnJade's own Panda URDF carries every
        # collision shape as a mesh, so a capsule is exported as a trimesh
        # capsule mesh rather than approximated by a cylinder.
        ET.SubElement(geometry, "mesh", filename=str(_capsule_mesh(geom, asset_dir or mesh_dir)))
    else:
        raise MjcfTranslationError(
            f"geom {geom.name!r} of type {kind.name} has no URDF counterpart; "
            "EnJade accepts box, sphere, cylinder and mesh collision geometry"
        )
    origin = ET.Element("origin")
    origin.set("xyz", " ".join(f"{v:.9g}" for v in _vec(geom.pos)))
    origin.set("rpy", " ".join(f"{v:.9g}" for v in _quat_to_rpy(geom.quat)))
    collision = ET.Element("collision", name=geom.name or "")
    collision.append(origin)
    collision.append(geometry)
    return collision


def _capsule_mesh(geom: Any, mesh_dir: Path) -> Path:
    import trimesh

    radius, half_length = float(geom.size[0]), float(geom.size[1])
    out = mesh_dir / f"unisim_capsule_{geom.name or geom.id}_{radius:.6g}_{half_length:.6g}.obj"
    if not out.exists():
        mesh = trimesh.creation.capsule(radius=radius, height=2.0 * half_length, count=[16, 16])
        mesh.export(out)
    return out


def _unit_quat(quat: Any) -> np.ndarray:
    """Normalize a MuJoCo quaternion.

    ``MjsBody.quat`` returns the literal MJCF attribute (for example
    ``"1 1 0 0"`` for a 90-degree turn) without normalizing it, so every
    rotation derived from the spec must normalize first.
    """
    values = np.asarray(_vec(quat), dtype=np.float64)
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm <= 0.0:
        raise MjcfTranslationError(f"invalid quaternion {values.tolist()}")
    return values / norm


def _quat_to_rpy(quat: Any) -> list[float]:
    w, x, y, z = _unit_quat(quat)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [float(roll), float(pitch), float(yaw)]


def _joint_to_urdf(joint: Any, parent: str, child: str, child_body: Any) -> ET.Element:
    kind = joint.type.name
    if kind == "mjJNT_HINGE":
        joint_type = "revolute"
    elif kind == "mjJNT_SLIDE":
        joint_type = "prismatic"
    else:
        raise MjcfTranslationError(
            f"joint {joint.name!r} is {kind}; EnJade supports only revolute and prismatic joints"
        )
    element = ET.Element("joint", name=joint.name, type=joint_type)
    ET.SubElement(element, "parent", link=parent)
    ET.SubElement(element, "child", link=child)
    ET.SubElement(element, "axis", xyz=" ".join(f"{v:.9g}" for v in _vec(joint.axis)))
    # URDF places the joint frame at the child body's pose in the parent
    # (MJCF ``body.pos``/``body.quat``); MJCF ``joint.pos`` is the axis location
    # inside the child frame, which URDF expresses by the axis itself.
    origin = ET.SubElement(element, "origin")
    origin.set("xyz", " ".join(f"{v:.9g}" for v in _vec(child_body.pos)))
    origin.set("rpy", " ".join(f"{v:.9g}" for v in _quat_to_rpy(child_body.quat)))
    if joint.limited:
        ET.SubElement(
            element,
            "limit",
            lower=f"{float(joint.range[0]):.9g}",
            upper=f"{float(joint.range[1]):.9g}",
            effort="0",
            velocity="0",
        )
    return element


def _diag_to_body_frame(diag: Any, quat: Any) -> list[float]:
    """Rotate a principal-axis diagonal inertia into the body frame."""
    w, x, y, z = _unit_quat(quat)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    tensor = rotation @ np.diag(_vec(diag)) @ rotation.T
    return [
        float(tensor[0, 0]),
        float(tensor[1, 1]),
        float(tensor[2, 2]),
        float(tensor[0, 1]),
        float(tensor[0, 2]),
        float(tensor[1, 2]),
    ]


def _fixed_joint(parent: str, body: Any) -> ET.Element:
    element = ET.Element("joint", name=f"{parent}_to_{body.name}_fixed", type="fixed")
    ET.SubElement(element, "parent", link=parent)
    ET.SubElement(element, "child", link=body.name)
    origin = ET.SubElement(element, "origin")
    origin.set("xyz", " ".join(f"{v:.9g}" for v in _vec(body.pos)))
    origin.set("rpy", " ".join(f"{v:.9g}" for v in _quat_to_rpy(body.quat)))
    return element


def _link_to_urdf(
    body: Any, spec: Any, model: Any, mesh_dir: Path, asset_dir: Path | None
) -> ET.Element:
    link = ET.Element("link", name=body.name)
    # Inertia comes from the compiled model: MuJoCo resolves geom-derived
    # inertia and principal-axis frames there, while the spec leaves
    # ``MjsBody.inertia`` at zero for bodies declared with ``diaginertia``.
    model_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body.name)
    mass = float(model.body_mass[model_body])
    if mass > 0:
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value=f"{mass:.9g}")
        ixx, iyy, izz, ixy, ixz, iyz = _diag_to_body_frame(
            model.body_inertia[model_body], model.body_iquat[model_body]
        )
        origin = ET.SubElement(inertial, "origin")
        origin.set("xyz", " ".join(f"{v:.9g}" for v in _vec(model.body_ipos[model_body])))
        origin.set("rpy", "0 0 0")
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f"{ixx:.9g}",
            iyy=f"{iyy:.9g}",
            izz=f"{izz:.9g}",
            ixy=f"{ixy:.9g}",
            ixz=f"{ixz:.9g}",
            iyz=f"{iyz:.9g}",
        )
    for geom in body.geoms:
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        collision = _geom_to_urdf(geom, spec, mesh_dir, asset_dir)
        if collision is not None:
            link.append(collision)
    return link


def collect_site_sensors(spec: Any, *, root_body: str | None = None) -> list[SiteSensor]:
    """Return the sites under the articulation root without exporting geometry.

    Used by the adapter to bind fingertip sensors before the URDF export runs,
    so a site pass never touches collision meshes.
    """
    world = spec.worldbody
    root = (
        world.bodies[0]
        if root_body is None
        else next((b for b in world.bodies if b.name == root_body), None)
    )
    if root is None:
        raise MjcfTranslationError(f"root body {root_body!r} is not a direct child of the world")
    sites: list[SiteSensor] = []

    def walk(body: Any) -> None:
        for site in body.sites:
            if site.name:
                sites.append(
                    SiteSensor(name=site.name, body=body.name, offset=tuple(_vec(site.pos)))  # type: ignore[arg-type]
                )
        for child in body.bodies:
            walk(child)

    walk(root)
    return sites


def translate_spec_to_urdf(
    spec: Any, *, root_body: str | None = None, asset_dir: Path | None = None
) -> tuple[ET.ElementTree, list[SiteSensor]]:
    """Return ``(urdf, site_sensors)`` for the articulation rooted at ``root_body``.

    ``root_body`` defaults to the first child of the world body. Every body
    below it becomes a link; joints attach child to parent, and a jointless
    child body becomes a ``fixed`` joint that EnJade merges into its parent.
    Sites below the root become ``position`` sensor specs bound to their
    owning body. Mesh paths are rewritten relative to ``asset_dir`` so the
    exported URDF resolves them next to itself; generated capsule meshes are
    written there too.
    """
    world = spec.worldbody
    if root_body is None:
        if not world.bodies:
            raise MjcfTranslationError("the MJCF scene has no bodies below the world")
        root = world.bodies[0]
    else:
        root = next((b for b in world.bodies if b.name == root_body), None)
        if root is None:
            raise MjcfTranslationError(
                f"root body {root_body!r} is not a direct child of the world"
            )
    mesh_dir = Path(spec.meshdir) if spec.meshdir else Path(".")
    # Compile once so geom-derived inertia and principal axes are resolved.
    model = spec.compile()
    robot = ET.Element("robot", name=root.name)
    sites: list[SiteSensor] = []

    def walk(body: Any, parent_name: str | None) -> None:
        robot.append(_link_to_urdf(body, spec, model, mesh_dir, asset_dir))
        for site in body.sites:
            sites.append(
                SiteSensor(
                    name=site.name,
                    body=body.name,
                    offset=tuple(_vec(site.pos)),  # type: ignore[arg-type]
                )
            )
        if parent_name is not None:
            joints = [j for j in body.joints if j.type.name in ("mjJNT_HINGE", "mjJNT_SLIDE")]
            unsupported = [
                j for j in body.joints if j.type.name not in ("mjJNT_HINGE", "mjJNT_SLIDE")
            ]
            if unsupported:
                raise MjcfTranslationError(
                    f"body {body.name!r} carries {unsupported[0].type.name}; "
                    "EnJade supports only revolute and prismatic joints"
                )
            if not joints:
                # A jointless child body is a fixed attachment; EnJade merges
                # fixed URDF links into their parent physically.
                robot.append(_fixed_joint(parent_name, body))
                for child in body.bodies:
                    walk(child, body.name)
                return
            for joint in joints:
                robot.append(_joint_to_urdf(joint, parent_name, body.name, body))
        elif body.joints:
            # A composed UniLab prismatic entity has a compiler-created slide
            # on the root mount body. Export it as a normal URDF joint from a
            # synthetic fixed world link; EnJade then drives it like any other
            # joint while the vendor asset remains untouched.
            unsupported = [
                joint
                for joint in body.joints
                if joint.type.name not in ("mjJNT_HINGE", "mjJNT_SLIDE")
            ]
            if unsupported:
                raise MjcfTranslationError(
                    f"root body {body.name!r} carries {unsupported[0].type.name}; "
                    "EnJade supports only revolute and prismatic joints"
                )
            for joint in body.joints:
                robot.append(_joint_to_urdf(joint, "world", body.name, body))
        for child in body.bodies:
            walk(child, body.name)

    if root.joints:
        robot.insert(0, ET.Element("link", name="world"))
    walk(root, None)
    return ET.ElementTree(robot), sites


def write_urdf(tree: ET.ElementTree, path: Path) -> Path:
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path
