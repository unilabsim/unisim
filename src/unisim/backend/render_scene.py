"""Cold-path public render-scene projections for MuJoCo-family adapters.

The projections read a visual twin (the model that carries the visual geoms)
and, when a physics model is given, verify that every posed body of that twin
is the same body in physics. The model is duck-typed through its public
arrays; mesh geoms go through the shared ``geom_mesh`` extraction, which loads
the optional MuJoCo package on this cold path. Heightfields become surface
triangle assets, textures are either rejected or flattened to their resolved
base color, and geoms of welded bodies fold into their nearest jointed or
mocap ancestor so the dynamic axis contains only bodies physics can pose.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..batch_render import CameraAxes, CameraSpec, RenderGeomType, RenderSceneDescription
from ..ray_query import RayMeshDescription
from ..utils.math import np_quat_apply, np_quat_mul
from ..visualization.mujoco_geom import geom_mesh

_GEOM_TYPES = {
    0: RenderGeomType.PLANE,
    2: RenderGeomType.SPHERE,
    3: RenderGeomType.CAPSULE,
    4: RenderGeomType.ELLIPSOID,
    5: RenderGeomType.CYLINDER,
    6: RenderGeomType.BOX,
    7: RenderGeomType.MESH,
}
_HFIELD = 1
_MESH = 7
_FIXED_CAMERA = 0
# Rendered geometry kinds whose size a model write cannot change: a plane is
# infinite and a mesh carries its scale in its vertices.
_SIZELESS_TYPES = (RenderGeomType.PLANE, RenderGeomType.MESH)
_DEFAULT_GEOM_RGBA = np.array([0.5, 0.5, 0.5, 1.0])
# ``mjtTextureRole`` slots that change a material's color.
_TEXTURE_COLOR_ROLES = (0, 1, 8)
_TEXTURE_BASE_COLOR = "mujoco:texture:base_color"
_TRANSFORM_ATOL = 1e-6
_PIN_RTOL = 1e-5
_PIN_ATOL = 1e-6
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


class _BodyTree:
    """Read-only parent-relative body offsets of one MuJoCo-family model."""

    def __init__(self, model: Any) -> None:
        self.mover = (np.asarray(model.body_jntnum) > 0) | (np.asarray(model.body_mocapid) >= 0)
        self.parent = np.asarray(model.body_parentid, dtype=np.intp)
        self.pos = np.asarray(model.body_pos, dtype=np.float64)
        self.quat = np.asarray(model.body_quat, dtype=np.float64)

    def nearest_mover(self, body: int) -> int:
        """Return the closest jointed or mocap body at or above ``body``, or ``-1``."""
        cursor = int(body)
        while cursor > 0 and not self.mover[cursor]:
            cursor = int(self.parent[cursor])
        return cursor if self.mover[cursor] else -1

    def parent_mover(self, body: int) -> int:
        """Return the nearest jointed or mocap ancestor of the mover ``body``, or ``-1``."""
        return self.nearest_mover(int(self.parent[body]))

    def transform(self, body: int, ancestor: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the pose of ``body`` relative to ``ancestor`` along fixed body offsets."""
        pos = np.zeros(3, dtype=np.float64)
        quat = _IDENTITY_QUAT.copy()
        cursor = int(body)
        while cursor != int(ancestor):
            pos = self.pos[cursor] + np_quat_apply(self.quat[cursor], pos)
            quat = np_quat_mul(self.quat[cursor], quat)
            cursor = int(self.parent[cursor])
        return pos, quat


def _body_aliases(model: Any) -> list[str]:
    names = [model.body(index).name for index in range(int(model.nbody))]
    aliases: list[str] = []
    occupied: set[str] = set()
    for index, name in enumerate(names):
        alias = name or f"body_{index}"
        if alias in occupied:
            raise ValueError(f"render body identity {alias!r} is not unique")
        aliases.append(alias)
        occupied.add(alias)
    return aliases


def _resolved_colors(model: Any) -> np.ndarray:
    """Resolve each geom's display color the way the native renderer does.

    A geom keeps its own rgba unless that rgba is the internal default and a
    material is assigned, in which case the material's rgba applies.
    """
    geom_rgba = np.array(model.geom_rgba, dtype=np.float64, copy=True)
    material_ids = np.asarray(model.geom_matid, dtype=np.intp)
    with_material = material_ids >= 0
    if not np.any(with_material):
        return geom_rgba
    is_default = np.all(np.isclose(geom_rgba, _DEFAULT_GEOM_RGBA, rtol=0.0, atol=1e-9), axis=1)
    inherit = with_material & is_default
    geom_rgba[inherit] = np.asarray(model.mat_rgba, dtype=np.float64)[material_ids[inherit]]
    return geom_rgba


def _textured_geoms(model: Any) -> np.ndarray:
    """Return which geoms reference a material that carries a color texture."""
    material_ids = np.asarray(model.geom_matid, dtype=np.intp)
    textured = np.zeros(material_ids.shape, dtype=np.bool_)
    if int(model.nmat) == 0:
        return textured
    slots = np.asarray(model.mat_texid, dtype=np.intp)[:, list(_TEXTURE_COLOR_ROLES)]
    has_texture = np.any(slots >= 0, axis=1)
    with_material = material_ids >= 0
    textured[with_material] = has_texture[material_ids[with_material]]
    return textured


def _mesh_asset(model: Any, kind: str, data_id: int) -> str:
    name = model.mesh(data_id).name if kind == "mesh" else model.hfield(data_id).name
    return f"mujoco:{kind}:{name if name else data_id}"


def _mesh_triangles(model: Any, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Copy one compiled mesh geom through ``geom_mesh`` and drop its zero-area faces."""
    extracted = geom_mesh(model, geom_id)
    if extracted is None:
        raise NotImplementedError(
            f"render projection found a mesh geom {model.geom(int(geom_id)).name!r} "
            "without an asset"
        )
    points = np.array(extracted[0], dtype=np.float32, copy=True)
    faces = np.array(extracted[1], dtype=np.int32, copy=True).reshape(-1, 3)
    triangles = points[faces]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    return points, faces[areas > 0.0].reshape(-1)


def _hfield_surface_triangles(model: Any, hfield_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the top surface of one heightfield with upward-wound faces."""
    rows = int(model.hfield_nrow[hfield_id])
    columns = int(model.hfield_ncol[hfield_id])
    address = int(model.hfield_adr[hfield_id])
    heights = np.asarray(
        model.hfield_data[address : address + rows * columns], dtype=np.float64
    ).reshape(rows, columns)
    half_x, half_y, elevation, _base = np.asarray(model.hfield_size[hfield_id], dtype=np.float64)
    grid_x, grid_y = np.meshgrid(
        np.linspace(-half_x, half_x, columns, dtype=np.float64),
        np.linspace(-half_y, half_y, rows, dtype=np.float64),
    )
    points = np.stack((grid_x, grid_y, heights * elevation), axis=-1).reshape(-1, 3)

    cells = np.arange((rows - 1) * (columns - 1), dtype=np.int64).reshape(rows - 1, columns - 1)
    row = cells // (columns - 1)
    column = cells % (columns - 1)
    lower_left = row * columns + column
    lower_right = lower_left + 1
    upper_left = lower_left + columns
    upper_right = upper_left + 1
    # Both faces wind counter-clockwise seen from above, so their normal is +z.
    faces = np.stack(
        (
            np.stack((lower_left, lower_right, upper_right), axis=-1),
            np.stack((lower_left, upper_right, upper_left), axis=-1),
        ),
        axis=2,
    ).reshape(-1, 3)
    return points, faces


def _same_transform(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> bool:
    """Compare two ``(pos, wxyz quat)`` transforms up to the quaternion sign."""
    if not np.allclose(first[0], second[0], rtol=0.0, atol=_TRANSFORM_ATOL):
        return False
    forward = np.linalg.norm(first[1] - second[1])
    flipped = np.linalg.norm(first[1] + second[1])
    return bool(min(forward, flipped) <= _TRANSFORM_ATOL)


def _require_poseable_movers(
    visual: _BodyTree,
    physics_model: Any,
    aliases: Sequence[str],
    movers: Sequence[int],
) -> None:
    """Fail closed when a posed visual body is not the same body in physics.

    Every posed body must exist under the same name in the physics model, be
    jointed or mocap there too, and sit at the same offset from its nearest
    posed ancestor, so a physics pose drives the visual geometry where it was
    authored.
    """
    physics = _BodyTree(physics_model)
    physics_index = {
        physics_model.body(index).name: index for index in range(int(physics_model.nbody))
    }
    for body in movers:
        alias = aliases[body]
        physics_body = physics_index.get(alias)
        if physics_body is None:
            raise NotImplementedError(
                f"render projection cannot pose visual body {alias!r}: it is absent from "
                "the physics model"
            )
        if not physics.mover[physics_body]:
            raise NotImplementedError(
                f"render projection cannot pose visual body {alias!r}: it is jointed or "
                "mocap in the visual model but static in the physics model"
            )
        visual_ancestor = visual.parent_mover(body)
        physics_ancestor = physics.parent_mover(physics_body)
        same_ancestor = visual_ancestor == physics_ancestor == -1 or (
            visual_ancestor >= 0
            and physics_ancestor >= 0
            and aliases[visual_ancestor] == physics_model.body(physics_ancestor).name
        )
        if not same_ancestor:
            raise NotImplementedError(
                f"render projection cannot pose visual body {alias!r}: its posed parent "
                "differs between the visual and physics models"
            )
        visual_offset = visual.transform(body, max(visual_ancestor, 0))
        physics_offset = physics.transform(physics_body, max(physics_ancestor, 0))
        if not _same_transform(visual_offset, physics_offset):
            raise NotImplementedError(
                f"render projection cannot pose visual body {alias!r}: its offset from "
                "its posed parent differs between the visual and physics models "
                f"({visual_offset[0].tolist()} versus {physics_offset[0].tolist()})"
            )


def _native_geom_index(model: Any, name: str) -> int:
    """Return the model geom index that one scene geom name came from."""
    try:
        return int(model.geom(name).id)
    except KeyError:
        pass
    if name.startswith("geom_") and name[5:].isdigit():
        # An unnamed geom carries its model index in its public alias.
        return int(name[5:])
    raise ValueError(f"render scene geom {name!r} is not a geom of the given model")


def resizable_render_geoms(
    model: Any, scene: RenderSceneDescription
) -> tuple[tuple[str, ...], np.ndarray]:
    """Return the names and sizes of the rendered geoms that physics can resize.

    Only spheres, boxes, capsules, cylinders, and ellipsoids have a size a model
    write can change. A geom with both collision masks at zero is visual-only
    and never reaches the physics model. Every other rendered primitive must
    carry a name, because its physics counterpart is looked up by name.

    ``model`` is the visual twin the scene was projected from and ``scene`` is
    that projection; the sizes come from the scene, in its geom order.
    """
    contype = np.asarray(model.geom_contype, dtype=np.int64)
    conaffinity = np.asarray(model.geom_conaffinity, dtype=np.int64)
    names: list[str] = []
    sizes: list[np.ndarray] = []
    for name, geom_type, size in zip(
        scene.geom_names, scene.geom_types, scene.geom_sizes, strict=True
    ):
        if geom_type in _SIZELESS_TYPES:
            continue
        index = _native_geom_index(model, name)
        if contype[index] == 0 and conaffinity[index] == 0:
            continue
        native_name = model.geom(index).name
        if not native_name:
            raise NotImplementedError(
                f"render projection cannot pin the size of the unnamed rendered geom "
                f"{index}; name the geom or give it zero collision masks"
            )
        names.append(native_name)
        sizes.append(np.asarray(size, dtype=np.float64))
    return tuple(names), np.asarray(sizes, dtype=np.float64).reshape(len(names), 3)


def pin_render_sizes(
    physics_model: Any, current_sizes: np.ndarray, names: Sequence[str], sizes: np.ndarray
) -> tuple[tuple[str, int, np.ndarray], ...]:
    """Pin the authored sizes of the rendered geoms that ``physics_model`` resizes.

    ``current_sizes`` is the physics model's per-world ``geom_size`` table and
    ``names`` with ``sizes`` come from :func:`resizable_render_geoms`. A current
    size that differs from the authored one means reset randomization ran before
    the projection; the projection then fails closed because the canonical
    scene would not match physics.
    """
    table = np.asarray(current_sizes, dtype=np.float64)
    pinned: list[tuple[str, int, np.ndarray]] = []
    for name, size in zip(names, sizes, strict=True):
        try:
            geom_id = int(physics_model.geom(name).id)
        except KeyError:
            continue  # the physics model does not simulate this visual geom
        if not np.allclose(table[:, geom_id], size, rtol=_PIN_RTOL, atol=_PIN_ATOL):
            raise NotImplementedError(
                f"render projection requires the authored size of rendered geom {name!r}, "
                "but its physics size already differs; project the render scene before any "
                "reset randomization, or leave geom sizes unchanged"
            )
        pinned.append((name, geom_id, np.array(size, dtype=np.float64)))
    return tuple(pinned)


def require_pinned_render_sizes(
    pinned: tuple[tuple[str, int, np.ndarray], ...] | None, sizes: np.ndarray
) -> None:
    """Fail closed when a ``geom_size`` write would resize a rendered geom.

    ``sizes`` is a ``(rows, ngeom, 3)`` table in physics geom order. A write
    that leaves every pinned geom at its authored size passes, so collision-only
    geoms stay randomizable while the backend renders.
    """
    if not pinned:
        return
    written = np.asarray(sizes, dtype=np.float64)
    for name, geom_id, size in pinned:
        if not np.allclose(written[:, geom_id], size, rtol=_PIN_RTOL, atol=_PIN_ATOL):
            raise NotImplementedError(
                f"the projected render scene pins the size of rendered geom {name!r}; the "
                "geom_size reset term may not resize it while this backend renders"
            )


def render_scene_from_mujoco_model(
    model: Any,
    *,
    physics_model: Any | None = None,
    visual_groups: Sequence[int] = (0, 1, 2),
    textures: str = "reject",
) -> RenderSceneDescription:
    """Project the canonical visual scene of one MuJoCo-family model.

    A geom is enabled when its group is in ``visual_groups`` (MuJoCo's default
    visibility is groups 0 to 2) and its resolved alpha is positive, so
    collision-only geoms never leave a ghost in the render. Geoms of static
    bodies are baked into the environment-local frame. Geoms of a jointed or
    mocap body, or of a body welded to one, attach to that posed body.
    Heightfields become surface triangle mesh assets. Textures are rejected
    unless ``textures="base_color"`` flattens them to the resolved material
    color and records the approximation in the descriptor.

    ``physics_model`` is the model that simulation poses. When given, every
    posed body of ``model`` must be the same body there, or the projection
    fails closed instead of producing a scene whose geometry physics cannot
    drive.
    """
    if textures not in ("reject", "base_color"):
        raise ValueError("textures must be 'reject' or 'base_color'")
    if isinstance(visual_groups, (str, bytes)) or not isinstance(visual_groups, Sequence):
        raise TypeError("visual_groups must be a sequence of geom groups")
    groups = tuple(int(group) for group in visual_groups)
    if not groups or any(group < 0 or group > 5 for group in groups):
        raise ValueError("visual_groups must contain MuJoCo geom groups in [0, 5]")

    aliases = _body_aliases(model)
    tree = _BodyTree(model)
    colors = _resolved_colors(model)
    enabled = np.isin(np.asarray(model.geom_group, dtype=np.intp), groups) & (colors[:, 3] > 0.0)
    textured = _textured_geoms(model) & enabled
    if np.any(textured) and textures == "reject":
        names = [
            model.geom(int(index)).name or f"geom_{index}" for index in np.flatnonzero(textured)
        ]
        raise NotImplementedError(
            "render projection does not carry textures; geoms "
            f"{names[:5]} reference a color texture; pass textures='base_color' to "
            "flatten them to their material color and record the approximation"
        )
    geom_ids = np.flatnonzero(enabled)
    if geom_ids.size == 0:
        raise NotImplementedError(
            f"render projection found no visible geom in groups {groups} with positive alpha"
        )

    geom_types: list[RenderGeomType] = []
    sizes: list[np.ndarray] = []
    local_geom_pos: list[np.ndarray] = []
    local_geom_quat: list[np.ndarray] = []
    geom_owners: list[int] = []
    meshes: list[RayMeshDescription] = []
    geom_mesh_ids: list[int] = []
    mesh_index: dict[str, int] = {}
    for geom_id in geom_ids:
        native_type = int(model.geom_type[geom_id])
        body = int(model.geom_bodyid[geom_id])
        owner = tree.nearest_mover(body)
        # Static geometry is baked into the environment-local frame (anchor 0);
        # posed geometry is expressed in its posed body's frame.
        offset_pos, offset_quat = tree.transform(body, max(owner, 0))
        geom_owners.append(owner)
        local_geom_pos.append(
            offset_pos + np_quat_apply(offset_quat, np.asarray(model.geom_pos[geom_id], np.float64))
        )
        local_geom_quat.append(
            np_quat_mul(offset_quat, np.asarray(model.geom_quat[geom_id], np.float64))
        )
        sizes.append(np.asarray(model.geom_size[geom_id], dtype=np.float64))

        data_id = int(model.geom_dataid[geom_id])
        if native_type in (_HFIELD, _MESH):
            kind = "hfield" if native_type == _HFIELD else "mesh"
            if data_id < 0:
                raise NotImplementedError(
                    f"render projection found a {kind} geom "
                    f"{model.geom(int(geom_id)).name!r} without an asset"
                )
            asset_id = _mesh_asset(model, kind, data_id)
            if asset_id not in mesh_index:
                points, faces = (
                    _hfield_surface_triangles(model, data_id)
                    if native_type == _HFIELD
                    else _mesh_triangles(model, int(geom_id))
                )
                mesh_index[asset_id] = len(meshes)
                meshes.append(
                    RayMeshDescription(
                        asset_id=asset_id,
                        points=points,
                        indices=faces.reshape(-1).astype(np.int32),
                    )
                )
            geom_types.append(RenderGeomType.MESH)
            geom_mesh_ids.append(mesh_index[asset_id])
        else:
            geom_type = _GEOM_TYPES.get(native_type)
            if geom_type is None:
                raise NotImplementedError(
                    f"render projection does not support geom type {native_type} "
                    f"({model.geom(int(geom_id)).name!r})"
                )
            geom_types.append(geom_type)
            geom_mesh_ids.append(-1)

    movers = sorted({owner for owner in geom_owners if owner >= 0})
    if physics_model is not None:
        _require_poseable_movers(tree, physics_model, aliases, movers)
    public_index = {body: index for index, body in enumerate(movers)}
    geom_names = tuple(
        model.geom(int(geom_id)).name or f"geom_{geom_id}" for geom_id in geom_ids
    )
    if len(set(geom_names)) != len(geom_names):
        raise ValueError("render projection requires unique geom names")
    return RenderSceneDescription(
        body_names=tuple(aliases[body] for body in movers),
        geom_types=tuple(geom_types),
        geom_sizes=np.stack(sizes),
        geom_local_pos=np.stack(local_geom_pos),
        geom_local_quat=np.stack(local_geom_quat),
        geom_body_ids=np.array(
            [public_index.get(owner, -1) for owner in geom_owners], dtype=np.intp
        ),
        geom_colors=np.array(colors[geom_ids], dtype=np.float32),
        geom_names=geom_names,
        geom_tags=tuple(
            (f"mujoco:geom_group:{int(model.geom_group[geom_id])}",) for geom_id in geom_ids
        ),
        meshes=tuple(meshes),
        geom_mesh_ids=np.array(geom_mesh_ids, dtype=np.intp),
        body_parent_ids=np.array(
            [public_index.get(tree.parent_mover(body), -1) for body in movers], dtype=np.intp
        ),
        approximations=(_TEXTURE_BASE_COLOR,) if np.any(textured) else (),
    )


def render_cameras_from_mujoco_model(
    model: Any,
    camera_names: Sequence[str],
    *,
    width: int,
    height: int,
    far: float = 50.0,
    physics_model: Any | None = None,
) -> tuple[CameraSpec, ...]:
    """Project named fixed MuJoCo cameras to public camera specs.

    A camera on a static body becomes world-fixed with its environment-local
    pose baked in. A camera on or under a jointed or mocap body follows that
    posed body. Tracking cameras are rejected because their viewpoint is not
    a function of the mount alone. ``width`` and ``height`` are supplied by
    the caller because MuJoCo cameras do not declare a resolution.
    """
    if isinstance(camera_names, (str, bytes)) or not isinstance(camera_names, Sequence):
        raise TypeError("camera_names must be a sequence of camera names")
    aliases = _body_aliases(model)
    tree = _BodyTree(model)
    specs: list[CameraSpec] = []
    movers: set[int] = set()
    for raw_name in camera_names:
        name = str(raw_name)
        try:
            camera_id = int(model.camera(name).id) if name else -1
        except KeyError as exc:
            raise ValueError(f"Camera '{name}' not found in MuJoCo model") from exc
        if camera_id < 0:
            raise ValueError(f"Camera '{name}' not found in MuJoCo model")
        if int(model.cam_mode[camera_id]) != _FIXED_CAMERA:
            raise NotImplementedError(
                f"render projection supports fixed cameras only; camera '{name}' tracks "
                "another object"
            )
        body = int(model.cam_bodyid[camera_id])
        owner = tree.nearest_mover(body)
        offset_pos, offset_quat = tree.transform(body, max(owner, 0))
        if owner >= 0:
            movers.add(owner)
        specs.append(
            CameraSpec(
                name=name,
                width=width,
                height=height,
                fov_y=float(model.cam_fovy[camera_id]),
                offset_pos=offset_pos
                + np_quat_apply(offset_quat, np.asarray(model.cam_pos[camera_id], np.float64)),
                offset_quat=np_quat_mul(
                    offset_quat, np.asarray(model.cam_quat[camera_id], np.float64)
                ),
                # A MuJoCo camera is an OpenGL frame: it looks along -Z with +Y up.
                axes=CameraAxes.OPENGL,
                mount_body=None if owner < 0 else aliases[owner],
                far=far,
            )
        )
    if physics_model is not None and movers:
        _require_poseable_movers(tree, physics_model, aliases, sorted(movers))
    return tuple(specs)


__all__ = ["render_cameras_from_mujoco_model", "render_scene_from_mujoco_model"]
