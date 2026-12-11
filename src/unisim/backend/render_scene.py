"""Cold-path public render-scene projections for MuJoCo-family adapters.

The projections read a visual twin (the model that carries the visual geoms)
and, when a physics model is given, verify that every posed body of that twin
is the same body in physics. The model is duck-typed through its public
arrays; the aliases, geom tables, tags, named-model lookups, body tree, and
mesh and heightfield assets come from the shared readers of
:mod:`unisim.backend.mujoco_projection`. Heightfields become surface triangle
assets, textures are either rejected or flattened to their resolved base
color, and geoms of welded bodies fold into their nearest jointed or mocap
ancestor so the dynamic axis contains only bodies physics can pose.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..perception.batch_render import CameraAxes, CameraSpec, RenderSceneDescription
from ..perception.descriptors import GeomType
from ..utils.math import np_quat_apply, np_quat_mul
from .mujoco_projection import (
    BodyTree,
    body_aliases,
    geom_alias,
    geom_table,
    geom_tags,
    mesh_assets,
    named_index,
)

_FIXED_CAMERA = 0
# Rendered geometry kinds whose size a model write cannot change: a plane is
# infinite and a mesh carries its scale in its vertices.
_SIZELESS_TYPES = (GeomType.PLANE, GeomType.MESH)
_DEFAULT_GEOM_RGBA = np.array([0.5, 0.5, 0.5, 1.0])
# ``mjtTextureRole`` slots that change a material's color.
_TEXTURE_COLOR_ROLES = (0, 1, 8)
_TEXTURE_BASE_COLOR = "mujoco:texture:base_color"
_TRANSFORM_ATOL = 1e-6
_PIN_RTOL = 1e-5
_PIN_ATOL = 1e-6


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
    visual: BodyTree,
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
    physics = BodyTree(physics_model)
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


def require_canonical_render_scene(
    *, fixed_variants: bool, generated_terrain: bool
) -> None:
    """Fail closed when one scene cannot describe every environment."""
    if fixed_variants:
        raise NotImplementedError(
            "render projection does not support per-environment fixed variants; the "
            "canonical render scene is one scene shared by every environment"
        )
    if generated_terrain:
        raise NotImplementedError(
            "render projection does not support generated terrain; environments sit on "
            "different sub-terrains of one heightfield"
        )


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

    aliases = body_aliases(model)
    tree = BodyTree(model)
    colors = _resolved_colors(model)
    enabled = np.isin(np.asarray(model.geom_group, dtype=np.intp), groups) & (colors[:, 3] > 0.0)
    textured = _textured_geoms(model) & enabled
    if np.any(textured) and textures == "reject":
        names = [geom_alias(model, index) for index in np.flatnonzero(textured)]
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
    table = geom_table(model, geom_ids)
    meshes, geom_mesh_ids = mesh_assets(model, table, heightfields="surface")

    geom_owners: list[int] = []
    local_geom_pos: list[np.ndarray] = []
    local_geom_quat: list[np.ndarray] = []
    for row, body in enumerate(table.body_ids.tolist()):
        owner = tree.nearest_mover(body)
        # Static geometry is baked into the environment-local frame (anchor 0);
        # posed geometry is expressed in its posed body's frame.
        offset_pos, offset_quat = tree.transform(body, max(owner, 0))
        geom_owners.append(owner)
        local_geom_pos.append(offset_pos + np_quat_apply(offset_quat, table.local_pos[row]))
        local_geom_quat.append(np_quat_mul(offset_quat, table.local_quat[row]))

    movers = sorted({owner for owner in geom_owners if owner >= 0})
    if physics_model is not None:
        _require_poseable_movers(tree, physics_model, aliases, movers)
    public_index = {body: index for index, body in enumerate(movers)}
    geom_names = tuple(geom_alias(model, geom_id) for geom_id in geom_ids)
    if len(set(geom_names)) != len(geom_names):
        raise ValueError("render projection requires unique geom names")
    return RenderSceneDescription(
        body_names=tuple(aliases[body] for body in movers),
        geom_types=table.kinds,
        geom_sizes=table.sizes,
        geom_local_pos=np.stack(local_geom_pos),
        geom_local_quat=np.stack(local_geom_quat),
        geom_body_ids=np.array(
            [public_index.get(owner, -1) for owner in geom_owners], dtype=np.intp
        ),
        geom_colors=np.array(colors[geom_ids], dtype=np.float32),
        geom_names=geom_names,
        geom_tags=geom_tags(model, geom_ids),
        meshes=meshes,
        geom_mesh_ids=geom_mesh_ids,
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
    aliases = body_aliases(model)
    tree = BodyTree(model)
    specs: list[CameraSpec] = []
    movers: set[int] = set()
    for raw_name in camera_names:
        name = str(raw_name)
        camera_id = named_index(model, "camera", name)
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


class RenderProjection(abc.ABC):
    """Cold-path render projection shared by the MuJoCo-family backends.

    One canonical visual scene describes every environment: the backend
    projects it from a visual twin through the model physics poses, and pins
    the size of every rendered geom physics can resize. A backend that adopts
    the projection supplies the four facts that differ between engines. List
    it before :class:`~unisim.backend.base.SimBackend`, whose defaults fail
    closed, so these methods take their place.
    """

    # ``(name, physics geom id, authored size)`` of the rendered geoms whose
    # physics size a projected render scene has pinned.
    _render_pinned_sizes: tuple[tuple[str, int, np.ndarray], ...] | None = None

    @abc.abstractmethod
    def _require_render_projection(self) -> None:
        """Fail closed on a closed backend or when one scene cannot describe every environment."""

    @abc.abstractmethod
    def _visual_model(self) -> Any:
        """Return the model that carries the rendered geometry."""

    @abc.abstractmethod
    def _physics_model(self) -> Any:
        """Return the model that physics poses."""

    @abc.abstractmethod
    def _current_geom_sizes(self) -> np.ndarray:
        """Return the physics ``geom_size`` table as it currently is, one row per world."""

    def get_render_scene_description(
        self,
        *,
        visual_groups: Sequence[int] = (0, 1, 2),
        textures: str = "reject",
    ) -> RenderSceneDescription:
        """Return the detached canonical visual scene of the visual twin."""
        self._require_render_projection()
        visual = self._visual_model()
        physics_model = self._physics_model()
        scene = render_scene_from_mujoco_model(
            visual,
            physics_model=physics_model,
            visual_groups=visual_groups,
            textures=textures,
        )
        # A projected scene is static. Resizing a geom that is both rendered
        # and simulated would change physics without changing the render, so
        # the ``geom_size`` reset term is withdrawn while the backend renders.
        # A size that reset randomization changed before the projection fails
        # closed instead of producing a scene that disagrees with physics.
        names, sizes = resizable_render_geoms(visual, scene)
        self._render_pinned_sizes = pin_render_sizes(
            physics_model, self._current_geom_sizes(), names, sizes
        )
        return scene

    def get_render_cameras(
        self,
        camera_names: Sequence[str],
        *,
        width: int,
        height: int,
        far: float = 50.0,
    ) -> tuple[CameraSpec, ...]:
        """Return detached public specs for named fixed cameras of the visual twin."""
        self._require_render_projection()
        return render_cameras_from_mujoco_model(
            self._visual_model(),
            camera_names,
            width=width,
            height=height,
            far=far,
            physics_model=self._physics_model(),
        )


__all__ = [
    "RenderProjection",
    "render_cameras_from_mujoco_model",
    "render_scene_from_mujoco_model",
]
