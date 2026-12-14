"""Cold-path reader that presents a Motrix scene to the MuJoCo-family projection.

Motrix compiles its source, the attached fragments, the generated terrain,
and its variants into one native ``SceneModel``, and that model is not the
source: heightfield elevations are renormalized and their rows are flipped,
a plane keeps a finite size but collides as the infinite plane, a heightfield
is raycast as its top surface and not as the solid MuJoCo closes, and the
world is not a link. Re-parsing the source would describe a different world,
so this reader snapshots the compiled model into the duck-typed model protocol
of :mod:`unisim.backend.ray_scene` and the ray projections that serve MuJoCo
and MJWarp serve Motrix unchanged. Geometry Motrix compiles but does not
expose, such as a mesh, fails closed here. Nothing imports ``motrixsim``: the
model is duck-typed through its public attributes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...perception.descriptors import MUJOCO_HFIELD_TYPE
from ...perception.ray_query import RayCollisionDescription, RaySceneDescription
from ..mujoco_projection import ModelObjectName
from ..ray_scene import ray_collision_from_mujoco_model, ray_scene_from_mujoco_model

#: MuJoCo geom codes of the Motrix shapes the ray projections can describe.
_MOTRIX_SHAPE_CODES: Mapping[str, int] = {
    "Plane": 0,
    "InfinitePlane": 0,
    "HField": MUJOCO_HFIELD_TYPE,
    "Sphere": 2,
    "Capsule": 3,
    "Ellipsoid": 4,
    "Cylinder": 5,
    "Cuboid": 6,
}

_MOTRIX_UNSUPPORTED_SHAPES: Mapping[str, str] = {
    "Mesh": "motrixsim exposes no mesh vertex or face introspection, so the collision "
    "mesh cannot be read without changing the collision world",
    "Sdf": "an SDF geom has no public geometry kind",
}

#: Why a scene with geometry the compiled model does not expose fails closed.
UNSUPPORTED_GEOMETRY = (
    "Motrix ray geometry supports planes, primitives, and heightfields only; a mesh, SDF, "
    "or unknown collision geom fails the whole projection rather than drop geometry:"
)

#: Why the primitive scene projection does not carry a heightfield.
HEIGHTFIELD_SCENE = (
    "a heightfield is a mesh asset, which only get_ray_collision_description() carries; "
    "get_ray_scene_description() serves primitive kinds"
)

#: Why a heightfield is projected as its top surface and not as the solid
#: ``mj_ray`` intersects. Measured against the engine's own ``raycast_closest``:
#: a ray from below or from the side reaches the top surface, which it hits
#: from either face, and no skirt wall or base closes it.
HEIGHTFIELD_SURFACE = (
    "the Motrix ray test reads the double-sided top surface of a heightfield; "
    "it has no skirt walls and no base"
)

_XYZW_TO_WXYZ = [3, 0, 1, 2]


@dataclass(frozen=True)
class MotrixSceneModelView:
    """One ``motrixsim.SceneModel`` snapshotted as a MuJoCo-family model.

    Body 0 is the world and link ``i`` is body ``i + 1``, named by
    ``body_names`` in link-index order. The geom tables are indexed by the
    native geom index; a geom Motrix marks visual-only has no collision group
    or affinity, so the projections drop it. The hfield tables hold the
    compiled heights in metres under a unit elevation scale and no base. Every
    array is read-only.
    """

    nbody: int
    body_names: tuple[str, ...]
    geom_names: tuple[str, ...]
    hfield_names: tuple[str, ...]
    body_parentid: np.ndarray
    geom_type: np.ndarray
    geom_size: np.ndarray
    geom_pos: np.ndarray
    geom_quat: np.ndarray
    geom_bodyid: np.ndarray
    geom_dataid: np.ndarray
    geom_group: np.ndarray
    geom_contype: np.ndarray
    geom_conaffinity: np.ndarray
    hfield_nrow: np.ndarray
    hfield_ncol: np.ndarray
    hfield_adr: np.ndarray
    hfield_size: np.ndarray
    hfield_data: np.ndarray
    #: The engine that qualifies every heightfield asset identity of the view.
    asset_source: str = "motrix"

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def mesh(self, index: int) -> ModelObjectName:
        """Fail closed: Motrix exposes no collision mesh to name."""
        raise NotImplementedError(
            f"{UNSUPPORTED_GEOMETRY} mesh {int(index)}: {_unsupported_reason('Mesh')}"
        )

    def body(self, index: int) -> ModelObjectName:
        """Return the public name of one body of the view."""
        return ModelObjectName(self.body_names[int(index)])

    def geom(self, index: int) -> ModelObjectName:
        """Return the public alias of one geom: its name, or ``geom_<i>`` if unnamed."""
        return ModelObjectName(self.geom_names[int(index)] or f"geom_{int(index)}")

    def hfield(self, index: int) -> ModelObjectName:
        """Return the name of one heightfield of the view."""
        return ModelObjectName(self.hfield_names[int(index)])

    def geom_tag(self, index: int) -> str:
        """Return the source-qualified group tag of one geom."""
        return f"motrix:collision_group:{int(self.geom_group[int(index)])}"


def shape_name(geom: Any) -> str:
    """Return the Motrix shape name of one geom, such as ``"Cuboid"`` or ``"HField"``."""
    shape = geom.shape
    return str(getattr(shape, "name", None) or str(shape).split(".")[-1])


def _unsupported_reason(name: str) -> str:
    return _MOTRIX_UNSUPPORTED_SHAPES.get(name, "unknown Motrix shape")


def unsupported_geometry_reason(scene_model: Any) -> str | None:
    """Return why the collision geometry fails both ray projections, or ``None``.

    Only collision geoms count: a visual-only geom of any shape is dropped by
    every projection. The reason names each offending geom.
    """
    unsupported = [
        (str(geom.name or f"#{int(geom.index)}"), shape_name(geom))
        for geom in scene_model.geoms
        if not geom.visual_only and shape_name(geom) not in _MOTRIX_SHAPE_CODES
    ]
    if not unsupported:
        return None
    details = "; ".join(
        f"geom {label} ({shape}): {_unsupported_reason(shape)}" for label, shape in unsupported
    )
    return f"{UNSUPPORTED_GEOMETRY}: {details}"


def motrix_geometry_limits(scene_model: Any) -> dict[str, str]:
    """Return the ray features this scene cannot project, each with its reason.

    Geometry the compiled model does not expose fails both projections. A
    heightfield is a mesh asset, which only the collision projection carries.
    """
    reason = unsupported_geometry_reason(scene_model)
    if reason is not None:
        return {"ray_scene": reason, "ray_collision": reason}
    shapes = {shape_name(geom) for geom in scene_model.geoms if not geom.visual_only}
    if "HField" in shapes:
        return {"ray_scene": HEIGHTFIELD_SCENE}
    return {}


def motrix_scene_model_view(scene_model: Any, *, link_names: Sequence[str]) -> MotrixSceneModelView:
    """Snapshot one ``motrixsim.SceneModel`` into the MuJoCo-family model protocol.

    ``link_names`` are the public body names of the links in link-index
    order, empty for a scene without a body. A collision geom of an
    unsupported shape raises ``NotImplementedError`` naming it; nothing is
    dropped or substituted.
    """
    names = tuple(str(name) for name in link_names)
    links = list(scene_model.links)
    if len(names) != len(links):
        raise ValueError(
            f"the Motrix scene has {len(links)} links and the public axis names {len(names)}; "
            "link_names must name every link in link-index order"
        )
    reason = unsupported_geometry_reason(scene_model)
    if reason is not None:
        raise NotImplementedError(reason)
    geoms = list(scene_model.geoms)
    count = len(geoms)
    tables = {
        "geom_type": np.zeros(count, dtype=np.int64),
        "geom_size": np.zeros((count, 3), dtype=np.float64),
        "geom_pos": np.zeros((count, 3), dtype=np.float64),
        "geom_quat": np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (count, 1)),
        "geom_bodyid": np.zeros(count, dtype=np.intp),
        "geom_dataid": np.full(count, -1, dtype=np.intp),
        "geom_group": np.zeros(count, dtype=np.int64),
        "geom_contype": np.zeros(count, dtype=np.int64),
        "geom_conaffinity": np.zeros(count, dtype=np.int64),
    }
    geom_names: list[str] = []
    for geom in geoms:
        index = int(geom.index)
        geom_names.append(str(geom.name or ""))
        shape = shape_name(geom)
        if shape not in _MOTRIX_SHAPE_CODES:
            continue
        tables["geom_type"][index] = _MOTRIX_SHAPE_CODES[shape]
        # A plane collides as the infinite plane; its source size is not geometry.
        if shape not in ("Plane", "InfinitePlane"):
            tables["geom_size"][index] = np.asarray(geom.size, dtype=np.float64)[:3]
        local_pose = np.asarray(geom.local_pose, dtype=np.float64)
        tables["geom_pos"][index] = local_pose[:3]
        tables["geom_quat"][index] = local_pose[3:7][_XYZW_TO_WXYZ]
        link = geom.link
        tables["geom_bodyid"][index] = 0 if link is None else int(link.index) + 1
        if shape == "HField":
            tables["geom_dataid"][index] = int(geom.hfield.index)
        if not geom.visual_only:
            tables["geom_group"][index] = int(geom.collision_group)
            tables["geom_contype"][index] = int(geom.collision_group)
            tables["geom_conaffinity"][index] = int(geom.collision_affinity)
    hfields = [scene_model.get_hfield(index) for index in range(int(scene_model.num_hfields))]
    heights = [np.asarray(hfield.height_matrix, dtype=np.float64) for hfield in hfields]
    for hfield, table in zip(hfields, heights, strict=True):
        if table.shape != (int(hfield.nrow), int(hfield.ncol)):
            raise NotImplementedError(
                f"Motrix hfield {hfield.name!r} compiled heights {table.shape} do not match "
                f"its grid ({int(hfield.nrow)}, {int(hfield.ncol)}); the collision world "
                "cannot be read"
            )
    hfield_size = np.zeros((len(hfields), 4), dtype=np.float64)
    for hfield_id, hfield in enumerate(hfields):
        bound = np.asarray(hfield.bound, dtype=np.float64)
        # The compiled heights are metres under a unit elevation scale. The
        # ray test reads the top surface only, so the engine's base bound is
        # not geometry and the depth stays zero.
        hfield_size[hfield_id] = (
            0.5 * (bound[3] - bound[0]),
            0.5 * (bound[4] - bound[1]),
            1.0,
            0.0,
        )

    body_parentid = np.zeros(len(links) + 1, dtype=np.intp)
    for link in links:
        parent = link.parent
        body_parentid[int(link.index) + 1] = 0 if parent is None else int(parent.index) + 1
    return MotrixSceneModelView(
        nbody=len(links) + 1,
        body_names=("world", *names),
        geom_names=tuple(geom_names),
        hfield_names=tuple(str(hfield.name) for hfield in hfields),
        body_parentid=body_parentid,
        hfield_nrow=np.asarray([int(hfield.nrow) for hfield in hfields], dtype=np.int64),
        hfield_ncol=np.asarray([int(hfield.ncol) for hfield in hfields], dtype=np.int64),
        hfield_adr=np.asarray([0] + [table.size for table in heights], dtype=np.int64)[:-1],
        hfield_size=hfield_size,
        hfield_data=np.concatenate([table.reshape(-1) for table in heights])
        if heights
        else np.zeros(0),
        **tables,
    )


def ray_scene_from_motrix_scene(
    scene_model: Any, *, link_names: Sequence[str], body_names: Sequence[str] | None = None
) -> RaySceneDescription:
    """Project the compiled Motrix collision primitives and public body identity."""
    return ray_scene_from_mujoco_model(
        motrix_scene_model_view(scene_model, link_names=link_names), body_names=body_names
    )


def ray_collision_from_motrix_scene(
    scene_model: Any, *, link_names: Sequence[str], body_names: Sequence[str] | None = None
) -> RayCollisionDescription:
    """Project the compiled Motrix collision geometry, identity, tags, and heightfields.

    A heightfield is its double-sided top surface, the form the engine's ray
    test reads; see :data:`HEIGHTFIELD_SURFACE`.
    """
    return ray_collision_from_mujoco_model(
        motrix_scene_model_view(scene_model, link_names=link_names),
        body_names=body_names,
        heightfields="surface",
    )


__all__ = [
    "HEIGHTFIELD_SCENE",
    "HEIGHTFIELD_SURFACE",
    "MotrixSceneModelView",
    "UNSUPPORTED_GEOMETRY",
    "motrix_geometry_limits",
    "motrix_scene_model_view",
    "ray_collision_from_motrix_scene",
    "ray_scene_from_motrix_scene",
    "shape_name",
    "unsupported_geometry_reason",
]
