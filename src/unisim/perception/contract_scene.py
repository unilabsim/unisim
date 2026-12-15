"""The canonical perception scene every conformance run shares.

The scene is small, asymmetric, and analytic, so one set of frozen vectors
checks a producer and its consumers on any engine. It has one static world
with an infinite floor, one static body turned a quarter turn about ``z`` so
that a quaternion-order slip moves it, and one dynamic body that slides
along ``x`` by its first joint coordinate and yaws about ``z`` by its second;
its collision cube sits off the joint axis, so a yaw-sign slip moves it too.
The geometry is a plane, two boxes, and a sphere; the sphere is visual-only
and one box is collision-only, so the render and ray scenes select different
geoms over the same bodies.

:data:`CONTRACT_SCENE_XML` is the same scene as MJCF for engine backends.
:class:`~unisim.backend.fake.FakeBackend` serves the analytic tables here,
which is what lets a plugin's conformance suite run without an engine. The
module is NumPy-only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .batch_render import CameraSpec, RenderSceneDescription
from .descriptors import GeomType, SiteFrameDescription
from .ray_query import RayCollisionDescription, RaySceneDescription

#: Public bodies of the contract scene, in model order.
CONTRACT_BODIES: tuple[str, ...] = ("world", "table", "base")

#: The only body physics poses in the contract scene.
CONTRACT_RENDER_BODIES: tuple[str, ...] = ("base",)

#: Fixed cameras of the contract scene: ``top`` looks straight down from
#: ``z = 3`` and ``side`` looks along ``+y`` from ``y = -2.5``.
CONTRACT_CAMERAS: tuple[str, ...] = ("top", "side")

#: Joint coordinates of the contract scene per environment: ``(slide, yaw)``.
#: Environment 1 slides the body half a metre, environment 2 yaws it by
#: 45 degrees, environment 3 does both.
CONTRACT_QPOS = np.array(
    [[0.0, 0.0], [0.5, 0.0], [0.0, 0.25 * np.pi], [0.5, 0.25 * np.pi]], dtype=np.float64
)

_HALF_SQRT_TWO = 0.5**0.5
_IDENTITY_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class _ContractGeom:
    """One geom of the contract scene, attached to a body in its local frame."""

    name: str
    body: str
    kind: GeomType
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    rgba: tuple[float, float, float, float]
    group: int
    collision: bool


_GEOMS: tuple[_ContractGeom, ...] = (
    _ContractGeom(
        "floor",
        "world",
        GeomType.PLANE,
        (5.0, 5.0, 0.1),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.2, 0.3, 0.8, 1.0),
        0,
        True,
    ),
    _ContractGeom(
        "table_top",
        "table",
        GeomType.BOX,
        (0.3, 0.2, 0.02),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.0, 0.0),
        (0.1, 0.6, 0.2, 1.0),
        1,
        True,
    ),
    _ContractGeom(
        "ball",
        "base",
        GeomType.SPHERE,
        (0.1, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.8, 0.1, 0.1, 1.0),
        2,
        False,
    ),
    _ContractGeom(
        "pad",
        "base",
        GeomType.BOX,
        (0.05, 0.05, 0.05),
        (0.15, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.3, 0.3, 0.3, 1.0),
        3,
        True,
    ),
)

#: Native parent of each contract body; the world has none.
_PARENT: dict[str, str | None] = {"world": None, "table": "world", "base": "world"}

#: Authored pose of the static contract bodies: position and unit ``wxyz``.
_STATIC_POSE: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "world": ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    "table": ((0.5, 0.0, 0.0), (_HALF_SQRT_TWO, 0.0, 0.0, _HALF_SQRT_TWO)),
}

#: Where the dynamic body sits at ``qpos = 0``.
_BASE_REST_POS = np.array([-1.0, 0.0, 0.3], dtype=np.float64)

#: Fixed cameras of the contract scene as OpenGL frames: position and unit
#: ``wxyz`` orientation, looking along the local ``-z`` with ``+y`` up.
_CAMERA_FRAMES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "top": ((0.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0)),
    "side": ((0.5, -2.5, 0.6), (_HALF_SQRT_TWO, _HALF_SQRT_TWO, 0.0, 0.0)),
}
_CAMERA_FOV_Y = 45.0

CONTRACT_SCENE_XML = """<mujoco model="unisim-perception-contract">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.2 0.3 0.8 1" group="0"
          contype="1" conaffinity="1"/>
    <body name="table" pos="0.5 0 0" quat="0.7071067811865476 0 0 0.7071067811865476">
      <geom name="table_top" type="box" size="0.3 0.2 0.02" pos="0 0 0.5" rgba="0.1 0.6 0.2 1"
            group="1" contype="1" conaffinity="1"/>
    </body>
    <body name="base" pos="-1 0 0.3">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <site name="probe" pos="0.2 0 0"/>
      <geom name="ball" type="sphere" size="0.1" rgba="0.8 0.1 0.1 1" group="2"
            contype="0" conaffinity="0"/>
      <geom name="pad" type="box" size="0.05 0.05 0.05" pos="0.15 0 0" rgba="0.3 0.3 0.3 1"
            group="3" contype="1" conaffinity="1"/>
    </body>
    <site name="origin" pos="0 0 0"/>
    <camera name="top" pos="0 0 3" xyaxes="1 0 0 0 1 0"/>
    <camera name="side" pos="0.5 -2.5 0.6" xyaxes="1 0 0 0 0 1"/>
  </worldbody>
</mujoco>
"""


def contract_pose(qpos: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the world pose of every contract body for joint coordinates ``qpos``.

    ``qpos`` is ``(num_envs, 1)`` or ``(num_envs, 2)``: the slide of ``base``
    and, when present, its yaw in radians. Each value is the ``(num_envs, 3)``
    position and the unit ``(num_envs, 4)`` ``wxyz`` orientation of one body
    in :data:`CONTRACT_BODIES` order.
    """
    coordinates = np.asarray(qpos, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (1, 2):
        raise ValueError(
            f"contract qpos must have shape (num_envs, 1 or 2), got {coordinates.shape}"
        )
    count = coordinates.shape[0]
    static = {
        name: (np.broadcast_to(pos, (count, 3)).copy(), np.broadcast_to(quat, (count, 4)).copy())
        for name, (pos, quat) in _STATIC_POSE.items()
    }
    yaw = coordinates[:, 1] if coordinates.shape[1] == 2 else np.zeros(count)
    base_pos = np.broadcast_to(_BASE_REST_POS, (count, 3)).copy()
    base_pos[:, 0] += coordinates[:, 0]
    base_quat = np.stack(
        (np.cos(0.5 * yaw), np.zeros(count), np.zeros(count), np.sin(0.5 * yaw)), axis=1
    )
    return {**static, "base": (base_pos, base_quat)}


def _selected(body_names: Sequence[str] | None, *, subject: str) -> tuple[str, ...]:
    if body_names is None:
        return CONTRACT_BODIES
    if isinstance(body_names, (str, bytes)) or not isinstance(body_names, Sequence):
        raise TypeError(f"{subject} body_names must be a sequence of strings or None")
    names = tuple(str(name) for name in body_names)
    if not names:
        raise ValueError(f"{subject} body_names cannot be empty")
    if len(set(names)) != len(names):
        raise ValueError(f"{subject} body_names must be unique: {names}")
    missing = [name for name in names if name not in CONTRACT_BODIES]
    if missing:
        raise KeyError(f"{subject} body_names are missing from the scene: {missing}")
    return names


def _env_pose(geom: _ContractGeom) -> tuple[np.ndarray, np.ndarray]:
    """Return the pose of one geom in the frame of the body that poses it.

    Geoms of the static world and ``table`` are baked into the
    environment-local frame; geoms of ``base`` stay in its frame.
    """
    if geom.body in CONTRACT_RENDER_BODIES:
        return np.asarray(geom.pos, dtype=np.float64), np.asarray(geom.quat, dtype=np.float64)
    body_pos, body_quat = _STATIC_POSE[geom.body]
    pos = np.asarray(body_pos, dtype=np.float64) + _rotate(
        np.asarray(body_quat, dtype=np.float64), np.asarray(geom.pos, dtype=np.float64)
    )
    return pos, _quat_mul(np.asarray(body_quat, dtype=np.float64), np.asarray(geom.quat))


def _rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate ``vector`` by the unit ``wxyz`` quaternion ``quat``."""
    w, x, y, z = quat
    cross = np.array(
        [
            y * vector[2] - z * vector[1],
            z * vector[0] - x * vector[2],
            x * vector[1] - y * vector[0],
        ]
    )
    return vector + 2.0 * (w * cross + np.cross(np.array([x, y, z]), cross))


def _quat_mul(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the unit ``wxyz`` product ``first * second``."""
    w1, x1, y1, z1 = first
    w2, x2, y2, z2 = second
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def contract_ray_scene_description(body_names: Sequence[str] | None = None) -> RaySceneDescription:
    """Return the contract collision primitives over the selected public body axis."""
    return contract_ray_collision_description(body_names).scene


def contract_ray_collision_description(
    body_names: Sequence[str] | None = None,
) -> RayCollisionDescription:
    """Return the contract collision geometry, identity, and tags over a body axis."""
    names = _selected(body_names, subject="ray")
    index = {name: position for position, name in enumerate(names)}
    geoms = [geom for geom in _GEOMS if geom.collision and geom.body in index]
    return RayCollisionDescription(
        scene=RaySceneDescription(
            num_bodies=len(names),
            geom_types=tuple(geom.kind for geom in geoms),
            geom_sizes=np.asarray([geom.size for geom in geoms], dtype=np.float32),
            geom_local_pos=np.asarray([geom.pos for geom in geoms], dtype=np.float32),
            geom_local_quat=np.asarray([geom.quat for geom in geoms], dtype=np.float32),
            geom_body_ids=np.asarray([index[geom.body] for geom in geoms], dtype=np.intp),
            body_names=names,
        ),
        geom_names=tuple(geom.name for geom in geoms),
        geom_tags=tuple((f"fake:geom_group:{geom.group}",) for geom in geoms),
        body_parent_ids=np.asarray(
            [
                index[parent] if (parent := _PARENT[name]) is not None and parent in index else -1
                for name in names
            ],
            dtype=np.intp,
        ),
    )


def contract_render_scene_description(
    *, visual_groups: Sequence[int] = (0, 1, 2), textures: str = "reject"
) -> RenderSceneDescription:
    """Return the contract visual scene for the given geom groups."""
    if textures != "reject":
        raise NotImplementedError("the contract scene carries no texture to flatten")
    if isinstance(visual_groups, (str, bytes)) or not isinstance(visual_groups, Sequence):
        raise TypeError("visual_groups must be a sequence of geom groups")
    groups = tuple(int(group) for group in visual_groups)
    if not groups or any(group < 0 or group > 5 for group in groups):
        raise ValueError("visual_groups must contain geom groups in [0, 5]")
    geoms = [geom for geom in _GEOMS if geom.group in groups]
    if not geoms:
        raise NotImplementedError(f"the contract scene has no visible geom in groups {groups}")
    poses = [_env_pose(geom) for geom in geoms]
    return RenderSceneDescription(
        body_names=CONTRACT_RENDER_BODIES,
        geom_types=tuple(geom.kind for geom in geoms),
        geom_sizes=np.asarray([geom.size for geom in geoms], dtype=np.float32),
        geom_local_pos=np.asarray([pos for pos, _quat in poses], dtype=np.float32),
        geom_local_quat=np.asarray([quat for _pos, quat in poses], dtype=np.float32),
        geom_body_ids=np.asarray(
            [
                CONTRACT_RENDER_BODIES.index(geom.body)
                if geom.body in CONTRACT_RENDER_BODIES
                else -1
                for geom in geoms
            ],
            dtype=np.intp,
        ),
        geom_colors=np.asarray([geom.rgba for geom in geoms], dtype=np.float32),
        geom_names=tuple(geom.name for geom in geoms),
        geom_tags=tuple((f"fake:geom_group:{geom.group}",) for geom in geoms),
        body_parent_ids=np.full(len(CONTRACT_RENDER_BODIES), -1, dtype=np.intp),
    )


def contract_render_cameras(
    camera_names: Sequence[str], *, width: int, height: int, far: float = 50.0
) -> tuple[CameraSpec, ...]:
    """Return public specs for named fixed cameras of the contract scene."""
    if isinstance(camera_names, (str, bytes)) or not isinstance(camera_names, Sequence):
        raise TypeError("camera_names must be a sequence of camera names")
    specs: list[CameraSpec] = []
    for raw_name in camera_names:
        name = str(raw_name)
        if name not in _CAMERA_FRAMES:
            raise ValueError(f"Camera '{name}' not found in contract scene")
        pos, quat = _CAMERA_FRAMES[name]
        specs.append(
            CameraSpec(
                name=name,
                width=width,
                height=height,
                fov_y=_CAMERA_FOV_Y,
                offset_pos=np.asarray(pos, dtype=np.float64),
                offset_quat=np.asarray(quat, dtype=np.float64),
                far=far,
            )
        )
    return tuple(specs)


def contract_site_frames(site_names: Sequence[str]) -> tuple[SiteFrameDescription, ...]:
    """Return the contract site frames: one site on the world and one on ``base``."""
    known = {
        "probe": SiteFrameDescription(
            site_name="probe",
            body_name="base",
            pos=np.asarray((0.2, 0.0, 0.0), dtype=np.float64),
            quat=np.asarray(_IDENTITY_QUAT, dtype=np.float64),
        ),
        "origin": SiteFrameDescription(
            site_name="origin",
            body_name="world",
            pos=np.zeros(3, dtype=np.float64),
            quat=np.asarray(_IDENTITY_QUAT, dtype=np.float64),
        ),
    }
    frames = []
    for raw_name in site_names:
        name = str(raw_name)
        if name not in known:
            raise KeyError(f"Site '{name}' not found in contract scene")
        frames.append(known[name])
    return tuple(frames)


__all__ = [
    "CONTRACT_BODIES",
    "CONTRACT_CAMERAS",
    "CONTRACT_QPOS",
    "CONTRACT_RENDER_BODIES",
    "CONTRACT_SCENE_XML",
    "contract_pose",
    "contract_ray_collision_description",
    "contract_ray_scene_description",
    "contract_render_cameras",
    "contract_render_scene_description",
    "contract_site_frames",
]
