"""Cold-path reader that presents a ``mujoco_warp.Model`` to the MuJoCo-family projection.

A ``mujoco_warp.Model`` keeps the compiled static tables of its source model
as Warp arrays, without names and with a singleton world dimension on the
per-model tables. This reader snapshots them into the duck-typed model
protocol of :mod:`unisim.backend.ray_scene`, so a caller that holds only the
Warp model, such as a ray plugin, gets the descriptor the MuJoCo projection
builds from the source: the same collision filter, heightfield solid, mesh
extraction, and body axis. Values are float32 on the Warp side and unnamed
bodies carry their ``body_<i>`` aliases. Nothing here imports ``mujoco_warp``;
the model is duck-typed through its arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...perception.ray_query import RayCollisionDescription, RaySceneDescription
from ..mujoco_projection import ModelObjectName
from ..ray_scene import ray_collision_from_mujoco_model, ray_scene_from_mujoco_model


def _host(value: Any, *, world: bool = False) -> np.ndarray:
    """Copy one Warp array, or a plain array, to the host.

    A Warp model stores its per-geom tables under a singleton world axis,
    which ``world=True`` drops. Asset tables such as ``hfield_size`` keep
    theirs: one heightfield is a ``(1, 4)`` table of its own, not a world row.
    """
    array = np.asarray(value.numpy() if hasattr(value, "numpy") else value)
    return array[0] if world and array.ndim >= 2 and array.shape[0] == 1 else array


@dataclass(frozen=True)
class MujocoWarpModelView:
    """One ``mujoco_warp.Model`` snapshotted as a MuJoCo-family model.

    The tables are indexed like the source model's. A Warp model carries no
    names, so every body but the world keeps its ``body_<i>`` alias and every
    asset is identified by its index. The world keeps the one name every
    MuJoCo model gives it, so a Warp projection shares the body axis of its
    source. Every array is read-only.
    """

    nbody: int
    ngeom: int
    geom_type: np.ndarray
    geom_size: np.ndarray
    geom_pos: np.ndarray
    geom_quat: np.ndarray
    geom_bodyid: np.ndarray
    geom_dataid: np.ndarray
    geom_contype: np.ndarray
    geom_conaffinity: np.ndarray
    geom_group: np.ndarray
    body_parentid: np.ndarray
    hfield_nrow: np.ndarray
    hfield_ncol: np.ndarray
    hfield_adr: np.ndarray
    hfield_size: np.ndarray
    hfield_data: np.ndarray
    mesh_vertadr: np.ndarray
    mesh_vertnum: np.ndarray
    mesh_faceadr: np.ndarray
    mesh_facenum: np.ndarray
    mesh_vert: np.ndarray
    mesh_face: np.ndarray

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    def body(self, index: int) -> ModelObjectName:
        """Return the world body's fixed name, or an unnamed body the projection aliases."""
        return ModelObjectName("world") if int(index) == 0 else ModelObjectName("")

    def geom(self, index: int) -> ModelObjectName:
        """Return the unnamed geom object of one geom; the projection assigns its alias."""
        return ModelObjectName("")

    def mesh(self, index: int) -> ModelObjectName:
        """Return the unnamed mesh asset of one index."""
        return ModelObjectName("")

    def hfield(self, index: int) -> ModelObjectName:
        """Return the unnamed heightfield asset of one index."""
        return ModelObjectName("")


def mujoco_warp_model_view(mjw_model: Any) -> MujocoWarpModelView:
    """Snapshot one ``mujoco_warp.Model`` into the MuJoCo-family model protocol.

    A Warp model has no per-mesh face count; it is derived from the face
    addresses and the total face count, as the engine's own readers do.
    """
    face_adr = _host(mjw_model.mesh_faceadr).astype(np.int64)
    face_num = np.diff(np.append(face_adr, int(mjw_model.nmeshface)))
    return MujocoWarpModelView(
        nbody=int(mjw_model.nbody),
        ngeom=int(mjw_model.ngeom),
        geom_type=_host(mjw_model.geom_type).astype(np.int64),
        geom_size=_host(mjw_model.geom_size, world=True).astype(np.float64),
        geom_pos=_host(mjw_model.geom_pos, world=True).astype(np.float64),
        geom_quat=_host(mjw_model.geom_quat, world=True).astype(np.float64),
        geom_bodyid=_host(mjw_model.geom_bodyid).astype(np.intp),
        geom_dataid=_host(mjw_model.geom_dataid, world=True).astype(np.intp),
        geom_contype=_host(mjw_model.geom_contype).astype(np.int64),
        geom_conaffinity=_host(mjw_model.geom_conaffinity).astype(np.int64),
        geom_group=_host(mjw_model.geom_group).astype(np.int64),
        body_parentid=_host(mjw_model.body_parentid).astype(np.intp),
        hfield_nrow=_host(mjw_model.hfield_nrow).astype(np.int64),
        hfield_ncol=_host(mjw_model.hfield_ncol).astype(np.int64),
        hfield_adr=_host(mjw_model.hfield_adr).astype(np.int64),
        hfield_size=_host(mjw_model.hfield_size).astype(np.float64),
        hfield_data=_host(mjw_model.hfield_data).astype(np.float64),
        mesh_vertadr=_host(mjw_model.mesh_vertadr).astype(np.int64),
        mesh_vertnum=_host(mjw_model.mesh_vertnum).astype(np.int64),
        mesh_faceadr=face_adr,
        mesh_facenum=face_num,
        mesh_vert=_host(mjw_model.mesh_vert).astype(np.float32),
        mesh_face=_host(mjw_model.mesh_face).astype(np.int32),
    )


def ray_scene_from_mujoco_warp_model(
    mjw_model: Any, *, body_names: Sequence[str] | None = None
) -> RaySceneDescription:
    """Project the collision primitives of one ``mujoco_warp.Model``."""
    return ray_scene_from_mujoco_model(mujoco_warp_model_view(mjw_model), body_names=body_names)


def ray_collision_from_mujoco_warp_model(
    mjw_model: Any, *, body_names: Sequence[str] | None = None
) -> RayCollisionDescription:
    """Project the collision geometry of one ``mujoco_warp.Model``."""
    return ray_collision_from_mujoco_model(mujoco_warp_model_view(mjw_model), body_names=body_names)


__all__ = [
    "MujocoWarpModelView",
    "mujoco_warp_model_view",
    "ray_collision_from_mujoco_warp_model",
    "ray_scene_from_mujoco_warp_model",
]
