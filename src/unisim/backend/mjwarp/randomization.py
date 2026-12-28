"""Per-world model-field expansion for the independent ``mjwarp`` backend.

MuJoCo Warp declares the leading dimension of randomizable ``Model`` fields as
``"*"``: every kernel reads ``field[worldid % field.shape[0]]``, so tiling a
field from ``(1, ...)`` to ``(nworld, ...)`` yields per-world semantics without
kernel changes.  Expansion replaces the array allocation, so it is a cold-path
operation: the backend expands the declared set once during construction,
*before* CUDA graph capture, and all later DR writes are in-place ``assign``
uploads into the same fixed-address arrays (graph-safe).

The field list is ported from mjlab's ``expand_model_fields`` usage and checked
against the pinned mujoco-warp 4.2 ``Model`` dataclass.  Derived fields are
expanded alongside their inputs because the ``set_const*`` recompute kernels
size their launch grid from the *output* field's leading dimension.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

# Payload-writable fields that require the complete ``mujoco_warp.set_const``
# recompute afterwards (mass/inertial family; superset of the level below).
SET_CONST_FIELDS = ("body_mass", "body_ipos", "body_iquat")
# Payload-writable fields that require the qpos0-dependent ``set_const``
# groups afterwards (the groups the deprecated ``set_const_0`` alias selects).
SET_CONST_0_FIELDS = ("body_inertia", "dof_armature")
# ``Model.opt`` sub-struct fields with per-world semantics.  ``gravity`` is
# declared ``array("*", wp.vec3)`` by mujoco-warp and every consumer kernel
# (passive gravity forces, potential-energy sensors, and the world
# acceleration seed) indexes it with ``worldid % gravity.shape[0]``, so tiling
# it alongside the model fields yields per-world gravity without kernel
# changes.  It needs no derived-quantity recomputation.
OPTION_VEC_FIELDS = ("gravity",)
# Payload-writable fields that need no derived-quantity recomputation.
NO_RECOMPUTE_FIELDS = (
    "geom_friction",
    "actuator_gainprm",
    "actuator_biasprm",
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "geom_solref",
    "geom_solimp",
    "dof_damping",
    "dof_frictionloss",
)
# Derived fields recomputed by the ``set_const*`` family.  They must be
# per-world as well: the recompute kernels launch over ``field.shape[0]`` and
# the step/forward kernels index them per world.
DERIVED_FIELDS = (
    "body_subtreemass",
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
    "actuator_acc0",
)

EXPANDED_MODEL_FIELDS: tuple[str, ...] = (
    SET_CONST_FIELDS + SET_CONST_0_FIELDS + NO_RECOMPUTE_FIELDS + DERIVED_FIELDS
)


class PrimitiveGeomBounds:
    """Cold-path geometry classification for batch-only bounds recomputation.

    Uses official MuJoCo primitive geometry formulas. Meshes, planes, height
    fields and SDFs may appear in dense payloads unchanged, but resizing them
    is unsupported. No model/XML metadata is consulted during reset.
    """

    def __init__(self, geom_types: np.ndarray, geom_enum: Any) -> None:
        count = geom_types.size
        self.halfsize_map = np.zeros((count, 3, 3), dtype=np.float32)
        self.radius_axes = np.zeros((count, 3), dtype=np.float32)
        self.required_positive = np.zeros((count, 3), dtype=bool)
        supported = np.zeros(count, dtype=bool)
        for kind, mapping, radius_axes, positive in (
            ("SPHERE", ((1, 0, 0),) * 3, (1, 0, 0), (True, False, False)),
            ("CAPSULE", ((1, 0, 0), (1, 0, 0), (1, 1, 0)), (1, 1, 0), (True, False, False)),
            ("ELLIPSOID", np.eye(3), (1, 1, 1), (True, True, True)),
            ("CYLINDER", ((1, 0, 0), (1, 0, 0), (0, 1, 0)), (1, 1, 0), (True, True, False)),
            ("BOX", np.eye(3), (1, 1, 1), (True, True, True)),
        ):
            ids = np.flatnonzero(geom_types == int(getattr(geom_enum, f"mjGEOM_{kind}")))
            self.halfsize_map[ids] = mapping
            self.radius_axes[ids] = radius_axes
            self.required_positive[ids] = positive
            supported[ids] = True
        self.supported_ids = np.flatnonzero(supported)
        self.unsupported_ids = np.flatnonzero(~supported)
        self.capsule_ids = np.flatnonzero(geom_types == int(geom_enum.mjGEOM_CAPSULE))
        self.ellipsoid_ids = np.flatnonzero(geom_types == int(geom_enum.mjGEOM_ELLIPSOID))
        self._torch_metadata_cache: dict[str, tuple[Any, ...]] = {}

    def compute(
        self,
        sizes: np.ndarray,
        previous_sizes: np.ndarray,
        previous_rbound: np.ndarray,
        previous_aabb: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate a dense size update and derive detached selected-row bounds."""
        unsupported = self.unsupported_ids
        if np.any(sizes[:, unsupported] != previous_sizes[:, unsupported]):
            raise NotImplementedError(
                "mjwarp geom_size supports resizing sphere, capsule, ellipsoid, cylinder and "
                "box primitives only; a non-primitive geometry was changed"
            )
        if np.any(sizes[:, self.supported_ids] < 0) or np.any(
            (sizes <= 0) & self.required_positive[None, :, :]
        ):
            raise ValueError(
                "geom_size primitive dimensions must be non-negative with positive radii/extents"
            )
        radius_vector = sizes * self.radius_axes[None, :, :]
        with np.errstate(over="ignore", invalid="ignore"):
            radii = np.linalg.norm(radius_vector, axis=-1)
        radii[:, self.capsule_ids] = radius_vector[:, self.capsule_ids].sum(axis=-1)
        radii[:, self.ellipsoid_ids] = sizes[:, self.ellipsoid_ids].max(axis=-1)
        halves = np.einsum("gij,rgj->rgi", self.halfsize_map, sizes)
        if not np.isfinite(radii).all() or not np.isfinite(halves).all():
            raise ValueError("geom_size derived bounds must be finite float32 values")
        rbound = previous_rbound.copy()
        aabb = previous_aabb.copy()
        rbound[:, self.supported_ids] = radii[:, self.supported_ids]
        aabb[:, self.supported_ids, 0] = 0
        aabb[:, self.supported_ids, 1] = halves[:, self.supported_ids]
        return rbound, aabb

    def compute_torch(
        self,
        sizes: Any,
        previous_sizes: Any,
        previous_rbound: Any,
        previous_aabb: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Validate and derive per-world geometry bounds without leaving the device."""
        import torch

        device = sizes.device
        key = str(device)
        metadata = self._torch_metadata_cache.get(key)
        if metadata is None:
            geom_ids = np.arange(self.halfsize_map.shape[0])
            metadata = (
                torch.as_tensor(self.halfsize_map, dtype=torch.float32, device=device),
                torch.as_tensor(self.radius_axes, dtype=torch.float32, device=device),
                torch.as_tensor(self.required_positive, dtype=torch.bool, device=device),
                torch.as_tensor(
                    np.isin(geom_ids, self.supported_ids), dtype=torch.bool, device=device
                ),
                torch.as_tensor(
                    np.isin(geom_ids, self.unsupported_ids), dtype=torch.bool, device=device
                ),
                torch.as_tensor(
                    np.isin(geom_ids, self.capsule_ids), dtype=torch.bool, device=device
                ),
                torch.as_tensor(
                    np.isin(geom_ids, self.ellipsoid_ids), dtype=torch.bool, device=device
                ),
            )
            self._torch_metadata_cache[key] = metadata
        (
            halfsize_map,
            radius_axes,
            required_positive,
            supported,
            unsupported,
            capsules,
            ellipsoids,
        ) = metadata

        unsupported_unchanged = torch.where(
            unsupported.reshape(1, -1, 1),
            sizes == previous_sizes,
            torch.ones_like(sizes, dtype=torch.bool),
        ).all(dim=(-1, -2))
        dimensions_valid = (
            torch.isfinite(sizes).all(dim=(-1, -2))
            & (sizes >= 0).all(dim=(-1, -2))
            & torch.where(required_positive.unsqueeze(0), sizes > 0, True).all(dim=(-1, -2))
        )

        radius_vector = sizes * radius_axes.unsqueeze(0)
        radii = torch.sqrt(torch.sum(radius_vector * radius_vector, dim=-1))
        radii = torch.where(capsules.unsqueeze(0), radius_vector.sum(dim=-1), radii)
        radii = torch.where(ellipsoids.unsqueeze(0), sizes.max(dim=-1).values, radii)
        halves = torch.einsum("gij,rgj->rgi", halfsize_map, sizes)
        rbound = torch.where(supported.unsqueeze(0), radii, previous_rbound)
        aabb = torch.stack(
            (
                torch.where(
                    supported.reshape(1, -1, 1),
                    torch.zeros_like(previous_aabb[..., 0, :]),
                    previous_aabb[..., 0, :],
                ),
                torch.where(
                    supported.reshape(1, -1, 1),
                    halves,
                    previous_aabb[..., 1, :],
                ),
            ),
            dim=-2,
        )
        bounds_finite = torch.isfinite(radii).all(dim=-1) & torch.isfinite(halves).all(dim=(-1, -2))
        return rbound, aabb, unsupported_unchanged, dimensions_valid, bounds_finite


def validate_expanded_model_fields(fields: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validate an optional caller-supplied sequence of expandable model field names."""
    if fields is None:
        return None
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise TypeError(
            "MjwarpBackend expanded_model_fields must be a sequence of field names or None"
        )
    selection = tuple(fields)
    for name in selection:
        if not isinstance(name, str) or not name or name == "opt.":
            raise ValueError(
                "MjwarpBackend expanded_model_fields must contain non-empty field names"
            )
    if len(set(selection)) != len(selection):
        raise ValueError(f"MjwarpBackend expanded_model_fields must be unique: {selection}")
    return selection


def _tile_per_world_array(
    warp: Any,
    owner: Any,
    attr: str,
    *,
    owner_label: str,
    nworld: int,
) -> bool:
    """Validate and optionally tile one ``(1, ...)`` Warp array to ``(nworld, ...)``."""
    array = getattr(owner, attr)
    shape = getattr(array, "shape", None)
    if shape is None or len(shape) == 0:
        raise ValueError(
            f"mujoco-warp {owner_label} field {attr!r} is not an expandable array"
        )
    if nworld <= 1 or shape[0] == nworld:
        return False
    if shape[0] != 1:
        raise RuntimeError(
            f"mujoco-warp {owner_label} field {attr!r} has unexpected leading dim "
            f"{shape[0]}; expected 1 (shared) or {nworld} (per-world)"
        )
    # ``array.shape`` counts warp vector elements (e.g. one ``wp.vec3`` per
    # world), while ``array.numpy()`` materializes trailing vector components,
    # so the replacement keeps the element-wise shape and the tiled host copy
    # keeps the NumPy shape.
    host = np.asarray(array.numpy())
    tiled = np.ascontiguousarray(np.broadcast_to(host, (nworld, *host.shape[1:])))
    replacement = warp.array(
        shape=(nworld, *shape[1:]),
        dtype=array.dtype,
        device=array.device,
    )
    replacement.assign(tiled)
    setattr(owner, attr, replacement)
    return True


def expand_model_fields(
    warp: Any,
    model: Any,
    nworld: int,
    *,
    fields: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Tile the declared DR model and option fields from ``(1, ...)`` to ``(nworld, ...)``.

    When ``fields`` is ``None``, expands the full default
    :data:`EXPANDED_MODEL_FIELDS` and :data:`OPTION_VEC_FIELDS` sets.  When an
    explicit sequence of field names is provided, validates each entry against
    ``model`` (using ``"opt.<name>"`` for ``Model.opt`` fields) and expands
    only those fields.

    Returns the names actually expanded.  Fields already per-world (e.g. from a
    prior expansion) are skipped, mirroring mjlab's guard.  A single-world
    backend keeps the shared arrays untouched.
    """
    selection = validate_expanded_model_fields(fields)
    if selection is None:
        if nworld <= 1:
            return ()
        model_fields = getattr(model, "__dataclass_fields__", None)
        if model_fields is None:
            raise TypeError(
                f"mjwarp DR expansion requires a mujoco_warp.Model dataclass, got {type(model)}"
            )
        expanded: list[str] = []
        for name in EXPANDED_MODEL_FIELDS:
            if name not in model_fields:
                raise RuntimeError(
                    f"mujoco-warp Model no longer declares DR field {name!r}; update the "
                    "mjwarp expansion field list for the pinned mujoco-warp version"
                )
            if _tile_per_world_array(warp, model, name, owner_label="Model", nworld=nworld):
                expanded.append(name)
        opt = getattr(model, "opt", None)
        if opt is not None:
            for name in OPTION_VEC_FIELDS:
                if getattr(opt, name, None) is None:
                    raise RuntimeError(
                        f"mujoco-warp Model.opt no longer declares DR field {name!r}; update the "
                        "mjwarp expansion field list for the pinned mujoco-warp version"
                    )
                if _tile_per_world_array(warp, opt, name, owner_label="Model.opt", nworld=nworld):
                    expanded.append(f"opt.{name}")
        return tuple(expanded)

    if not selection:
        return ()
    model_fields = getattr(model, "__dataclass_fields__", None)
    if model_fields is None:
        raise TypeError(
            f"mjwarp DR expansion requires a mujoco_warp.Model dataclass, got {type(model)}"
        )
    opt = getattr(model, "opt", None)
    expanded = []
    for name in selection:
        if name.startswith("opt."):
            opt_name = name[4:]
            if opt is None or getattr(opt, opt_name, None) is None:
                raise ValueError(
                    f"Unknown mujoco-warp Model.opt field in expanded_model_fields: {name!r}"
                )
            if _tile_per_world_array(warp, opt, opt_name, owner_label="Model.opt", nworld=nworld):
                expanded.append(name)
        else:
            if name not in model_fields:
                if opt is not None and getattr(opt, name, None) is not None:
                    raise ValueError(
                        f"Unknown mujoco-warp Model field in expanded_model_fields: {name!r}; "
                        f"use 'opt.{name}' for Model.opt fields"
                    )
                raise ValueError(
                    f"Unknown mujoco-warp Model field in expanded_model_fields: {name!r}"
                )
            if _tile_per_world_array(warp, model, name, owner_label="Model", nworld=nworld):
                expanded.append(name)
    return tuple(expanded)
