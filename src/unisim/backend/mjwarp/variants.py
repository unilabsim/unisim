"""Compiler-coherent fixed model variants for the MJWarp adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping

import numpy as np

from unisim.capabilities.inspection import mujoco_model_configuration

_GEOM_FIELD_NAMES = (
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "geom_pos",
    "geom_quat",
    "geom_solref",
    "geom_solimp",
    "geom_friction",
    "geom_margin",
    "geom_gap",
)
_BODY_FIELD_NAMES = (
    "body_mass",
    "body_subtreemass",
    "body_inertia",
    "body_invweight0",
    "body_ipos",
    "body_iquat",
    "body_gravcomp",
)
_SITE_FIELD_NAMES = (
    "site_pos",
    "site_quat",
)
_JOINT_FIELD_NAMES = (
    "jnt_range",
    "jnt_stiffness",
    "jnt_axis",
    "jnt_pos",
    "jnt_solref",
    "jnt_solimp",
)
_DOF_FIELD_NAMES = (
    "dof_armature",
    "dof_damping",
    "dof_frictionloss",
    "dof_solimp",
    "dof_invweight0",
)
_QPOS_FIELD_NAMES = ("qpos_spring",)
# Preserve MuJoCo's actuator rows alongside their variant joint limits; Warp's
# set_length_range has different semantics for ordinary motors.
_ACTUATOR_FIELD_NAMES = ("actuator_lengthrange",)
# These qpos0 offsets follow each variant's subtree COM. MJWarp reads them per
# world for trackcom and recomputes them in set_const, so retain every source row.
_CAMLIGHT_DERIVED_FIELD_NAMES = ("cam_poscom0", "light_poscom0")
VARIANT_FIELDS: tuple[str, ...] = (
    _GEOM_FIELD_NAMES
    + _BODY_FIELD_NAMES
    + _SITE_FIELD_NAMES
    + _JOINT_FIELD_NAMES
    + _QPOS_FIELD_NAMES
    + _DOF_FIELD_NAMES
    + _ACTUATOR_FIELD_NAMES
    + _CAMLIGHT_DERIVED_FIELD_NAMES
)
_GEOM_FIELDS = frozenset(_GEOM_FIELD_NAMES)
_BODY_FIELDS = frozenset(_BODY_FIELD_NAMES)
_SITE_FIELDS = frozenset(_SITE_FIELD_NAMES)
_JOINT_FIELDS = frozenset(_JOINT_FIELD_NAMES)
_DOF_FIELDS = frozenset(_DOF_FIELD_NAMES)
_QPOS_FIELDS = frozenset(_QPOS_FIELD_NAMES)
_ACTUATOR_FIELDS = frozenset(_ACTUATOR_FIELD_NAMES)
_CAMLIGHT_DERIVED_FIELDS = frozenset(_CAMLIGHT_DERIVED_FIELD_NAMES)
_ALIGNED_VARIANT_FIELDS = (
    _BODY_FIELDS
    | _SITE_FIELDS
    | _JOINT_FIELDS
    | _DOF_FIELDS
    | _QPOS_FIELDS
    | _ACTUATOR_FIELDS
    | _CAMLIGHT_DERIVED_FIELDS
)
_INERT_SLOT_EPSILON = float(np.finfo(np.float32).eps)
_PUBLIC_LAYOUT_SCALARS = (
    "nq",
    "nv",
    "na",
    "nu",
    "nbody",
    "njnt",
    "nsite",
    "ncam",
    "nlight",
    "npair",
    "nexclude",
    "neq",
    "ntendon",
    "nwrap",
    "nsensor",
    "nsensordata",
    "nmocap",
)
_NAMED_ENTITY_COUNTS = {
    "body": "nbody",
    "joint": "njnt",
    "site": "nsite",
    "actuator": "nu",
    "sensor": "nsensor",
    "tendon": "ntendon",
}
_ALLOWED_GEOM_FIELDS = _GEOM_FIELDS | {"geom_dataid", "geom_matid"}
# Compiler diagnostic flags and geom-derived body collision masks can change
# with optional mesh geometry. They are shared metadata in the pinned
# mujoco-warp contract, whose kernels use the canonical geom masks instead.
_IGNORED_COMPILER_FLAGS = frozenset(
    {
        "body_sameframe",
        "body_simple",
        "body_contype",
        "body_conaffinity",
        "dof_simplenum",
        "geom_sameframe",
        "site_sameframe",
    }
)
_IGNORED_COMPILER_METADATA_PREFIXES = ("body_geom", "body_bvh", "geom_bvh")
_SHARED_PARAMETER_PREFIXES = (
    "body_",
    "geom_",
    "jnt_",
    "dof_",
    "actuator_",
    "sensor_",
    "site_",
    "pair_",
    "eq_",
    "wrap_",
    "light_",
    "cam_",
    "tendon_",
    "exclude_",
    "qpos0",
    "qpos_spring",
)
# Compiler outputs which may follow variant inputs without becoming shared
# inputs themselves. Warp recomputes supported per-world outputs after
# installation; unbatched diagnostic metadata remains canonical.
_ALLOWED_DERIVED_FIELDS = (
    frozenset(
        {
            "dof_M0",
            "dof_length",
            "body_margin",
            "actuator_acc0",
            "tendon_length0",
            "tendon_invweight0",
        }
    )
    | _CAMLIGHT_DERIVED_FIELDS
)


@dataclass(frozen=True)
class FixedVariantRealization:
    """Backend-local canonical model and per-variant compiler outputs."""

    canonical_model: Any
    source_indices: tuple[int, ...]
    fields: Mapping[str, np.ndarray]
    geom_dataid: np.ndarray
    geom_matid: np.ndarray
    playback_model_files: tuple[str, ...]
    report_requested: tuple[dict[str, Any], ...] = ()

    def executor_rows(self, source_indices: np.ndarray) -> np.ndarray:
        """Map immutable catalog indices to this realization's compact rows."""

        rows = {source: row for row, source in enumerate(self.source_indices)}
        try:
            return np.asarray([rows[int(source)] for source in source_indices], dtype=np.intp)
        except KeyError as exc:
            raise ValueError(f"fixed variant source {exc.args[0]} is not materialized") from exc


_MESH_SNAPSHOT_FIELDS = (
    "name",
    "file",
    "content_type",
    "refpos",
    "refquat",
    "scale",
    "uservert",
    "usernormal",
    "usertexcoord",
    "userface",
    "userfacenormal",
    "userfacetexcoord",
    "inertia",
    "smoothnormal",
    "needsdf",
    "maxhullvert",
    "octree_maxdepth",
    "material",
)
_MATERIAL_SNAPSHOT_FIELDS = (
    "name",
    "rgba",
    "specular",
    "shininess",
    "reflectance",
    "metallic",
    "roughness",
    "emission",
    "texrepeat",
    "texuniform",
    "textures",
)
_TEXTURE_SNAPSHOT_FIELDS = (
    "file",
    "content_type",
    "type",
    "builtin",
    "colorspace",
    "gridlayout",
    "width",
    "height",
    "nchannel",
    "hflip",
    "vflip",
    "random",
    "gridsize",
    "rgb1",
    "rgb2",
    "markrgb",
    "data",
    "cubefiles",
    "mark",
)


@dataclass(frozen=True)
class _VariantSnapshot:
    """Small compiler-derived rows and asset payloads for one selected variant.

    A compiled MjSpec embeds the full mesh payload and the compiled reference
    model carries the same arrays again, so retaining either one per assigned
    variant makes peak construction memory scale with the variant count.  The
    snapshot keeps only what the pooling and field-installation steps read:
    detached copies of the authoring asset fields, the compiled asset IDs, the
    runtime field rows, and the configuration report.
    """

    modelfiledir: str
    meshdir: str
    texturedir: str
    meshes: tuple[Any, ...]
    materials: tuple[Any, ...]
    textures: Mapping[str, Any]
    mesh_ids: Mapping[str, int]
    material_ids: Mapping[str, int]
    fields: Mapping[str, np.ndarray]
    geom_dataid: np.ndarray
    geom_matid: np.ndarray
    geom_type: np.ndarray
    report: dict[str, Any]

    def texture(self, name: str) -> Any:
        return self.textures[name]


def _snapshot_asset(element: Any, names: tuple[str, ...]) -> Any:
    """Copy the fields the asset pooling helpers read into a detached record."""

    values: dict[str, Any] = {}
    for name in names:
        value = getattr(element, name)
        if isinstance(value, np.ndarray):
            value = np.array(value)
        elif not isinstance(value, (str, bytes, int, float, bool, type(None))):
            # Vector getters such as material.textures return live views into
            # spec memory; list() materializes detached Python scalars.
            try:
                value = list(value)
            except TypeError:
                pass
        values[name] = value
    return SimpleNamespace(**values)


def _snapshot_variant(spec: Any, reference: Any, sdk: Any) -> _VariantSnapshot:
    """Snapshot every downstream input of one variant, then release it."""

    texture_names = {str(name) for material in spec.materials for name in material.textures if name}
    fields: dict[str, np.ndarray] = {}
    for name in VARIANT_FIELDS:
        # Model fields are views into the compiled model; copy them so the
        # reference model itself can be released by the caller.
        values = np.array(getattr(reference, name), dtype=np.float32)
        if name == "geom_aabb":
            values = values.reshape(int(reference.ngeom), 2, 3)
        fields[name] = values
    return _VariantSnapshot(
        modelfiledir=str(spec.modelfiledir or ""),
        meshdir=str(getattr(spec, "meshdir", "")),
        texturedir=str(getattr(spec, "texturedir", "")),
        meshes=tuple(_snapshot_asset(mesh, _MESH_SNAPSHOT_FIELDS) for mesh in spec.meshes),
        materials=tuple(
            _snapshot_asset(material, _MATERIAL_SNAPSHOT_FIELDS) for material in spec.materials
        ),
        textures={
            name: _snapshot_asset(spec.texture(name), _TEXTURE_SNAPSHOT_FIELDS)
            for name in texture_names
        },
        mesh_ids={str(mesh.name): int(reference.mesh(mesh.name).id) for mesh in spec.meshes},
        material_ids={
            str(material.name): int(reference.material(material.name).id)
            for material in spec.materials
        },
        fields=fields,
        geom_dataid=np.array(reference.geom_dataid, dtype=np.int32),
        geom_matid=np.array(reference.geom_matid, dtype=np.int32),
        geom_type=np.array(reference.geom_type, dtype=np.int32),
        report=mujoco_model_configuration(reference, sdk),
    )


def prepare_fixed_variants(
    plan: Any,
    *,
    sim_dt: float,
    sensor_body_names: tuple[str, ...] = (),
) -> FixedVariantRealization:
    """Compile and merge a construction-time :class:`FixedVariantPlan`."""

    import mujoco

    assigned_indices = {int(source) for source in plan.assignment}
    snapshots: dict[int, _VariantSnapshot] = {}
    canonical_index = 0
    canonical_ngeom = -1
    canonical_authoring_spec: Any = None

    def compile_source(index: int, descriptor: Any) -> tuple[Any, Any]:
        path = Path(descriptor.model_file)
        if not path.is_file():
            raise ValueError(f"fixed variant {index} model source does not exist: {path}")
        try:
            spec = _load_spec(path)
            _inject_tracking_sensors(spec, sensor_body_names)
            # Compile a detached copy so the authoring spec snapshotted for
            # asset pooling below does not acquire compiler-generated texture
            # buffers.
            reference = spec.copy().compile()
        except Exception as exc:
            raise ValueError(
                f"fixed variant {index} model source could not be loaded or compiled: {path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return spec, reference

    # Pass one determines the canonical source while streaming: every variant
    # is compiled transiently and each selected variant is reduced to a small
    # snapshot of compiler-derived rows, so peak memory stays flat in the
    # number of assigned variants.  Only the current canonical candidate's
    # authoring spec stays resident for asset pooling below; it may be
    # unassigned but defines the optional-slot union of a uniform-public
    # catalog.
    for index, descriptor in enumerate(plan.variants):
        spec, reference = compile_source(index, descriptor)
        if int(reference.ngeom) > canonical_ngeom:
            previous_canonical = canonical_index
            canonical_index = index
            canonical_ngeom = int(reference.ngeom)
            canonical_authoring_spec = spec
            if previous_canonical not in assigned_indices:
                snapshots.pop(previous_canonical, None)
        if index in assigned_indices or index == canonical_index:
            snapshots[index] = _snapshot_variant(spec, reference, mujoco)
        del spec, reference

    selected_indices = tuple(sorted(assigned_indices | {canonical_index}))
    selected = frozenset(selected_indices)
    canonical_spec = canonical_authoring_spec.copy()
    del canonical_authoring_spec
    mesh_maps, material_maps = _pool_assets(
        canonical_spec,
        snapshots,
        selected_indices,
        canonical_index,
    )
    canonical = canonical_spec.compile()

    # Pass two validates the complete catalog transiently.  Only selected
    # geom mappings are retained for executor field installation.
    selected_geom_maps: dict[int, np.ndarray] = {}
    for index, descriptor in enumerate(plan.variants):
        _spec, reference = compile_source(index, descriptor)
        geom_map = _validate_layout(plan.layout.value, index, reference, canonical)
        _validate_shared_model_parameters(index, reference, canonical, geom_map)
        _validate_shared_options(index, reference, canonical)
        if index in selected:
            selected_geom_maps[index] = geom_map
        del _spec, reference

    field_values = {
        name: np.broadcast_to(
            _canonical_field(canonical, name),
            (len(selected_indices), *_canonical_field(canonical, name).shape),
        ).copy()
        for name in VARIANT_FIELDS
    }
    dataids = np.full((len(selected_indices), int(canonical.ngeom)), -1, dtype=np.int32)
    matids = np.full((len(selected_indices), int(canonical.ngeom)), -1, dtype=np.int32)
    geom_present = np.zeros((len(selected_indices), int(canonical.ngeom)), dtype=bool)
    for row, source_index in enumerate(selected_indices):
        geom_map = selected_geom_maps[source_index]
        geom_present[row, geom_map] = True
        for name in _GEOM_FIELDS:
            field_values[name][row, ~geom_present[row]] = 0.0

    for row, source_index in enumerate(selected_indices):
        snapshot = snapshots[source_index]
        geom_map = selected_geom_maps[source_index]
        for name in VARIANT_FIELDS:
            values = snapshot.fields[name]
            if name in _GEOM_FIELDS:
                field_values[name][row, geom_map] = values
            elif name in _ALIGNED_VARIANT_FIELDS:
                if values.shape != field_values[name].shape[1:]:
                    raise ValueError(
                        f"fixed variant {source_index} changes aligned layout field {name}: "
                        f"{values.shape} != {field_values[name].shape[1:]}"
                    )
                field_values[name][row] = values
            else:  # pragma: no cover - the sets above partition VARIANT_FIELDS.
                raise AssertionError(name)

        source_dataids = snapshot.geom_dataid
        source_matids = snapshot.geom_matid
        for source_geom, canonical_geom in enumerate(geom_map):
            source_dataid = int(source_dataids[source_geom])
            if source_dataid >= 0:
                fallback = (
                    source_dataid
                    if _same_non_mesh_asset(snapshot, canonical, source_geom, canonical_geom)
                    else -1
                )
                dataids[row, canonical_geom] = mesh_maps[source_index].get(source_dataid, fallback)
            source_matid = int(source_matids[source_geom])
            if source_matid >= 0:
                matids[row, canonical_geom] = material_maps[source_index][source_matid]

    if plan.layout.value == "uniform_public_layout":
        for row, source_index in enumerate(selected_indices):
            absent_bodies = _absent_body_slots(canonical, selected_geom_maps[source_index])
            _make_absent_slots_inert(field_values, canonical, row, absent_bodies)
    required_hulls = _required_collision_mesh_ids(canonical, geom_present, dataids)
    canonical = _ensure_mesh_hulls(canonical_spec, canonical, required_hulls)
    canonical.opt.timestep = float(sim_dt)
    _validate_collision_mesh_hulls(canonical, selected_indices, geom_present, dataids)

    for values in field_values.values():
        values.setflags(write=False)
    dataids.setflags(write=False)
    matids.setflags(write=False)
    return FixedVariantRealization(
        canonical_model=canonical,
        source_indices=selected_indices,
        fields=MappingProxyType(field_values),
        geom_dataid=dataids,
        geom_matid=matids,
        playback_model_files=tuple(
            str(Path(plan.variants[source].model_file)) for source in selected_indices
        ),
        report_requested=tuple(snapshots[source].report for source in selected_indices),
    )


def install_fixed_variant_fields(
    warp: Any,
    device_model: Any,
    realization: FixedVariantRealization,
    assignment: np.ndarray,
) -> None:
    """Install fixed per-world rows into already expanded Warp Model arrays."""

    rows = realization.executor_rows(np.asarray(assignment, dtype=np.int64))
    for name in VARIANT_FIELDS:
        _install_variant_field(warp, device_model, realization, name, rows)

    for name, table in (
        ("geom_dataid", realization.geom_dataid),
        ("geom_matid", realization.geom_matid),
    ):
        shared = getattr(device_model, name)
        tail = int(realization.canonical_model.ngeom)
        if tuple(shared.shape) != (1, tail):
            raise RuntimeError(
                f"mjwarp fixed-variant field {name} has shape {tuple(shared.shape)}; "
                f"expected {(1, tail)} before per-world installation"
            )
        # MJWarp compiles missing-mesh rejection only for batched geom_dataid
        # (leading dimension > 1). Keep one-world variants batched with a
        # duplicate row so absent optional mesh slots are filtered as well.
        installed_rows = (
            np.repeat(rows, 2) if name == "geom_dataid" and rows.size == 1 else rows
        )
        replacement = warp.array(
            shape=(installed_rows.size, tail),
            dtype=shared.dtype,
            device=shared.device,
        )
        replacement.assign(table[installed_rows])
        setattr(device_model, name, replacement)


def _install_variant_field(
    warp: Any,
    device_model: Any,
    realization: FixedVariantRealization,
    name: str,
    rows: np.ndarray,
) -> None:
    array = getattr(device_model, name)
    leading_dim = int(array.shape[0])
    if leading_dim == 1:
        expanded = warp.array(
            shape=(rows.size, *array.shape[1:]),
            dtype=array.dtype,
            device=array.device,
        )
        setattr(device_model, name, expanded)
        array = expanded
    elif leading_dim != rows.size:
        raise RuntimeError(
            f"mjwarp fixed-variant field {name} has shape {tuple(array.shape)}; "
            f"expected leading dimension {rows.size}"
        )
    array.assign(realization.fields[name][rows])


def _absent_body_slots(canonical: Any, geom_map: np.ndarray) -> np.ndarray:
    """Identify bodies whose complete canonical geometry subtree is absent."""

    nbody = int(canonical.nbody)
    geom_bodyid = np.asarray(canonical.geom_bodyid, dtype=np.intp)
    has_subtree_geom = np.zeros(nbody, dtype=bool)
    has_subtree_geom[geom_bodyid] = True
    has_present_geom = np.zeros(nbody, dtype=bool)
    has_present_geom[geom_bodyid[geom_map]] = True
    parentid = np.asarray(canonical.body_parentid, dtype=np.intp)
    for body in range(nbody - 1, 0, -1):
        parent = int(parentid[body])
        has_subtree_geom[parent] |= has_subtree_geom[body]
        has_present_geom[parent] |= has_present_geom[body]
    absent = has_subtree_geom & ~has_present_geom
    absent[0] = False
    return absent


def _make_absent_slots_inert(
    fields: dict[str, np.ndarray],
    canonical: Any,
    row: int,
    absent_bodies: np.ndarray,
) -> None:
    """Apply the uniform-public dummy-body convention to one realized row."""

    body_ids = np.flatnonzero(absent_bodies)
    if body_ids.size == 0:
        return
    fields["body_mass"][row, body_ids] = _INERT_SLOT_EPSILON
    fields["body_inertia"][row, body_ids] = _INERT_SLOT_EPSILON
    fields["body_invweight0"][row, body_ids] = 1.0 / _INERT_SLOT_EPSILON
    fields["body_gravcomp"][row, body_ids] = 1.0

    parentid = np.asarray(canonical.body_parentid, dtype=np.intp)
    affected = np.zeros(int(canonical.nbody), dtype=bool)
    for body in body_ids:
        ancestor = int(body)
        while True:
            affected[ancestor] = True
            if ancestor == 0:
                break
            ancestor = int(parentid[ancestor])
    subtree_mass = np.asarray(fields["body_mass"][row], dtype=np.float64).copy()
    for body in range(int(canonical.nbody) - 1, 0, -1):
        subtree_mass[parentid[body]] += subtree_mass[body]
    fields["body_subtreemass"][row, affected] = subtree_mass[affected]

    import mujoco

    joint_bodyid = np.asarray(canonical.jnt_bodyid, dtype=np.intp)
    joint_type = np.asarray(canonical.jnt_type)
    absent_joints = absent_bodies[joint_bodyid]
    bounded_hinges = (
        absent_joints
        & (joint_type == int(mujoco.mjtJoint.mjJNT_HINGE))
        & np.asarray(canonical.jnt_limited, dtype=bool)
    )
    fields["jnt_range"][row, bounded_hinges, 0] = -_INERT_SLOT_EPSILON
    fields["jnt_range"][row, bounded_hinges, 1] = _INERT_SLOT_EPSILON
    fields["jnt_stiffness"][row, absent_joints] = 0.0

    spring_joints = np.flatnonzero(absent_joints & (joint_type != int(mujoco.mjtJoint.mjJNT_FREE)))
    for joint in spring_joints:
        address = int(canonical.jnt_qposadr[joint])
        width = 4 if joint_type[joint] == int(mujoco.mjtJoint.mjJNT_BALL) else 1
        fields["qpos_spring"][row, address : address + width] = canonical.qpos0[
            address : address + width
        ]

    absent_dofs = absent_bodies[np.asarray(canonical.dof_bodyid, dtype=np.intp)]
    fields["dof_armature"][row, absent_dofs] = 0.0
    # RK4 evaluates damping explicitly, so inverse-epsilon damping on epsilon inertia diverges.
    fields["dof_damping"][row, absent_dofs] = (
        0.0
        if int(canonical.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_RK4)
        else 1.0 / _INERT_SLOT_EPSILON
    )
    fields["dof_frictionloss"][row, absent_dofs] = 0.0
    fields["dof_invweight0"][row, absent_dofs] = 1.0 / _INERT_SLOT_EPSILON


def _load_spec(path: Path) -> Any:
    import mujoco

    return mujoco.MjSpec.from_file(str(path))


def _inject_tracking_sensors(spec: Any, body_names: tuple[str, ...]) -> None:
    """Mirror the backend's canonical sensor injection in every variant spec."""

    if not body_names:
        return
    if any(not isinstance(name, str) or not name for name in body_names):
        raise ValueError("sensor_body_names must contain non-empty strings")

    import mujoco

    for body_name in body_names:
        spec.add_sensor(
            name=f"track_pos_w_{body_name}",
            type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname=body_name,
        )
    for body_name in body_names:
        spec.add_sensor(
            name=f"track_quat_w_{body_name}",
            type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname=body_name,
        )
    for body_name in body_names:
        spec.add_sensor(
            name=f"track_linvel_w_{body_name}",
            type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname=body_name,
        )
    for body_name in body_names:
        spec.add_sensor(
            name=f"track_angvel_w_{body_name}",
            type=mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,
            objname=body_name,
        )


def _canonical_field(model: Any, name: str) -> np.ndarray:
    values = np.asarray(getattr(model, name), dtype=np.float32)
    if name == "geom_aabb":
        return values.reshape(int(model.ngeom), 2, 3)
    return values


def _collision_mesh_geoms(canonical: Any) -> np.ndarray:
    colliding = (np.asarray(canonical.geom_contype) != 0) | (
        np.asarray(canonical.geom_conaffinity) != 0
    )
    if int(canonical.npair):
        colliding[np.asarray(canonical.pair_geom1, dtype=np.intp)] = True
        colliding[np.asarray(canonical.pair_geom2, dtype=np.intp)] = True
    return np.flatnonzero(
        (np.asarray(canonical.geom_type) == _mesh_geom_type(canonical)) & colliding
    )


def _required_collision_mesh_ids(
    canonical: Any,
    geom_present: np.ndarray,
    dataids: np.ndarray,
) -> np.ndarray:
    candidates = _collision_mesh_geoms(canonical)
    present = geom_present[:, candidates]
    mesh_ids = dataids[:, candidates][present]
    return np.unique(mesh_ids[mesh_ids >= 0])


def _ensure_mesh_hulls(canonical_spec: Any, canonical: Any, mesh_ids: np.ndarray) -> Any:
    """Build only collision-bound pooled-mesh hulls, preserving all other model arrays."""

    import mujoco

    required = np.asarray(mesh_ids, dtype=np.intp)
    missing = required[
        (np.asarray(canonical.mesh_graphadr)[required] < 0)
        | (np.asarray(canonical.mesh_polynum)[required] <= 0)
    ]
    if not missing.size:
        return canonical

    # CONVEX allocates collision-hull buffers for otherwise unreferenced meshes
    # without changing the public model layout, but rotates mesh data into its
    # own inertia frame. Build the retained hulls separately with collision
    # holders and each mesh's declared inertia, then restore every non-hull array.
    hull_spec = canonical_spec.copy()
    mesh_inertia_spec = canonical_spec.copy()
    holder = mesh_inertia_spec.worldbody.add_body()
    for mesh_id in missing:
        mesh_id = int(mesh_id)
        hull_spec.meshes[mesh_id].inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        holder.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_inertia_spec.meshes[mesh_id].name,
            contype=1,
            conaffinity=1,
        )
    hull_model = hull_spec.compile()
    mesh_inertia_model = mesh_inertia_spec.compile()
    if (
        int(hull_model.nmesh) != int(canonical.nmesh)
        or int(hull_model.ngeom) != int(canonical.ngeom)
        or not np.array_equal(hull_model.mesh_vertadr, canonical.mesh_vertadr)
        or int(mesh_inertia_model.nmesh) != int(canonical.nmesh)
        or not np.array_equal(mesh_inertia_model.mesh_vertadr, canonical.mesh_vertadr)
    ):
        raise RuntimeError("temporary mesh-hull compilation changed the canonical asset layout")

    for name in dir(canonical):
        if name.startswith("_"):
            continue
        if name.startswith("nmeshhull"):
            if getattr(hull_model, name) != getattr(mesh_inertia_model, name):
                raise RuntimeError(f"temporary mesh-hull compilation changed model field {name}")
            continue
        source = (
            mesh_inertia_model
            if name.startswith(("mesh_graph", "mesh_poly", "mesh_hull"))
            else canonical
        )
        values = getattr(source, name)
        if not isinstance(values, np.ndarray):
            continue
        target = getattr(hull_model, name)
        if not isinstance(target, np.ndarray) or target.shape != values.shape:
            raise RuntimeError(f"temporary mesh-hull compilation changed model field {name}")
        if not target.flags.writeable:
            if not np.array_equal(target, values):
                raise RuntimeError(f"temporary mesh-hull compilation changed model field {name}")
            continue
        target[...] = values
    invalid = required[
        (np.asarray(hull_model.mesh_graphadr)[required] < 0)
        | (np.asarray(hull_model.mesh_polynum)[required] <= 0)
    ]
    if invalid.size:
        raise ValueError(
            "MuJoCo did not build convex-hull data for pooled meshes "
            f"{invalid.tolist()} in their declared inertia modes"
        )
    return hull_model


def _validate_collision_mesh_hulls(
    canonical: Any,
    source_indices: tuple[int, ...],
    geom_present: np.ndarray,
    dataids: np.ndarray,
) -> None:
    """Reject any live collision-mesh row whose pooled asset has no usable hull."""

    candidates = _collision_mesh_geoms(canonical)
    graph = np.asarray(canonical.mesh_graph)
    graph_addresses = np.asarray(canonical.mesh_graphadr)
    polygon_counts = np.asarray(canonical.mesh_polynum)
    polygon_addresses = np.asarray(canonical.mesh_polyadr)
    polygon_face_addresses = np.asarray(canonical.mesh_polyvertadr)
    polygon_face_counts = np.asarray(canonical.mesh_polyvertnum)
    polygon_normals = np.asarray(canonical.mesh_polynormal)
    for row, source_index in enumerate(source_indices):
        present = candidates[geom_present[row, candidates]]
        for geom_id in present:
            mesh_id = int(dataids[row, geom_id])
            valid = 0 <= mesh_id < int(canonical.nmesh)
            if valid:
                graph_address = int(graph_addresses[mesh_id])
                polygon_count = int(polygon_counts[mesh_id])
                polygon_address = int(polygon_addresses[mesh_id])
                polygon_end = polygon_address + polygon_count
                valid = (
                    0 <= graph_address < len(graph)
                    and polygon_count > 0
                    and polygon_address >= 0
                    and polygon_end <= len(polygon_face_addresses)
                    and polygon_end <= len(polygon_face_counts)
                    and polygon_end <= len(polygon_normals)
                )
            if not valid:
                geom_name = str(canonical.geom(int(geom_id)).name)
                raise ValueError(
                    f"fixed variant {source_index} collision geom {geom_name!r} references "
                    f"pooled mesh {mesh_id} without valid convex-hull data "
                    "(requires mesh_graphadr >= 0, mesh_polynum > 0, and valid mesh_polyadr "
                    "face tables)"
                )


def _pool_assets(
    canonical_spec: Any,
    snapshots: Mapping[int, _VariantSnapshot],
    source_indices: tuple[int, ...],
    canonical_index: int,
) -> tuple[dict[int, dict[int, int]], dict[int, dict[int, int]]]:
    """Pool all source meshes/materials and return compiled-ID mappings."""

    mesh_pool: dict[tuple[Any, ...], str] = {}
    material_pool: dict[tuple[Any, ...], str] = {}
    texture_pool: dict[tuple[Any, ...], str] = {}
    for mesh in canonical_spec.meshes:
        mesh_pool[_mesh_key(canonical_spec, mesh)] = mesh.name
    for material in canonical_spec.materials:
        material_pool[_material_key(canonical_spec, material, ())] = material.name

    mesh_names_by_variant: list[dict[str, str]] = []
    material_names_by_variant: list[dict[str, str]] = []
    for source_index in source_indices:
        snapshot = snapshots[source_index]
        variant = source_index
        mesh_names: dict[str, str] = {}
        for mesh in snapshot.meshes:
            if variant == canonical_index:
                pooled_name = mesh.name
            else:
                key = _mesh_key(snapshot, mesh)
                pooled_name = mesh_pool.get(key)
                if pooled_name is None:
                    pooled_name = _copy_mesh(canonical_spec, snapshot, mesh, variant)
                    mesh_pool[key] = pooled_name
            if mesh.name in mesh_names:
                raise ValueError(f"fixed variant {variant} has duplicate mesh name {mesh.name!r}")
            mesh_names[mesh.name] = pooled_name
        mesh_names_by_variant.append(mesh_names)

        material_names: dict[str, str] = {}
        for material in snapshot.materials:
            if variant == canonical_index:
                pooled_name = material.name
            else:
                pooled_textures = tuple(
                    _pool_texture(canonical_spec, snapshot, texture, texture_pool)
                    if texture
                    else ""
                    for texture in _material_texture_names(material)
                )
                key = _material_key(snapshot, material, pooled_textures)
                pooled_name = material_pool.get(key)
                if pooled_name is None:
                    pooled_name = _copy_material(
                        canonical_spec,
                        snapshot,
                        material,
                        variant,
                        pooled_textures,
                    )
                    material_pool[key] = pooled_name
            if material.name in material_names:
                raise ValueError(
                    f"fixed variant {variant} has duplicate material name {material.name!r}"
                )
            material_names[material.name] = pooled_name
        material_names_by_variant.append(material_names)

    canonical = canonical_spec.compile()
    mesh_maps: dict[int, dict[int, int]] = {}
    material_maps: dict[int, dict[int, int]] = {}
    for source_index, snapshot, mesh_names, material_names in zip(
        source_indices,
        [snapshots[source] for source in source_indices],
        mesh_names_by_variant,
        material_names_by_variant,
        strict=True,
    ):
        mesh_map = {
            snapshot.mesh_ids[name]: int(canonical.mesh(pooled_name).id)
            for name, pooled_name in mesh_names.items()
        }
        material_map = {
            snapshot.material_ids[name]: int(canonical.material(pooled_name).id)
            for name, pooled_name in material_names.items()
        }
        mesh_maps[source_index] = mesh_map
        material_maps[source_index] = material_map
    return mesh_maps, material_maps


def _mesh_key(spec: Any, mesh: Any) -> tuple[Any, ...]:
    path = _asset_path(spec, mesh.file, "meshdir") if mesh.file else ""
    vector_names = (
        "refpos",
        "refquat",
        "scale",
        "uservert",
        "usernormal",
        "usertexcoord",
        "userface",
        "userfacenormal",
        "userfacetexcoord",
    )
    vectors = tuple(_vector_key(getattr(mesh, name)) for name in vector_names)
    return (
        mesh.content_type,
        path,
        vectors,
        int(mesh.inertia),
        bool(mesh.smoothnormal),
        bool(mesh.needsdf),
        int(mesh.maxhullvert),
        int(mesh.octree_maxdepth),
        mesh.material,
    )


def _copy_mesh(target: Any, source_spec: Any, source: Any, variant: int) -> str:
    base = source.name or "mesh"
    name = f"unisim_mjwarp_v{variant}_{base}"
    while any(mesh.name == name for mesh in target.meshes):
        name = f"_{name}"
    copied = target.add_mesh(name=name)
    copied.file = "" if not source.file else _asset_path(source_spec, source.file, "meshdir")
    copied.content_type = source.content_type
    for field in ("refpos", "refquat", "scale"):
        setattr(copied, field, np.asarray(getattr(source, field)))
    for field in ("inertia", "smoothnormal", "needsdf", "maxhullvert", "octree_maxdepth"):
        setattr(copied, field, getattr(source, field))
    copied.material = source.material
    for field in (
        "uservert",
        "usernormal",
        "usertexcoord",
        "userface",
        "userfacenormal",
        "userfacetexcoord",
    ):
        setattr(copied, field, list(getattr(source, field)))
    return name


def _material_texture_names(material: Any) -> tuple[str, ...]:
    """Return MuJoCo's fixed ten material texture slots, including empties."""

    names = tuple(str(name) for name in material.textures)
    if len(names) != 10:
        raise ValueError(f"material {material.name!r} has {len(names)} texture slots; expected 10")
    return names


def _material_key(spec: Any, material: Any, textures: tuple[str, ...]) -> tuple[Any, ...]:
    del spec
    return (
        _vector_key(material.rgba),
        float(material.specular),
        float(material.shininess),
        float(material.reflectance),
        float(material.metallic),
        float(material.roughness),
        float(material.emission),
        _vector_key(material.texrepeat),
        bool(material.texuniform),
        textures,
    )


def _copy_material(
    target: Any,
    source_spec: Any,
    source: Any,
    variant: int,
    textures: tuple[str, ...],
) -> str:
    del source_spec
    base = source.name or "material"
    name = f"unisim_mjwarp_v{variant}_{base}"
    while any(material.name == name for material in target.materials):
        name = f"_{name}"
    copied = target.add_material(name=name)
    copied.rgba[:] = np.asarray(source.rgba)
    for field in (
        "specular",
        "shininess",
        "reflectance",
        "metallic",
        "roughness",
        "emission",
    ):
        setattr(copied, field, getattr(source, field))
    copied.texrepeat[:] = np.asarray(source.texrepeat)
    copied.texuniform = source.texuniform
    copied.textures = list(textures)
    return name


def _pool_texture(
    target: Any,
    source_spec: Any,
    name: str,
    pool: dict[tuple[Any, ...], str],
) -> str:
    source = source_spec.texture(name)
    key = _texture_key(source_spec, source)
    pooled = pool.get(key)
    if pooled is not None:
        return pooled
    pooled = f"unisim_mjwarp_tex_{len(pool)}_{name}"
    while any(texture.name == pooled for texture in target.textures):
        pooled = f"_{pooled}"
    copied = target.add_texture(name=pooled)
    copied.file = "" if not source.file else _asset_path(source_spec, source.file, "texturedir")
    copied.content_type = source.content_type
    for field in (
        "type",
        "builtin",
        "colorspace",
        "gridlayout",
        "width",
        "height",
        "nchannel",
        "hflip",
        "vflip",
        "random",
    ):
        setattr(copied, field, getattr(source, field))
    for field in ("gridsize", "rgb1", "rgb2", "markrgb", "data", "cubefiles"):
        setattr(copied, field, getattr(source, field))
    copied.mark = source.mark
    pool[key] = pooled
    return pooled


def _texture_key(spec: Any, texture: Any) -> tuple[Any, ...]:
    path = _asset_path(spec, texture.file, "texturedir") if texture.file else ""
    return (
        texture.content_type,
        path,
        int(texture.type),
        str(texture.builtin),
        int(texture.colorspace),
        str(texture.gridlayout),
        _vector_key(texture.gridsize),
        int(texture.width),
        int(texture.height),
        int(texture.nchannel),
        bool(texture.hflip),
        bool(texture.vflip),
        float(texture.random),
        _vector_key(texture.rgb1),
        _vector_key(texture.rgb2),
        str(texture.mark),
        _vector_key(texture.markrgb),
        _vector_key(texture.data),
        _vector_key(texture.cubefiles),
    )


def _asset_path(spec: Any, file: str, directory_attr: str) -> str:
    path = Path(file)
    if path.is_absolute():
        return str(path.resolve())
    root = Path(spec.modelfiledir or ".")
    directory = getattr(spec, directory_attr, "")
    if directory:
        directory_path = Path(directory)
        root = directory_path if directory_path.is_absolute() else root / directory_path
    return str((root / path).resolve())


def _vector_key(value: Any) -> tuple[Any, ...]:
    array = np.asarray(value)
    if array.dtype.kind in "iuf":
        return (array.dtype.str, array.tobytes())
    return tuple(array.tolist())


def _validate_layout(
    layout: str,
    source_index: int,
    reference: Any,
    canonical: Any,
) -> np.ndarray:
    if layout not in ("same_layout", "uniform_public_layout"):
        raise ValueError(f"mjwarp fixed variants do not support layout {layout!r}")

    canonical_scalars = {
        name: int(getattr(canonical, name))
        for name in _PUBLIC_LAYOUT_SCALARS
        if hasattr(canonical, name)
    }
    canonical_named = {kind: _entity_names(canonical, kind) for kind in _NAMED_ENTITY_COUNTS}
    canonical_geoms = _entity_names(canonical, "geom")
    if len(set(canonical_geoms)) != len(canonical_geoms) or "" in canonical_geoms:
        raise ValueError("canonical fixed-variant geoms must have unique, non-empty names")

    canonical_geom_ids = {name: geom_id for geom_id, name in enumerate(canonical_geoms)}
    for name, expected in canonical_scalars.items():
        actual = int(getattr(reference, name))
        if actual != expected:
            raise ValueError(
                f"fixed variant {source_index} changes public layout field {name}: "
                f"{actual} != {expected}"
            )
    for kind, expected_names in canonical_named.items():
        actual_names = _entity_names(reference, kind)
        if actual_names != expected_names:
            raise ValueError(f"fixed variant {source_index} changes {kind} names or order")

    geoms = _entity_names(reference, "geom")
    if len(set(geoms)) != len(geoms) or "" in geoms:
        raise ValueError(f"fixed variant {source_index} geoms must have unique, non-empty names")
    if layout == "same_layout" and int(reference.ngeom) != int(canonical.ngeom):
        raise ValueError(
            f"fixed variant {source_index} changes geom layout: {reference.ngeom} != "
            f"{canonical.ngeom}"
        )
    unknown = set(geoms) - set(canonical_geoms)
    if unknown:
        raise ValueError(
            f"fixed variant {source_index} has geoms absent from the canonical layout: "
            f"{sorted(unknown)}"
        )
    geom_map = np.asarray([canonical_geom_ids[name] for name in geoms], dtype=np.int32)
    canonical_types = np.asarray(canonical.geom_type, dtype=np.int32)
    reference_types = np.asarray(reference.geom_type, dtype=np.int32)
    if np.any(reference_types != canonical_types[geom_map]):
        raise ValueError(f"fixed variant {source_index} changes a present geom type")
    missing = np.setdiff1d(np.arange(int(canonical.ngeom)), geom_map)
    if missing.size and layout == "same_layout":
        raise ValueError(f"fixed variant {source_index} omits canonical geom slots: {missing}")
    if missing.size:
        mesh_type = _mesh_geom_type(canonical)
        if np.any(canonical_types[missing] != mesh_type):
            raise ValueError(
                f"fixed variant {source_index} omits non-mesh geom slots {missing.tolist()}; "
                "uniform_public_layout only permits optional mesh slots"
            )
    return geom_map


def _validate_shared_model_parameters(
    source_index: int,
    reference: Any,
    canonical: Any,
    geom_map: np.ndarray,
) -> None:
    """Fail closed when a source changes a field the canonical model shares."""

    for name in dir(canonical):
        if not name.startswith(_SHARED_PARAMETER_PREFIXES):
            continue
        if (
            name in _IGNORED_COMPILER_FLAGS
            or name.startswith(_IGNORED_COMPILER_METADATA_PREFIXES)
            or name in _ALIGNED_VARIANT_FIELDS
            or name in _ALLOWED_GEOM_FIELDS
            or name in _ALLOWED_DERIVED_FIELDS
        ):
            continue
        try:
            expected = getattr(canonical, name)
            actual = getattr(reference, name)
        except AttributeError:  # pragma: no cover - pybind optional metadata.
            continue
        if not isinstance(expected, np.ndarray) or not isinstance(actual, np.ndarray):
            continue
        if expected.shape != actual.shape:
            continue
        same = (
            np.array_equal(expected[geom_map], actual)
            if name.startswith("geom_")
            else np.array_equal(expected, actual)
        )
        if not same:
            raise ValueError(f"fixed variant {source_index} changes shared field {name}")


def _validate_shared_options(source_index: int, reference: Any, canonical: Any) -> None:
    """Reject variant sources that change solver or numerical options."""

    for name in dir(canonical.opt):
        if name.startswith("_") or name == "timestep":
            continue
        try:
            expected = getattr(canonical.opt, name)
            actual = getattr(reference.opt, name)
        except AttributeError:  # pragma: no cover - option schema drift.
            continue
        if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
            if not np.array_equal(expected, actual):
                raise ValueError(f"fixed variant {source_index} changes option {name}")
        elif isinstance(expected, (bool, int, float)) and isinstance(actual, (bool, int, float)):
            if expected != actual:
                raise ValueError(f"fixed variant {source_index} changes option {name}")


def _same_non_mesh_asset(
    reference: Any,
    canonical: Any,
    source_geom: int,
    canonical_geom: int,
) -> bool:
    mesh_type = _mesh_geom_type(canonical)
    return (
        int(reference.geom_type[source_geom]) != mesh_type
        and int(canonical.geom_type[canonical_geom]) != mesh_type
    )


def _mesh_geom_type(model: Any) -> int:
    del model
    import mujoco

    return int(mujoco.mjtGeom.mjGEOM_MESH)


def _entity_names(model: Any, kind: str) -> tuple[str, ...]:
    accessor = getattr(model, kind)
    count = getattr(model, _NAMED_ENTITY_COUNTS.get(kind, f"n{kind}"))
    return tuple(str(accessor(index).name) for index in range(int(count)))
