"""Native affine-body articulation for the libuipc coupled scene profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from unisim.visualization.mujoco_geom import geom_mesh


@dataclass(frozen=True)
class _BodyTemplate:
    geometry: Any
    masks: tuple[int, int] | None
    friction: float
    planes: tuple[tuple[float, np.ndarray], ...]


@dataclass
class _BodyPatch:
    geometry: Any
    transform: np.ndarray
    velocity: np.ndarray


@dataclass
class _JointBinding:
    geometry_id: int
    effort: np.ndarray
    coordinate: np.ndarray


def _rotation(mujoco: Any, quaternion: np.ndarray) -> np.ndarray:
    matrix = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)


def _vee(matrix: Any, xp: Any) -> Any:
    return xp.stack((matrix[..., 2, 1], matrix[..., 0, 2], matrix[..., 1, 0]), axis=-1)


def _proper_rotation(matrix: Any, xp: Any) -> Any:
    # ABD permits finite affine strain. Report the closest proper rotation in
    # the public articulation state, rather than exposing its shear DOFs.
    left, _, right = xp.linalg.svd(matrix)
    determinant = xp.linalg.det(left @ right)
    left[..., :, 2] *= xp.where(determinant < 0, -1.0, 1.0)[..., None]
    return left @ right


class Articulation:
    """Fixed-base MJCF tree realized with native ABD bodies and joint constraints.

    Joint and body state is a projection of the native affine configuration.
    Device readback copies native matrices to CUDA tensors and computes that
    projection on the device; host resets and joint efforts use native setters.
    """

    def __init__(
        self,
        sdk: Any,
        mujoco: Any,
        model: Any,
        num_envs: int,
        *,
        body_stiffness: float = 1e8,
        joint_strength: float = 1e6,
        device_id: int = 0,
    ) -> None:
        self.sdk = sdk
        self.model = model
        self.num_envs = num_envs
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("libuipc articulation device_id must be a nonnegative integer")
        self._device_id = device_id
        self._body_stiffness = float(body_stiffness)
        self._joint_strength = float(joint_strength)
        if (
            not np.isfinite([body_stiffness, joint_strength]).all()
            or min(body_stiffness, joint_strength) <= 0
        ):
            raise ValueError("libuipc body and joint stiffness must be positive and finite")
        self._hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        self._slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
        self._filter_parent = not bool(
            int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        )
        self._validate(mujoco)
        self._body_names = tuple(
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or f"body_{body}"
            for body in range(model.nbody)
        )
        self._parents = np.asarray(model.body_parentid, dtype=np.int64).copy()
        self._joint_bodies = np.asarray(model.jnt_bodyid, dtype=np.int64).copy()
        self._joint_parents = self._parents[self._joint_bodies]
        self._joint_types = np.asarray(model.jnt_type, dtype=np.int64).copy()
        self._has_slide = bool(np.any(self._joint_types == self._slide))
        self._has_hinge = bool(np.any(self._joint_types == self._hinge))
        self._axes = np.asarray(model.jnt_axis, dtype=np.float64).copy()
        self._anchors = np.asarray(model.jnt_pos, dtype=np.float64).copy()
        self._qpos0 = np.asarray(model.qpos0, dtype=np.float64).copy()
        self._body_joints = np.full(model.nbody, -1, dtype=np.int64)
        self._body_joints[self._joint_bodies] = np.arange(model.njnt)
        self._fixed = np.ones(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            self._fixed[body] = self._fixed[self._parents[body]] and self._body_joints[body] < 0
        data = mujoco.MjData(model)
        data.qpos[:] = self._qpos0
        mujoco.mj_forward(model, data)
        self._rest = np.broadcast_to(np.eye(4), (model.nbody, 4, 4)).copy()
        self._rest[:, :3, :3] = data.xmat.reshape(-1, 3, 3)
        self._rest[:, :3, 3] = data.xpos
        self._rest[0] = np.eye(4)
        rotation = self._rest[:, :3, :3]
        position = self._rest[:, :3, 3]
        parent_rotation = rotation[self._parents].swapaxes(-1, -2)
        self._relative_rotation = parent_rotation @ rotation
        self._relative_position = (
            parent_rotation @ (position - position[self._parents])[..., None]
        )[..., 0]
        self._axis_parent = (self._relative_rotation[self._joint_bodies] @ self._axes[..., None])[
            ..., 0
        ]
        self._world_anchors = np.asarray(data.xanchor, dtype=np.float64).copy()
        self._world_axes = np.asarray(data.xaxis, dtype=np.float64).copy()
        self._templates = tuple(self._make_body(mujoco, data, body) for body in range(model.nbody))
        self._contact_elements: list[Any | None] | None = None
        self._body_slots: list[list[Any]] = []
        self._joint_bindings: list[list[_JointBinding]] = []
        self._indices: np.ndarray
        self._patches: list[list[_BodyPatch]] = []
        self._accessor: Any = None
        self._all_state: _BodyPatch | None = None
        self._tensor_cache: dict[str, Any] = {}

    def _validate(self, mujoco: Any) -> None:
        model = self.model
        if (
            model.nq != model.nv
            or model.nq != model.njnt
            or any(int(kind) not in (self._hinge, self._slide) for kind in model.jnt_type)
        ):
            raise NotImplementedError("libuipc supports fixed-base scalar hinge/slide joints")
        if np.any(model.body_jntnum > 1) or model.nmocap or model.neq or model.ntendon:
            raise NotImplementedError(
                "libuipc requires a single-joint tree without mocap or equality/tendons"
            )
        if not np.array_equal(model.jnt_qposadr, np.arange(model.nq)) or not np.array_equal(
            model.jnt_dofadr, np.arange(model.nv)
        ):
            raise ValueError("libuipc expected scalar public joint ordering")
        if model.npair or model.nexclude:
            raise NotImplementedError(
                "libuipc does not support explicit MJCF contact pairs or exclusions"
            )
        for index in np.flatnonzero(model.jnt_type == self._hinge):
            lower, upper = model.jnt_range[index]
            if not model.jnt_limited[index] or upper - lower >= 2 * np.pi:
                raise NotImplementedError(
                    "libuipc hinge projection requires a finite range shorter than one turn"
                )
        primitives = {
            int(getattr(mujoco.mjtGeom, kind))
            for kind in (
                "mjGEOM_BOX",
                "mjGEOM_SPHERE",
                "mjGEOM_CAPSULE",
                "mjGEOM_CYLINDER",
                "mjGEOM_ELLIPSOID",
                "mjGEOM_PLANE",
                "mjGEOM_MESH",
            )
        }
        for geom in range(model.ngeom):
            if not (int(model.geom_contype[geom]) or int(model.geom_conaffinity[geom])):
                continue
            if int(model.geom_type[geom]) not in primitives:
                raise NotImplementedError("libuipc collision requires primitive or mesh geometry")
            if model.geom_condim[geom] != 3 or model.geom_priority[geom] != 0:
                raise NotImplementedError("libuipc requires condim=3 and default contact priority")

    def _make_body(self, mujoco: Any, data: Any, body: int) -> _BodyTemplate:
        model, sdk = self.model, self.sdk
        masks: tuple[int, int] | None = None
        friction = 0.0
        vertices: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        planes: list[tuple[float, np.ndarray]] = []
        volume = 0.0
        offset = 0
        for geom in np.flatnonzero(model.geom_bodyid == body):
            geom_masks = int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])
            if not any(geom_masks):
                continue
            geom_friction = float(model.geom_friction[geom, 0])
            if masks is not None and (masks != geom_masks or geom_friction != friction):
                raise NotImplementedError(
                    "libuipc requires one collision mask and friction per body"
                )
            masks, friction = geom_masks, geom_friction
            if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                if not self._fixed[body]:
                    raise NotImplementedError("libuipc ground planes must be fixed")
                normal = data.geom_xmat[geom].reshape(3, 3)[:, 2].copy()
                planes.append((float(normal @ data.geom_xpos[geom]), normal))
                continue
            mesh = geom_mesh(model, int(geom))
            if mesh is None:
                raise NotImplementedError("libuipc cannot tessellate collision geometry")
            points, triangles = mesh
            local_rotation = _rotation(mujoco, model.geom_quat[geom])
            points = points @ local_rotation.T + model.geom_pos[geom]
            tri = points[triangles]
            signed_volume = float(np.sum(tri[:, 0] * np.cross(tri[:, 1], tri[:, 2]))) / 6.0
            if not np.isfinite(signed_volume) or signed_volume == 0:
                raise ValueError("libuipc collision geometry must enclose nonzero volume")
            if signed_volume < 0:
                triangles = triangles[:, [0, 2, 1]]
            volume += abs(signed_volume)
            vertices.append(points)
            faces.append(triangles + offset)
            offset += len(points)

        mass = float(model.body_mass[body])
        center = np.asarray(model.body_ipos[body], dtype=np.float64)
        inertia_rotation = _rotation(mujoco, model.body_iquat[body])
        inertia = inertia_rotation @ np.diag(model.body_inertia[body]) @ inertia_rotation.T
        if mass <= 0 and self._fixed[body]:
            # The fixed world/root proxy needs positive ABD mass, but has no
            # dynamic mass contribution and cannot feed back into the solver.
            mass, center, inertia = 1.0, np.zeros(3), np.eye(3)
        abd_mass = sdk.geometry.affine_body.from_rigid_body(mass, center, inertia)
        if mass <= 0 or np.linalg.eigvalsh(abd_mass).min() <= 0:
            raise ValueError(f"libuipc body {self._body_names[body]} requires positive ABD inertia")
        constitution = sdk.constitution.AffineBodyConstitution()
        if vertices:
            native = sdk.geometry.trimesh(np.concatenate(vertices), np.concatenate(faces))
            sdk.geometry.label_surface(native)
            constitution.apply_to(native, self._body_stiffness, abd_mass, volume)
        else:
            native = constitution.create_proxy(self._body_stiffness, abd_mass, mass / 1000.0)
        sdk.view(native.transforms())[0] = self._rest[body]
        sdk.view(native.instances().find(sdk.builtin.is_fixed))[:] = int(self._fixed[body])
        return _BodyTemplate(native, masks, friction, tuple(planes))

    def _configure_contacts(self, scene: Any) -> None:
        table = scene.contact_tabular()
        default = table.default_element()
        default_model = table.default_model()
        resistance = default_model.resistance()
        elements = [
            table.create(f"rigid_{body}") if template.masks is not None else None
            for body, template in enumerate(self._templates)
        ]
        welds = np.asarray(self.model.body_weldid)
        # MuJoCo's default parent filtering also filters welded descendants.
        for body, element in enumerate(elements):
            if element is None:
                continue
            template = self._templates[body]
            assert template.masks is not None
            table.insert(
                element,
                default,
                max(template.friction, default_model.friction_rate()),
                resistance,
                bool(template.masks[0] & 1 or template.masks[1] & 1),
            )
            for other in range(body + 1):
                if elements[other] is None:
                    continue
                other_template = self._templates[other]
                assert other_template.masks is not None
                enabled = bool(
                    template.masks[0] & other_template.masks[1]
                    or template.masks[1] & other_template.masks[0]
                )
                if welds[body] == welds[other] or (self._fixed[body] and self._fixed[other]):
                    enabled = False
                elif self._filter_parent and welds[body] and welds[other]:
                    enabled &= (
                        welds[self._parents[welds[body]]] != welds[other]
                        and welds[self._parents[welds[other]]] != welds[body]
                    )
                table.insert(
                    element,
                    elements[other],
                    max(template.friction, other_template.friction),
                    resistance,
                    enabled,
                )
        self._contact_elements = elements

    def add_world(self, scene: Any, group: Any, row: int) -> None:
        """Create the environment's rigid bodies, contact pairs, and native joints."""
        if self._contact_elements is None:
            self._configure_contacts(scene)
        assert self._contact_elements is not None
        if row != len(self._body_slots) or row >= self.num_envs:
            raise ValueError("libuipc articulation worlds must be added in order")
        sdk = self.sdk
        slots = []
        for body, template in enumerate(self._templates):
            native = template.geometry.copy()
            group.apply_to(native)
            contact = self._contact_elements[body]
            if contact is not None:
                contact.apply_to(native)
            object_ = scene.objects().create(f"env_{row}/rigid_{body}")
            slot, _ = object_.geometries().create(native)
            slots.append(slot)
            for height, normal in template.planes:
                assert contact is not None
                plane = sdk.geometry.ground(height, normal)
                group.apply_to(plane)
                contact.apply_to(plane)
                object_.geometries().create(plane)
        self._body_slots.append(slots)
        bindings: list[_JointBinding | None] = [None] * self.model.njnt
        ids = np.zeros(1, dtype=np.int32)
        strength = np.array([self._joint_strength], dtype=np.float64)
        for body in range(1, self.model.nbody):
            parent = self._parents[body]
            joint = self._body_joints[body]
            args = [slots[parent]], ids, [slots[body]], ids, strength
            if joint < 0:
                if not self._fixed[body]:
                    native = sdk.constitution.AffineBodyFixedJoint().create_geometry(*args)
                    scene.objects().create(f"env_{row}/fixed_{body}").geometries().create(native)
                continue
            hinge = self._joint_types[joint] == self._hinge
            constitution = sdk.constitution
            base = (
                constitution.AffineBodyRevoluteJoint()
                if hinge
                else constitution.AffineBodyPrismaticJoint()
            )
            start = self._world_anchors[joint]
            end = start + self._world_axes[joint] * 0.05
            native = base.create_geometry(start[None], end[None], *args)
            coordinate = "angle" if hinge else "distance"
            sdk.view(native.edges().find(f"init_{coordinate}"))[:] = self._qpos0[joint]
            sdk.view(native.edges().find(coordinate))[:] = self._qpos0[joint]
            if self.model.jnt_limited[joint]:
                limit = (
                    constitution.AffineBodyRevoluteJointLimit()
                    if hinge
                    else constitution.AffineBodyPrismaticJointLimit()
                )
                lower, upper = self.model.jnt_range[joint]
                limit.apply_to(native, float(lower), float(upper), self._joint_strength)
            effort = (
                constitution.AffineBodyRevoluteJointExternalForce()
                if hinge
                else constitution.AffineBodyPrismaticJointExternalForce()
            )
            effort.apply_to(native, 0.0)
            force_name = "external_torque" if hinge else "external_force"
            sdk.view(native.edges().find(f"{force_name}/is_constrained"))[:] = 1
            slot, _ = scene.objects().create(f"env_{row}/joint_{joint}").geometries().create(native)
            attrs = slot.geometry().edges()
            bindings[joint] = _JointBinding(
                int(slot.id()),
                sdk.view(attrs.find(force_name)).reshape(-1),
                sdk.view(attrs.find(coordinate)).reshape(-1),
            )
        if any(binding is None for binding in bindings):
            raise RuntimeError("libuipc failed to bind every public joint")
        self._joint_bindings.append([binding for binding in bindings if binding is not None])

    def _patch(self, offset: int, count: int) -> _BodyPatch:
        sdk = self.sdk
        geometry = self._accessor.create_geometry(offset, count)
        attrs = geometry.instances()
        return _BodyPatch(
            geometry,
            sdk.view(attrs.create(sdk.builtin.transform, np.eye(4))),
            sdk.view(attrs.create(sdk.builtin.velocity, np.zeros((4, 4)))),
        )

    def bind(self, world: Any) -> None:
        """Audit native ABD indices and cache state patches after World.init."""
        sdk = self.sdk
        self._accessor = world.features().find(sdk.core.AffineBodyStateAccessorFeature)
        if (
            self._accessor is None
            or self._accessor.body_count() != self.model.nbody * self.num_envs
        ):
            raise RuntimeError("libuipc failed to bind the expected affine body count")
        rows = []
        for slots in self._body_slots:
            indices = []
            for slot in slots:
                meta = slot.geometry().meta()
                offset = int(
                    np.asarray(sdk.view(meta.find(sdk.builtin.backend_abd_body_offset))).item()
                )
                indices.append(offset)
            rows.append(indices)
            self._patches.append([self._patch(offset, 1) for offset in indices])
        self._indices = np.asarray(rows, dtype=np.intp)
        count = self._accessor.body_count()
        if not np.array_equal(np.sort(self._indices.ravel()), np.arange(count)):
            raise RuntimeError("libuipc affine body indices are overlapping or incomplete")
        self._all_state = self._patch(0, count)
        transforms, velocities = self.get_body_state()
        if not np.allclose(transforms, self._rest[None], atol=1e-8) or not np.allclose(
            velocities, 0.0, atol=1e-8
        ):
            raise RuntimeError("libuipc changed authored affine body ordering or rest state")

    def get_body_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ordered affine transforms and derivatives in host memory."""
        assert self._all_state is not None
        self._accessor.copy_to(self._all_state.geometry)
        return self._all_state.transform[self._indices], self._all_state.velocity[self._indices]

    def _project(
        self, transforms: Any, velocities: Any, xp: Any, tables: tuple[Any, ...]
    ) -> tuple[Any, Any]:
        parents, children, relative_rotation, relative_position, axes, axis_parent, ref, hinge = (
            tables
        )
        rotation = _proper_rotation(transforms[..., :3, :3], xp)
        position = transforms[..., :3, 3]
        derivative = velocities[..., :3, :3] @ rotation.swapaxes(-1, -2)
        angular = _vee(derivative - derivative.swapaxes(-1, -2), xp) * 0.5
        rp = rotation[:, parents]
        world_axis = (rp @ axis_parent[..., None])[..., 0]
        # Both projections use the same affine frames. Omit unused operations
        # using the immutable joint inventory, without reading a device mask.
        sliding_state = None
        if self._has_slide:
            delta = position[:, children] - position[:, parents]
            local = (rp.swapaxes(-1, -2) @ delta[..., None])[..., 0]
            slide = ((local - relative_position) * axis_parent).sum(axis=-1)
            linear = velocities[..., :3, 3]
            relative_velocity = linear[:, children] - linear[:, parents]
            cross = np.cross if xp is np else xp.linalg.cross
            relative_velocity -= cross(angular[:, parents], delta)
            sliding_velocity = (relative_velocity * world_axis).sum(axis=-1)
            if not self._has_hinge:
                return ref + slide, sliding_velocity
            sliding_state = slide, sliding_velocity

        rc = rotation[:, children]
        joint_rotation = relative_rotation.swapaxes(-1, -2) @ rp.swapaxes(-1, -2) @ rc
        sine = (_vee(joint_rotation - joint_rotation.swapaxes(-1, -2), xp) * axes).sum(
            axis=-1
        ) * 0.5
        cosine = (
            joint_rotation[..., 0, 0] + joint_rotation[..., 1, 1] + joint_rotation[..., 2, 2] - 1.0
        ) * 0.5
        angle = xp.arctan2(sine, cosine)
        angular_velocity = ((angular[:, children] - angular[:, parents]) * world_axis).sum(axis=-1)
        if sliding_state is None:
            return ref + angle, angular_velocity
        slide, sliding_velocity = sliding_state
        return ref + xp.where(hinge, angle, slide), xp.where(
            hinge, angular_velocity, sliding_velocity
        )

    def _projection_tables(self) -> tuple[np.ndarray, ...]:
        # Center atan2's interval on the authored travel range whenever it
        # crosses the rest frame's branch cut. This changes only readback,
        # preserving native joint anchors, limits and FK reference angles.
        hinge = self._joint_types == self._hinge
        rotations = self._relative_rotation[self._joint_bodies]
        refs = self._qpos0.copy()
        for i in np.flatnonzero(hinge):
            if np.max(np.abs(self.model.jnt_range[i] - refs[i])) < np.pi:
                continue
            center = self.model.jnt_range[i].mean()
            shift = center - refs[i]
            skew = _skew(self._axes[i])
            rotations[i] = rotations[i] @ (
                np.eye(3) + np.sin(shift) * skew + (1 - np.cos(shift)) * (skew @ skew)
            )
            refs[i] = center
        return (
            self._joint_parents,
            self._joint_bodies,
            rotations,
            self._relative_position[self._joint_bodies],
            self._axes,
            self._axis_parent,
            refs,
            hinge,
        )

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        transforms, velocities = self.get_body_state()
        return self._project(transforms, velocities, np, self._projection_tables())

    def _tensor_runtime(self, device: Any) -> tuple[Any, Any]:
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("libuipc tensor readback requires its CUDA device")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index != self._device_id:
            raise ValueError(
                "libuipc cannot write an affine matrix buffer on a different CUDA device"
            )
        return torch, torch.device(f"cuda:{index}")

    def _read_body_tensors(self, torch: Any, device: Any) -> tuple[Any, Any, tuple[Any, ...]]:
        from uipc.backend import BufferView

        key = str(device)
        if key not in self._tensor_cache:
            count = self._accessor.body_count()
            transforms = torch.empty((count, 4, 4), dtype=torch.float64, device=device)
            velocities = torch.empty_like(transforms)
            tables = tuple(
                torch.as_tensor(table, device=device) for table in self._projection_tables()
            )
            indices = torch.as_tensor(self._indices, device=device)
            self._tensor_cache[key] = transforms, velocities, tables, indices
        transforms, velocities, tables, indices = self._tensor_cache[key]
        count = self._accessor.body_count()
        vector_bytes = 16 * transforms.element_size()
        torch.cuda.synchronize(device)
        self._accessor.copy_transform_to(
            BufferView(transforms.data_ptr(), 0, count, vector_bytes, vector_bytes, "cuda")
        )
        self._accessor.copy_velocity_to(
            BufferView(velocities.data_ptr(), 0, count, vector_bytes, vector_bytes, "cuda")
        )
        torch.cuda.synchronize(device)
        # Native Eigen Matrix4x4 data is exported in column-major order.
        return transforms[indices].swapaxes(-1, -2), velocities[indices].swapaxes(-1, -2), tables

    def get_body_state_tensor(self, device: Any) -> tuple[Any, Any]:
        """Return independent CUDA affine transforms and derivatives in body order."""
        torch, device = self._tensor_runtime(device)
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            transforms, velocities, _ = self._read_body_tensors(torch, device)
            return transforms, velocities

    def get_state_tensor(self, device: Any) -> tuple[Any, Any]:
        """Publish projected CUDA joint state from native D2D matrix snapshots."""
        qpos, qvel, _ = self.get_joint_and_body_tensors(device)
        return qpos, qvel

    def get_joint_and_body_tensors(self, device: Any) -> tuple[Any, Any, Any]:
        """Share one native read between joint projection and spatial sensor publication."""
        torch, device = self._tensor_runtime(device)
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            transforms, velocities, tables = self._read_body_tensors(torch, device)
            qpos, qvel = self._project(transforms, velocities, torch, tables)
            return qpos.to(torch.float32), qvel.to(torch.float32), transforms

    def _forward_common(
        self, qpos: Any, qvel: Any, xp: Any, tables: tuple[Any, ...], device: Any = None
    ) -> tuple[Any, Any]:
        base_rotations, base_positions, axis_parent, refs, anchors, skews = tables
        kwargs = {"dtype": xp.float64} if xp is np else {"dtype": xp.float64, "device": device}

        def copy(value: Any) -> Any:
            return value.copy() if xp is np else value.clone()

        cross = np.cross if xp is np else xp.linalg.cross
        count = len(qpos)
        transforms = copy(xp.broadcast_to(xp.eye(4, **kwargs), (count, self.model.nbody, 4, 4)))
        velocities = xp.zeros_like(transforms)
        angular = xp.zeros((count, self.model.nbody, 3), **kwargs)
        for body in range(1, self.model.nbody):
            parent, joint = self._parents[body], self._body_joints[body]
            rp = transforms[:, parent, :3, :3]
            relative_rotation = copy(xp.broadcast_to(base_rotations[body], (count, 3, 3)))
            relative_position = copy(xp.broadcast_to(base_positions[body], (count, 3)))
            extra_angular = xp.zeros((count, 3), **kwargs)
            extra_velocity = xp.zeros_like(extra_angular)
            if joint >= 0:
                displacement = qpos[:, joint] - refs[joint]
                world_axis = (rp @ axis_parent[joint, :, None])[..., 0]
                if self._joint_types[joint] == self._slide:
                    relative_position += displacement[:, None] * axis_parent[joint]
                    extra_velocity = world_axis * qvel[:, joint, None]
                else:
                    skew = skews[joint]
                    rot = (
                        xp.eye(3, **kwargs)
                        + xp.sin(displacement)[:, None, None] * skew
                        + (1 - xp.cos(displacement))[:, None, None] * (skew @ skew)
                    )
                    relative_rotation = relative_rotation @ rot
                    anchor = anchors[joint]
                    relative_position += (
                        base_rotations[body] @ anchor
                        - (relative_rotation @ anchor[..., None])[..., 0]
                    )
                    extra_angular = world_axis * qvel[:, joint, None]
                    anchor_arm = -(rp @ relative_rotation @ anchor[..., None])[..., 0]
                    extra_velocity = cross(extra_angular, anchor_arm)
            world_rotation = rp @ relative_rotation
            arm = (rp @ relative_position[..., None])[..., 0]
            transforms[:, body, :3, :3] = world_rotation
            transforms[:, body, :3, 3] = transforms[:, parent, :3, 3] + arm
            angular[:, body] = angular[:, parent] + extra_angular
            velocities[:, body, :3, 3] = (
                velocities[:, parent, :3, 3] + cross(angular[:, parent], arm) + extra_velocity
            )
            if xp is np:
                derivative = np.cross(
                    angular[:, body, :, None], world_rotation, axisa=1, axisb=1, axisc=1
                )
            else:
                derivative = xp.linalg.cross(
                    angular[:, body, :, None].expand_as(world_rotation), world_rotation, dim=1
                )
            velocities[:, body, :3, :3] = derivative
        return transforms, velocities

    def _forward_tables(self) -> tuple[np.ndarray, ...]:
        return (
            self._relative_rotation,
            self._relative_position,
            self._axis_parent,
            self._qpos0,
            self._anchors,
            np.asarray([_skew(axis) for axis in self._axes]),
        )

    def _forward(self, qpos: np.ndarray, qvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._forward_common(qpos, qvel, np, self._forward_tables())

    def forward_tensor(self, qpos: Any, qvel: Any) -> tuple[Any, Any]:
        import torch

        key = "forward:" + str(qpos.device)
        if key not in self._tensor_cache:
            self._tensor_cache[key] = tuple(
                torch.as_tensor(table, device=qpos.device) for table in self._forward_tables()
            )
        return self._forward_common(
            qpos.to(torch.float64),
            qvel.to(torch.float64),
            torch,
            self._tensor_cache[key],
            qpos.device,
        )

    def set_state(self, rows: np.ndarray, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Reset selected affine bodies by exact fixed-base MJCF forward kinematics."""
        rows = np.asarray(rows)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= self.num_envs)
            or len(np.unique(rows)) != len(rows)
        ):
            raise ValueError("libuipc selected environment rows must be unique valid integers")
        qpos, qvel = np.asarray(qpos), np.asarray(qvel)
        expected = (len(rows), self.model.nq)
        if (
            qpos.shape != expected
            or qvel.shape != expected
            or qpos.dtype.kind not in "fi"
            or qvel.dtype.kind not in "fi"
            or not np.isfinite([qpos, qvel]).all()
        ):
            raise ValueError(f"libuipc selected joint state must be finite with shape {expected}")
        transforms, velocities = self._forward(qpos, qvel)
        for index, row in enumerate(rows):
            for joint, binding in enumerate(self._joint_bindings[int(row)]):
                binding.coordinate[:] = qpos[index, joint]
            for body, patch in enumerate(self._patches[int(row)]):
                patch.transform[0] = transforms[index, body]
                patch.velocity[0] = velocities[index, body]
                self._accessor.copy_from(patch.geometry)

    def set_effort(self, efforts: np.ndarray) -> None:
        """Overwrite native joint effort targets in public generalized order."""
        efforts = np.asarray(efforts)
        expected = (self.num_envs, self.model.nv)
        if (
            efforts.shape != expected
            or efforts.dtype.kind not in "fi"
            or not np.isfinite(efforts).all()
        ):
            raise ValueError(f"libuipc generalized efforts must be finite with shape {expected}")
        for row, bindings in enumerate(self._joint_bindings):
            for joint, binding in enumerate(bindings):
                binding.effort[:] = efforts[row, joint]
