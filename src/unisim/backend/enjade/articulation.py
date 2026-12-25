"""Kinematics between UniSim link origins and EnJade's maximal COM coordinates."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from unisim.backend.base import ContactWrenchViews, TrackedBodyStateViews
from unisim.utils import math as rotation

from .contacts import ContactProjection
from .sensors import Sensors


class Articulation:
    def __init__(
        self,
        torch: Any,
        sim: Any,
        run: Any,
        io: Any,
        root: int | None,
        sensors: Mapping[str, Mapping[str, Any]] | None = None,
        static_root: str | None = None,
        static_names: Sequence[str] = (),
    ):
        self.t = torch
        # A fixed-base articulation's root link is merged away by EnJade's URDF
        # loader, yet UniLab tracks it as the entity root. Its world pose is the
        # constant base pose, so it is served as a static row instead of a body.
        self.static_root = static_root
        self.static_names = frozenset(static_names)
        self.device = io.device
        self.sim = sim
        self.run = run
        self.io = io
        self.floating = root is not None
        self.root_index = root if root is not None else 0
        self.n = sim.num_envs
        model = sim.worlds[0].model
        self.names = tuple(b.name for b in model.bodies)
        self.links = tuple(k for k in model.body_names if k in self.names or k in model.link_frames)
        if any(k not in model.link_frames for k in self.names):
            warnings.warn(
                "Missing EnJade link frames. Using body COM frames for those bodies.",
                RuntimeWarning,
                stacklevel=3,
            )
        self.b = len(self.names)
        self.j = len(model.joints)
        self.root = self.names[root] if root is not None else None
        self._bindings: dict[tuple[str, ...], tuple[Any, TrackedBodyStateViews]] = {}
        self._static_bindings: dict[tuple[str, ...], tuple[Any, TrackedBodyStateViews, Any]] = {}
        self._contacts: ContactProjection | None = None
        self._body_graph: Any = None
        self._native = [
            (
                torch.from_dlpack(w.body_pose),
                torch.from_dlpack(w.body_velocity),
                torch.from_dlpack(w.body_rotation_rate),
            )
            for w in sim.worlds
        ]
        self.pose = self.empty(self.n, self.b, 7)
        self.velocity = self.empty(self.n, self.b, 3)
        self.rate = self.empty(self.n, self.b, 3, 3)
        self.indices = torch.tensor([model.body_id(k) for k in self.links], device=self.device)
        self.frames = self.tensor(
            [model.link_frames.get(k, (0, 0, 0, 1, 0, 0, 0)) for k in self.links]
        )
        self.pos = self.empty(self.n, len(self.links), 3)
        self.quat = self.empty(self.n, len(self.links), 4)
        self.lin = torch.empty_like(self.pos)
        self.ang = torch.empty_like(self.pos)
        self.views = dict(io.views)
        self._reset: Any = None
        self.sensors = Sensors(self, sensors or {})
        if self.floating:
            self.views["qpos"] = self.empty(self.n, 7 + self.j)
            self.views["qvel"] = self.empty(self.n, 6 + self.j)
        if self.floating or sensors:
            self._bind_bodies()
        self.home = self.views["qpos"][0].detach().cpu().numpy().copy()
        self.defaults = {
            "gravity": self.tensor(sim.gravity).repeat(self.n, 1),
            "body_mass": self.tensor([b.mass for b in model.bodies]).repeat(self.n, 1),
        }
        if run.joint_io.column == 0:
            control = torch.from_dlpack(sim.worlds[0].joint_control)
            self.defaults.update(
                kp=control[:, 3].repeat(self.n, 1), kd=control[:, 4].repeat(self.n, 1)
            )
        self.current = {k: v.clone() for k, v in self.defaults.items()}
        torch.cuda.current_stream(self.device).synchronize()

    def tensor(self, data: Any) -> Any:
        return self.t.as_tensor(np.asarray(data, dtype=np.float32), device=self.device)

    def empty(self, *shape: int) -> Any:
        return self.t.empty(shape, device=self.device, dtype=self.t.float32)

    def _publish(self) -> None:
        t = self.t
        for i, (pose, velocity, rate) in enumerate(self._native):
            self.pose[i].copy_(pose)
            self.velocity[i].copy_(velocity)
            self.rate[i].copy_(rate)
        # Rdot is a finite matrix difference. Project Rdot R^T onto skew matrices.
        q = self.pose[..., 3:]
        r = rotation.matrix_from_quat(q)
        w = self.rate @ r.transpose(-1, -2)
        skew = (w - w.transpose(-1, -2)) * 0.5
        omega = t.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1)
        parent = q.index_select(1, self.indices)
        offset = rotation.quat_apply(parent, self.frames[:, :3])
        self.pos.copy_(self.pose[..., :3].index_select(1, self.indices) + offset)
        self.quat.copy_(rotation.quat_mul(parent, self.frames[:, 3:]))
        self.ang.copy_(omega.index_select(1, self.indices))
        self.lin.copy_(
            self.velocity.index_select(1, self.indices) + t.linalg.cross(self.ang, offset)
        )
        self.sensors.publish(self)
        if self.floating:
            p, v = self.views["qpos"], self.views["qvel"]
            p[:, :3].copy_(self.pos[:, self.root_index])
            p[:, 3:7].copy_(self.quat[:, self.root_index])
            v[:, :3].copy_(self.lin[:, self.root_index])
            v[:, 3:6].copy_(
                rotation.quat_apply_inverse(
                    self.quat[:, self.root_index], self.ang[:, self.root_index]
                )
            )
            p[:, 7:].copy_(self.io.views["qpos"])
            v[:, 6:].copy_(self.io.views["qvel"])

    def _bind_bodies(self) -> None:
        if self._body_graph is not None:
            return
        t = self.t
        self._publish()
        stream = t.cuda.Stream(device=self.device)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, stream=stream):
            self._publish()
        self._body_graph = graph

    def refresh(self) -> None:
        if self._body_graph is not None:
            self._body_graph.replay()
            for ids, dest in self._bindings.values():
                self._select(ids, dest)
            if self._contacts is not None:
                self._contacts.refresh()
            self.t.cuda.current_stream(self.device).synchronize()

    def _select(self, ids: Any, dest: TrackedBodyStateViews) -> None:
        for src, out in zip(
            (self.pos, self.quat, self.lin, self.ang),
            (dest.pos_w, dest.quat_w, dest.lin_vel_w, dest.ang_vel_w),
            strict=True,
        ):
            self.t.index_select(src, 1, ids, out=out)

    def tracked(self, names: tuple[str, ...]) -> TrackedBodyStateViews:
        if (
            not names
            or len(set(names)) != len(names)
            or any(
                k not in self.links and k not in self.static_names and k != self.static_root
                for k in names
            )
        ):
            raise ValueError(f"Expected unique URDF body names from {self.links}")
        self._bind_bodies()
        if self.static_root in names or any(name in self.static_names for name in names):
            return self._tracked_with_static_root(names)
        if names == self.links:
            return TrackedBodyStateViews(names, self.pos, self.quat, self.lin, self.ang)
        if names not in self._bindings:
            ids = self.t.tensor([self.links.index(k) for k in names], device=self.device)
            shape = (self.n, len(names))
            dest = TrackedBodyStateViews(
                names,
                self.empty(*shape, 3),
                self.empty(*shape, 4),
                self.empty(*shape, 3),
                self.empty(*shape, 3),
            )
            self._select(ids, dest)
            self._bindings[names] = (ids, dest)
        return self._bindings[names][1]

    def _tracked_with_static_root(self, names: tuple[str, ...]) -> TrackedBodyStateViews:
        """Serve the fixed-base root as a constant identity row next to live bodies."""
        live = tuple(k for k in names if k not in self.static_names and k != self.static_root)
        key = names
        if key not in self._static_bindings:
            if live:
                source = self.tracked(live)
            else:
                source = TrackedBodyStateViews(
                    (),
                    self.empty(self.n, 0, 3),
                    self.empty(self.n, 0, 4),
                    self.empty(self.n, 0, 3),
                    self.empty(self.n, 0, 3),
                )
            dest = TrackedBodyStateViews(
                names,
                self.empty(self.n, len(names), 3),
                self.empty(self.n, len(names), 4),
                self.empty(self.n, len(names), 3),
                self.empty(self.n, len(names), 3),
            )
            identity = self.t.tensor([0.0, 0.0, 0.0], device=self.device)
            rest_quat = self.t.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

            def publish() -> None:
                row = 0
                for index, name in enumerate(names):
                    if name in self.static_names or name == self.static_root:
                        dest.pos_w[:, index] = identity
                        dest.quat_w[:, index] = rest_quat
                        dest.lin_vel_w[:, index] = 0.0
                        dest.ang_vel_w[:, index] = 0.0
                    else:
                        dest.pos_w[:, index] = source.pos_w[:, row]
                        dest.quat_w[:, index] = source.quat_w[:, row]
                        dest.lin_vel_w[:, index] = source.lin_vel_w[:, row]
                        dest.ang_vel_w[:, index] = source.ang_vel_w[:, row]
                        row += 1

            self._static_bindings[key] = (None, dest, publish)
        _, dest, publish = self._static_bindings[key]
        publish()
        return dest

    def contacts(self, assignment: Any) -> ContactWrenchViews:
        self._bind_bodies()
        if self._contacts is None:
            self._contacts = ContactProjection(self, assignment)
        elif assignment is not None:
            self._contacts.validate(assignment)
        return self._contacts.views

    def _prepare_reset(self) -> None:
        self._reset = self.run.bind_articulation_reset()
        self.stage = {
            name: self.t.from_dlpack(getattr(self._reset, name))
            for name in ("qpos", "qvel", "gravity", "gains", "mass", "pose", "velocity", "angular")
        }

    def _stage_coordinates(self, q: Any, v: Any) -> None:
        if self.floating:
            # UniSim supplies link-origin velocity and body-frame angular
            # velocity. EnJade consumes world-frame COM twist.
            root = q[:, 3:7]
            frame = self.frames[self.root_index]
            body = rotation.quat_mul(root, rotation.quat_conjugate(frame[3:]))
            com = rotation.quat_apply(body, -frame[:3])
            omega = rotation.quat_apply(root, v[:, 3:6])
            self.stage["pose"][:, self.root_index, :3] = q[:, :3] + com
            self.stage["pose"][:, self.root_index, 3:] = body
            self.stage["angular"][:, self.root_index] = omega
            self.stage["velocity"][:, self.root_index] = v[:, :3] + self.t.linalg.cross(omega, com)
            q, v = q[:, 7:], v[:, 6:]
        self.stage["qpos"].copy_(q)
        self.stage["qvel"].copy_(v)

    def _check(self, value: Any, dtype: Any, shape: tuple[int, ...], field: str) -> None:
        if (
            not isinstance(value, self.t.Tensor)
            or value.device != self.device
            or value.dtype != dtype
            or tuple(value.shape) != shape
            or not value.is_contiguous()
        ):
            raise ValueError(
                f"{field} must be contiguous {dtype} on {self.device} with shape {shape}"
            )

    def write(self, selector: Any, qpos: Any, qvel: Any, payload: Any, masked: bool) -> None:
        from unisim.dr.types import validate_tensor_reset_payload

        t = self.t
        if masked:
            self._check(selector, t.bool, (self.n,), "reset_mask")
            rows = self.n
            mask = selector
        else:
            if not isinstance(selector, t.Tensor) or selector.ndim != 1:
                raise ValueError("env_indices must be a vector")
            rows = len(selector)
            self._check(selector, t.int64, (rows,), "env_indices")
            if (
                rows > self.n
                or ((selector < 0) | (selector >= self.n)).any().item()
                or selector.unique().numel() != rows
            ):
                raise ValueError("env_indices must be unique and in range")
            mask = t.zeros(self.n, dtype=t.bool, device=self.device)
            mask.index_fill_(0, selector, True)

        def merge(old: Any, value: Any, name: str) -> Any:
            self._check(value, t.float32, (rows, old.shape[1]), name)
            if not t.isfinite(value).all().item():
                raise ValueError(f"Nonfinite {name}")
            if masked:
                return t.where(mask[:, None], value, old)
            return old.index_copy(0, selector, value)

        q = merge(self.views["qpos"], qpos, "qpos")
        v = merge(self.views["qvel"], qvel, "qvel")
        if self.floating:
            norms = t.linalg.vector_norm(qpos[:, 3:7], dim=-1)
            if masked:
                norms = t.where(mask, norms, 1.0)
            if ((norms - 1).abs() > 1e-4).any().item():
                raise ValueError("Floating root requires a unit wxyz quaternion")
            q[:, 3:7] = t.nn.functional.normalize(q[:, 3:7], dim=1)
        updated = self.current.copy()
        if payload is not None:
            validate_tensor_reset_payload(
                payload,
                device=self.device,
                allowed_terms=self.defaults,
                allow_actuator_gain_masks=True,
            )
            for name in payload.requested_terms():
                value = getattr(payload, name)
                old = self.current[name]
                proposed = merge(old, value, name)
                columns = getattr(payload, name + "_mask", None)
                if columns is not None:
                    self._check(columns, t.bool, (self.j,), name + "_mask")
                    proposed = t.where(columns, proposed, old)
                if name == "body_mass" and (proposed <= 0).any().item():
                    raise ValueError("body_mass must be positive")
                if name in ("kp", "kd") and (proposed < 0).any().item():
                    raise ValueError("PD gains must be nonnegative")
                updated[name] = proposed
        if self._reset is None:
            self._prepare_reset()
        self._stage_coordinates(q, v)
        self.stage["mass"].copy_(updated["body_mass"])
        self.stage["gravity"].copy_(updated["gravity"])
        if "kp" in updated:
            self.stage["gains"][:, 0].copy_(updated["kp"])
            self.stage["gains"][:, 1].copy_(updated["kd"])
        else:
            self.stage["gains"].zero_()
        self.io.mask.copy_(mask)
        t.cuda.current_stream(self.device).synchronize()
        self._reset.commit_joints()
        self.current = updated

    def restore(self, mask: Any) -> None:
        for name, default in self.defaults.items():
            current = self.current[name]
            current.copy_(self.t.where(mask[:, None], default, current))
        self.t.cuda.current_stream(self.device).synchronize()
