"""Bind EnJade worlds once and replay the transfers on the caller's Torch stream."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class TensorIO:
    """The graphs own no input allocations. Keep every DLPack owner alive."""

    def __init__(
        self,
        torch: Any,
        sim: Any,
        run: Any,
        column: int,
        kp: float,
        kd: float,
        *,
        preserve_control: bool = False,
    ):
        self.preserve_control = preserve_control
        self.torch = torch
        self.mask = torch.from_dlpack(run.reset_mask)
        shared = getattr(run, "joint_io", None)
        self.rows = (
            []
            if shared is not None
            else [
                (torch.from_dlpack(w.joint_state), torch.from_dlpack(w.joint_control))
                for w in sim.worlds
            ]
        )
        self.device = self.mask.device
        self._native: dict[str, list[Any]] = {}
        shape = (len(sim.worlds), len(sim.worlds[0].model.joints))
        for state, control in self.rows:
            if (
                state.shape != (shape[1], 3)
                or control.shape != (shape[1], 5)
                or any(
                    t.device != self.device or t.dtype != torch.float32 for t in (state, control)
                )
            ):
                raise RuntimeError("Incompatible EnJade joint tensor layout")
        self.views = (
            {
                "qpos": torch.from_dlpack(shared.qpos),
                "qvel": torch.from_dlpack(shared.qvel),
                "ctrl": torch.from_dlpack(shared.action),
            }
            if shared is not None
            else {
                name: torch.empty(shape, dtype=torch.float32, device=self.device)
                for name in ("qpos", "qvel", "ctrl")
            }
        )
        if any(
            t.device != self.device
            or t.dtype != torch.float32
            or t.shape != shape
            or not t.is_contiguous()
            for t in self.views.values()
        ):
            raise RuntimeError("Incompatible EnJade public joint buffers")
        self.cloth = {}
        self.shells = []
        model = sim.worlds[0].model
        sections = {name: model.vertex_slice(name) for name in model.shell_names}
        if not sections and len(model.data.tet_indices):
            # A native solid model has a single unnamed deformable vertex block.
            sections[model.name] = slice(0, model.soft_vertex_count)
        for name, section in sections.items():
            sources = [
                (
                    torch.from_dlpack(w.position_data)[section],
                    torch.from_dlpack(w.velocity)[section],
                )
                for w in sim.worlds
            ]
            target = {
                field: torch.empty(
                    (shape[0], *sources[0][0].shape), device=self.device, dtype=torch.float32
                )
                for field in ("positions", "velocities")
            }
            self.cloth[name] = target
            self.shells.append((sources, target))
        self.column = column
        self.kp, self.kd = kp, kd
        self.read = torch.cuda.CUDAGraph() if self.rows or self.shells else None
        self.write = torch.cuda.CUDAGraph() if self.rows else None
        if self.read is None:
            return
        # Warm up the copy kernels without disturbing native initial controls.
        self._publish()
        torch.cuda.current_stream(self.device).synchronize()
        stream = torch.cuda.Stream(device=self.device)
        if self.read is not None:
            with torch.cuda.graph(self.read, stream=stream):
                self._publish()
        if self.write is not None:
            with torch.cuda.graph(self.write, stream=stream):
                self._scatter()

    def _publish(self) -> None:
        for i, (state, control) in enumerate(self.rows):
            self.views["qpos"][i].copy_(state[:, 0])
            self.views["qvel"][i].copy_(state[:, 2])
            self.views["ctrl"][i].copy_(control[:, self.column])
        for sources, target in self.shells:
            for i, (positions, velocities) in enumerate(sources):
                target["positions"][i].copy_(positions)
                target["velocities"][i].copy_(velocities)

    def _scatter(self) -> None:
        for i, (_, control) in enumerate(self.rows):
            if not self.preserve_control:
                control.zero_()
            control[:, self.column].copy_(self.views["ctrl"][i])
            if self.column == 0 and not self.preserve_control:
                control[:, 3].fill_(self.kp)
                control[:, 4].fill_(self.kd)

    def native_state(self, worlds: Any) -> dict[str, Any]:
        if not self.rows:
            raise ValueError("Native snapshots require enjade_joint_io=False")
        if not self._native:
            self._native = {
                name: [self.torch.from_dlpack(getattr(w, name)) for w in worlds]
                for name in ("position_data", "body_pose")
            }
            self._native["joint_state"] = [row[0] for row in self.rows]
        return {name: self.torch.stack(rows) for name, rows in self._native.items()}

    def upload_commands(self, commands: Any, active: Sequence[bool] | None) -> None:
        if not self.rows or not self.preserve_control:
            raise ValueError("Full commands require native position models without joint I/O")
        self._validate_control(commands, (*self.views["ctrl"].shape, 5))
        controls = [row[1] for row in self.rows]
        values = list(commands.detach().unbind())
        if active is not None:
            controls = [row for row, keep in zip(controls, active, strict=True) if keep]
            values = [row for row, keep in zip(values, active, strict=True) if keep]
        self.torch._foreach_copy_(controls, values)
        self.torch.cuda.current_stream(self.device).synchronize()

    def _validate_control(self, ctrl: Any, shape: tuple[int, ...]) -> None:
        torch = self.torch
        if (
            not isinstance(ctrl, torch.Tensor)
            or ctrl.device != self.device
            or ctrl.dtype != torch.float32
            or ctrl.shape != shape
            or not ctrl.is_contiguous()
            or not torch.isfinite(ctrl).all().item()
        ):
            raise ValueError(
                f"Expected finite contiguous float32 ctrl on {self.device} with shape {shape}"
            )

    def upload(self, ctrl: Any) -> None:
        torch = self.torch
        self._validate_control(ctrl, tuple(self.views["ctrl"].shape))
        self.views["ctrl"].copy_(ctrl.detach())
        if self.write is not None:
            self.write.replay()
        torch.cuda.current_stream(self.device).synchronize()

    def refresh(self) -> None:
        if self.read is None:
            return
        self.read.replay()
        self.torch.cuda.current_stream(self.device).synchronize()
