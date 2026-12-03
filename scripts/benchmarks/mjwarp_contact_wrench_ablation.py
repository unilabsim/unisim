#!/usr/bin/env python3
"""Compare MJWarp per-body contact extraction with FlashDexRetarget's path (#591).

The baseline is the actual ``ContactLinks.force()`` implementation from a local
FlashDexRetarget checkout, including its captured ``contact_force`` and
``link_net_force`` reduction. Each side measures physics-only and
physics-plus-contact control steps; their difference is the extraction cost.
This is a launch/device-time ablation, not an RL throughput benchmark. Scenes
start at their sealed default ``qpos0`` with zero control; it is not a trained
policy rollout.

Example:

.. code-block:: console

   uv run --no-sync python scripts/benchmarks/mjwarp_contact_wrench_ablation.py \
     --flashdex-root /path/to/FlashDexRetarget \
     --task taco=/path/to/taco/task/scene.xml \
     --task oakink2=/path/to/oakink2/task/scene.xml
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _git(root: Path, *arguments: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *arguments], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _nvidia_smi(query: str) -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _provenance(flashdex_root: Path) -> dict[str, Any]:
    distributions = {}
    for name in ("torch", "warp-lang", "mujoco-warp", "mujoco-core"):
        try:
            distributions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            distributions[name] = "missing"
    return {
        "unisim_head": _git(ROOT, "rev-parse", "HEAD"),
        "unisim_dirty": bool(_git(ROOT, "status", "--porcelain")),
        "flashdex_head": _git(flashdex_root, "rev-parse", "HEAD"),
        "flashdex_dirty": bool(_git(flashdex_root, "status", "--porcelain")),
        "gpu": _nvidia_smi("name"),
        "driver_version": _nvidia_smi("driver_version"),
        "python": platform.python_version(),
        "distributions": distributions,
    }


def _measure(operation: Callable[[], None], *, iterations: int, warmup: int) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        operation()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - started) / iterations * 1e3
    submit_samples = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        started = time.perf_counter()
        operation()
        submit_samples.append((time.perf_counter() - started) * 1e3)
    return {
        "submit_ms": statistics.mean(submit_samples),
        "submit_median_ms": statistics.median(submit_samples),
        "wall_ms": wall,
    }


def _extra(with_contacts: dict[str, float], physics_only: dict[str, float]) -> dict[str, float]:
    return {key: with_contacts[key] - physics_only[key] for key in with_contacts}


def _statistics(samples: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.mean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[max(0, round(0.95 * (len(samples) - 1)))],
    }


def _downstream_device_time(
    physics: Callable[[], None], contacts: Any, *, iterations: int, warmup: int
) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        physics()
        contacts.force()
    torch.cuda.synchronize()
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(iterations):
        physics()
        start.record()
        contacts.force()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return _statistics(samples)


def _unisim_device_time(
    backend: Any, physics: Callable[[], None], *, iterations: int, warmup: int
) -> dict[str, float]:
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    original = backend._launch_contact_wrench_refresh

    def timed() -> None:
        start.record()
        original()
        end.record()

    backend._launch_contact_wrench_refresh = timed
    try:
        for _ in range(warmup):
            physics()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iterations):
            physics()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        return _statistics(samples)
    finally:
        del backend._launch_contact_wrench_refresh


def _downstream(
    args: argparse.Namespace, name: str, scene_xml: Path
) -> dict[str, Any]:
    import torch
    from flashdex_h2r.mjwarp.sim import MultiSim, TaskModel
    from flashdex_h2r.mjwarp.views import ContactLinks
    from flashdex_h2r.robot import contact_links

    model = TaskModel.load(name, str(scene_xml), args.sim_dt)
    multi = MultiSim([model], [args.num_envs], "cuda", args.nconmax, args.njmax)
    links = {side: contact_links(side) for side in ("right", "left")}
    contacts = ContactLinks(multi, [model], links)
    multi.capture()

    def physics() -> None:
        for _ in range(args.substeps):
            multi.step()

    def with_contacts() -> None:
        physics()
        contacts.force()

    physics_only = _measure(physics, iterations=args.iterations, warmup=args.warmup)
    measured = _measure(with_contacts, iterations=args.iterations, warmup=args.warmup)
    device_extraction = _downstream_device_time(
        physics, contacts, iterations=args.iterations, warmup=args.warmup
    )
    force = contacts.force()
    result = {
        "physics_only": physics_only,
        "with_contacts": measured,
        "extra": _extra(measured, physics_only),
        "device_extraction": device_extraction,
        "nacon": int(multi.sims[0].nacon.item()),
        "max_abs_force_n": float(force.abs().max().item()),
        "force_shape": list(force.shape),
    }
    multi.check_overflow("contact wrench ablation")
    contacts = multi = model = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.set_stream(torch.cuda.default_stream())
    torch.cuda.empty_cache()
    return result


def _assignment(model: Any, names: list[str]) -> np.ndarray:
    from flashdex_h2r.mjwarp.views import body_link_table

    body_link = body_link_table(model, names)
    body_ids = [model.body(name).id for name in names]
    assignment = np.full(model.ngeom, -1, dtype=np.int32)
    for geom in range(model.ngeom):
        link = body_link[int(model.geom_bodyid[geom])]
        if link >= 0:
            assignment[geom] = body_ids[link]
    return assignment


def _unisim(args: argparse.Namespace, name: str, scene_xml: Path) -> dict[str, Any]:
    import torch
    from flashdex_h2r.robot import contact_links

    from unisim import MjwarpBackend
    from unisim.scene import SceneCfg

    backend = MjwarpBackend(
        SceneCfg(model_file=str(scene_xml)),
        num_envs=args.num_envs,
        sim_dt=args.sim_dt,
        nconmax=args.nconmax,
        njmax=args.njmax,
        validate_tensor_finite=False,
    )
    try:
        if not backend._cuda_graph_enabled:
            raise RuntimeError(backend._cuda_graph_disable_reason)
        ctrl = torch.zeros(
            (args.num_envs, backend.num_actuators), dtype=torch.float32, device="cuda"
        )

        def physics() -> None:
            backend.step_tensor(ctrl, nsteps=args.substeps)

        physics_only = _measure(physics, iterations=args.iterations, warmup=args.warmup)
        names = [body for side in ("right", "left") for body in contact_links(side)]
        views = backend.get_contact_wrench_views(_assignment(backend._cpu_model, names))

        def with_contacts() -> None:
            physics()
            backend.get_contact_wrench_views()

        measured = _measure(with_contacts, iterations=args.iterations, warmup=args.warmup)
        device_extraction = _unisim_device_time(
            backend, physics, iterations=args.iterations, warmup=args.warmup
        )
        result = {
            "physics_only": physics_only,
            "with_contacts": measured,
            "extra": _extra(measured, physics_only),
            "device_extraction": device_extraction,
            "nacon": int(backend._device_data.nacon.numpy()[0]),
            "max_abs_force_n": float(views.wrench_w[..., :3].abs().max().item()),
            "wrench_shape": list(views.wrench_w.shape),
            "count_shape": list(views.count.shape),
            "position_shape": list(views.position_w.shape),
        }
        if np.any(backend._device_data.overflow.numpy()):
            raise RuntimeError(f"{name}: MJWarp overflow during contact wrench ablation")
        return result
    finally:
        backend.close()
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flashdex-root", type=Path, required=True)
    parser.add_argument("--task", action="append", required=True, help="NAME=SCENE_XML")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--sim-dt", type=float, default=1.0 / 240.0)
    parser.add_argument("--nconmax", type=int, default=384)
    parser.add_argument("--njmax", type=int, default=1536)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    root = args.flashdex_root.resolve()
    sys.path.insert(0, str(root / "src" / "simulator" / "isaacsim" / "_vendor"))
    sys.path.insert(0, str(root / "src"))
    tasks = []
    for declaration in args.task:
        name, separator, filename = declaration.partition("=")
        if not separator or not name or not filename:
            parser.error(f"--task must be NAME=SCENE_XML, got {declaration!r}")
        tasks.append((name, Path(filename).resolve()))
    report: dict[str, Any] = {
        "format": "unisim-mjwarp-contact-wrench-ablation-v1",
        "provenance": _provenance(root),
        "config": {
            "initial_state": "model.qpos0",
            "control": "zero",
            **{
                key: getattr(args, key)
                for key in (
                    "num_envs",
                    "substeps",
                    "sim_dt",
                    "nconmax",
                    "njmax",
                    "iterations",
                    "warmup",
                )
            },
        },
        "tasks": {},
    }
    for name, scene_xml in tasks:
        print(f"running {name}: {scene_xml}", flush=True)
        report["tasks"][name] = {
            "scene_xml": str(scene_xml),
            "scene_sha256": hashlib.sha256(scene_xml.read_bytes()).hexdigest(),
            "flashdex_contact_links": _downstream(args, name, scene_xml),
            "unisim_contact_wrench": _unisim(args, name, scene_xml),
        }
        print(json.dumps({name: report["tasks"][name]}, indent=2), flush=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
