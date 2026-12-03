"""Measure the public MuJoCo CPU declarative floating-root servo step cost.

Usage:

  uv run --no-sync python scripts/benchmarks/mujoco_floating_root_servo.py \
      --warmup 5 --iterations 20

Each environment contains one free 1 kg box with no gravity, contact, or
actuator. The default sweep reproduces issue #587. This is a host-boundary
ablation, not an RL throughput benchmark; it requires the ``mujoco`` extra and
Torch.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from unisim import FloatingRootServoConfig, create_backend
from unisim.scene import SceneCfg

MJCF = """<mujoco>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="box">
      <freejoint name="box_free"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
TARGET = np.array([0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


def make_backend(path: Path, num_envs: int) -> Any:
    backend = create_backend(
        "mujoco",
        scene=SceneCfg(model_file=str(path)),
        num_envs=num_envs,
        sim_dt=0.002,
        base_name="box",
        body_state_required=True,
        refresh_pre_step_body_state=False,
    )
    backend.materialize()
    return backend


def measure(backend: Any, ctrl: Any, nsteps: int, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        backend.step_tensor(ctrl, nsteps)
    started = time.perf_counter()
    for _ in range(iterations):
        backend.step_tensor(ctrl, nsteps)
    return (time.perf_counter() - started) / iterations * 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, nargs="+", default=[16, 1024])
    parser.add_argument("--nsteps", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if (
        any(value <= 0 for value in args.num_envs + args.nsteps)
        or args.warmup < 0
        or args.iterations <= 0
    ):
        parser.error("env/substep/iteration counts must be positive and warmup nonnegative")

    import torch

    print(
        f"mjbatch-uni={importlib.metadata.version('mjbatch-uni')}, "
        f"mujoco={importlib.metadata.version('mujoco')}, "
        f"torch={torch.__version__}, numpy={np.__version__}"
    )
    print("| num_envs | nsteps | no servo (us/call) | declarative servo (us/call) |")
    print("| ---: | ---: | ---: | ---: |")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "scene.xml"
        path.write_text(MJCF)
        for num_envs in args.num_envs:
            for nsteps in args.nsteps:
                costs = []
                for with_servo in (False, True):
                    backend = make_backend(path, num_envs)
                    try:
                        if with_servo:
                            backend.configure_floating_root_servo(
                                FloatingRootServoConfig(
                                    body_name="box",
                                    kp_t=100.0,
                                    kd_t=20.0,
                                    kp_r=10.0,
                                    kd_r=2.0,
                                )
                            )
                            backend.set_floating_root_servo_target("box", TARGET)
                        ctrl = torch.zeros((num_envs, 0), dtype=torch.float32)
                        costs.append(measure(backend, ctrl, nsteps, args.warmup, args.iterations))
                    finally:
                        backend.close()
                print(f"| {num_envs} | {nsteps} | {costs[0]:.1f} | {costs[1]:.1f} |")


if __name__ == "__main__":
    main()
