"""Keep SDK and accelerator discovery out of the UniSim import path."""

from __future__ import annotations

import importlib
import inspect
import sys
from typing import Any

from unisim.errors import OptionalDependencyError


class EnJadeDependencyError(OptionalDependencyError):
    """The optional EnJade runtime could not be loaded."""


HINT = (
    "EnJade requires Linux, CUDA Torch, and enjade[robot] built for the visible "
    "GPU with CUDA 13. See docs/en/enjade.md."
)


def load_runtime(*, joint_io: bool) -> tuple[Any, Any]:
    if sys.platform != "linux":
        raise EnJadeDependencyError(HINT)
    try:
        sdk = importlib.import_module("enjade")
        torch = importlib.import_module("torch")
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("CUDA Torch unavailable")
        for name in ("Simulation", "URDFCfg", "SceneCfg", "SimulationCfg"):
            getattr(sdk, name)
        # Validate the installed artifact ABI and GPU target before loading a scene.
        with torch.cuda.device(0):
            kernels = importlib.import_module("enjade.aot.dispatch").programs()
            if joint_io and (
                "joint_io" not in inspect.signature(sdk.Simulation.capture_run).parameters
                or not hasattr(kernels.model.joint, "joint_state_io")
                or not hasattr(getattr(kernels.model, "control", None), "reset_joints")
                or not hasattr(getattr(kernels.model, "control", None), "reset_surface")
                or not hasattr(
                    getattr(getattr(kernels, "contact", None), "wrench", None), "reduce_contacts"
                )
            ):
                raise RuntimeError(
                    "Rebuild EnJade with CuTe contact and reset kernels or set "
                    "enjade_joint_io=False to use the legacy per-world transfers."
                )
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        raise EnJadeDependencyError(f"{HINT} {exc}") from exc
    return sdk, torch
