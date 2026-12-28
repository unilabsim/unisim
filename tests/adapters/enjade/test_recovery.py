"""Independent simulation failure handling, including the strict fallback."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unisim import create_backend
from unisim.backend.enjade.backend import EnJadeBackend
from unisim.errors import BackendError
from unisim.scene import SceneCfg


def _backend(codes, *, independent=True, enabled=True):
    backend = object.__new__(EnJadeBackend)
    backend._closed = False
    backend._count = len(codes)
    backend._art = None
    backend._recover_world_errors = enabled
    clocks = [{"error": c, "failed_frame": 7 if c else 0} for c in codes]
    status = {"error": int(np.bitwise_or.reduce(codes)), "worlds": clocks}
    if len(codes) == 1:
        status = clocks[0]
    backend._run = SimpleNamespace(independent=independent, result=lambda: status)
    backend._io = SimpleNamespace(device="cpu")
    backend._torch = SimpleNamespace(
        int32=np.int32, tensor=lambda x, device, dtype: np.array(x, dtype=dtype)
    )
    return backend


@pytest.mark.parametrize("codes", [[32], [0, 32], [2, 0, 16, 48]])
def test_local_rejection(codes, monkeypatch):
    b = _backend(codes)
    restored = []
    monkeypatch.setattr(b, "reset_default", restored.extend)
    receipt = b._finish(stepping=True)
    assert restored == list(np.flatnonzero(codes))
    assert receipt["simulation_error"].tolist() == codes
    assert receipt["failed_frame"].tolist() == [7 if c else 0 for c in codes]


@pytest.mark.parametrize("code", [1, 4, 8, 64, 128, 33])
def test_fatal_errors(code):
    with pytest.raises(BackendError):
        _backend([32, code])._finish(stepping=True)


def test_reset_shared_and_strict_errors_are_fatal():
    with pytest.raises(BackendError):
        _backend([0, 32])._finish()
    with pytest.raises(BackendError):
        _backend([0, 32], independent=False)._finish(stepping=True)
    with pytest.raises(BackendError):
        _backend([0, 32], enabled=False)._finish(stepping=True)


@pytest.mark.parametrize("joint_io", [True, False])
def test_cuda_reset_clears_only_rejected_clock(joint_io):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("enjade")
    arm = Path(__file__).resolve().parents[2] / "contract/fixtures/enjade_arm.urdf"
    b = create_backend(
        "enjade",
        SceneCfg(model_file=str(arm)),
        num_envs=2,
        sim_dt=1 / 120,
        enjade_joint_io=joint_io,
        enjade_recover_world_errors=True,
    )
    try:
        ctrl = torch.full((2, 1), 0.1, device="cuda")
        assert b.step_tensor(ctrl) is None
        state = b.get_state_views()["qpos"]
        good = state[0].clone()
        # Inject a latched device rejection, leaving both captured graphs intact.
        clocks = torch.from_dlpack(b._run.state)
        clocks[1, 2:] = torch.tensor([32, 2], device="cuda", dtype=torch.int32)
        torch.cuda.synchronize()
        receipt = b.step_tensor(ctrl)
        assert receipt["simulation_error"].tolist() == [0, 32]
        assert receipt["failed_frame"].tolist() == [0, 2]
        assert [c["completed"] for c in b._run.result()["worlds"]] == [2, 0]
        assert torch.isfinite(state).all() and not torch.equal(state[0], good)
        assert b.step_tensor(ctrl) is None
        assert [c["completed"] for c in b._run.result()["worlds"]] == [3, 1]
    finally:
        b.close()
