"""Version gating for the optional MJWarp runtime."""

from __future__ import annotations

import pytest

from unisim.backend.mjwarp.dependencies import MjwarpDependencyError, load_mjwarp_dependencies


def test_mujoco_warp_4_0_is_rejected_before_runtime_import(monkeypatch) -> None:
    monkeypatch.setattr(
        "unisim.backend.mjwarp.dependencies.metadata.version", lambda _name: "4.0.1"
    )
    monkeypatch.setattr(
        "unisim.backend.mjwarp.dependencies.importlib.import_module",
        lambda _name: pytest.fail("an incompatible runtime must not be imported"),
    )

    with pytest.raises(MjwarpDependencyError, match=r"requires the mujoco-warp 4\.1 line"):
        load_mjwarp_dependencies()
