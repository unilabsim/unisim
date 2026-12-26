"""Version gating for the optional MJWarp runtime."""

from __future__ import annotations

import pytest

from unisim.backend.mjwarp.dependencies import MjwarpDependencyError, load_mjwarp_dependencies


@pytest.mark.parametrize("version", ["4.0.1", "4.1.0"])
def test_older_mujoco_warp_is_rejected_before_runtime_import(monkeypatch, version: str) -> None:
    monkeypatch.setattr(
        "unisim.backend.mjwarp.dependencies.metadata.version", lambda _name: version
    )
    monkeypatch.setattr(
        "unisim.backend.mjwarp.dependencies.importlib.import_module",
        lambda _name: pytest.fail("an incompatible runtime must not be imported"),
    )

    with pytest.raises(MjwarpDependencyError, match=r"requires the mujoco-warp 4\.2 line"):
        load_mjwarp_dependencies()
