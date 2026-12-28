"""Genesis must preserve declared topology or reject the scene before SDK loading."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import DeformableMesh, SupportLevel, create_backend, get_adapter_capabilities
from unisim.backend.genesis.backend import GenesisBackend
from unisim.scene import SceneCfg


@pytest.mark.parametrize("volume", [True, False])
def test_declared_mesh_is_unsupported(volume):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    mesh = (
        DeformableMesh("solid", vertices, np.array([[0, 1, 2, 3]]))
        if volume
        else DeformableMesh("shell", vertices[:3], np.array([[0, 1, 2]]), thickness=0.01)
    )
    scene = SceneCfg(model_file="missing.xml", deformable_meshes=(mesh,))
    report = get_adapter_capabilities("genesis", profile="coupled")
    for feature in ("scene", "volume", "surface", "state.tensor", "reset.packed"):
        assert report.get("deformable." + feature).support == SupportLevel.UNSUPPORTED
    with pytest.raises(NotImplementedError, match="coupled SceneCfg"):
        create_backend("genesis", scene)
    with pytest.raises(NotImplementedError, match="coupled SceneCfg"):
        GenesisBackend(scene, 2, 0.002)


def test_bound_host_sensor_refreshes_after_tensor_step():
    backend = object.__new__(GenesisBackend)
    backend.backend_type = "genesis"
    backend._num_envs = 1
    backend._closed = backend._entity_faulted = backend._host_cache_stale = False
    backend._materialized = True
    backend._sensor_cache = np.zeros((1, 1))
    backend._sensor_slots = {"speed": (0, 1)}

    def sync():
        backend._sensor_cache.fill(3)
        backend._host_cache_stale = False

    backend._sync_host_cache_from_tensor = sync
    torch = pytest.importorskip("torch")
    backend._tensor_device = lambda device=None: torch.device("cpu")
    backend._tensor_refresh_body_state = lambda: None
    backend._body_ids = {"tip": 0}
    backend._tensor_body_pos = torch.ones(1, 1, 3)
    backend._tensor_body_quat = torch.zeros(1, 1, 4)
    backend._tensor_body_lin_vel = backend._tensor_body_ang_vel = torch.zeros(1, 1, 3)
    view = backend.bind_sensor_data(("speed", "track_pos_w_tip"))
    backend._host_cache_stale = True
    np.testing.assert_array_equal(view.read(), [[3, 1, 1, 1]])
    backend._closed = True
    with pytest.raises(RuntimeError, match="closed"):
        view.read()
