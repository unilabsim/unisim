import subprocess
import sys

import pytest

import unisim


def test_import_does_not_pull_unilab_or_engine_modules():
    code = (
        "import sys, unisim; "
        "blocked = [name for name in sys.modules if name == 'unilab' or "
        "name.startswith(('hydra', 'torch', 'gymnasium', 'mujoco', 'mjbatch', 'motrixsim', "
        "'newton', 'warp', 'superdex'))]; "
        "assert not blocked, blocked"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_utils_math_stays_numpy_only_when_torch_is_unavailable():
    code = """
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise ImportError('torch blocked for this test')
        return None

sys.meta_path.insert(0, NoTorch())
import unisim.utils
import unisim.utils.math as m
assert 'torch' not in sys.modules
import numpy as np
q = m.np_yaw_to_quat(np.array([0.25]))
assert m.np_quat_mul(q, m.np_quat_conjugate(q)).shape == (1, 4)
assert 'torch' not in sys.modules
try:
    m.quat_mul
except ImportError:
    pass
else:
    raise AssertionError('expected ImportError for a Torch primitive without Torch')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_public_exports_are_resolvable_and_wildcard_import_is_safe():
    namespace: dict[str, object] = {}
    exec("from unisim import *", {}, namespace)

    assert set(unisim.__all__).issubset(namespace)
    assert namespace["MjcfSubprocessBackend"] is unisim.MjcfSubprocessBackend


def test_capability_inventory_does_not_import_or_discover_optional_sdks():
    code = """
import importlib.abc
import sys

blocked = {'unilab', 'mujoco', 'mjbatch', 'motrixsim', 'pydrake', 'warp',
           'newton', 'genesis', 'superdex', 'isaacgym', 'isaacsim', 'torch', 'omni'}

class NoSDKs(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        assert fullname.split('.')[0] not in blocked, fullname
        return None

sys.meta_path.insert(0, NoSDKs())
from unisim import ADAPTER_SPECS, CapabilityReport, FakeBackend, get_adapter_capabilities
from unisim.capabilities.inventory import get_tensor_platform_profiles
for spec in ADAPTER_SPECS:
    for profile in ('default', 'unrecorded-profile'):
        report = get_adapter_capabilities(spec.name, profile=profile)
        assert isinstance(report, CapabilityReport)
        assert all(not item.runtime_verified(report.scope) for item in report.declarations)
        assert report == CapabilityReport.from_dict(report.to_dict())
assert FakeBackend().get_capabilities().scope.adapter == 'fake'
profiles = get_tensor_platform_profiles()
assert set(profiles) == {spec.name for spec in ADAPTER_SPECS}
assert not blocked.intersection(sys.modules), blocked.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_visualization_playback_primitives_load_without_viser_or_engine_sdks():
    code = """
import importlib.abc
import sys

blocked = {'unilab', 'viser', 'trimesh', 'mujoco', 'mjbatch', 'motrixsim', 'pydrake', 'warp',
           'newton', 'genesis', 'superdex', 'isaacgym', 'isaacsim', 'torch', 'omni'}

class NoOptionalRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        assert fullname.split('.')[0] not in blocked, fullname
        return None

sys.meta_path.insert(0, NoOptionalRuntime())
import unisim.visualization
assert 'unisim.visualization.render_many' not in sys.modules
from unisim.visualization import (
    debug_primitives, fit_camera, mujoco_geom, playback_clock, viser_playback_controls, viser_utils,
)
clock = playback_clock.PlaybackClock([0.0, 0.1, 0.35])
clock.set_playing(True, now=10.0)
assert clock.advance(now=10.2) == 1
assert viser_playback_controls.PlaybackTimelineGui is not None
assert viser_utils.nominal_fps([0.0, 0.02, 0.04]) == 50.0
lookat, distance = fit_camera.fit_camera(
    [[0.0, 0.0, 0.0], [1.0, 0.5, 0.2]], azimuth=90.0, elevation=-30.0, fovy=45.0)
assert distance > 0.0 and len(lookat) == 3
assert callable(mujoco_geom.geom_mesh)
arrow = debug_primitives.segment_arrow(
    [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], rgba=(1.0, 0.0, 0.0, 1.0))
assert arrow is not None and arrow.kind == 'arrow'
assert not blocked.intersection(sys.modules), blocked.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_visualization_resolves_render_many_on_first_access():
    pytest.importorskip("mujoco")
    import importlib

    import unisim.visualization as visualization

    assert "render_many" in visualization.__all__
    renderer = visualization.render_many
    assert renderer is importlib.import_module("unisim.visualization.render_many")
    assert renderer is visualization.render_many
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        visualization.missing


def test_batch_render_contract_runs_without_torch_or_engine_sdks():
    """The contract, the fake renderer, the factory, and conformance stay NumPy-only."""
    code = """
import importlib.abc
import sys

# The conformance helper may probe whether Torch exists and the factory has to
# try the plugin package, so both fail as if they were not installed. Every
# other optional runtime must not be looked up at all.
absent = {'torch', 'spatialrt'}
blocked = {'unilab', 'mujoco', 'mjbatch', 'motrixsim', 'pydrake', 'warp', 'newton', 'genesis',
           'superdex', 'isaacgym', 'isaacsim', 'uniray', 'viser', 'trimesh', 'omni'}

class NoOptionalRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split('.')[0]
        if root in absent:
            raise ModuleNotFoundError(f'No module named {fullname!r}')
        assert root not in blocked, fullname
        return None

sys.meta_path.insert(0, NoOptionalRuntime())
import numpy as np
import unisim
from unisim import BackendError, PluginSpec, OptionalDependencyError
from unisim.backend import render_scene
import unisim.factory
scene = unisim.RenderSceneDescription(
    body_names=('slab',),
    geom_types=(unisim.GeomType.PLANE, unisim.GeomType.BOX),
    geom_sizes=np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.1]]),
    geom_local_pos=np.zeros((2, 3)),
    geom_local_quat=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
    geom_body_ids=np.array([-1, 0], dtype=np.intp),
    geom_colors=np.array([[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]], dtype=np.float32),
    body_parent_ids=np.array([-1], dtype=np.intp),
)
camera = unisim.CameraSpec(
    name='cam', width=8, height=8, fov_y=90.0,
    offset_pos=[0.0, 0.0, 2.0], offset_quat=[1.0, 0.0, 0.0, 0.0])
renderer = unisim.create_batch_renderer('fake', num_envs=2, num_cameras=1, width=8, height=8)
renderer.materialize(scene)
renderer.bind_cameras((camera,))
result = renderer.render()
assert result.rgbd.shape == (2, 1, 8, 8, 4)
assert abs(float(result.depth[0, 0, 4, 4]) - 1.9) < 1e-6
unisim.assert_batch_renderer_conformance(
    unisim.create_batch_renderer('fake', num_envs=1, num_cameras=2, width=8, height=8))
# The shipped identity is only planned, so it is refused before any import.
try:
    unisim.create_batch_renderer('spatialrt', num_envs=1, num_cameras=1, width=8, height=8)
except BackendError:
    pass
else:
    raise AssertionError('a planned renderer must not be created')
# Dispatched as released, the lazy plugin import still fails closed.
unisim.perception.batch_render.BATCH_RENDERER_SPECS = (
    PluginSpec('spatialrt', 'spatialrt', 'available'),
)
try:
    unisim.create_batch_renderer('spatialrt', num_envs=1, num_cameras=1, width=8, height=8)
except OptionalDependencyError:
    pass
else:
    raise AssertionError('spatialrt must fail closed without the plugin')
loaded = (absent | blocked).intersection(sys.modules)
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr or result.stdout
