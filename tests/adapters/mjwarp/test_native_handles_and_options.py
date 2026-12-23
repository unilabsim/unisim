"""CPU unit tests for MJWarp native handles, selective field expansion, and graph toggle.

These tests exercise the public contracts using lightweight dataclasses and
constructor-free ``MjwarpBackend`` shells, requiring neither a CUDA device nor
the optional ``mujoco_warp`` / ``warp`` runtime.
"""

from __future__ import annotations

import warnings
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import unisim
from unisim import MjwarpBackend, MjwarpNativeHandles
from unisim.backend import mjwarp as mjwarp_pkg
from unisim.backend.mjwarp.randomization import (
    EXPANDED_MODEL_FIELDS,
    OPTION_VEC_FIELDS,
    expand_model_fields,
    validate_expanded_model_fields,
)
from unisim.scene import SceneCfg


class _FakeWarpArray:
    """Minimal stand-in for a Warp device array used by ``expand_model_fields``."""

    def __init__(self, data: np.ndarray, *, shape: tuple[int, ...] | None = None) -> None:
        self._data = np.asarray(data, dtype=np.float32).copy()
        self.shape = self._data.shape if shape is None else shape
        self.dtype = self._data.dtype
        self.device = "cuda:0"

    def numpy(self) -> np.ndarray:
        return self._data.copy()

    def assign(self, value: np.ndarray) -> None:
        arr = np.asarray(value, dtype=np.float32)
        if arr.shape[0] != self.shape[0]:
            raise ValueError(f"leading dim mismatch: {arr.shape} vs {self.shape}")
        self._data = arr.copy()


class _FakeWarp:
    """Minimal Warp namespace implementing ``array`` for host-side tests."""

    @staticmethod
    def array(shape: tuple[int, ...], dtype: Any, device: Any) -> _FakeWarpArray:
        del device
        return _FakeWarpArray(np.zeros(shape, dtype=dtype), shape=shape)


@dataclass
class _FakeOpt:
    gravity: _FakeWarpArray = field(
        default_factory=lambda: _FakeWarpArray(
            np.array([[0.0, 0.0, -9.81]], dtype=np.float32),
            shape=(1,),
        )
    )


def _make_fake_model() -> Any:
    """Build a dataclass mirroring all default expanded fields plus extra MJWarp fields."""
    fields_spec: dict[str, tuple[int, ...]] = {
        "body_mass": (1, 4),
        "body_ipos": (1, 4, 3),
        "body_iquat": (1, 4, 4),
        "body_inertia": (1, 4, 3),
        "dof_armature": (1, 6),
        "geom_friction": (1, 5, 3),
        "actuator_gainprm": (1, 3, 10),
        "actuator_biasprm": (1, 3, 10),
        "geom_size": (1, 5, 3),
        "geom_rbound": (1, 5),
        "geom_aabb": (1, 5, 2, 3),
        "geom_solref": (1, 5, 2),
        "geom_solimp": (1, 5, 5),
        "dof_damping": (1, 6),
        "dof_frictionloss": (1, 6),
        "body_subtreemass": (1, 4),
        "dof_invweight0": (1, 6),
        "body_invweight0": (1, 4, 2),
        "tendon_length0": (1, 1),
        "tendon_invweight0": (1, 1),
        "actuator_acc0": (1, 3),
        # Additional non-default MJWarp Model fields useful for custom expansion.
        "geom_pos": (1, 5, 3),
        "geom_quat": (1, 5, 4),
    }

    @dataclass
    class _FakeModel:
        body_mass: _FakeWarpArray
        body_ipos: _FakeWarpArray
        body_iquat: _FakeWarpArray
        body_inertia: _FakeWarpArray
        dof_armature: _FakeWarpArray
        geom_friction: _FakeWarpArray
        actuator_gainprm: _FakeWarpArray
        actuator_biasprm: _FakeWarpArray
        geom_size: _FakeWarpArray
        geom_rbound: _FakeWarpArray
        geom_aabb: _FakeWarpArray
        geom_solref: _FakeWarpArray
        geom_solimp: _FakeWarpArray
        dof_damping: _FakeWarpArray
        dof_frictionloss: _FakeWarpArray
        body_subtreemass: _FakeWarpArray
        dof_invweight0: _FakeWarpArray
        body_invweight0: _FakeWarpArray
        tendon_length0: _FakeWarpArray
        tendon_invweight0: _FakeWarpArray
        actuator_acc0: _FakeWarpArray
        geom_pos: _FakeWarpArray
        geom_quat: _FakeWarpArray
        opt: _FakeOpt
        nq: int = 7

    kwargs: dict[str, Any] = {
        name: _FakeWarpArray(np.full(shape, idx + 1.0, dtype=np.float32))
        for idx, (name, shape) in enumerate(fields_spec.items())
    }
    kwargs["opt"] = _FakeOpt()
    return _FakeModel(**kwargs)


def test_native_handles_exports_and_immutability() -> None:
    assert unisim.MjwarpNativeHandles is MjwarpNativeHandles
    assert mjwarp_pkg.MjwarpNativeHandles is MjwarpNativeHandles
    assert "MjwarpNativeHandles" in unisim.__all__
    assert "MjwarpNativeHandles" in mjwarp_pkg.__all__

    cpu_model, device_model, device_data = object(), object(), object()
    handles = MjwarpNativeHandles(
        cpu_model=cpu_model,
        device_model=device_model,
        device_data=device_data,
    )
    assert handles.cpu_model is cpu_model
    assert handles.device_model is device_model
    assert handles.device_data is device_data
    with pytest.raises(FrozenInstanceError):
        handles.cpu_model = object()  # type: ignore[misc]


def test_mjwarp_native_handles_returns_references_and_checks_health() -> None:
    backend = MjwarpBackend.__new__(MjwarpBackend)
    backend._entity_faulted = False
    backend._entity_closed = False
    backend._cpu_model = object()
    backend._device_model = object()
    backend._device_data = object()

    handles = backend.mjwarp_native_handles()
    assert isinstance(handles, MjwarpNativeHandles)
    assert handles.cpu_model is backend._cpu_model
    assert handles.device_model is backend._device_model
    assert handles.device_data is backend._device_data

    backend._entity_closed = True
    with pytest.raises(RuntimeError, match="closed"):
        backend.mjwarp_native_handles()

    backend._entity_closed = False
    backend._entity_faulted = True
    with pytest.raises(RuntimeError, match="faulted"):
        backend.mjwarp_native_handles()


def test_expand_model_fields_default_matches_full_set() -> None:
    model = _make_fake_model()
    expanded = expand_model_fields(_FakeWarp, model, nworld=4)

    expected = EXPANDED_MODEL_FIELDS + tuple(f"opt.{name}" for name in OPTION_VEC_FIELDS)
    assert expanded == expected
    for name in EXPANDED_MODEL_FIELDS:
        assert getattr(model, name).shape[0] == 4
    assert model.opt.gravity.shape[0] == 4
    # Non-default fields stay shared under the default expansion policy.
    assert model.geom_pos.shape[0] == 1
    assert model.geom_quat.shape[0] == 1

    # Single-world default remains a no-op.
    single_model = _make_fake_model()
    assert expand_model_fields(_FakeWarp, single_model, nworld=1) == ()
    assert single_model.geom_friction.shape[0] == 1


def test_expand_model_fields_custom_subset_and_extra_fields() -> None:
    model = _make_fake_model()
    requested = ("geom_friction", "geom_pos", "geom_quat", "opt.gravity")
    expanded = expand_model_fields(_FakeWarp, model, nworld=3, fields=requested)

    assert expanded == requested
    assert model.geom_friction.shape[0] == 3
    assert model.geom_pos.shape[0] == 3
    assert model.geom_quat.shape[0] == 3
    assert model.opt.gravity.shape[0] == 3
    np.testing.assert_array_equal(
        model.opt.gravity.numpy(),
        np.tile(np.array([[0.0, 0.0, -9.81]], dtype=np.float32), (3, 1)),
    )
    # Unrequested DR fields remain shared at leading dimension 1.
    assert model.body_mass.shape[0] == 1
    assert model.dof_damping.shape[0] == 1

    # Empty explicit sequence expands nothing.
    empty_model = _make_fake_model()
    assert expand_model_fields(_FakeWarp, empty_model, nworld=4, fields=()) == ()
    assert empty_model.geom_friction.shape[0] == 1
    assert empty_model.opt.gravity.shape[0] == 1


def test_expand_model_fields_validates_custom_field_names() -> None:
    model = _make_fake_model()

    with pytest.raises(ValueError, match="Unknown mujoco-warp Model field"):
        expand_model_fields(_FakeWarp, model, nworld=1, fields=("no_such_field",))

    with pytest.raises(ValueError, match="use 'opt.gravity'"):
        expand_model_fields(_FakeWarp, model, nworld=4, fields=("gravity",))

    with pytest.raises(ValueError, match="Unknown mujoco-warp Model.opt field"):
        expand_model_fields(_FakeWarp, model, nworld=4, fields=("opt.no_such_opt",))

    with pytest.raises(ValueError, match="not an expandable array"):
        expand_model_fields(_FakeWarp, model, nworld=4, fields=("nq",))

    with pytest.raises(TypeError, match="sequence of field names or None"):
        validate_expanded_model_fields("geom_friction")

    with pytest.raises(ValueError, match="non-empty field names"):
        validate_expanded_model_fields(("",))

    with pytest.raises(ValueError, match="non-empty field names"):
        validate_expanded_model_fields(("opt.",))

    with pytest.raises(ValueError, match="must be unique"):
        validate_expanded_model_fields(("geom_friction", "geom_friction"))


def test_mjwarp_constructor_validates_new_options(tmp_path: Path) -> None:
    scene = SceneCfg(model_file=str(tmp_path / "model.xml"))

    with pytest.raises(TypeError, match="enable_internal_cuda_graphs must be bool"):
        MjwarpBackend(scene, num_envs=2, sim_dt=0.01, enable_internal_cuda_graphs=0)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="expanded_model_fields must be a sequence"):
        MjwarpBackend(scene, num_envs=2, sim_dt=0.01, expanded_model_fields="geom_friction")

    with pytest.raises(ValueError, match="expanded_model_fields must be unique"):
        MjwarpBackend(
            scene,
            num_envs=2,
            sim_dt=0.01,
            expanded_model_fields=("geom_friction", "geom_friction"),
        )


def test_disable_internal_cuda_graphs_skips_capture_and_uses_eager_fallback() -> None:
    backend = MjwarpBackend.__new__(MjwarpBackend)
    backend._enable_internal_cuda_graphs = False
    backend._overflow_check_interval = 0
    backend._reset_scratch_capacity = 8
    backend._reset_scratch_data = None
    backend._reset_scratch_qpos_staging = None
    backend._reset_scratch_qvel_staging = None
    backend._reset_scratch_reset_graph = None
    backend._reset_scratch_forward_graph = None
    backend._device_model = object()
    backend._device_data = object()
    backend._external_capture = None
    backend._floating_root_servos = {}
    backend._physics_step_tensor_views = ()
    backend._contact_wrench_views = None
    backend._contact_record_guard = None
    backend._contact_record_frozen = False

    recorded_steps: list[str] = []

    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("internal CUDA graph capture should not run when disabled")

    backend._warp = SimpleNamespace(
        ScopedCapture=_forbidden,
        ScopedDevice=_forbidden,
        capture_launch=_forbidden,
    )
    backend._mujoco_warp = SimpleNamespace(
        step=lambda *args, **kwargs: recorded_steps.append("step"),
        reset_data=lambda *args, **kwargs: recorded_steps.append("reset_data"),
    )
    backend._reset_mask_device = object()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backend._initialize_cuda_graphs(device=object())

    assert caught == []
    assert backend._cuda_graph_enabled is False
    assert backend._replay_backend_graphs is False
    assert backend._cuda_graph_disable_reason == "internal CUDA graphs disabled by configuration"
    assert backend._step_graph is None
    assert backend._forward_graph is None
    assert backend._reset_graph is None
    assert backend._set_const_graphs == {}
    assert backend._can_use_reset_scratch(1) is False

    diag = backend.get_tensor_runtime_diagnostics()["cuda_graph"]
    assert diag.requested is False
    assert diag.enabled is False
    assert diag.disable_reason == "internal CUDA graphs disabled by configuration"

    # Eager execution remains functional when internal graphs are disabled.
    backend._execute_device_steps(2)
    backend._execute_device_reset()
    assert recorded_steps == ["step", "step", "reset_data"]

    # Calling the graph-only scratch helper directly raises a clear RuntimeError.
    with pytest.raises(RuntimeError, match="requires initialized internal CUDA graphs"):
        backend._execute_reset_scratch_forward(
            np.zeros((1, 2), dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )
