import numpy as np
import pytest

import unisim
from unisim import (
    ADAPTER_SPECS,
    BackendCapability,
    BenchmarkCase,
    FakeBackend,
    TensorExecution,
    TensorIOSpec,
    TensorLifecycleCapabilities,
    assert_backend_conformance,
    contract,
    create_backend,
)
from unisim.backend import base as backend_base
from unisim.backend.base import ContactWrenchViews, HostBridgeTransferPlan, PreStepControlOutput


def test_contact_wrench_views_is_one_public_contract() -> None:
    assert unisim.ContactWrenchViews is ContactWrenchViews
    assert contract.ContactWrenchViews is ContactWrenchViews
    assert backend_base.ContactWrenchViews is ContactWrenchViews
    for module in (unisim, contract, backend_base):
        assert "ContactWrenchViews" in module.__all__


def test_fake_backend_conforms() -> None:
    backend = FakeBackend(num_envs=3, num_actuators=2)
    assert_backend_conformance(backend)
    assert not any(
        hasattr(backend, name)
        for name in ("step", "reset", "get_state", "set_state", "get_dof_pos", "get_sensor_data")
    )
    assert BackendCapability.STATE_WRITE in backend.capability_flags


def test_tensor_lifecycle_fails_closed_by_default() -> None:
    torch = pytest.importorskip("torch")
    backend = FakeBackend(num_envs=2, num_actuators=1)
    assert backend.get_tensor_execution() is TensorExecution.UNSUPPORTED
    assert backend.get_tensor_capabilities() == TensorLifecycleCapabilities(
        execution=TensorExecution.UNSUPPORTED
    )
    assert backend.get_tensor_runtime_diagnostics() == {}
    with pytest.raises(NotImplementedError, match="fake does not support tensor stepping"):
        backend.step_tensor(np.zeros((2, 1), dtype=np.float32))
    with pytest.raises(NotImplementedError, match="does not support backend state views"):
        backend.get_state_views()
    with pytest.raises(NotImplementedError, match="does not support sensor views"):
        backend.get_sensor_view("test")
    with pytest.raises(NotImplementedError, match="does not support contact wrench views"):
        backend.get_contact_wrench_views()
    with pytest.raises(NotImplementedError, match="does not support complete sensor refresh"):
        backend.refresh_sensors()
    assert backend.get_capabilities().get("state.sensor_refresh").support.value == "unknown"
    with pytest.raises(NotImplementedError, match="does not support tensor state writes"):
        backend.set_state_tensor(np.zeros(1, dtype=np.int64), np.zeros((1, 1)), np.zeros((1, 1)))
    with pytest.raises(NotImplementedError, match="mask-driven tensor state writes"):
        backend.set_state_tensor_mask(
            torch.zeros(2, dtype=torch.bool), np.zeros((2, 1)), np.zeros((2, 1))
        )
    with pytest.raises(NotImplementedError, match="does not support packed host-bridge"):
        backend.bind_host_bridge_io(TensorIOSpec(state_fields=("qpos",)))
    with pytest.raises(NotImplementedError, match="does not support packed body pose blocks"):
        backend.bind_host_bridge_io(TensorIOSpec(body_names=("base",), body_fields=("pos_w",)))
    with pytest.raises(NotImplementedError, match="does not support packed body pose views"):
        HostBridgeTransferPlan.get_body_pose_views(None)  # type: ignore[arg-type]


def test_tensor_io_body_request_defaults_and_validation() -> None:
    default = TensorIOSpec(state_fields=("qpos",), sensor_names=("angle",))
    assert default.body_names == ()
    assert default.body_fields == ()

    with pytest.raises(ValueError, match="state fields, sensors, or bodies"):
        TensorIOSpec(state_fields=(), sensor_names=(), body_names=())
    with pytest.raises(ValueError, match="body fields require body_names"):
        TensorIOSpec(sensor_names=("angle",), body_fields=("pos_w",))


def test_benchmark_api_is_only_data() -> None:
    case = BenchmarkCase("future-step-case")
    assert case.schema_version == "0.1"
    assert case.name == "future-step-case"


def test_factory_keeps_optional_backend_lazy() -> None:
    backend = create_backend("fake", num_envs=1, num_actuators=1)
    assert isinstance(backend, FakeBackend)


def test_adapter_manifest_covers_roadmap_backends() -> None:
    assert {spec.name for spec in ADAPTER_SPECS} == {
        "mujoco",
        "motrix",
        "motrix_gpu",
        "drake",
        "mjwarp",
        "newton",
        "superdex",
        "genesis",
        "isaacgym",
        "isaacsim",
    }


def test_unknown_backend_fails_closed() -> None:
    with np.testing.assert_raises_regex(ValueError, "unknown UniSim backend"):
        create_backend("missing")


def test_factory_rejects_invalid_body_state_required() -> None:
    with np.testing.assert_raises_regex(TypeError, "body_state_required must be bool"):
        create_backend("fake", body_state_required=1)  # type: ignore[arg-type]


def test_factory_rejects_invalid_pre_step_body_state_refresh() -> None:
    with np.testing.assert_raises_regex(TypeError, "refresh_pre_step_body_state must be bool"):
        create_backend("fake", refresh_pre_step_body_state=1)  # type: ignore[arg-type]


def test_factory_scopes_pre_step_body_state_refresh_to_mujoco() -> None:
    with np.testing.assert_raises_regex(
        TypeError, "refresh_pre_step_body_state is only supported by the mujoco backend"
    ):
        create_backend("fake", refresh_pre_step_body_state=False)


def test_factory_scopes_tracked_body_names_to_mujoco_and_mjwarp() -> None:
    with np.testing.assert_raises_regex(
        TypeError, "tracked_body_names is only supported by the mujoco and mjwarp backends"
    ):
        create_backend("fake", num_envs=1, num_actuators=1, tracked_body_names=("root",))


def test_factory_rejects_duplicate_tracked_body_names() -> None:
    with np.testing.assert_raises_regex(ValueError, "tracked_body_names must be unique"):
        create_backend(
            "mjwarp",
            tracked_body_names=("root", "root"),
            body_state_required=True,
        )


def test_fake_factory_path_is_engine_independent() -> None:
    backend = create_backend("fake", num_envs=2, num_actuators=1)
    assert isinstance(backend, FakeBackend)
    assert backend.backend_type == "fake"


def test_ctrl_only_pre_step_backends_fail_closed_on_wrench() -> None:
    backend = FakeBackend(num_envs=2, num_actuators=1)
    ctrl = np.zeros((2, 1))
    body_ids = np.zeros(2, dtype=np.intp)
    force = np.zeros((2, 2, 3))
    backend.set_pre_step_control(
        lambda owner, c: PreStepControlOutput(ctrl=c, body_ids=body_ids, force=force)
    )
    with pytest.raises(
        NotImplementedError, match="FakeBackend does not support pre-step control wrenches"
    ):
        backend._apply_pre_step_control(ctrl)


def test_pre_step_wrench_output_validation() -> None:
    backend = FakeBackend(num_envs=2, num_actuators=1)
    ctrl = np.zeros((2, 1))
    body_ids = np.zeros(2, dtype=np.intp)

    # A wrench without body_ids names no target.
    backend.set_pre_step_control(
        lambda owner, c: PreStepControlOutput(ctrl=c, force=np.zeros((2, 1, 3)))
    )
    with pytest.raises(ValueError, match="wrench requires body_ids"):
        backend._apply_pre_step_control(ctrl)

    # body_ids without force/torque is equally meaningless.
    backend.set_pre_step_control(lambda owner, c: PreStepControlOutput(ctrl=c, body_ids=body_ids))
    with pytest.raises(ValueError, match="requires force and/or torque"):
        backend._apply_pre_step_control(ctrl)

    # Shape and finiteness are validated before any backend consumes it.
    backend.set_pre_step_control(
        lambda owner, c: PreStepControlOutput(ctrl=c, body_ids=body_ids, force=np.zeros((2, 3, 3)))
    )
    with pytest.raises(ValueError, match="force must have shape"):
        backend._apply_pre_step_control(ctrl)
    bad = np.full((2, 2, 3), np.nan)
    backend.set_pre_step_control(
        lambda owner, c: PreStepControlOutput(ctrl=c, body_ids=body_ids, force=bad)
    )
    with pytest.raises(ValueError, match="contains NaN or Inf"):
        backend._apply_pre_step_control(ctrl)


def test_coarse_capability_flags_do_not_shadow_semantic_report() -> None:
    backend = FakeBackend(num_envs=2, num_actuators=1)
    assert "state_write" in {flag.value for flag in backend.capability_flags}
    assert isinstance(backend.get_capabilities().declarations, tuple)
