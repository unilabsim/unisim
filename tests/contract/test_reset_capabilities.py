"""Engine-independent negative paths for selected-row reset capabilities."""

import numpy as np
import pytest

from unisim import FakeBackend
from unisim.backend.base import MocapPoseBinding
from unisim.dr.types import DomainRandomizationCapabilities, TensorResetRandomizationPayload


def test_new_reset_terms_are_never_silently_advertised_or_filtered() -> None:
    fields = ("geom_size", "geom_solref", "geom_solimp", "dof_damping", "dof_frictionloss")
    payload = TensorResetRandomizationPayload(**{name: np.zeros((1, 1)) for name in fields})
    assert payload.requested_terms() == frozenset(fields)
    assert not payload.is_empty()
    unsupported = DomainRandomizationCapabilities().get_unsupported_reset_terms(
        payload.requested_terms()
    )
    assert unsupported == frozenset(fields)
    partial_caps = DomainRandomizationCapabilities(supported_reset_terms=frozenset({"geom_size"}))
    assert partial_caps.supports_reset_term("geom_size")
    assert partial_caps.get_unsupported_reset_terms(payload.requested_terms()) == frozenset(
        fields[1:]
    )
    supported_caps = DomainRandomizationCapabilities(supported_reset_terms=frozenset(fields))
    assert not supported_caps.get_unsupported_reset_terms(payload.requested_terms())


def test_reset_randomization_conformance_round_trips_one_declared_term() -> None:
    pytest.importorskip("torch")
    from unisim.backend.base import (
        TensorDataPlane,
        TensorExecution,
        TensorLifecycleCapabilities,
    )
    from unisim.conformance import assert_reset_randomization_conformance

    class RoundTripBackend(FakeBackend):
        def __init__(self) -> None:
            super().__init__(num_envs=2, num_actuators=3)
            self.kp_table = np.full(3, 20.0, dtype=np.float32)

        def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
            return DomainRandomizationCapabilities(supported_reset_terms=frozenset({"kp"}))

        def get_tensor_capabilities(self) -> TensorLifecycleCapabilities:
            return TensorLifecycleCapabilities(
                execution=TensorExecution.HOST_BRIDGE,
                selected_reset=True,
                reset_randomization=True,
                state_fields=frozenset({"qpos", "qvel"}),
                torch_devices=("cpu",),
                data_plane=TensorDataPlane.HOST_BRIDGE,
                stream_event_ownership="test-stub",
            )

        def get_reset_term_default(self, term: str) -> np.ndarray:
            assert term == "kp"
            return self.kp_table.copy()

        def get_default_qpos(self) -> np.ndarray:
            return np.zeros(3, dtype=np.float32)

        def set_state_tensor(self, env_indices, qpos, qvel, randomization=None):
            if randomization is not None and randomization.kp is not None:
                self.kp_table = randomization.kp.detach().cpu().numpy()[0].copy()
            return None

    backend = RoundTripBackend()
    assert not backend.get_dr_capabilities().supports_actuator_gain_masks
    assert_reset_randomization_conformance(backend)
    np.testing.assert_allclose(backend.kp_table, 20.05, rtol=1e-4)

    class SelectiveBackend(RoundTripBackend):
        def get_dr_capabilities(self) -> DomainRandomizationCapabilities:
            return DomainRandomizationCapabilities(
                supported_reset_terms=frozenset({"kp"}),
                supports_actuator_gain_masks=True,
            )

        def get_reset_term_target_mask(self, term: str) -> np.ndarray:
            assert term == "kp"
            return np.array([True, False, False])

        def set_state_tensor(self, env_indices, qpos, qvel, randomization=None):
            if randomization is not None and randomization.kp is not None:
                self.kp_table[0] = randomization.kp.detach().cpu().numpy()[0, 0].copy()
            return None

    selective = SelectiveBackend()
    assert_reset_randomization_conformance(selective)
    np.testing.assert_allclose(selective.kp_table, [20.05, 20.0, 20.0], rtol=1e-4)

    class SilentSelectiveBackend(SelectiveBackend):
        def set_state_tensor(self, env_indices, qpos, qvel, randomization=None):
            return None

    with pytest.raises((AssertionError, ValueError)):
        assert_reset_randomization_conformance(SilentSelectiveBackend())

    class NoCompatibleServoBackend(SilentSelectiveBackend):
        def get_reset_term_target_mask(self, term: str) -> np.ndarray:
            assert term == "kp"
            return np.zeros(3, dtype=bool)

    assert_reset_randomization_conformance(NoCompatibleServoBackend())

    class SilentBackend(RoundTripBackend):
        def set_state_tensor(self, env_indices, qpos, qvel, randomization=None):
            return None

    with pytest.raises((AssertionError, ValueError)):
        assert_reset_randomization_conformance(SilentBackend())

    # FakeBackend declares no reset terms: the check is a no-op.
    assert_reset_randomization_conformance(FakeBackend())


@pytest.mark.parametrize(
    "name",
    (
        "get_default_geom_sizes",
        "get_geom_solref",
        "get_geom_solimp",
        "get_dof_damping",
        "get_dof_frictionloss",
        "bind_mocap_pose",
    ),
)
def test_unimplemented_backends_fail_explicitly(name: str) -> None:
    backend = FakeBackend(num_envs=2, num_actuators=1)
    with pytest.raises(NotImplementedError):
        getattr(backend, name)(*(("root",) if name == "bind_mocap_pose" else ()))


@pytest.mark.parametrize("adapter", ("mujoco", "motrix", "genesis"))
@pytest.mark.parametrize(
    "field", ("geom_size", "geom_solref", "geom_solimp", "dof_damping", "dof_frictionloss")
)
def test_model_file_adapter_rejects_new_payload_before_any_state_access(adapter, field) -> None:
    # Construction requires optional SDKs. Calling the unbound method on an
    # object with only the documented capability query proves the rejection
    # precedes every state/native-runtime access, without mocking an engine.
    import importlib

    class CapabilityOnly:
        def get_dr_capabilities(self):
            return DomainRandomizationCapabilities()

    module = importlib.import_module(f"unisim.backend.{adapter}.backend")
    class_name = {
        "mujoco": "MuJoCoBackend",
        "motrix": "MotrixBackend",
        "genesis": "GenesisBackend",
    }[adapter]
    backend_class = getattr(module, class_name)
    with pytest.raises(NotImplementedError, match=field):
        backend_class._host_set_state(
            CapabilityOnly(),
            np.array([0]),
            np.zeros((1, 1)),
            np.zeros((1, 1)),
            TensorResetRandomizationPayload(**{field: np.zeros((1, 1))}),
        )


def _binding():
    state = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32), (3, 1))
    writes = []

    def write(rows, poses):
        writes.append(rows.copy())
        state[rows] = poses

    return MocapPoseBinding("test", "root", 3, state[0], lambda: state, write), writes


@pytest.mark.parametrize(
    "rows,poses,error",
    (
        (np.array([0.5]), np.zeros((1, 7)), TypeError),
        (np.array([True]), np.zeros((1, 7)), TypeError),
        (np.array([0, 0]), np.zeros((2, 7)), ValueError),
        (np.array([-1]), np.zeros((1, 7)), IndexError),
        (np.array([3]), np.zeros((1, 7)), IndexError),
        (np.array([0]), np.zeros((1, 6)), ValueError),
        (np.array([0]), np.zeros((1, 7), dtype=np.int32), TypeError),
        (np.array([0]), np.full((1, 7), np.nan), ValueError),
        (np.array([0]), np.zeros((1, 7)), ValueError),
    ),
)
def test_mocap_invalid_writes_do_not_call_adapter(rows, poses, error) -> None:
    binding, writes = _binding()
    before = binding.read()
    with pytest.raises(error):
        binding.write(rows, poses)
    assert not writes
    np.testing.assert_array_equal(binding.read(), before)


def test_mocap_sparse_write_default_snapshot_and_empty_ids() -> None:
    binding, writes = _binding()
    pose = binding.default_pose.copy()
    pose[:3] = [1, 2, 3]
    binding.write(np.array([2]), pose[None])
    np.testing.assert_array_equal(binding.read()[2], pose)
    np.testing.assert_array_equal(binding.read()[:2], np.tile(binding.default_pose, (2, 1)))
    binding.read()[:] = 8  # Detached read must not let consumers mutate physics.
    assert binding.read()[2, 0] == 1
    with pytest.raises(ValueError):
        binding.default_pose[0] = 2
    binding.write(np.array([], dtype=np.int32), np.zeros((0, 7), dtype=np.float32))
    assert len(writes) == 1
