from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("motrixsim")

from unisim import MotrixBackend, assert_backend_conformance
from unisim.scene import SceneCfg

MODEL = """<mujoco model='unisim-test'>
  <option timestep='0.01'/>
  <worldbody><body name='base'><joint name='slide' type='slide' axis='1 0 0'/>
    <geom type='box' size='0.05 0.05 0.05'/></body></worldbody>
  <actuator><motor joint='slide' ctrlrange='-1 1'/></actuator>
</mujoco>"""


@pytest.mark.parametrize("nsteps", [1, 4])
def test_link_kinematics_follow_integrated_slide(tmp_path: Path, nsteps: int) -> None:
    model_path = tmp_path / "slide.xml"
    model_path.write_text(MODEL)
    backend = MotrixBackend(SceneCfg(str(model_path)), num_envs=2, sim_dt=0.01)
    try:
        ids = backend.get_body_ids(["base"])
        backend._host_step(np.array([[1.0], [-1.0]], dtype=np.float32), nsteps)
        state = backend._host_get_state()
        assert np.all(np.abs(state["qpos"][:, 0]) > 0)
        np.testing.assert_allclose(backend._host_get_body_pos_w(ids)[:, 0, 0], state["qpos"][:, 0])
        np.testing.assert_allclose(
            backend._host_get_body_lin_vel_w(ids)[:, 0, 0], state["qvel"][:, 0]
        )
    finally:
        backend.close()


def test_world_force_stays_aligned_while_the_root_spins(tmp_path: Path) -> None:
    path = tmp_path / "spin.xml"
    path.write_text(
        """<mujoco><option gravity="0 0 0"/>
        <worldbody><body name="base"><freejoint/>
        <geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>"""
    )
    backend = MotrixBackend(SceneCfg(str(path)), num_envs=1, sim_dt=0.01)
    try:
        state = backend._host_get_state()
        velocity = np.zeros_like(state["qvel"])
        velocity[:, 5] = 20.0
        backend._host_set_state(np.array([0]), state["qpos"], velocity)
        backend._persistent_joint_f[:, 0] = 10.0
        backend._host_step(np.zeros((1, 0)), nsteps=4)
        np.testing.assert_allclose(
            backend._host_get_state()["qvel"][0, :3], [0.4, 0.0, 0.0], atol=1e-6
        )
    finally:
        backend.close()


def test_motrix_backend_contract(tmp_path: Path) -> None:
    model_path = tmp_path / "model.xml"
    model_path.write_text(MODEL)
    backend = MotrixBackend(SceneCfg(model_file=str(model_path)), num_envs=2, sim_dt=0.01)
    assert_backend_conformance(backend)
    assert backend.get_tensor_capabilities().packed_reset
    backend._host_step(np.zeros((2, 1)))
    state = backend._host_get_state()
    widths = backend.get_public_state_widths()
    assert state["qpos"].shape == (2, backend.model.num_dof_pos)
    assert state["qpos"].shape == (2, widths.nq)
    assert state["qvel"].shape == (2, widths.nv)


def test_selected_joint_damping_and_contact_overrides(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from unisim.dr.types import TensorResetRandomizationPayload

    model_path = tmp_path / "slide.xml"
    model_path.write_text(MODEL)
    backend = MotrixBackend(SceneCfg(str(model_path)), num_envs=3, sim_dt=0.01)
    try:
        fields = {
            "dof_damping": torch.tensor([[0.4], [0.7]]),
            "geom_solref": torch.tensor([[[0.04, 0.7]], [[0.05, 0.8]]]),
            "geom_solimp": torch.tensor([[[0.6, 0.9, 0.002, 0.4, 2.0]]]).repeat(2, 1, 1),
        }
        assert fields.keys() <= backend.get_tensor_capabilities().packed_reset_fields
        before = {term: backend.get_reset_term_default(term) for term in fields}
        state = backend._host_get_state()
        rows = np.array([0, 2])
        qpos, qvel = state["qpos"][rows], state["qvel"][rows]
        payload = TensorResetRandomizationPayload(**fields)
        backend._host_set_state(rows, qpos, qvel, payload)
        for term, values in fields.items():
            live = backend.get_reset_term_default(term)
            np.testing.assert_allclose(live[rows], values.numpy())
            np.testing.assert_array_equal(live[1], before[term][1])
        fields["geom_solimp"][0, 0, 2] = -1
        with pytest.raises(ValueError, match="geom_solimp"):
            backend._host_set_state(rows, qpos + 1, qvel, payload)
        np.testing.assert_array_equal(backend._host_get_state()["qpos"][rows], qpos)
        backend._host_set_state(rows, qpos, qvel)
        for term, baseline in before.items():
            np.testing.assert_allclose(backend.get_reset_term_default(term), baseline)
    finally:
        backend.close()


def test_non_portable_body_torque_supported(tmp_path: Path) -> None:
    model_path = tmp_path / "model.xml"
    model_path.write_text(MODEL)
    backend = MotrixBackend(SceneCfg(model_file=str(model_path)), num_envs=2, sim_dt=0.01)
    try:
        capabilities = backend.get_dr_capabilities()
        assert "body_torque" in capabilities.supported_interval_terms
        zero = np.zeros((2, 1, 3), dtype=np.float32)
        torque = np.zeros((2, 1, 3), dtype=np.float32)
        torque[:, 0, 1] = (0.5, -0.25)
        backend.apply_body_force(np.asarray([0]), zero, torque=torque)
        # Re-applying the identical torque restages the absolute target (motrixsim
        # consumes staged wrenches on the next step) and stays accepted.
        backend.apply_body_force(np.asarray([0]), zero, torque=torque)
        with pytest.raises(ValueError, match="body torque must have shape"):
            backend.apply_body_force(np.asarray([0]), zero, torque=np.zeros((2, 2, 3)))
        backend._host_reset()
        # After a reset the applied-torque baseline is cleared; a zero torque write
        # stages an explicit zero without faulting.
        backend.apply_body_force(np.asarray([0]), zero, torque=zero)
    finally:
        backend.close()


def test_non_portable_constant_body_force_persists_across_steps(tmp_path: Path) -> None:
    """Restaging an identical force must keep accelerating (motrixsim consumes
    staged wrenches per step, so absolute restaging is required; see the
    delta-accounting regression where a constant force lasted a single step)."""
    model_path = tmp_path / "model.xml"
    model_path.write_text(MODEL)
    backend = MotrixBackend(SceneCfg(model_file=str(model_path)), num_envs=2, sim_dt=0.01)
    try:
        # Slider box: default density gives a 1 kg body; 10 N along x at dt=0.01
        # adds 0.1 m/s per affected step. The fixed-base native state contains
        # only the slide velocity at index 0.
        force = np.zeros((2, 1, 3), dtype=np.float64)
        force[:, 0, 0] = 10.0
        zero = np.zeros((2, 1, 3), dtype=np.float64)
        controls = np.zeros((2, 1), dtype=np.float64)
        for expected_step in (1, 2, 3):
            backend.apply_body_force(np.asarray([0]), force)
            backend._host_step(controls)
            qvel = backend._host_get_state()["qvel"]
            np.testing.assert_allclose(qvel[:, 0], 0.1 * expected_step, atol=1e-4)
        # Dropping the target to zero must not kick the body backwards.
        backend.apply_body_force(np.asarray([0]), zero)
        backend._host_step(controls)
        qvel = backend._host_get_state()["qvel"]
        np.testing.assert_allclose(qvel[:, 0], 0.3, atol=1e-4)
    finally:
        backend.close()
