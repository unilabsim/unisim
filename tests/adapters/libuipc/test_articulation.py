"""Real libuipc ABD tree, selected state, limits, and coupled FEM contact."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unisim.backend.libuipc.articulation import Articulation
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity

_GRIPPER = """
<mujoco><option gravity="0 0 0" timestep="0.005"/>
  <worldbody>
    <body name="mount"><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <body name="carriage" pos="0 0 .06">
        <inertial pos="0 0 0" mass=".15" diaginertia=".0002 .0002 .0002"/>
        <joint name="lift" type="slide" axis="0 0 1" range="0 .15"/>
        <body name="left" pos="-.075 0 0">
          <joint name="left_slide" type="slide" axis="1 0 0" range="0 .055"/>
          <geom type="box" size=".015 .04 .04" mass=".08" friction="1 .01 .001"/>
        </body>
        <body name="right" pos=".075 0 0">
          <joint name="right_slide" type="slide" axis="-1 0 0" range="0 .055"/>
          <geom type="box" size=".015 .04 .04" mass=".08" friction="1 .01 .001"/>
        </body>
      </body>
    </body>
    <body name="floor"><geom type="box" size="1 1 .025" pos="0 0 -.225"/></body>
  </worldbody>
</mujoco>
"""

_HINGE = """
<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep="0.005"/>
  <worldbody>
    <body name="mount"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
      <body name="link" pos=".2 0 0" quat=".9238795 0 0 .3826834">
        <joint name="hinge" type="hinge" axis="0 0 1" pos=".02 0 0" range="-.6 .6"/>
        <geom type="box" pos=".05 0 0" size=".05 .01 .01" mass=".1"
              contype="0" conaffinity="0"/>
        <body name="fixed_child" pos=".12 0 0">
          <inertial pos="0 0 0" mass=".05" diaginertia=".0001 .0001 .0001"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def runtime():
    sdk = pytest.importorskip("uipc")
    mujoco = pytest.importorskip("mujoco")
    try:
        get_device_identity(0)
    except CudaIpcError as exc:
        pytest.skip(f"libuipc CUDA runtime requires an available GPU: {exc}")
    return sdk, mujoco


def _scene(sdk):
    config = sdk.Scene.default_config()
    config["dt"] = 0.005
    config["gravity"] = [[0.0], [0.0], [0.0]]
    return sdk.Scene(config)


def _engine(sdk, scene, articulation, tmp_path: Path):
    engine = sdk.Engine("cuda", str(tmp_path))
    world = sdk.World(engine)
    world.init(scene)
    assert world.is_valid()
    articulation.bind(world)
    return engine, world


def _advance(engine, world, steps):
    for _ in range(steps):
        world.advance()
        assert world.is_valid() and engine.frame_stats()["converged"]


def test_multibody_gripper_and_fem_contact_feedback(runtime, tmp_path):
    sdk, mujoco = runtime
    model = mujoco.MjModel.from_xml_string(_GRIPPER)
    articulation = Articulation(sdk, mujoco, model, 2)
    scene = _scene(sdk)
    groups = scene.subscene_tabular()
    vertices = np.array([[-0.03, -0.03, 0.01], [0.03, -0.03, 0.01], [0, 0.03, 0.01], [0, 0, 0.07]])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int32)
    for row in range(2):
        group = groups.create(f"env_{row}")
        articulation.add_world(scene, group, row)
        # Both grippers overlap in native world coordinates but cannot collide
        # with other environments. Only the first FEM lies between its pads.
        mesh = sdk.geometry.tetmesh(vertices + [0, 0.4 * row, 0], elements)
        sdk.geometry.label_surface(mesh)
        sdk.geometry.label_triangle_orient(mesh)
        sdk.constitution.StableNeoHookean().apply_to(
            mesh, sdk.constitution.ElasticModuli.youngs_poisson(1e4, 0.3), 500.0
        )
        group.apply_to(mesh)
        scene.objects().create(f"soft_{row}").geometries().create(mesh)
    engine, world = _engine(sdk, scene, articulation, tmp_path)
    articulation.set_state(
        np.array([1]), np.array([[0.01, 0.005, 0.008]]), np.array([[0.02, 0.03, 0.04]])
    )
    qpos, qvel = articulation.get_state()
    np.testing.assert_allclose(qpos, [[0, 0, 0], [0.01, 0.005, 0.008]], atol=1e-8)
    np.testing.assert_allclose(qvel, [[0, 0, 0], [0.02, 0.03, 0.04]], atol=1e-8)
    articulation.set_state(np.array([1]), np.zeros((1, 3)), np.zeros((1, 3)))
    fem = world.features().find(sdk.core.FiniteElementStateAccessorFeature)
    state = fem.create_geometry()
    positions = sdk.view(state.vertices().create(sdk.builtin.position, np.zeros(3))).reshape(-1, 3)
    fem.copy_to(state)
    start = positions.copy()
    articulation.set_effort(np.array([[0, 0.8, 0.8], [0, 0.8, 0.8]]))
    _advance(engine, world, 25)
    fem.copy_to(state)
    qpos, _ = articulation.get_state()
    assert (qpos[0, 1:] > 0.01).all()
    assert (qpos[1, 1:] - qpos[0, 1:] > 0.01).all()
    np.testing.assert_allclose(qpos[1, 1:], 0.055, atol=5e-4)
    assert np.linalg.norm(positions[:4] - start[:4]) > 1e-3
    np.testing.assert_allclose(positions[4:], start[4:], atol=1e-6)


def test_hinge_fixed_child_reset_and_limit(runtime, tmp_path):
    sdk, mujoco = runtime
    model = mujoco.MjModel.from_xml_string(_HINGE)
    articulation = Articulation(sdk, mujoco, model, 2)
    scene = _scene(sdk)
    for row in range(2):
        articulation.add_world(scene, scene.subscene_tabular().create(f"env_{row}"), row)
    engine, world = _engine(sdk, scene, articulation, tmp_path)
    articulation.set_state(np.array([1]), np.array([[0.2]]), np.array([[0.4]]))
    qpos, qvel = articulation.get_state()
    np.testing.assert_allclose(qpos, [[0.0], [0.2]], atol=1e-8)
    np.testing.assert_allclose(qvel, [[0.0], [0.4]], atol=1e-8)
    reference = mujoco.MjData(model)
    reference.qpos[:] = 0.2
    reference.qvel[:] = 0.4
    mujoco.mj_forward(model, reference)
    transforms, derivatives = articulation.get_body_state()
    np.testing.assert_allclose(transforms[1, :, :3, 3], reference.xpos, atol=1e-8)
    np.testing.assert_allclose(
        transforms[1, :, :3, :3], reference.xmat.reshape(-1, 3, 3), atol=1e-8
    )
    articulation.set_state(np.array([1]), np.zeros((1, 1)), np.zeros((1, 1)))
    articulation.set_effort(np.array([[0.0], [0.08]]))
    _advance(engine, world, 45)
    final_pos, final_vel = articulation.get_state()
    np.testing.assert_allclose(final_pos, [[0.0], [0.6]], atol=1e-3)
    np.testing.assert_allclose(final_vel, 0.0, atol=1e-2)

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA-enabled Torch is required for device matrix readback")
    device_pos, device_vel = articulation.get_state_tensor("cuda:0")
    np.testing.assert_allclose(device_pos.cpu(), final_pos, atol=1e-6)
    np.testing.assert_allclose(device_vel.cpu(), final_vel, atol=1e-6)
    device_transforms, device_derivatives = articulation.get_body_state_tensor("cuda:0")
    transforms, derivatives = articulation.get_body_state()
    np.testing.assert_allclose(device_transforms.cpu(), transforms, atol=1e-9)
    np.testing.assert_allclose(device_derivatives.cpu(), derivatives, atol=1e-9)


def test_hinge_projection_crosses_rest_branch_cut() -> None:
    sdk = pytest.importorskip("uipc")
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_HINGE.replace("-.6 .6", "-.02 3.8"))
    articulation = Articulation(sdk, mujoco, model, 4)
    qpos = np.array([[0.0], [3.12], [3.25], [3.8]])
    qvel = np.full_like(qpos, 0.25)
    matrices, derivatives = articulation._forward(qpos, qvel)
    positions, velocities = articulation._project(
        matrices, derivatives, np, articulation._projection_tables()
    )
    np.testing.assert_allclose(positions, qpos, atol=1e-10)
    np.testing.assert_allclose(velocities, qvel, atol=1e-10)
    model.jnt_range[0] = [-np.pi, np.pi]
    with pytest.raises(NotImplementedError, match="shorter than one turn"):
        Articulation(sdk, mujoco, model, 4)


def test_coupled_materializer_rejects_multijoint_bodies(runtime):
    sdk, mujoco = runtime
    source = """
    <mujoco><worldbody><body><joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 1 0"/><geom size="0.1"/></body></worldbody></mujoco>
    """
    with pytest.raises(NotImplementedError, match="single-joint tree"):
        Articulation(sdk, mujoco, mujoco.MjModel.from_xml_string(source), 1)
