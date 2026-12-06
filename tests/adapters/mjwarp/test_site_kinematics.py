"""CPU contract coverage for MJWarp's device tensor site kinematics."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytest.importorskip("warp")

from unisim import MjwarpBackend  # noqa: E402
from unisim.scene import SceneCfg  # noqa: E402

MODEL = """<mujoco model="site-kinematics">
  <worldbody>
    <body name="arm">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <body name="slider" pos="1 0 0">
        <joint name="slide" type="slide" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <site name="tip" pos="1 0 0"/>
      </body>
    </body>
    <body name="mocap_target" mocap="true">
      <site name="mocap_site" pos="0.25 0 0"/>
    </body>
  </worldbody>
</mujoco>"""


def _backend(qpos_rows: tuple[tuple[float, ...], ...]) -> MjwarpBackend:
    model = mujoco.MjModel.from_xml_string(MODEL)
    data_rows = []
    for qpos in qpos_rows:
        data = mujoco.MjData(model)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        data_rows.append(data)

    backend = object.__new__(MjwarpBackend)
    backend._num_envs = len(data_rows)
    backend._nv = model.nv
    backend._mujoco = mujoco
    backend._cpu_model = model
    backend._site_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        for name in ("tip", "mocap_site")
    }
    backend._site_index_cache = {}
    backend._tensor_kinematics_bound = False
    backend._require_entity_healthy = lambda: None
    backend._publish_site_pose_state = lambda: None
    backend._stable_views = {
        "qpos": torch.as_tensor(
            np.stack([data.qpos.copy() for data in data_rows]), dtype=torch.float32
        ),
        "site_xpos": torch.as_tensor(
            np.stack([data.site_xpos.copy() for data in data_rows]), dtype=torch.float32
        ),
        "site_xquat": torch.as_tensor(
            np.stack([data.site_xquat.copy() for data in data_rows]),
            dtype=torch.float32,
        ),
        "xanchor": torch.as_tensor(
            np.stack([data.xanchor.copy() for data in data_rows]), dtype=torch.float32
        ),
        "xaxis": torch.as_tensor(
            np.stack([data.xaxis.copy() for data in data_rows]), dtype=torch.float32
        ),
        "mocap_pos": torch.as_tensor(
            np.stack([data.mocap_pos.copy() for data in data_rows]), dtype=torch.float32
        ),
        "mocap_quat": torch.as_tensor(
            np.stack([data.mocap_quat.copy() for data in data_rows]), dtype=torch.float32
        ),
    }
    backend._stable_tensor_field_view = lambda name: backend._stable_views[name]
    return backend


def test_site_pose_tensor_returns_selected_device_site_poses() -> None:
    backend = _backend(((0.0, 0.0), (np.pi / 2, 0.0)))

    result = backend.get_site_pose_tensor(("tip", "mocap_site"))

    assert result.site_names == ("tip", "mocap_site")
    assert result.pos_w.device == backend._stable_views["qpos"].device
    assert result.pos_w.shape == (2, 2, 3)
    np.testing.assert_allclose(result.pos_w[0, 0].numpy(), (2.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(result.pos_w[1, 0].numpy(), (0.0, 2.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(result.quat_w[0, 0].numpy(), (1.0, 0.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(
        result.quat_w[1, 0].numpy(),
        (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)),
        atol=1e-6,
    )


def test_site_pose_tensor_reads_cuda_quaternion_fields(tmp_path) -> None:
    warp = pytest.importorskip("warp")
    warp.init()
    if not torch.cuda.is_available() or not bool(warp.get_device().is_cuda):
        pytest.skip("MJWarp site pose runtime coverage requires an active CUDA device")

    model_file = tmp_path / "site-kinematics.xml"
    model_file.write_text(MODEL, encoding="utf-8")
    backend = MjwarpBackend(SceneCfg(model_file=str(model_file)), num_envs=1, sim_dt=0.01)
    try:
        result = backend.get_site_pose_tensor(("tip", "mocap_site"))

        assert result.pos_w.device.type == "cuda"
        assert result.quat_w.device.type == "cuda"
        torch.testing.assert_close(
            result.pos_w[:, 0],
            torch.tensor(((2.0, 0.0, 0.0),), device=result.pos_w.device),
            atol=1e-5,
            rtol=0.0,
        )
        torch.testing.assert_close(
            result.pos_w[:, 1],
            torch.tensor(((0.25, 0.0, 0.0),), device=result.pos_w.device),
            atol=1e-5,
            rtol=0.0,
        )
        torch.testing.assert_close(
            result.quat_w[:, 0],
            torch.tensor(((1.0, 0.0, 0.0, 0.0),), device=result.quat_w.device),
            atol=1e-5,
            rtol=0.0,
        )
        torch.testing.assert_close(
            result.quat_w[:, 1],
            torch.tensor(((1.0, 0.0, 0.0, 0.0),), device=result.quat_w.device),
            atol=1e-5,
            rtol=0.0,
        )
    finally:
        backend.close()


def test_site_jacobian_tensor_lazily_binds_metadata_and_preserves_dof_order() -> None:
    backend = _backend(((0.0, 0.0), (0.0, 0.0)))
    assert not backend._tensor_kinematics_bound

    result = backend.get_site_jacobian_tensor("tip", (1, 0))

    assert backend._tensor_kinematics_bound
    assert result.dof_indices == (1, 0)
    expected = np.asarray(((0.0, 0.0), (1.0, 2.0), (0.0, 0.0)), dtype=np.float32)
    np.testing.assert_allclose(result.jacp[0].numpy(), expected, atol=1e-6)
    np.testing.assert_allclose(result.jacr[0, :, 0].numpy(), (0.0, 0.0, 0.0), atol=1e-6)
    np.testing.assert_allclose(result.jacr[0, :, 1].numpy(), (0.0, 0.0, 1.0), atol=1e-6)


def test_candidate_state_site_kinematics_handles_mocap_without_committing() -> None:
    backend = _backend(((0.0, 0.0), (0.0, 0.0)))
    candidate = torch.tensor(((np.pi / 2, 0.2), (0.4, -0.3)), dtype=torch.float32)
    env_indices = torch.tensor((1, 0), dtype=torch.int64)

    result = backend.get_site_kinematics_for_state_tensor("tip", env_indices, candidate, (0, 1))

    assert backend._tensor_kinematics_bound
    expected_positions = []
    expected_jacp = []
    expected_jacr = []
    for theta, slide in candidate.tolist():
        cosine, sine = np.cos(theta), np.sin(theta)
        position = np.asarray((2 * cosine - slide * sine, 2 * sine + slide * cosine, 0.0))
        expected_positions.append(position)
        expected_jacp.append(
            np.asarray(
                ((-position[1], -sine), (position[0], cosine), (0.0, 0.0)),
                dtype=np.float32,
            )
        )
        expected_jacr.append(np.asarray(((0.0, 0.0), (0.0, 0.0), (1.0, 0.0)), dtype=np.float32))
    np.testing.assert_allclose(result.pos_w.numpy(), expected_positions, atol=1e-6)
    np.testing.assert_allclose(result.jacp.numpy(), expected_jacp, atol=1e-6)
    np.testing.assert_allclose(result.jacr.numpy(), expected_jacr, atol=1e-6)
    np.testing.assert_allclose(
        backend._stable_views["qpos"].numpy(), np.zeros((2, 2), dtype=np.float32)
    )

    mocap_poses = torch.tensor(
        ((1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0), (4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0)),
        dtype=torch.float32,
    )
    mocap_result = backend.get_site_kinematics_for_state_tensor(
        "mocap_site",
        env_indices,
        candidate,
        (),
        mocap_poses={"mocap_target": mocap_poses},
    )
    np.testing.assert_allclose(
        mocap_result.pos_w.numpy(), ((1.25, 2.0, 3.0), (4.25, 5.0, 6.0)), atol=1e-6
    )
