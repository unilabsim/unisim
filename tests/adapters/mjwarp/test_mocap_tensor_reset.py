"""Real-CUDA mocap defaults and public writes across MJWarp tensor resets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unisim import MjwarpBackend
from unisim.scene import SceneCfg

pytest.importorskip("mujoco_warp")
warp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

MOCAP_COUNT = 16
NUM_ENVS = 4
MOCAP_BODIES = "\n".join(
    f"<body name='obstacle_{index}' mocap='true' "
    f"pos='{index + 1} {-0.25 * index} {0.125 * index}' "
    f"quat='{np.sqrt(0.5) if index % 2 == 0 else 1.0} 0 0 "
    f"{np.sqrt(0.5) if index % 2 == 0 else 0.0}'>"
    "<geom type='sphere' size='0.02'/></body>"
    for index in range(MOCAP_COUNT)
)
MODEL = f"""<mujoco model='unisim-test-mjwarp-mocap-tensor-reset'>
  <option timestep='0.01' gravity='0 0 0'/>
  <worldbody>
    <body name='base'><joint name='slide' type='slide' axis='1 0 0'/>
      <geom type='box' size='0.05 0.05 0.05'/></body>
    {MOCAP_BODIES}
  </worldbody>
  <sensor>
    <framepos name='obstacle_0_pos' objtype='body' objname='obstacle_0'/>
    <framepos name='obstacle_15_pos' objtype='body' objname='obstacle_15'/>
  </sensor>
</mujoco>"""


@pytest.fixture
def backend(tmp_path: Path):
    warp.init()
    if not torch.cuda.is_available() or not bool(warp.get_device().is_cuda):
        pytest.skip("mjwarp mocap tensor reset tests require CUDA")
    source = tmp_path / "mocap.xml"
    source.write_text(MODEL)
    instance = MjwarpBackend(SceneCfg(model_file=str(source)), NUM_ENVS, 0.01)
    yield instance
    instance.close()


def _custom_poses(backend: MjwarpBackend, body_name: str, offset: float) -> np.ndarray:
    binding = backend.bind_mocap_pose(body_name)
    poses = np.tile(binding.default_pose, (NUM_ENVS, 1))
    poses[:, 0] += offset + np.arange(NUM_ENVS, dtype=np.float32)
    poses[:, 1] -= 2 * offset
    return poses


def _write_all(backend: MjwarpBackend, body_name: str, offset: float) -> None:
    backend.bind_mocap_pose(body_name).write(
        np.arange(NUM_ENVS, dtype=np.intp), _custom_poses(backend, body_name, offset)
    )


def _reset_state(backend: MjwarpBackend, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    count = int(rows.shape[0])
    qpos = torch.as_tensor(
        np.tile(backend.get_default_qpos(), (count, 1)), dtype=torch.float32, device="cuda"
    )
    qvel = torch.as_tensor(
        np.tile(backend.get_init_qvel(), (count, 1)), dtype=torch.float32, device="cuda"
    )
    return qpos, qvel


def _expected_defaults(
    backend: MjwarpBackend,
    before: tuple[np.ndarray, np.ndarray],
    selected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    expected_pos, expected_quat = before[0].copy(), before[1].copy()
    expected_pos[selected] = backend._default_mocap_pos
    expected_quat[selected] = backend._default_mocap_quat
    return expected_pos, expected_quat


def _assert_poses(
    backend: MjwarpBackend, expected: tuple[np.ndarray, np.ndarray]
) -> None:
    np.testing.assert_array_equal(backend._device_data.mocap_pos.numpy(), expected[0])
    np.testing.assert_array_equal(backend._device_data.mocap_quat.numpy(), expected[1])
    for index in (0, MOCAP_COUNT - 1):
        pose = backend.bind_mocap_pose(f"obstacle_{index}").read()
        np.testing.assert_array_equal(pose[:, :3], expected[0][:, index])
        np.testing.assert_array_equal(pose[:, 3:], expected[1][:, index])
    for index in (0, MOCAP_COUNT - 1):
        sensor = backend._host_read_sensor(f"obstacle_{index}_pos")
        np.testing.assert_allclose(sensor, expected[0][:, index], atol=1e-6)


def test_selected_tensor_reset_restores_mocap_defaults_and_host_cache(backend) -> None:
    _write_all(backend, "obstacle_0", 10)
    _write_all(backend, "obstacle_15", 20)
    before = (backend._device_data.mocap_pos.numpy(), backend._device_data.mocap_quat.numpy())
    rows = torch.tensor([2, 0], dtype=torch.int64, device="cuda")
    qpos, qvel = _reset_state(backend, rows)

    backend.set_state_tensor(rows, qpos, qvel)

    expected = _expected_defaults(backend, before, np.array([0, 2]))
    _assert_poses(backend, expected)


def test_masked_tensor_reset_restores_only_true_rows_and_publishes_forward(backend) -> None:
    _write_all(backend, "obstacle_0", 30)
    _write_all(backend, "obstacle_15", 40)
    before = (backend._device_data.mocap_pos.numpy(), backend._device_data.mocap_quat.numpy())
    mask = torch.tensor([True, False, True, False], dtype=torch.bool, device="cuda")
    rows = torch.arange(NUM_ENVS, dtype=torch.int64, device="cuda")
    qpos, qvel = _reset_state(backend, rows)

    backend.set_state_tensor_mask(mask, qpos, qvel, full_refresh=False)

    expected = _expected_defaults(backend, before, np.array([0, 2]))
    _assert_poses(backend, expected)


def test_masked_mocap_write_updates_only_true_rows_and_flushes_once(backend) -> None:
    before = (backend._device_data.mocap_pos.numpy(), backend._device_data.mocap_quat.numpy())
    mask = torch.tensor([False, True, False, True], dtype=torch.bool, device="cuda")
    poses_np = _custom_poses(backend, "obstacle_0", 45)
    poses = torch.as_tensor(poses_np, dtype=torch.float32, device="cuda")

    backend.set_mocap_pose_tensor_mask("obstacle_0", mask, poses)
    backend.flush_mocap_tensor_scatter()

    expected = (before[0].copy(), before[1].copy())
    selected = np.array([1, 3])
    expected[0][selected, 0] = poses_np[selected, :3]
    expected[1][selected, 0] = poses_np[selected, 3:]
    _assert_poses(backend, expected)


def test_host_mocap_binding_after_tensor_reset_cannot_restore_stale_rows(backend) -> None:
    _write_all(backend, "obstacle_0", 50)
    _write_all(backend, "obstacle_1", 60)
    rows = torch.tensor([1], dtype=torch.int64, device="cuda")
    qpos, qvel = _reset_state(backend, rows)
    backend.set_state_tensor(rows, qpos, qvel)
    expected = _expected_defaults(
        backend,
        (backend._mocap_pos.copy(), backend._mocap_quat.copy()),
        np.array([1]),
    )

    new_pose = _custom_poses(backend, "obstacle_0", 70)[1:2]
    backend.bind_mocap_pose("obstacle_0").write(np.array([1]), new_pose)
    expected[0][1, 0] = new_pose[0, :3]
    expected[1][1, 0] = new_pose[0, 3:]
    other_pose = _custom_poses(backend, "obstacle_1", 80)[3:4]
    backend.bind_mocap_pose("obstacle_1").write(np.array([3]), other_pose)
    expected[0][3, 1] = other_pose[0, :3]
    expected[1][3, 1] = other_pose[0, 3:]

    _assert_poses(backend, expected)


def test_packed_reset_with_sixteen_mocap_bodies_preserves_staged_public_writes(backend) -> None:
    _write_all(backend, "obstacle_0", 90)
    _write_all(backend, "obstacle_15", 100)
    before = (backend._device_data.mocap_pos.numpy(), backend._device_data.mocap_quat.numpy())
    transaction = backend.bind_packed_reset()
    staged: dict[int, tuple[int, np.ndarray]] = {}
    for index in range(MOCAP_COUNT):
        body_name = f"obstacle_{index}"
        row = index % NUM_ENVS
        poses = _custom_poses(backend, body_name, 110 + index)
        transaction.write_mocap_pose(
            body_name,
            torch.tensor([row], dtype=torch.int64, device="cuda"),
            torch.as_tensor(poses[row : row + 1], dtype=torch.float32, device="cuda"),
        )
        staged[index] = (row, poses[row])
    rows = torch.tensor([0, 2], dtype=torch.int64, device="cuda")
    qpos, qvel = _reset_state(backend, rows)

    transaction.commit_state(rows, qpos, qvel)

    expected = _expected_defaults(backend, before, np.array([0, 2]))
    for index, (row, pose) in staged.items():
        expected[0][row, index] = pose[:3]
        expected[1][row, index] = pose[3:]
    _assert_poses(backend, expected)
