"""MuJoCo adapter exports complete ordered body-pair contact batches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mjbatch")
pytest.importorskip("torch")

from unisim import MuJoCoBackend
from unisim.scene import SceneCfg

_MODEL = """
<mujoco model='mujoco-body-pair-contact'>
  <option timestep='0.005' iterations='50'/>
  <worldbody>
    <body name='ground'><geom name='ground_geom' type='plane' size='2 2 .1'/></body>
    <body name='box' pos='0 0 .025'>
      <freejoint name='root'/>
      <geom name='box_geom' type='box' size='.05 .04 .03' mass='1' friction='1 0.01 0.001'/>
    </body>
  </worldbody>
  <sensor>
    <contact name='box_ground' body1='box' body2='ground'
             data='found force dist pos normal tangent' num='8' reduce='none'/>
    <contact name='ground_box' body1='ground' body2='box'
             data='found force dist pos normal tangent' num='8' reduce='none'/>
  </sensor>
</mujoco>
"""


def _backend(tmp_path: Path, model: str = _MODEL, num_envs: int = 1) -> MuJoCoBackend:
    model_path = tmp_path / "body-pair.xml"
    model_path.write_text(model, encoding="utf-8")
    backend = MuJoCoBackend(
        SceneCfg(model_file=str(model_path)),
        num_envs=num_envs,
        sim_dt=0.005,
        base_name="box",
    )
    backend.materialize()
    backend._host_step(np.zeros((num_envs, 0)), nsteps=4)
    return backend


def test_mujoco_body_pair_batch_aggregates_multicontact_and_order(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    try:
        batch = backend.bind_body_pair_contact_views(("box_ground", "ground_box"))
        assert batch.sensor_names == ("box_ground", "ground_box")
        assert bool(batch.active[0, 0])
        assert int(batch.count[0, 0]) > 1
        np.testing.assert_array_equal(batch.active[:, 0], batch.active[:, 1])
        np.testing.assert_array_equal(batch.count[:, 0], batch.count[:, 1])
        np.testing.assert_allclose(batch.force_w[0, 0], -batch.force_w[0, 1], atol=1e-5)
        np.testing.assert_allclose(batch.force_w[0, 0, 2], 9.81, atol=1.0)
        assert abs(float(batch.position_w[0, 0, 2])) < 0.01
        assert np.isfinite(batch.position_w.numpy()).all()
    finally:
        backend.close()


def test_mujoco_body_pair_capacity_overflow_fails_closed(tmp_path: Path) -> None:
    model = _MODEL.replace("num='8'", "num='1'")
    backend = _backend(tmp_path, model)
    try:
        with pytest.raises(RuntimeError, match="exceeding its configured num=1"):
            backend.bind_body_pair_contact_views(("box_ground",))
    finally:
        backend.close()


def test_mujoco_body_pair_reset_clears_only_selected_rows(tmp_path: Path) -> None:
    backend = _backend(tmp_path, num_envs=2)
    try:
        batch = backend.bind_body_pair_contact_views(("box_ground",))
        assert batch.active[:, 0].all()
        assert (batch.count[:, 0] > 1).all()
        previous_position = batch.position_w[1, 0].clone()
        previous_force = batch.force_w[1, 0].clone()
        backend._host_reset(np.asarray((0,), dtype=np.int32))
        assert not bool(batch.active[0, 0])
        assert int(batch.count[0, 0]) == 0
        np.testing.assert_array_equal(batch.position_w[0, 0], np.zeros(3))
        np.testing.assert_array_equal(batch.force_w[0, 0], np.zeros(3))
        np.testing.assert_array_equal(batch.active[1], [True])
        np.testing.assert_array_equal(batch.position_w[1, 0], previous_position)
        np.testing.assert_array_equal(batch.force_w[1, 0], previous_force)
    finally:
        backend.close()
