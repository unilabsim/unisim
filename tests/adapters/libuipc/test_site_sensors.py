"""SDK-free checks of the libuipc sensor boundary: framepos sites pass, others fail."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.backend.base import TensorIOSpec
from unisim.backend.libuipc.backend import LibuipcBackend
from unisim.backend.libuipc.tensor import LibuipcHostBridgeTransferPlan
from unisim.backend.mjcf_sites import world_site_positions
from unisim.scene import SceneCfg

mujoco = pytest.importorskip("mujoco")

_ARM_WITH_SITES = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <joint name="slide" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.05 0.05 0.05"/>
      <site name="pinch" pos="0.01 0.02 0.03"/>
      <body name="tip" pos="0 0 0.1">
        <geom type="sphere" size="0.02"/>
        <site name="tap" pos="0 0 -0.02"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <framepos name="pinch_pos" objtype="site" objname="pinch"/>
    <framepos name="tap_pos" objtype="site" objname="tap"/>
  </sensor>
</mujoco>
"""


def test_framepos_sites_map_to_owning_body_and_offset() -> None:
    model = mujoco.MjModel.from_xml_string(_ARM_WITH_SITES)
    sites = world_site_positions(mujoco, model)
    assert set(sites) == {"pinch_pos", "tap_pos"}
    base, tip = model.body("base").id, model.body("tip").id
    assert sites["pinch_pos"][0] == base
    np.testing.assert_allclose(sites["pinch_pos"][1], [0.01, 0.02, 0.03])
    assert sites["tap_pos"][0] == tip
    np.testing.assert_allclose(sites["tap_pos"][1], [0.0, 0.0, -0.02])


def test_no_sensors_yields_an_empty_mapping() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    assert world_site_positions(mujoco, model) == {}


def test_other_sensor_kinds_fail_closed_with_name_and_kind() -> None:
    xml = _ARM_WITH_SITES.replace(
        '<framepos name="tap_pos" objtype="site" objname="tap"/>',
        '<framequat name="tap_pos" objtype="site" objname="tap"/>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(NotImplementedError, match="tap_pos.*FRAMEQUAT"):
        world_site_positions(mujoco, model)
    partial = world_site_positions(mujoco, model, include_sites=True, require_all=False)
    assert set(partial) == {"pinch", "tap", "pinch_pos"}


def test_site_and_sensor_must_resolve_to_same_binding_if_sharing_a_name() -> None:
    xml = _ARM_WITH_SITES.replace('name="tap_pos"', 'name="pinch"')
    model = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(ValueError, match="Conflicting.*pinch"):
        world_site_positions(mujoco, model, include_sites=True)


def test_body_and_site_sensors_republish_from_one_transform_snapshot() -> None:
    torch = pytest.importorskip("torch")
    model = mujoco.MjModel.from_xml_string(_ARM_WITH_SITES)
    backend = object.__new__(LibuipcBackend)
    backend._torch = torch
    backend._device = torch.device("cpu")
    backend._closed = False
    backend._faulted = False
    backend._num_envs = 2
    backend._model = model
    backend._site_sensors = world_site_positions(mujoco, model)
    backend._body_ids = {"base": model.body("base").id, "tip": model.body("tip").id}
    backend._bind_spatial_sensors()
    transforms = torch.eye(4, dtype=torch.float64).repeat(2, model.nbody, 1, 1)
    backend._publish_spatial_sensors(transforms)
    body = backend.get_sensor_view("track_pos_w_base")
    site = backend.get_sensor_view("pinch_pos")
    backend._qpos = backend._qvel = backend._ctrl = torch.zeros(2, 1)
    backend._stats = dict(
        d2d_count=0, d2d_bytes=0, d2h_count=0, d2h_bytes=0, synchronization_count=0
    )
    backend._device_io = None
    plan = LibuipcHostBridgeTransferPlan(
        backend,
        TensorIOSpec(
            state_fields=("qpos", "qvel"),
            sensor_names=("track_pos_w_base", "pinch_pos"),
            device="cpu",
        ),
    )
    transforms[1, model.body("base").id, :3, 3] = torch.tensor([1, 2, 3])
    transforms[1, model.body("base").id, :2, :2] = torch.tensor([[0, -1], [1, 0]])
    backend._publish_spatial_sensors(transforms)
    torch.testing.assert_close(body, torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]))
    torch.testing.assert_close(site, torch.tensor([[0.01, 0.02, 0.03], [0.98, 2.01, 3.03]]))
    assert backend.get_sensor_view("pinch_pos").data_ptr() == site.data_ptr()
    assert plan.read_state_sensors()["pinch_pos"] is site
    assert plan.read_selected_state_sensors()["track_pos_w_base"] is body
    snapshot = backend.get_state_views("qpos", "cpu")["qpos"]
    backend._qpos.fill_(2)
    assert plan.read_state_sensors()["qpos"] is backend._qpos
    assert snapshot.count_nonzero() == 0
    assert plan.transfer_stats["d2d_count"] == 1
    assert plan.transfer_stats["d2d_bytes"] == snapshot.numel() * snapshot.element_size()
    view = backend.bind_sensor_data(("track_pos_w_base", "pinch_pos"))
    np.testing.assert_allclose(view.read(), torch.cat((body, site), dim=1).numpy())
    assert plan.transfer_stats["d2h_count"] == 1
    assert plan.transfer_stats["d2h_bytes"] == (body.numel() + site.numel()) * body.element_size()
    with pytest.raises(ValueError, match="finite"):
        plan.write_control(torch.full_like(backend._ctrl, torch.nan))
    assert not backend._faulted
    assert torch.all(backend._ctrl == 2)


def test_nonzero_armature_requires_explicit_opt_in() -> None:
    xml = _ARM_WITH_SITES.replace('name="slide"', 'name="slide" armature=".0005"')
    xml = xml.replace(
        "</mujoco>",
        '<actuator><position name="motor" joint="slide" kp="25"/></actuator></mujoco>',
    )
    backend = object.__new__(LibuipcBackend)
    backend._model = mujoco.MjModel.from_xml_string(xml)
    backend._layout = None
    backend._ignore_armature = False
    scene = SceneCfg(model_file="arm.xml")
    with pytest.raises(NotImplementedError, match="armature"):
        backend._build_metadata(mujoco, scene)
    backend._ignore_armature = True
    with pytest.warns(RuntimeWarning, match="armature"):
        backend._build_metadata(mujoco, scene)
