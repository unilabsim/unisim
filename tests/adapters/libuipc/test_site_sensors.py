"""SDK-free checks of the libuipc sensor boundary: framepos sites pass, others fail."""

from __future__ import annotations

import numpy as np
import pytest

from unisim.backend.libuipc.backend import classify_site_sensors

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
    sites = classify_site_sensors(mujoco, model)
    assert set(sites) == {"pinch_pos", "tap_pos"}
    base, tip = model.body("base").id, model.body("tip").id
    assert sites["pinch_pos"][0] == base
    np.testing.assert_allclose(sites["pinch_pos"][1], [0.01, 0.02, 0.03])
    assert sites["tap_pos"][0] == tip
    np.testing.assert_allclose(sites["tap_pos"][1], [0.0, 0.0, -0.02])


def test_no_sensors_yields_an_empty_mapping() -> None:
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    assert classify_site_sensors(mujoco, model) == {}


def test_other_sensor_kinds_fail_closed_with_name_and_kind() -> None:
    xml = _ARM_WITH_SITES.replace(
        '<framepos name="tap_pos" objtype="site" objname="tap"/>',
        '<framequat name="tap_pos" objtype="site" objname="tap"/>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(NotImplementedError, match="tap_pos.*FRAMEQUAT"):
        classify_site_sensors(mujoco, model)
