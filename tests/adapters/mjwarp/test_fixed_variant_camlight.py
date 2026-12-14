"""CPU regression tests for camera/light fixed-variant derived fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from unisim.backend.mjwarp.variants import (  # noqa: E402
    VARIANT_FIELDS,
    prepare_fixed_variants,
)
from unisim.dr.types import (  # noqa: E402
    FixedVariantLayout,
    FixedVariantPlan,
    ModelSourceDescriptor,
)


def _write_mass_variant(path: Path, masses: tuple[float, float], visual: str) -> str:
    path.write_text(
        f"""
        <mujoco>
          <worldbody>
            {visual}
            <body name="object_a" pos="1 0 1">
              <freejoint/>
              <geom name="object_a_geom" type="sphere" size="0.1" mass="{masses[0]}"/>
            </body>
            <body name="object_b" pos="-1 0 1">
              <freejoint/>
              <geom name="object_b_geom" type="sphere" size="0.1" mass="{masses[1]}"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    return str(path)


@pytest.mark.parametrize(
    ("field", "visual"),
    [
        (
            "light_poscom0",
            '<light name="sun" directional="true" pos="1 2 3" dir="0 0 -1"/>',
        ),
        ("cam_poscom0", '<camera name="follow" mode="trackcom" pos="1 2 3"/>'),
    ],
)
def test_subtree_com_offsets_are_installed_per_variant(
    tmp_path: Path,
    field: str,
    visual: str,
) -> None:
    sources = tuple(
        _write_mass_variant(tmp_path / f"variant_{index}.xml", masses, visual)
        for index, masses in enumerate(((1.0, 2.0), (3.0, 5.0)))
    )
    oracles = tuple(mujoco.MjModel.from_xml_path(source) for source in sources)
    assert not np.array_equal(getattr(oracles[0], field), getattr(oracles[1], field))

    realization = prepare_fixed_variants(
        FixedVariantPlan(
            assignment=np.asarray([0, 1, 0], dtype=np.int32),
            variants=tuple(ModelSourceDescriptor(source) for source in sources),
            layout=FixedVariantLayout.SAME_LAYOUT,
        ),
        sim_dt=0.002,
    )

    assert field in VARIANT_FIELDS
    expected = np.stack([getattr(oracle, field) for oracle in oracles]).astype(np.float32)
    np.testing.assert_allclose(realization.fields[field], expected, rtol=0, atol=0)
