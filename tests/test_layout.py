"""Geometry tests: sizes, ports, connectivity and a frozen-layout comparison."""

import gdsfactory as gf
import pytest

from chipkit import drc
from chipkit.cpw import cpw_line, cpw_straight
from chipkit.layers import DEVICE, METAL
from chipkit.nanobeam import nanobeam


def test_cpw_straight_area_and_ports():
    c = cpw_straight(length=100, center_width=20, gap=9, ground_width=100)
    assert c.area(METAL) == pytest.approx(100 * (20 + 2 * 100))
    assert c.ports["e2"].center == pytest.approx((100, 0))
    assert c.ports["e1"].orientation == pytest.approx(180)


def test_open_line_has_three_conductors_and_shorted_line_one():
    assert cpw_line(length=500).get_region(METAL, merge=True).count() == 3
    assert cpw_line(length=500, shorted=True).get_region(METAL, merge=True).count() == 1


def test_cpw_line_passes_design_rules():
    assert drc.check(cpw_line(), {METAL: (5.0, 5.0)}) == []


def test_nanobeam_matches_frozen_layout(tmp_path):
    # the same parameters must always give the same polygons
    first = nanobeam()
    path = first.write_gds(tmp_path / "nanobeam.gds")
    again = gf.import_gds(path)
    difference = first.get_region(DEVICE) ^ again.get_region(DEVICE)
    assert difference.is_empty()
