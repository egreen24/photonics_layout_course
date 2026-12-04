"""Alignment marks."""

import gdsfactory as gf

from .layers import MARK


@gf.cell
def alignment_cross(size: float = 100.0, width: float = 10.0, layer: tuple = MARK) -> gf.Component:
    """A plus sign centred on the origin: two overlapping bars, each size long and width wide."""
    if width >= size:
        raise ValueError("width must be smaller than size")
    c = gf.Component()
    half, w = size / 2, width / 2
    c.add_polygon([(-half, -w), (half, -w), (half, w), (-half, w)], layer=layer)
    c.add_polygon([(-w, -half), (w, -half), (w, half), (-w, half)], layer=layer)
    return c