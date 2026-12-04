"""Coplanar waveguides: impedance formulas and layout cells. Lengths in micrometres."""

import gdsfactory as gf
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipk

from .layers import METAL


def cpw_impedance(center_width: float, gap: float, eps_r: float) -> float:
    """Characteristic impedance (ohms) of a CPW on a thick substrate, zero-thickness metal."""
    if center_width <= 0 or gap <= 0 or eps_r < 1:
        raise ValueError("center_width and gap must be positive, eps_r at least 1")
    k = center_width / (center_width + 2 * gap)
    k_prime = np.sqrt(1 - k**2)
    eps_eff = (eps_r + 1) / 2
    # scipy's ellipk takes the parameter m = k**2, not the modulus k
    return float(30 * np.pi / np.sqrt(eps_eff) * ellipk(k_prime**2) / ellipk(k**2))

def gap_for_impedance(center_width: float, z0: float = 50.0, eps_r: float = 10.0) -> float:
    """Gap (um) that gives impedance z0 for this centre width."""

    def mismatch(gap: float) -> float:
        return cpw_impedance(center_width, gap, eps_r) - z0

    return float(brentq(mismatch, 1e-3 * center_width, 1e3 * center_width))

@gf.cell
def cpw_straight(
    length: float = 100.0,
    center_width: float = 20.0,
    gap: float = 9.0,
    ground_width: float = 100.0,
    layer: tuple = METAL,
) -> gf.Component:
    """Straight CPW along x: a centre strip and two ground planes. Ports e1 (left), e2 (right)."""
    c = gf.Component()
    y1 = center_width / 2  # edge of the centre strip
    y2 = y1 + gap  # inner edge of the ground plane
    y3 = y2 + ground_width  # outer edge of the ground plane
    c.add_polygon([(0, -y1), (length, -y1), (length, y1), (0, y1)], layer=layer)
    c.add_polygon([(0, y2), (length, y2), (length, y3), (0, y3)], layer=layer)
    c.add_polygon([(0, -y3), (length, -y3), (length, -y2), (0, -y2)], layer=layer)
    c.add_port(
        name="e1",
        center=(0, 0),
        width=center_width,
        orientation=180,
        layer=layer,
        port_type="electrical",
    )
    c.add_port(
        name="e2",
        center = (length, 0),
        width=center_width,
        orientation = 0,
        layer=layer,
        port_type="electrical",
    )
    return c

@gf.cell
def cpw_taper(
    length: float = 200.0,
    width1: float = 150.0,
    gap1: float = 68.0,
    width2: float = 20.0,
    gap2: float = 9.0,
    ground_width: float = 100.0,
    layer: tuple = METAL,
) -> gf.Component:
    """CPW whose centre width and gap change linearly from (width1, gap1) to (width2, gap2)."""
    c = gf.Component()
    a1, a2 = width1 / 2, width2 / 2  # centre-strip edges at the two ends
    b1, b2 = a1 + gap1, a2 + gap2  # ground inner edges at the two ends
    outer = b1 + ground_width
    c.add_polygon([(0, -a1), (length, -a2), (length, a2), (0, a1)], layer=layer)
    c.add_polygon([(0, b1), (length, b2), (length, outer), (0, outer)], layer=layer)
    c.add_polygon([(0, -outer), (length, -outer), (length, -b2), (0, -b1)], layer=layer)
    c.add_port(
        name="e1",
        center=(0, 0),
        width=width1,
        orientation=180,
        layer=layer,
        port_type="electrical",
    )
    c.add_port(
        name="e2",
        center=(length, 0),
        width=width2,
        orientation=0,
        layer=layer,
        port_type="electrical",
    )
    return c


@gf.cell
def cpw_launcher(
    pad_length: float = 200.0,
    pad_width: float = 150.0,
    taper_length: float = 200.0,
    center_width: float = 20.0,
    z0: float = 50.0,
    eps_r: float = 10.0,
    ground_width: float = 100.0,
    layer: tuple = METAL,
) -> gf.Component:
    """Bond pad plus taper, gaps chosen to keep the impedance at z0. Port e1 is the narrow end."""
    gap_pad = gap_for_impedance(pad_width, z0, eps_r)
    gap_line = gap_for_impedance(center_width, z0, eps_r)
    c = gf.Component()
    pad = c << cpw_straight(pad_length, pad_width, gap_pad, ground_width, layer)
    taper = c << cpw_taper(
        taper_length, pad_width, gap_pad, center_width, gap_line, ground_width, layer
    )
    taper.connect("e1", pad.ports["e2"])
    c.add_port("e1", port=taper.ports["e2"])
    return c

@gf.cell
def cpw_short(
    length: float = 10.0,
    center_width: float = 20.0,
    gap: float = 9.0,
    ground_width: float = 100.0,
    layer: tuple = METAL,
) -> gf.Component:
    """Metal strap that joins the centre strip to both grounds: a short-circuit termination."""
    c = gf.Component()
    half_height = center_width / 2 + gap + ground_width
    c.add_polygon(
        [(0, -half_height), (length, -half_height), (length, half_height), (0, half_height)],
        layer=layer,
    )
    c.add_port(
        name="e1",
        center=(0, 0),
        width=center_width,
        orientation=180,
        layer=layer,
        port_type="electrical",
    )
    return c

@gf.cell
def cpw_line(
    length: float = 1000.0,
    center_width: float = 20.0,
    z0: float = 50.0,
    eps_r: float = 10.0,
    shorted: bool = False,
    layer: tuple = METAL,
) -> gf.Component:
    """Launcher, straight CPW of the given length, then a second launcher or a short."""
    gap = gap_for_impedance(center_width, z0, eps_r)
    c = gf.Component()
    launch = c << cpw_launcher(center_width=center_width, z0=z0, eps_r=eps_r, layer=layer)
    line = c << cpw_straight(length, center_width, gap, layer=layer)
    line.connect("e1", launch.ports["e1"])
    if shorted:
        end = c << cpw_short(center_width=center_width, gap=gap, layer=layer)
    else:
        end = c << cpw_launcher(center_width=center_width, z0=z0, eps_r=eps_r, layer=layer)
    end.connect("e1", line.ports["e2"])
    c.info["gap"] = round(gap, 4)
    c.info["z0"] = round(cpw_impedance(center_width, gap, eps_r), 3)
    return c