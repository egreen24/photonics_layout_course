"""Photonic-crystal nanobeam cavities. Lengths in micrometres."""

import gdsfactory as gf
import numpy as np
from numpy.typing import NDArray

from .layers import DEVICE, ETCH, TEXT


def hole_positions(
    n_mirror: int = 10,
    n_taper: int = 6,
    a_mirror: float = 0.33,
    a_cavity: float = 0.30,
) -> NDArray[np.float64]:
    """x positions of the hole centres, symmetric about 0, in increasing order.

    The spacing grows quadratically from a_cavity at the centre to a_mirror over
    n_taper holes on each side, then stays at a_mirror for n_mirror more holes.
    """
    if n_mirror < 0 or n_taper < 1:
        raise ValueError("n_mirror must be >= 0 and n_taper >= 1")
    if a_mirror <= 0 or a_cavity <= 0:
        raise ValueError("lattice constants must be positive")
    steps = np.arange(1,n_taper)/n_taper  # 1/n, 2/n, ... for the gaps inside the taper
    taper_gaps = a_cavity + (a_mirror - a_cavity) * (steps)**2
    gaps = np.concatenate([taper_gaps, np.full(n_mirror, a_mirror)])
    right = a_cavity / 2 + np.concatenate([[0.0], np.cumsum(gaps)])
    return np.concatenate([-right[::-1],right])


def _circle(x: float, y: float, radius: float, n_points: int = 64) -> NDArray[np.float64]:
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    return np.column_stack([x + radius * np.cos(angles), y + radius * np.sin(angles)])


@gf.cell
def nanobeam(
    width: float = 0.70,
    hole_radius: float = 0.09,
    n_mirror: int = 10,
    n_taper: int = 6,
    a_mirror: float = 0.33,
    a_cavity: float = 0.30,
    end_length: float = 2.0,
    layer: tuple = DEVICE,
) -> gf.Component:
    """Beam along x, centred on the origin, with the holes cut out of it."""
    if 2 * hole_radius >= width:
        raise ValueError("holes must be narrower than the beam")
    xs = hole_positions(n_mirror, n_taper, a_mirror, a_cavity)
    half_length = xs[-1] + hole_radius + end_length
    body = gf.Component()
    body.add_polygon(
        [
            (-half_length, -width / 2),
            (half_length, -width / 2),
            (half_length, width / 2),
            (-half_length, width / 2),
        ],
        layer=layer,
    )
    holes = gf.Component()
    for x in xs:
        holes.add_polygon(_circle(x, 0.0, hole_radius), layer=layer)
    c = gf.Component()
    c.add_polygon(body.get_region(layer) - holes.get_region(layer), layer=layer)
    c.add_port(name="o1", center=(-half_length, 0), width=width, orientation=180, layer=layer)
    c.add_port(name="o2", center=(half_length, 0), width=width, orientation=0, layer=layer)
    c.info["n_holes"] = int(xs.size)
    c.info["length"] = round(float(2 * half_length), 4)
    return c


@gf.cell
def etch_mask(
    component: gf.Component,
    margin: float = 2.0,
    layer_in: tuple = DEVICE,
    layer_out: tuple = ETCH,
) -> gf.Component:
    """Tone inversion: everything inside the grown bounding box that is NOT on layer_in."""
    c = gf.Component()
    c.add_ref(component)
    box = component.dbbox().enlarged(margin, margin)  # bounding box in um, grown by the margin
    window = gf.kdb.Region(box.to_itype(c.kcl.dbu))  # the same box as a region in database units
    c.add_polygon(window - component.get_region(layer_in), layer=layer_out)
    return c


def sweep_rows(scales: tuple[float, ...], pitch: float = 10.0) -> list[dict]:
    """One row per device in a lattice-scaling sweep: name, scale, sizes and position."""
    rows = []
    for i, scale in enumerate(scales):
        rows.append(
            {
                "name": f"NB{i:02d}",
                "scale": float(scale),
                "a_mirror_um": round(0.33 * scale, 4),
                "a_cavity_um": round(0.30 * scale, 4),
                "hole_radius_um": round(0.09 * scale, 4),
                "x_um": 0.0,
                "y_um": float(i * pitch),
            }
        )
    return rows


@gf.cell
def nanobeam_sweep(
    scales: tuple[float, ...] = (0.96, 0.98, 1.00, 1.02, 1.04),
    pitch: float = 10.0,
    text_size: float = 3.0,
) -> gf.Component:
    """Nanobeams with scaled lattice and holes, stacked along y, each with its name beside it."""
    c = gf.Component()
    for row in sweep_rows(scales, pitch):
        beam = c << nanobeam(
            hole_radius=row["hole_radius_um"],
            a_mirror=row["a_mirror_um"],
            a_cavity=row["a_cavity_um"],
        )
        beam.move((row["x_um"], row["y_um"]))
        label = c << gf.components.text(row["name"], size=text_size, layer=TEXT)
        label.xmax = beam.xmin - 3.0
        label.y = row["y_um"]
    return c