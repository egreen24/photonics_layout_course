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