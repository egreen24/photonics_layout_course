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