"""Waveguide modes by the effective index method. Lengths and wavelengths in micrometres."""

import numpy as np
from scipy.optimize import brentq


def n_si(wavelength: float) -> float:
    """Refractive index of silicon near room temperature (Sellmeier fit, 1.2 to 2 um)."""
    w2 = wavelength**2
    return float(np.sqrt(11.6858 + 0.939816 / w2 + 8.10461e-3 * 1.1071**2 / (w2 - 1.1071**2)))


def n_sio2(wavelength: float) -> float:
    """Refractive index of fused silica (Malitson)."""
    w2 = wavelength**2
    return float(
        np.sqrt(
            1
            + 0.6961663 * w2 / (w2 - 0.0684043**2)
            + 0.4079426 * w2 / (w2 - 0.1162414**2)
            + 0.8974794 * w2 / (w2 - 9.896161**2)
        )
    )


def slab_neff(
    n_core: float,
    n_clad: float,
    thickness: float,
    wavelength: float,
    polarization: str = "TE",
    mode: int = 0,
) -> float:
    """Effective index of a guided mode of a symmetric slab waveguide."""
    if polarization not in ("TE", "TM"):
        raise ValueError("polarization must be 'TE' or 'TM'")
    if n_core <= n_clad:
        raise ValueError("n_core must be larger than n_clad")
    k0 = 2 * np.pi / wavelength
    ratio = (n_core / n_clad) ** 2 if polarization == "TM" else 1.0

    def mismatch(n_eff: float) -> float:
        kx = k0 * np.sqrt(n_core**2 - n_eff**2)   # transverse wavenumber in the core
        gamma = k0 * np.sqrt(n_eff**2 - n_clad**2)  # decay rate in the cladding
        return kx * thickness - mode*np.pi - 2 * np.arctan(ratio * gamma / kx)

    low, high = n_clad + 1e-9, n_core - 1e-9
    if mismatch(low) < 0:
        raise ValueError(f"{polarization}{mode} is not guided (below cut-off)")
    return float(brentq(mismatch, low, high))


def strip_neff(width: float = 0.5, thickness: float = 0.22, wavelength: float = 1.55) -> float:
    """Effective index of the fundamental TE-like mode of a silicon strip in oxide."""
    n_clad = n_sio2(wavelength)
    n_slab = slab_neff(n_si(wavelength), n_clad, thickness, wavelength, "TE")
    return slab_neff(n_slab, n_clad, width, wavelength, "TM")


def group_index(
    width: float = 0.5, thickness: float = 0.22, wavelength: float = 1.55, step: float = 1e-3
) -> float:
    """n_g = n_eff - wavelength * d(n_eff)/d(wavelength), by a central difference."""
    upper = strip_neff(width, thickness, wavelength + step)
    lower = strip_neff(width, thickness, wavelength - step)
    slope = (upper - lower) / (2 * step)
    return strip_neff(width, thickness, wavelength) - wavelength * slope