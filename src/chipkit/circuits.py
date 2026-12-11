"""Compact models for circuit-level prediction. Lengths and wavelengths in micrometres."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def compact_neff(
    wavelength: ArrayLike,
    n0: float,
    ng: float,
    n2: float = 0.0,
    wavelength0: float = 1.55,
) -> NDArray[np.float64]:
    """Effective index as a Taylor series around wavelength0, given n_eff and n_g there."""
    d = np.asarray(wavelength, dtype=float) - wavelength0
    n1 = -(ng - n0) / wavelength0  # slope that reproduces the group index
    return n0 + n1 * d + n2 * d**2


def fsr(wavelength: float, ng: float, delta_length:float) -> float:
    """Free spectral range in um."""
    return (wavelength**2) / (ng*delta_length)


def delta_length_for_fsr(wavelength: float, ng: float, fsr_target: float) -> float:
    """Path difference in um that gives the requested FSR (um)."""
    return (wavelength**2) / (fsr_target * ng)


def fsr(wavelength: float, ng: float, delta_length: float) -> float:
    """Free spectral range (um) of an interferometer with path difference delta_length."""
    if delta_length <= 0 or ng <= 0:
        raise ValueError("delta_length and ng must be positive")
    return wavelength**2 / (ng * delta_length)


def delta_length_for_fsr(wavelength: float, ng: float, fsr_target: float) -> float:
    """Path difference (um) that gives the requested free spectral range (um)."""
    if fsr_target <= 0 or ng <= 0:
        raise ValueError("fsr_target and ng must be positive")
    return wavelength**2 / (ng * fsr_target)


def mzi_transmission(
    wavelength: ArrayLike,
    delta_length: float,
    neff: ArrayLike,
    loss_db_per_cm: float = 0.0,
    split: float = 0.5,
) -> NDArray[np.float64]:
    """Power transmission of a 1x2 / 2x1 Mach-Zehnder with one arm longer by delta_length."""
    if not 0 <= split <= 1:
        raise ValueError("split must be between 0 and 1")
    wavelength = np.asarray(wavelength, dtype=float)
    phase = 2 * np.pi * neff * delta_length / wavelength
    # field (not power) loss over the extra length; 1e-4 converts um to cm
    amplitude = 10 ** (-loss_db_per_cm * (delta_length * 1e-4) / 20)
    field = split + (1 - split) * amplitude * np.exp(-1j * phase)
    return np.abs(field) ** 2