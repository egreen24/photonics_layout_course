import numpy as np
import pytest

from chipkit.cpw import cpw_impedance, gap_for_impedance
from chipkit.nanobeam import hole_positions


def test_impedance_at_the_self_dual_point():
    # when k = 1/sqrt(2) the two elliptic integrals are equal, so Z0 = 30*pi/sqrt(eps_eff)
    width = 10.0
    gap = width * (np.sqrt(2) - 1) / 2
    assert cpw_impedance(width, gap, eps_r=1.0) == pytest.approx(30 * np.pi)


def agm(a, b):
    """Arithmetic-geometric mean, which gives elliptic integrals without scipy."""
    for _ in range(10):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


def test_impedance_matches_an_independent_calculation():
    # K(k') / K(k) = agm(1, k') / agm(1, k), with k and k' themselves, not their squares
    width, gap, eps_r = 20.0, 10.0, 10.0
    k = width / (width + 2 * gap)
    k_prime = np.sqrt(1 - k**2)
    expected = 30 * np.pi / np.sqrt((eps_r + 1) / 2) * agm(1, k_prime) / agm(1, k)
    assert cpw_impedance(width, gap, eps_r) == pytest.approx(expected)


def test_impedance_scales_with_effective_permittivity():
    # eps_eff = (eps_r + 1) / 2, so eps_r = 7 halves the vacuum value
    assert cpw_impedance(20, 9, 7.0) == pytest.approx(cpw_impedance(20, 9, 1.0) / 2)


def test_wider_gap_gives_higher_impedance():
    assert cpw_impedance(20, 15, 10) > cpw_impedance(20, 9, 10) > cpw_impedance(20, 4, 10)


@pytest.mark.parametrize(("width", "gap", "eps_r"), [(0, 9, 10), (20, 0, 10), (20, 9, 0.5)])
def test_impedance_rejects_impossible_values(width, gap, eps_r):
    with pytest.raises(ValueError):
        cpw_impedance(width, gap, eps_r)


@pytest.mark.parametrize(("z0", "eps_r"), [(50.0, 10.0), (75.0, 10.0), (50.0, 3.8)])
def test_gap_for_impedance_round_trip(z0, eps_r):
    gap = gap_for_impedance(20.0, z0, eps_r)
    assert cpw_impedance(20.0, gap, eps_r) == pytest.approx(z0, rel=1e-6)


def test_holes_are_symmetric_and_sorted():
    x = hole_positions(n_mirror=4, n_taper=3, a_mirror=0.33, a_cavity=0.30)
    assert x.size == 2 * (4 + 3)
    assert np.all(np.diff(x) > 0)
    assert x == pytest.approx(-x[::-1])


def test_centre_gap_is_the_cavity_lattice_constant():
    x = hole_positions(n_mirror=4, n_taper=3, a_mirror=0.33, a_cavity=0.30)
    gaps = np.diff(x)
    assert gaps[gaps.size // 2] == pytest.approx(0.30)


def test_mirror_gaps_are_the_mirror_lattice_constant():
    gaps = np.diff(hole_positions(n_mirror=4, n_taper=3, a_mirror=0.33, a_cavity=0.30))
    assert gaps[:4] == pytest.approx(0.33)
    assert gaps[-4:] == pytest.approx(0.33)


def test_taper_is_quadratic():
    gaps = np.diff(hole_positions(n_mirror=0, n_taper=3, a_mirror=0.33, a_cavity=0.30))
    centre = gaps.size // 2
    assert gaps[centre + 1] == pytest.approx(0.30 + 0.03 * (1 / 3) ** 2)
    assert gaps[centre + 2] == pytest.approx(0.30 + 0.03 * (2 / 3) ** 2)
