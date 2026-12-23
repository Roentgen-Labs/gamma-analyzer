"""Pre-processing: sorting and duplicates, CAX value, noise estimate and the step (glitch) detector."""

import numpy as np
import pytest
from synthetic import PhotonPDD, fff_model

from gamma_analyzer.edges import crossing, deepest_crossing, fit_cubic_inflection, hill, hill_inflection
from gamma_analyzer.preprocess import cax_value, glitches, noise_pct, prepare, reference_spread_pct


def test_prepare_sorts_and_averages_duplicates():
    prep = prepare([2.0, 0.0, 1.0, 1.0, 3.0, np.nan, 4.0], [4.0, 0.0, 1.0, 3.0, 9.0, 5.0, 16.0])
    assert prep.x.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert prep.y.tolist() == [0.0, 2.0, 4.0, 9.0, 16.0]
    assert prep.warnings


def test_prepare_rejects_too_few_points():
    with pytest.raises(ValueError):
        prepare([0.0, 1.0], [1.0, 2.0])


def test_cax_value_from_quadratic_fit():
    m = fff_model()
    x = np.arange(-140.0, 140.01, 1.0) + 0.5  # no sample at 0
    c = cax_value(x, m(x))
    assert c.value == pytest.approx(float(m(0.0)), rel=1e-6)


def test_noise_estimate(rng):
    x = np.arange(-100.0, 100.01, 1.0)
    p = 100.0 * (1 - 3e-5 * x ** 2)
    noisy = p + 0.3 * rng.standard_normal(x.size)
    assert noise_pct(x, noisy, noisy >= 80) == pytest.approx(0.3, rel=0.2)
    assert noise_pct(x, p, p >= 80) < 1e-6


def uneven(rng, start: float, stop: float, step: float) -> np.ndarray:
    """Positions with steps between 0.5 and 1.5 times ``step``, as in scans with dense and coarse parts."""
    return start + np.cumsum(step * rng.uniform(0.5, 1.5, int((stop - start) / step)))


def test_noise_estimate_on_uneven_positions(rng):
    x = uneven(rng, -100.0, 100.0, 1.0)
    p = 100.0 * (1 - 3e-5 * x ** 2) + 0.05 * x
    assert noise_pct(x, p, p >= 80) < 1e-6
    noisy = p + 0.3 * rng.standard_normal(x.size)
    assert noise_pct(x, noisy, noisy >= 80) == pytest.approx(0.3, rel=0.25)


def test_noise_is_not_estimated_over_long_stretches():
    x = np.arange(-100.0, 100.01, 10.0)
    p = 100.0 * (1 - 3e-5 * x ** 2 - 1e-9 * x ** 4)
    assert noise_pct(x, p, p >= 60) is not None and noise_pct(x, p, p >= 60, max_span=25.0) is None


def test_reference_spread():
    assert reference_spread_pct(None) is None
    assert reference_spread_pct(np.array([10.0, 10.5, 9.5])) == pytest.approx(10.0)


def test_glitch_detector_finds_steps_and_spikes():
    m = PhotonPDD()
    z = np.arange(0.0, 300.0, 1.0)
    p = 100 * m(z) / m(m.dmax())
    beyond = z >= m.dmax() + 10.0  # the region the depth-dose analysis examines (photons)
    assert glitches(z, p, beyond) == []
    stepped = p.copy()
    stepped[z >= 150.0] += 0.3
    found = glitches(z, stepped, beyond)
    assert len(found) == 1 and found[0][0] == pytest.approx(149.5) and found[0][1] == pytest.approx(0.3, abs=0.01)
    spiked = p.copy()
    spiked[100] += 1.0
    assert glitches(z, spiked, beyond)


def test_glitch_detector_on_uneven_positions(rng):
    m = PhotonPDD()
    z = uneven(rng, 0.0, 300.0, 1.5)
    p = 100 * m(z) / m(m.dmax())
    beyond = z >= m.dmax() + 10.0
    assert glitches(z, p, beyond) == []
    noisy = p + 0.05 * rng.standard_normal(z.size)
    assert glitches(z, noisy, beyond) == []
    k = int(np.searchsorted(z, 150.0))
    noisy[k:] -= 0.8
    found = glitches(z, noisy, beyond)
    assert len(found) == 1 and z[k - 1] < found[0][0] < z[k] and found[0][1] == pytest.approx(-0.8, abs=0.2)


def test_glitch_detector_quiet_on_smooth_noisy_curves(rng):
    m = PhotonPDD()
    z = np.arange(0.0, 300.0, 1.0)
    p = 100 * m(z) / m(m.dmax())
    beyond = z >= m.dmax() + 10.0
    alarms = sum(bool(glitches(z, q, beyond)) for q in (p + 0.1 * rng.standard_normal(z.size) for _ in range(100)))
    assert alarms == 0


def test_crossing_on_spline_and_linear():
    x = np.arange(0.0, 10.0, 1.0)
    y = 100 - x ** 2  # parabola: the spline is exact for a quadratic
    assert crossing(x, y, 51.0, +1) == pytest.approx(7.0, abs=1e-9)
    assert crossing(x, y, 60.0, +1) == pytest.approx(np.sqrt(40.0), abs=1e-6)
    lin = crossing(x, y, 60.0, +1, linear=True)
    assert lin == pytest.approx(6 + (64 - 60) / (64 - 51))
    assert crossing(x, y, 101.0, +1) is None and crossing(x, y, -50.0, +1) is None
    z = np.arange(0.0, 50.0, 1.0)
    d = 100 * np.exp(-((z - 20) / 15) ** 2)
    assert deepest_crossing(z, d, 50.0, after=20.0) == pytest.approx(20 + 15 * np.sqrt(np.log(2)), abs=1e-3)


def test_cubic_inflection_is_exact_on_a_cubic():
    x = np.arange(80.0, 120.01, 1.0)
    p = 50 - 0.5 * (x - 101.3) - 0.002 * (x - 101.3) ** 3
    fit = fit_cubic_inflection(x, p, guess=100.0, half_window=4.0)
    assert fit.inside and fit.position == pytest.approx(101.3, abs=1e-9)
    assert fit.value == pytest.approx(50.0, abs=1e-9) and fit.slope == pytest.approx(0.5, abs=1e-9)


def test_hill_inflection_formula():
    a, b, c, d = 80.0, 100.0, 30.0, 2.0
    u_ip = hill_inflection(b, c)
    u = np.linspace(u_ip - 1e-3, u_ip + 1e-3, 3)
    second = np.diff(hill(u, a, b, c, d), 2)
    assert abs(second[0]) < 1e-9
    assert u_ip == pytest.approx(b * ((c - 1) / (c + 1)) ** (1 / c))
