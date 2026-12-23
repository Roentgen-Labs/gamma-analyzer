"""V1-V3: the 1D gamma index against closed-form results, brute force and PyMedPhys (spec section 9)."""

import numpy as np
import pytest
from scipy.special import erf

from gamma_analyzer.gamma import GammaCriteria, gamma_1d

TIGHT = 1e-9


def sigmoid_profile(x, half=50.0, s=3.0, centre=0.0):
    return 50.0 * (erf((x - centre + half) / (s * np.sqrt(2))) - erf((x - centre - half) / (s * np.sqrt(2))))


# -- V1: analytic cases ---------------------------------------------------------------------------------------------
def test_identical_curves_give_zero():
    x = np.linspace(-80, 80, 321)
    d = sigmoid_profile(x)
    r = gamma_1d(x, d, x, d, GammaCriteria(2, 2))
    assert np.nanmax(r.gamma) == 0.0
    assert r.pass_rate == 100.0


@pytest.mark.parametrize("offset", [-3.0, -1.0, 0.5, 2.0, 4.4])
@pytest.mark.parametrize("dose_pct", [1.0, 2.0, 3.0])
def test_constant_offset_on_flat_curve(offset, dose_pct):
    """Flat reference, evaluated = reference + c: gamma = |c| / dD everywhere (global, norm 100)."""
    x = np.linspace(-20, 20, 81)
    ref = np.full_like(x, 80.0)
    r = gamma_1d(x, ref, x, ref + offset, GammaCriteria(dose_pct, 2.0), norm_value=100.0)
    assert np.allclose(r.gamma, abs(offset) / dose_pct, atol=TIGHT, rtol=0)


@pytest.mark.parametrize("slope", [0.5, 2.0, 10.0])
@pytest.mark.parametrize("shift", [-1.5, 0.3, 2.0])
@pytest.mark.parametrize("crit", [(2.0, 2.0), (3.0, 3.0), (1.0, 1.0), (2.0, 1.0)])
def test_shifted_ramp_closed_form(slope, shift, crit):
    """Linear reference D = s x + b shifted by dx: gamma = |s dx| / sqrt(dD^2 + s^2 dd^2)."""
    dose, dta = crit
    x = np.linspace(-10, 10, 201)
    ref = 50.0 + slope * x
    ev_x = np.linspace(-30, 30, 37)  # coarse, but a straight line is exact for any sampling
    ev = 50.0 + slope * (ev_x - shift)
    r = gamma_1d(x, ref, ev_x, ev, GammaCriteria(dose, dta, threshold_pct=0), norm_value=100.0)
    expected = abs(slope * shift) / np.hypot(dose, slope * dta)
    assert np.allclose(r.gamma, expected, atol=TIGHT, rtol=0)


@pytest.mark.parametrize("shift", [0.5, 1.0, 1.7, 3.0])
def test_step_edge(shift):
    """Sharp edge moved outward by dx: a reference point at 0 < x_r < dx (dose 0) has gamma = (dx - x_r) / dd."""
    dta = 2.0
    x_ref = np.concatenate([np.linspace(-20, 0, 41), np.linspace(1e-9, 10, 101)])
    ref = np.where(x_ref <= 0, 100.0, 0.0)
    x_ev = np.concatenate([np.linspace(-20, shift, 81), np.linspace(shift + 1e-9, 20, 81)])
    ev = np.where(x_ev <= shift, 100.0, 0.0)
    r = gamma_1d(x_ref, ref, x_ev, ev, GammaCriteria(2.0, dta, threshold_pct=0), norm_value=100.0)
    sel = (r.x > 0) & (r.x < shift)
    assert sel.any()
    assert np.allclose(r.gamma[sel], (shift - r.x[sel]) / dta, atol=1e-6, rtol=0)


def test_local_versus_global():
    x = np.linspace(-10, 10, 41)
    ref = np.full_like(x, 50.0)
    g = gamma_1d(x, ref, x, ref + 1.0, GammaCriteria(2, 2, local=False), norm_value=100.0)
    loc = gamma_1d(x, ref, x, ref + 1.0, GammaCriteria(2, 2, local=True), norm_value=100.0)
    assert np.allclose(g.gamma, 0.5, atol=TIGHT)
    assert np.allclose(loc.gamma, 1.0, atol=TIGHT)  # 2 % of 50 = 1


def test_gamma_of_exactly_one_passes():
    x = np.linspace(-10, 10, 41)
    ref = np.full_like(x, 80.0)
    r = gamma_1d(x, ref, x, ref + 2.0, GammaCriteria(2, 2), norm_value=100.0)
    assert np.allclose(r.gamma, 1.0, atol=TIGHT)
    assert r.pass_rate == 100.0
    r2 = gamma_1d(x, ref, x, ref + 2.01, GammaCriteria(2, 2), norm_value=100.0)
    assert r2.pass_rate == 0.0


def test_threshold_and_counts():
    x = np.linspace(-80, 80, 161)
    ref = sigmoid_profile(x)
    r = gamma_1d(x, ref, x, ref, GammaCriteria(2, 2, threshold_pct=10), norm_value=100.0)
    assert r.n_evaluated == int((ref >= 10.0).sum())
    assert r.n_outside == 0


def test_points_outside_the_evaluated_range_are_not_evaluated():
    x = np.linspace(-80, 80, 161)
    ref = sigmoid_profile(x)
    xe = np.linspace(-40, 40, 81)
    r = gamma_1d(x, ref, xe, sigmoid_profile(xe), norm_value=100.0)
    assert r.n_outside == int(((x < -40) | (x > 40)).sum())
    assert np.all(np.isnan(r.gamma[(x < -40) | (x > 40)]))
    assert r.pass_rate == 100.0


def test_failing_intervals_and_regions():
    x = np.linspace(-80, 80, 321)
    ref = sigmoid_profile(x)
    ev = ref.copy()
    ev[(x > 10) & (x < 20)] += 5.0
    labels = np.where(np.abs(x) < 40, "in-field", "out")
    r = gamma_1d(x, ref, x, ev, GammaCriteria(2, 2), norm_value=100.0, regions=labels)
    assert r.failing_intervals and all(10 <= a <= b <= 20 for a, b in r.failing_intervals)
    assert r.regions["out"][1] == 100.0
    assert r.regions["in-field"][1] < 100.0
    assert r.max_dose_difference == pytest.approx(5.0)


def test_unsorted_and_duplicate_positions():
    x = np.linspace(-50, 50, 101)
    ref = sigmoid_profile(x, half=30)
    order = np.random.default_rng(1).permutation(x.size)
    xe = np.concatenate([x[order], [0.0]])
    ev = np.concatenate([ref[order], [ref[50]]])
    r = gamma_1d(x, ref, xe, ev, norm_value=100.0)
    assert np.nanmax(r.gamma) == pytest.approx(0.0, abs=TIGHT)


def test_invalid_input():
    with pytest.raises(ValueError):
        GammaCriteria(0, 2)
    with pytest.raises(ValueError):
        GammaCriteria(2, 2, threshold_pct=100)
    with pytest.raises(ValueError):
        gamma_1d([0, 1], [1, 1], [0], [1])


# -- V2: brute force on a 0.001 mm grid ------------------------------------------------------------------------------
def brute_force(x_ref, d_ref, x_ev, d_ev, dose, dta, norm=100.0, local=False, search=8.0, step=0.001):
    out = np.empty(x_ref.size)
    for i, (xr, dr) in enumerate(zip(x_ref, d_ref, strict=True)):
        lo, hi = max(x_ev[0], xr - search), min(x_ev[-1], xr + search)
        xs = np.arange(lo, hi + step / 2, step)
        de = np.interp(xs, x_ev, d_ev)
        dd = dose / 100.0 * (dr if local else norm)
        out[i] = np.sqrt(np.min(((xs - xr) / dta) ** 2 + ((de - dr) / dd) ** 2))
    return out


@pytest.mark.parametrize("case", range(4))
def test_brute_force_agreement(case, rng):
    x_ref = np.arange(-70, 70.01, 1.0)
    x_ev = np.arange(-75, 75.01, [0.5, 1.0, 2.0, 1.3][case])
    ref = sigmoid_profile(x_ref, half=50, s=3.0)
    ev = sigmoid_profile(x_ev, half=50 + rng.uniform(-1.5, 1.5), s=3.0 + rng.uniform(-0.5, 0.5),
                         centre=rng.uniform(-1, 1)) * (1 + rng.uniform(-0.02, 0.02))
    ev = ev * (1 + 0.003 * rng.standard_normal(ev.size))
    local = case == 3
    crit = GammaCriteria(2.0, 2.0, local=local, threshold_pct=10)
    r = gamma_1d(x_ref, ref, x_ev, ev, crit, norm_value=100.0)
    sel = ref >= 10
    bf = brute_force(x_ref[sel], ref[sel], x_ev, ev, 2.0, 2.0, local=local)
    assert np.max(np.abs(r.gamma[sel] - bf)) < 1e-3
    assert np.all(r.gamma[sel] <= bf + 1e-12)  # the exact minimum is never above a sampled one


# -- V3: PyMedPhys ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dose,dta,local", [(2, 2, False), (1, 1, False), (3, 3, False), (2, 2, True)])
def test_against_pymedphys(dose, dta, local, rng):
    """PyMedPhys searches distance shells of DTA / interp_fraction; at 1000 it converges to the exact result.

    (At its default of 10, local gamma on steep low-dose edges is off by up to 2 in this case.)
    """
    pymedphys = pytest.importorskip("pymedphys")
    x = np.arange(-80, 80.01, 1.0)
    ref = sigmoid_profile(x, half=50, s=3.5)
    ev = sigmoid_profile(x, half=50.8, s=3.2, centre=0.4) * 1.01 * (1 + 0.004 * rng.standard_normal(x.size))
    ours = gamma_1d(x, ref, x, ev, GammaCriteria(dose, dta, local=local, threshold_pct=10), norm_value=100.0)
    theirs = pymedphys.gamma((x,), ref, (x,), ev, dose_percent_threshold=dose, distance_mm_threshold=dta,
                             lower_percent_dose_cutoff=10, interp_fraction=1000, local_gamma=local,
                             global_normalisation=100.0, interp_algo="scipy")
    valid = ~np.isnan(theirs)
    assert valid.sum() == ours.n_evaluated
    assert np.max(np.abs(ours.gamma[valid] - theirs[valid])) < 0.002
    their_rate = 100.0 * np.mean(theirs[valid] <= 1)
    assert abs(ours.pass_rate - their_rate) <= 0.5
