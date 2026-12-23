"""Compare the program with independent software and with published results, on public scans; prints docs/VALIDATION.md's
tables. Needs the files of tools/fetch_public_data.py --varian; gamma and reader need PyMedPhys, edges needs pylinac.

    python tools/validation_study.py                 everything (about two minutes)
    python tools/validation_study.py gamma edges     only these parts
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gamma_analyzer import ComparisonOptions, GammaCriteria, analyze, analyze_profile, compare, read_file
from gamma_analyzer.edges import crossing
from gamma_analyzer.model import Modality, Scan
from gamma_analyzer.profiles import ProfileOptions

ROOT = Path(__file__).resolve().parents[1] / "tests" / "data" / "public"
VARIAN = "truebeam/references/TB_RepresentativeData_Eclipse/W2CAD/"
MCC = "pymcc/pymcc/testfiles_mcc/"
#: name: (file, nominal energy, FFF)
PROFILES = {
    "TrueBeam 6 MV FFF": (VARIAN + "6FFF/6X FFFOpen_PRF_sorted.ASC", 6.0, True),
    "TrueBeam 10 MV FFF": (VARIAN + "10FFF/10X FFF_Open_PRF_sorted.ASC", 10.0, True),
    "Halcyon 6 MV FFF": ("goldenbeam/MeasuredGB.txt", 6.0, True),
    "TrueBeam 6 MV": (VARIAN + "6MV/6 MV_Open_PRF_sorted.ASC", 6.0, False),
    "TrueBeam 15 MV": (VARIAN + "15MV/15MV_Open_PRF_sorted.ASC", 15.0, False),
    "University of Wisconsin 6 MV": ("mppg/P06_Open_OPP.ASC", 6.0, False),
}


def profiles(name: str, smallest: float = 0.0) -> Iterator[Scan]:
    path, energy, fff = PROFILES[name]
    for s in read_file(ROOT / path).scans:
        if s.curve.is_profile and (s.nominal_field_mm or 0.0) >= smallest:
            yield s.with_meta(energy=energy, fff=fff)


def summary(values) -> str:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return f"n = {v.size:3d}, mean {v.mean():+.3f}, SD {v.std():.3f}, range {v.min():+.3f} to {v.max():+.3f}"


# -- parts --------------------------------------------------------------------------------------------------------
def published() -> None:
    """Results that the pymcc project prints in its README for its own files."""
    rows = [("10x10PDD.mcc", 1, "PDD at 10 cm (%)", "pdd100", 67.1191), ("10x10PDD.mcc", 1, "PDD at 20 cm (%)", "pdd200", 38.5241),
            ("10x10PDD.mcc", 1, "TPR20,10 (estimate)", "tpr20_10", 0.66720), ("10x10PDD.mcc", 1, "Surface dose (%)", "surface_dose", 47.7130),
            ("E6_20X20pddxy.mcc", 1, "R80 (mm)", "r80", 19.9865), ("E6_20X20pddxy.mcc", 1, "R50 (mm)", "r50", 23.7883),
            ("E6_20X20pddxy.mcc", 1, "Rp (mm)", "rp", 29.7946), ("E6_20X20pddxy.mcc", 2, "50 % width in-plane (mm)", "width50", 204.0244),
            ("E6_20X20pddxy.mcc", 2, "field centre in-plane (mm)", "centre50", 0.3168),
            ("E6_20X20pddxy.mcc", 3, "50 % width cross-plane (mm)", "width50", 203.3941),
            ("E6_20X20pddxy.mcc", 3, "field centre cross-plane (mm)", "centre50", 0.4985),
            ("starcheck.mcc", 15, "50 % width, first diagonal (mm)", "width50", 276.4968),
            ("starcheck.mcc", 16, "50 % width, second diagonal (mm)", "width50", 275.6960)]
    for name, index, label, key, value in rows:
        ours = analyze(next(s for s in read_file(ROOT / MCC / name).scans if s.index == index)).get(key)
        print(f"  {name:20s} {label:34s} pymcc {value:9.4f}   here {ours:9.4f}   difference {ours - value:+.4f}")


def gamma() -> None:
    """2 %/2 mm gamma of 6 MV scans of two clinics, here and with PyMedPhys on the same normalised curves."""
    import pymedphys

    first = [*read_file(ROOT / VARIAN / "6MV/6 MV_Open_PDD_sorted.ASC").scans, *profiles("TrueBeam 6 MV", 100.0)]
    second = [*read_file(ROOT / "mppg/P06_Open_OPD_2.ASC").scans, *profiles("University of Wisconsin 6 MV", 100.0)]
    differences: dict[bool, list[float]] = {False: [], True: []}
    for a in first:
        for b in second:
            same = a.curve is b.curve and all(getattr(a.meta, k) == getattr(b.meta, k) for k in (
                "field_inplane_mm", "field_crossplane_mm", "ssd_mm"))
            if not same or abs((a.meta.depth_mm or 0.0) - (b.meta.depth_mm or 0.0)) > 0.5:
                continue
            a6, b6 = a.with_meta(energy=6.0, fff=False), b.with_meta(energy=6.0, fff=False)
            text = f"  {a6.describe()[:62]:62s}"
            for local in (False, True):
                c = compare(a6, b6, ComparisonOptions(criteria=GammaCriteria(2.0, 2.0, local=local), extra_criteria=()))
                ra, ma, g = c.reference_analysis, c.measured_analysis, c.gamma
                xr, xm = (ra.x, ma.x) if a.curve.is_profile else (ra.z, ma.z)
                fine = np.arange(xm[0], xm[-1], 0.02)
                other = pymedphys.gamma(xr, ra.p, fine, np.interp(fine, xm, ma.p), 2, 2, lower_percent_dose_cutoff=10,
                                        interp_fraction=100, max_gamma=5, local_gamma=local, quiet=True, interp_algo="scipy",
                                        global_normalisation=100.0)
                ok = g.evaluated & np.isfinite(other)
                mine = np.minimum(g.gamma[ok], 5.0)
                differences[local].append(float(np.abs(mine - other[ok]).max()))
                text += (f" | {'local' if local else 'global'}: here {100 * np.mean(mine <= 1 + 1e-9):6.2f} % (max {mine.max():.3f}), "
                         f"PyMedPhys {100 * np.mean(other[ok] <= 1):6.2f} % (max {other[ok].max():.3f})")
            print(text)
    for local, d in differences.items():
        print(f"  largest difference of a gamma value, {'local' if local else 'global'}: {max(d):.4f} ({len(d)} pairs)")


def edges() -> None:
    """Field edges and penumbrae against pylinac. Inflection points: pylinac's Hill fit of the same samples with the same
    window. Flattened beams: pylinac works on samples 0.1 mm apart, its 50 % level converted to 50 % of the CAX value."""
    from pylinac.core.profile import FWXMProfilePhysical, HillProfilePhysical
    from pylinac.metrics.profile import PenumbraLeftMetric, PenumbraRightMetric

    for name, (_, _, fff) in PROFILES.items():
        if name.startswith("University"):
            continue
        position, width, penumbra, default = [], [], [], []
        for s in profiles(name, 100.0 if fff else 50.0):
            a = analyze(s)
            if fff:
                separation = a.get("ip_separation")
                p = HillProfilePhysical(values=a.p, x_values=a.x, dpmm=1.0, ground=False, hill_window_ratio=8.0 / separation)
                left, right = p.field_edge_idx("left"), p.field_edge_idx("right")
                position += [a.get("ip_left") - left, a.get("ip_right") - right]
                width.append(separation - (right - left))
                if s.nominal_field_mm == 200.0:
                    p = HillProfilePhysical(values=a.p, x_values=a.x, dpmm=1.0, ground=False)
                    default += [p.field_edge_idx("left") - a.get("ip_left"), a.get("ip_right") - p.field_edge_idx("right")]
                continue
            x = np.arange(np.ceil(a.x[0] * 10) / 10, a.x[-1], 0.1)
            y = np.interp(x, a.x, a.p)
            top = int(np.argmax(y))
            base = max(y[:top + 1].min(), y[top:].min())
            p = FWXMProfilePhysical(values=y, dpmm=10.0, ground=False, fwxm_height=100.0 * (50.0 - base) / (y.max() - base))
            width.append(a.get("width50") - (p.field_edge_idx("right") - p.field_edge_idx("left")) / 10.0)
            sides = PenumbraLeftMetric(), PenumbraRightMetric()
            p.compute(list(sides))
            penumbra += [a.get(f"penumbra_{side}") - m.calculate() for side, m in zip(("left", "right"), sides, strict=True)]
        if fff:
            print(f"  {name:20s} inflection points (mm): {summary(position)}")
            print(f"  {'':20s} their separation (mm): {summary(width)}")
            print(f"  {'':20s} 20x20, pylinac's own window: its points lie further inside by (mm): {summary(default)}")
        else:
            print(f"  {name:20s} 50 % width (mm):      {summary(width)}")
            print(f"  {'':20s} 80-20 % penumbra (mm): {summary(penumbra)}")


def reader() -> None:
    """PTW files read here and by PyMedPhys' own reader."""
    from pymedphys._experimental.fileformats.mephysto.api import load_mephysto

    files = scans = 0
    worst = 0.0
    for path in sorted(p for folder in ("pymcc", "bistromath", "beamscheme") for p in (ROOT / folder).rglob("*.mcc")):
        ours = {s.index: s for s in read_file(path).scans}
        try:
            distances, doses, *_ = load_mephysto(str(path), sort=False)
        except (AttributeError, ValueError, IndexError, KeyError) as exc:
            print(f"  {path.name}: PyMedPhys cannot read it ({type(exc).__name__}); {len(ours)} scans here")
            continue
        files += 1
        for i, (x, y) in enumerate(zip(distances, doses, strict=True), start=1):
            s = ours[i]
            order, own = np.argsort(x, kind="stable"), np.argsort(s.positions, kind="stable")
            worst = max(worst, float(np.abs(np.asarray(x)[order] - s.positions[own]).max()),
                        float(np.abs(np.asarray(y)[order] - s.values[own]).max() / np.abs(y).max()))
            scans += 1
    print(f"  {files} files, {scans} scans: number of scans and samples equal, largest difference {worst:.1e}")


def fields() -> None:
    """Measured field size against the collimator setting projected to the depth."""
    for name, (_, _, fff) in PROFILES.items():
        key, what = ("ip_separation", "separation of the inflection points") if fff else ("width50", "50 % width")
        off = [v - s.projected_field_mm for s in profiles(name, 100.0) if (v := analyze(s).get(key)) is not None]
        print(f"  {name:30s} {what} minus projected field (mm): {summary(off)}")


def levels() -> None:
    """20x20 FFF profiles, about 10 cm deep: how far the AERB widths move when the CAX value is 0.5 % too low."""
    for name in list(PROFILES)[:3]:
        s = next(s for s in profiles(name) if s.nominal_field_mm == 200.0 and abs((s.meta.depth_mm or 0.0) - 100.0) < 3.0)
        a = analyze(s)
        text = f"  {name:20s} noise {a.get('noise'):.3f} %"
        for level in (90, 75, 60):
            left, right = -a.get(f"x{level}_left"), a.get(f"x{level}_right")
            slope = (np.interp(right - 1, a.x, a.p) - np.interp(right + 1, a.x, a.p)) / 2
            wider = crossing(a.x, 1.005 * a.p, level, +1) - crossing(a.x, 1.005 * a.p, level, -1) - (right - left)
            text += f" | X{level}: {slope:.2f} %/mm, {wider:+.2f} mm"
        print(text)


def sampling() -> None:
    """Change of the field size when a real FFF scan is thinned to 2 or 3 mm steps, by edge method."""
    change: dict[tuple[str, int], list[float]] = {(m, t): [] for m in ("hill", "cubic", "derivative") for t in (2, 3)}
    count = 0
    for name in list(PROFILES)[:3]:
        for s in profiles(name, 100.0):
            step = float(np.median(np.diff(np.sort(s.positions))))
            if step > 1.3:
                continue
            count += 1
            for method in ("hill", "cubic", "derivative"):
                options = ProfileOptions(edge_method=method)
                full = analyze_profile(s, options).get("ip_separation")
                for target in (2, 3):
                    every = max(1, round(target / step))
                    for start in range(min(every, 3)):
                        thin = replace(s, positions=s.positions[start::every], values=s.values[start::every], reference_signal=None)
                        change[method, target].append(analyze_profile(thin, options).get("ip_separation") - full)
    print(f"  {count} profiles, 10x10 and larger, thinned to about 2 and 3 mm (3 starting points each)")
    for (method, target), d in change.items():
        print(f"  {method:10s} {target} mm: SD {np.std(d):.2f} mm, largest change {np.abs(d).max():.2f} mm")


def shape() -> None:
    """Can the shape of a profile tell FFF from flattened beams? The beam type is known, the program is not told."""
    for smallest, largest in ((100.0, 149.0), (150.0, 299.0), (300.0, 401.0)):
        right = wrong = undecided = 0
        for name, (_, _, fff) in PROFILES.items():
            for s in profiles(name, smallest):
                if s.nominal_field_mm > largest:
                    continue
                a = analyze_profile(s.with_meta(modality=Modality.PHOTON, energy=None, fff=None))
                if any("not decidable" in w for w in a.warnings):
                    undecided += 1
                elif (a.beam == "fff") is fff:
                    right += 1
                else:
                    wrong += 1
        print(f"  fields {smallest / 10:g} to {largest / 10:g} cm: {right} right, {wrong} wrong, {undecided} left open")


def electrons() -> None:
    """Practical range against a different way to find the steepest tangent: a sigmoid fitted to the whole fall-off."""
    from scipy.optimize import curve_fit

    def sigmoid(z, top, middle, width, power):
        return top / (1 + np.exp((z - middle) / width)) ** power

    off = []
    files = [ROOT / MCC / f for f in ("E6_20X20pddxy.mcc", "E20_20x20pddxy.mcc")] + [ROOT / "beameclipse/todosLosPDD.txt"] + sorted(
        (ROOT / VARIAN / "GGPB").glob("*.ASC"))
    for path in files:
        for s in read_file(path).scans:
            if s.curve.is_profile:
                continue
            a = analyze(s)
            if a.beam != "electron" or a.get("rp") is None:
                continue
            z, p, rp = a.z, a.p, a.get("rp")
            tail = z > rp + max(5.0, 0.1 * rp)
            slope, level = np.polyfit(z[tail], p[tail], 1) if tail.sum() > 3 else (0.0, 0.0)
            use = (z > a.get("dmax_grid")) & (p > 15.0) & (p < 85.0) if a.get("dmax_grid") else (z > a.dmax.depth) & (p > 15.0) & (p < 85.0)
            fit, _ = curve_fit(sigmoid, z[use], p[use] - level - slope * z[use], p0=(100.0, z[use].mean(), 3.0, 1.0), maxfev=20000)
            t = np.linspace(z[use][0], z[use][-1], 4001)
            curve = sigmoid(t, *fit) + level + slope * t
            steep = np.gradient(curve, t)
            i = int(np.argmin(steep))
            off.append(rp - (level - curve[i] + steep[i] * t[i]) / (steep[i] - slope))
    print(f"  Rp here minus Rp from a sigmoid fit (mm): {summary(off)}")


@dataclass
class Drift:
    """A real scan and a known change of the beam."""

    what: str
    path: str
    index: int
    beam: dict
    key: str  # the parameter that must show the change
    unit: str
    applied: float | None  # the change of that parameter; None: follows from the scan (symmetry)
    verdict: str
    stretch: float = 1.0  # positions x stretch: field size, or range of electrons
    shift_mm: float = 0.0  # beam steering
    tilt_per_mm: float = 0.0  # dose x (1 + tilt x position)
    attenuation_per_mm: float = 0.0  # dose x exp(-attenuation x depth): softer photon beam

    def apply(self, s: Scan, noise_pct: float = 0.1) -> Scan:
        """The scan as it would be measured after the change, with new random noise."""
        x = s.positions
        noise = np.random.default_rng(1).standard_normal(x.size) * noise_pct / 100.0
        y = s.values * (1 + self.tilt_per_mm * x) * np.exp(-self.attenuation_per_mm * x) * (1 + noise)
        return replace(s, positions=x * self.stretch + self.shift_mm, values=y, reference_signal=None)

    def run(self, noise_pct: float = 0.1):
        """(comparison, change that it reports)."""
        s = next(q for q in read_file(ROOT / self.path).scans if q.index == self.index).with_meta(**self.beam)
        c = compare(s, self.apply(s, noise_pct), ComparisonOptions(extra_criteria=()))
        before, after = c.reference_analysis.get(self.key), c.measured_analysis.get(self.key)
        return c, 100.0 * (after - before) / before if self.unit == "% rel." else after - before


FFF_SCAN = (PROFILES["TrueBeam 6 MV FFF"][0], 28, {"energy": 6.0, "fff": True})  # 20x20, 10 cm deep: 220 mm wide
FLAT_SCAN = (PROFILES["TrueBeam 6 MV"][0], 28, {"energy": 6.0, "fff": False})
PDD_SCAN = (VARIAN + "6MV/6 MV_Open_PDD_sorted.ASC", 5, {"energy": 6.0, "fff": False})
ELECTRON_SCAN = (MCC + "E6_20X20pddxy.mcc", 1, {})
DRIFTS = [
    Drift("FFF 20x20, field 1 mm wider", *FFF_SCAN, "ip_separation", "mm", 1.0, "pass", stretch=1 + 1 / 220.1),
    Drift("FFF 20x20, field 2.5 mm wider", *FFF_SCAN, "ip_separation", "mm", 2.5, "fail", stretch=1 + 2.5 / 220.1),
    Drift("FFF 20x20, beam 1.5 mm to one side", *FFF_SCAN, "ip_centre", "mm", 1.5, "pass", shift_mm=1.5),
    Drift("FFF 20x20, dose tilted by 0.5 % per 10 cm", *FFF_SCAN, "symmetry", "%", None, "pass", tilt_per_mm=5e-5),
    Drift("FFF 20x20, dose tilted by 2 % per 10 cm", *FFF_SCAN, "symmetry", "%", None, "fail", tilt_per_mm=2e-4),
    Drift("6 MV 20x20, field 1 mm wider", *FLAT_SCAN, "width50", "mm", 1.0, "pass", stretch=1 + 1 / 221.1),
    Drift("6 MV 20x20, dose tilted by 1 % per 10 cm", *FLAT_SCAN, "symmetry", "%", None, "fail", tilt_per_mm=1e-4),
    Drift("6 MV 10x10, PDD at 10 cm 0.5 % lower", *PDD_SCAN, "pdd100", "% rel.", -0.5, "pass", attenuation_per_mm=0.005 / 86),
    Drift("6 MV 10x10, PDD at 10 cm 1.5 % lower", *PDD_SCAN, "pdd100", "% rel.", -1.5, "fail", attenuation_per_mm=0.0151 / 86),
    Drift("6 MeV, range 3 % longer", *ELECTRON_SCAN, "r50", "% rel.", 3.0, "pass", stretch=1.03),
    Drift("6 MeV, range 5 % longer", *ELECTRON_SCAN, "r50", "% rel.", 5.0, "fail", stretch=1.05),
]


def drift() -> None:
    """Known changes applied to real scans, with new random noise of 0.1 %: what does the comparison report?"""
    for d in DRIFTS:
        c, reported = d.run()
        why = dict.fromkeys([r.key for r in c.failures] + [k.key for k in c.limit_failures] + ([] if c.gamma_ok else ["gamma"]))
        print(f"  {d.what:42s} {d.key:13s} {reported:+.2f} {d.unit:6s} gamma {c.gamma.pass_rate:6.2f} %  "
              f"{c.verdict.upper():5s} {', '.join(why)}")


PARTS: dict[str, Callable[[], None]] = {f.__name__: f for f in (
    published, gamma, edges, reader, fields, levels, sampling, shape, electrons, drift)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", metavar="part", help=f"any of: {', '.join(PARTS)} (default: all)")
    args = parser.parse_args(argv)
    if unknown := set(args.parts) - set(PARTS):
        parser.error(f"unknown part: {', '.join(sorted(unknown))}")
    if not ROOT.is_dir():
        parser.error("no public data: run python tools/fetch_public_data.py --varian first")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    for name in args.parts or PARTS:
        print(f"\n{name}: {' '.join(PARTS[name].__doc__.split())}")
        try:
            PARTS[name]()
        except ImportError as exc:
            print(f"  skipped: {exc}")
        except FileNotFoundError as exc:
            print(f"  stopped, {exc.filename} is missing: python tools/fetch_public_data.py --varian")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
