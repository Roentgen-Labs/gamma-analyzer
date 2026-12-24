"""Command line interface: ``gamma-analyzer <command>``. Run ``gamma-analyzer --help`` for the list.

    gamma-analyzer scans FILE...                      list the scans in files
    gamma-analyzer analyze FILE... [--json/--csv]     beam parameters of every scan
    gamma-analyzer compare -r BASELINE -m MEASURED    pair scans, compare with tolerances, gamma
    gamma-analyzer app                                open the web app (needs gamma-analyzer[app])

``--pdf PATH`` writes a PDF report (needs matplotlib: gamma-analyzer[pdf]).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .compare import (
    Comparison,
    ComparisonOptions,
    NotComparable,
    Pairing,
    check_limits,
    compare,
    pair_scans,
)
from .depthdose import DepthDoseOptions
from .export import (
    DISCLAIMER,
    analysis_dict,
    comparison_dict,
    document,
    write_analysis_csv,
    write_comparison_csv,
    write_gamma_curve_csv,
    write_json,
)
from .gamma import GammaCriteria
from .model import Curve, Modality, Scan
from .profiles import ProfileOptions

SET_KEYS = {
    "energy": ("energy", float),
    "fff": ("fff", lambda v: v.strip().lower() in ("1", "true", "yes", "fff", "y")),
    "modality": ("modality", lambda v: Modality(v.strip().lower())),
    "field": (("field_inplane_mm", "field_crossplane_mm"), float),
    "field_inplane": ("field_inplane_mm", float),
    "field_crossplane": ("field_crossplane_mm", float),
    "depth": ("depth_mm", float),
    "ssd": ("ssd_mm", float),
    "machine": ("machine", str),
    "detector": ("detector", str),
}


def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


def _parse_sets(items: Sequence[str] | None) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        key = key.strip().lower()
        if not sep or key not in SET_KEYS:
            raise SystemExit(f"error: --set expects KEY=VALUE with KEY one of {', '.join(SET_KEYS)}")
        fields, conv = SET_KEYS[key]
        try:
            converted = conv(value)
        except ValueError as exc:
            raise SystemExit(f"error: --set {key}: {exc}") from None
        for f in (fields if isinstance(fields, tuple) else (fields,)):
            out[f] = converted
    return out


def _fill(scan: Scan, sets: dict[str, object], beam: str | None = None) -> Scan:
    """Apply --set and --beam only where the file is silent."""
    missing = {k: v for k, v in sets.items() if getattr(scan.meta, k) is None}
    if Modality.ELECTRON in (scan.meta.modality, missing.get("modality")):
        missing.pop("fff", None)  # electrons have no FFF beam
    out = scan.with_meta(**missing) if missing else scan
    said = [f"{k}={v.value if isinstance(v, Modality) else v}" for k, v in missing.items()]
    if beam and (filled := out.with_beam(beam)) is not out:
        out = filled
        said.append(f"beam={beam}")
    if said:
        out.warnings.append("set on the command line: " + ", ".join(said))
    return out


def _load(args) -> tuple[list[Scan], ...]:
    """The scans of ``args.files``, or of ``args.reference`` and ``args.measured``."""
    sets = _parse_sets(args.set)
    groups = [args.files] if hasattr(args, "files") else [args.reference, args.measured]
    return tuple(_read(paths, args.curve, args.unit, sets, getattr(args, "beam", None)) for paths in groups)


def _read(paths: Sequence[str], curve: str | None, unit: str | None, sets: dict[str, object],
          beam: str | None) -> list[Scan]:
    from .readers import read_file

    scans: list[Scan] = []
    for path in paths:
        try:
            fr = read_file(path, curve=Curve(curve) if curve else None, position_unit=unit)
        except ValueError as exc:
            raise ValueError(f"{Path(path).name}: {exc}") from exc
        for w in fr.warnings:
            print(f"  [{Path(path).name}] {w}", file=sys.stderr)
        scans.extend(_fill(s, sets, beam) for s in fr.scans)
    return scans


def _select(scans: list[Scan], numbers: Sequence[int] | None) -> list[Scan]:
    if not numbers:
        return scans
    out = []
    for n in numbers:
        if not 1 <= n <= len(scans):
            raise SystemExit(f"error: --scan {n}: there are {len(scans)} scans (see 'gamma-analyzer scans')")
        out.append(scans[n - 1])
    return out


def _fmt(v: float | None, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _profile_options(args) -> ProfileOptions:
    return ProfileOptions(edge_method=args.edge, region=args.region)


def _depth_options(args) -> DepthDoseOptions:
    return DepthDoseOptions(ionisation=True if args.ionisation else None)


# -- commands -----------------------------------------------------------------------------------------------------
def cmd_scans(args) -> int:
    scans, = _load(args)
    print(f"{'#':>3}  {'scan':28s} {'points':>6} {'range (mm)':>16}  description")
    for i, s in enumerate(scans, start=1):
        rng = f"{s.positions.min():.1f}..{s.positions.max():.1f}"
        print(f"{i:>3}  {s.label[:28]:28s} {s.positions.size:>6} {rng:>16}  {s.describe()}")
        for w in s.warnings:
            print(f"{'':6}! {w}")
    return 0


def _checked(passed: bool | None) -> str:
    return "not measured" if passed is None else "pass" if passed else "FAIL"


def _print_analysis(a) -> None:
    print(f"\n== {a.scan.label}: {a.scan.describe()}")
    print(f"   method: {a.method}")
    width = max((len(v.label) for v in a.values.values()), default=20)
    for v in a.values.values():
        note = f"  [{v.note}]" if v.note else ""
        unit = v.unit if v.value is not None else ""
        print(f"   {v.label:{width}s} {v.formatted():>10s} {unit:5s} {v.group}{note}")
    for c in check_limits(a):
        print(f"   limit: {c.label} = {_fmt(c.value)} {c.limit.text} ({c.limit.source}; {c.limit.condition}): "
              f"{_checked(c.passed)}")
    for w in a.warnings:
        print(f"   ! {w}")
    for n in a.notes:
        print(f"   - {n}")


def cmd_analyze(args) -> int:
    from . import analyze

    scans = _select(*_load(args), args.scan)
    popts, dopts = _profile_options(args), _depth_options(args)
    analyses = []
    for s in scans:
        try:
            analyses.append(analyze(s, popts, dopts))
        except ValueError as exc:
            _err(f"{s.label}: {exc}")
    if not args.quiet:
        for a in analyses:
            _print_analysis(a)
        print(f"\n{DISCLAIMER}")
    if args.json:
        write_json(document("analysis", [analysis_dict(a) for a in analyses], {"files": list(args.files)}), args.json)
    if args.csv:
        write_analysis_csv(analyses, args.csv)
    if args.pdf:
        from .report import analysis_report

        Path(args.pdf).write_bytes(analysis_report(analyses, _report_info(args, "Beam data analysis")))
    return 0 if len(analyses) == len(scans) else 2


def _print_comparison(c: Comparison) -> None:
    g = c.gamma
    print(f"\n== {c.measured.label}  vs reference  {c.reference.label}")
    print(f"   {c.reference.describe()}")
    print(f"   method: {c.reference_analysis.method}; percent tolerances as {c.options.percent_mode} change")
    for o in c.overridden:
        print(f"   ! pairing rule overridden: {o}")
    for n in c.setup_notes:
        print(f"   - {n}")
    rows = [r for r in c.rows if r.group != "Quality"]
    width = max((len(r.label) for r in rows), default=20)
    print(f"   {'parameter':{width}s} {'reference':>10s} {'measured':>10s} {'diff':>8s} {'deviation':>12s}"
          f" {'tolerance':>12s}  status")
    for r in rows:
        dev = "" if r.deviation is None else f"{r.deviation:+.2f} {r.deviation_unit}"
        tol = r.tolerance.text if r.tolerance else ""
        status = r.status.upper() if r.status == "fail" else r.status
        print(f"   {r.label:{width}s} {_fmt(r.reference):>10s} {_fmt(r.measured):>10s} "
              f"{'' if r.difference is None else f'{r.difference:+.2f}':>8s} {dev:>12s} {tol:>12s}  {status}"
              + (f"  ({r.remark})" if r.remark and r.tolerance else ""))
    for k in c.limits:
        print(f"   limit ({k.scan}): {k.label} = {_fmt(k.value)} {k.limit.text} ({k.limit.source}): "
              f"{_checked(k.passed)}")
    rate = "n/a" if g.pass_rate is None else f"{g.pass_rate:.1f} %"
    print(f"   gamma {g.criteria.label}: pass rate {rate} of {g.n_evaluated} points "
          f"(action level {c.options.action_pass_rate:g} %); mean {_fmt(g.mean)}, p95 {_fmt(g.p95)}, "
          f"max {_fmt(g.maximum)}")
    if g.regions:
        print("   by region: " + ", ".join(f"{k} {_fmt(r, 1)} % ({n})" for k, (n, r) in g.regions.items()))
    if g.failing_intervals:
        print("   gamma > 1 at: " + ", ".join(f"{a:.1f}..{b:.1f} mm" for a, b in g.failing_intervals[:8]))
    for e in c.extra_gamma:
        print(f"   gamma {e.criteria.short}: {_fmt(e.pass_rate, 1)} %")
    for w in c.warnings + [f"reference: {w}" for w in c.reference_analysis.warnings] + \
            [f"measured: {w}" for w in c.measured_analysis.warnings]:
        print(f"   ! {w}")
    if c.missing:
        print(f"   ! {c.missing}")
    print(f"   VERDICT: {c.verdict.upper()}")


def cmd_compare(args) -> int:
    refs, meas = _load(args)
    if args.mirror:
        for i, s in enumerate(meas):
            if s.curve.is_profile:
                meas[i] = s.mirrored(relabel=False)
                meas[i].warnings.append("left and right exchanged on the command line")
    criteria = GammaCriteria(args.dose, args.dta, args.local, args.threshold)
    extra = tuple(GammaCriteria(d, t, args.local, args.threshold) for d, t in ((1.0, 1.0), (3.0, 3.0))
                  if (d, t) != (args.dose, args.dta))
    opts = ComparisonOptions(criteria=criteria, extra_criteria=extra, action_pass_rate=args.action,
                             percent_mode=args.percent, centre_profiles=args.centre,
                             profile=_profile_options(args), depth_dose=_depth_options(args))
    comparisons: list[Comparison] = []
    unpaired: list[Pairing] = []
    errors = 0
    if args.ref_scan or args.scan:
        if not (args.ref_scan and args.scan):
            raise SystemExit("error: give both --ref-scan and --scan to compare one chosen pair")
        pairs = [(_select(meas, [args.scan])[0], _select(refs, [args.ref_scan])[0], [])]
    else:
        pairs = [(p.measured, p.reference, p.notes) for p in pair_scans(refs, meas)]
    for m, r, notes in pairs:
        if r is None:
            print(f"\n== {m.label}: {m.describe()}\n   ! " + "; ".join(notes))
            unpaired.append(Pairing(m, None, list(notes)))
            errors += 1
            continue
        try:
            c = compare(r, m, opts, force=args.force)
        except NotComparable as exc:
            print(f"\n== {m.label} vs {r.label}\n   ! {exc} (use --force with --ref-scan/--scan to override)")
            unpaired.append(Pairing(m, None, [f"not compared with {r.label}: {exc}"]))
            errors += 1
            continue
        except ValueError as exc:
            _err(f"{m.label} vs {r.label}: {exc}")
            errors += 1
            continue
        c.setup_notes[:0] = notes
        comparisons.append(c)
        if not args.quiet:
            _print_comparison(c)
    if not args.quiet:
        failed, incomplete = (sum(c.verdict == v for c in comparisons) for v in ("fail", "incomplete"))
        print(f"\n{len(comparisons)} compared, {failed} failed, {f'{incomplete} incomplete, ' if incomplete else ''}"
              f"{errors} not compared.\n{DISCLAIMER}")
    if args.json:
        write_json(document("comparison", [comparison_dict(c) for c in comparisons],
                            {"reference": list(args.reference), "measured": list(args.measured)}), args.json)
    if args.csv:
        write_comparison_csv(comparisons, args.csv)
    if args.curves:
        out = Path(args.curves)
        out.mkdir(parents=True, exist_ok=True)
        for c in comparisons:
            name = f"{Path(c.measured.source).stem}_{c.measured.index}_vs_{Path(c.reference.source).stem}_{c.reference.index}"
            write_gamma_curve_csv(c, out / f"{name}.csv")
    if args.pdf:
        from .report import comparison_report

        Path(args.pdf).write_bytes(comparison_report(comparisons, unpaired, _report_info(args)))
    if errors:
        return 2
    if args.strict and any(c.verdict != "pass" for c in comparisons):
        return 1
    return 0


def _report_info(args, title: str | None = None):
    from .report import ReportInfo

    info = ReportInfo(institution=args.institution or "", measured_by=args.measured_by or "",
                      logo=Path(args.logo).read_bytes() if args.logo else None)
    if title:
        info.title = title
    return info


def cmd_app(args) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        _err('the web app needs Streamlit:  pip install "gamma-analyzer[app]"')
        return 2
    from .desktop import APP_SETTINGS, run_app

    if getattr(sys, "frozen", False):  # gamma-analyzer.exe: there is no separate Python to call
        return run_app(args.streamlit_args)
    app = Path(__file__).with_name("app.py")
    settings = [text for name, value in APP_SETTINGS.items() for text in (f"--{name}", str(value).lower())]
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *settings, *args.streamlit_args])


# -- parser -------------------------------------------------------------------------------------------------------
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--curve", choices=[c.value for c in Curve], help="curve type for text/CSV files")
    p.add_argument("--unit", choices=["mm", "cm"], help="position unit for text/CSV files")
    p.add_argument("--set", action="append", metavar="KEY=VALUE",
                   help="set-up value used where a file is silent: " + ", ".join(SET_KEYS))
    p.add_argument("--beam", choices=["fff", "flattened", "electron"],
                   help="beam type of the scans whose file does not state it (default: decided from the shape)")
    p.add_argument("--edge", choices=["hill", "cubic", "derivative"], default="hill",
                   help="FFF inflection point: Hill fit (NCS-33, default), local cubic or maximum gradient")
    p.add_argument("--region", choices=["measured", "nominal"], default="measured",
                   help="IEC flattened area from the measured width (default) or the nominal field")
    p.add_argument("--ionisation", action="store_true", help="electron depth curves are ionisation curves")
    p.add_argument("--json", metavar="PATH", help="write results as JSON")
    p.add_argument("--csv", metavar="PATH", help="write results as CSV")
    p.add_argument("--pdf", metavar="PATH", help="write a PDF report (needs matplotlib)")
    p.add_argument("--institution", metavar="TEXT", help="institution name printed on the PDF report")
    p.add_argument("--measured-by", metavar="NAME", help="name printed in the 'Measured by' box of the PDF")
    p.add_argument("--logo", metavar="FILE", help="PNG or JPEG logo printed on the PDF report")
    p.add_argument("-q", "--quiet", action="store_true", help="no console report")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gamma-analyzer", description=__doc__.split("\n")[0],
                                     epilog=DISCLAIMER)
    parser.add_argument("--version", action="version", version=f"gamma-analyzer {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scans", help="list the scans in files")
    p.add_argument("files", nargs="+")
    p.add_argument("--curve", choices=[c.value for c in Curve])
    p.add_argument("--unit", choices=["mm", "cm"])
    p.add_argument("--set", action="append", metavar="KEY=VALUE")
    p.set_defaults(func=cmd_scans)

    p = sub.add_parser("analyze", help="beam parameters of every scan")
    p.add_argument("files", nargs="+")
    p.add_argument("--scan", type=int, action="append", help="only scan N (as numbered by 'scans'); repeatable")
    _common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("compare", help="compare measurements with their reference (baseline)")
    p.add_argument("-r", "--reference", action="append", required=True, metavar="FILE",
                   help="reference (baseline) file; repeatable")
    p.add_argument("-m", "--measured", action="append", required=True, metavar="FILE",
                   help="measurement file; repeatable")
    p.add_argument("--ref-scan", type=int, help="compare only reference scan N ...")
    p.add_argument("--scan", type=int, help="... with measured scan M")
    p.add_argument("--force", action="store_true", help="compare even if the set-up differs (printed in the report)")
    p.add_argument("--dose", type=float, default=2.0, help="gamma dose criterion, %% (default 2)")
    p.add_argument("--dta", type=float, default=2.0, help="gamma distance criterion, mm (default 2)")
    p.add_argument("--local", action="store_true", help="local instead of global gamma")
    p.add_argument("--threshold", type=float, default=10.0, help="gamma low-dose threshold, %% (default 10)")
    p.add_argument("--action", type=float, default=95.0, help="gamma pass-rate action level, %% (default 95)")
    p.add_argument("--percent", choices=["relative", "points"], default="relative",
                   help="percent tolerances as relative change (default) or percentage points")
    p.add_argument("--centre", action="store_true", help="centre each profile on its field centre for gamma")
    p.add_argument("--mirror", action="store_true",
                   help="exchange left and right of the measured profiles (stored in the opposite direction)")
    p.add_argument("--curves", metavar="DIR", help="write point-by-point gamma curves (CSV) to DIR")
    p.add_argument("--strict", action="store_true", help="exit code 1 if any comparison fails or is incomplete")
    _common(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("app", help="open the web app in the browser (Streamlit)")
    p.add_argument("streamlit_args", nargs=argparse.REMAINDER, help="passed on to 'streamlit run'")
    p.set_defaults(func=cmd_app)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    streamlit_args: list[str] = []
    if argv[:1] == ["app"] and not {"-h", "--help"} & set(argv):  # argparse refuses options that it does not know
        argv, streamlit_args = argv[:1], [a for a in argv[1:] if a != "--"]
    args = build_parser().parse_args(argv)
    if streamlit_args:
        args.streamlit_args = streamlit_args
    try:
        return int(args.func(args) or 0)
    except FileNotFoundError as exc:
        _err(str(exc))
        return 2
    except ValueError as exc:
        _err(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
