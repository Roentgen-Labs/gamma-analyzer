"""Build the GitHub Pages site: ``python tools/build_site.py [--out _site] [--wheel path/to/gamma_analyzer-*.whl]``.

The site has no server. Everything runs in the visitor's browser:

- ``index.html``: the home page.
- ``app/``: the Streamlit web app (``src/gamma_analyzer/app.py``), run in the browser by stlite on Pyodide. It
  installs this package from the wheel next to it, so the app on the site is the one in this repository, and the
  scans a visitor opens are read in the browser, not uploaded.
- ``images/``: the comparison figure of the shipped example, drawn at build time (needs matplotlib), with the
  numbers quoted on the home page taken from the same comparison.

Without ``--wheel`` the wheel is built with ``pip wheel``. Open ``_site/index.html`` through a local web server
(``python -m http.server -d _site``): the app cannot load from a ``file://`` page.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gamma_analyzer import __version__  # noqa: E402

TEMPLATES = ROOT / "site"
EXAMPLES = ROOT / "src" / "gamma_analyzer" / "examples"
SITE_URL = "https://roentgen-labs.github.io/gamma-analyzer/"
REPO_URL = "https://github.com/Roentgen-Labs/gamma-analyzer"
#: stlite (Streamlit in the browser, https://github.com/whitphx/stlite). 1.14.0 runs Streamlit 1.65 on Python 3.14.
STLITE_VERSION = "1.14.0"
#: what the app needs besides the wheel's own dependencies (numpy, scipy): matplotlib draws the PDF report
APP_REQUIREMENTS = ("matplotlib",)
EXAMPLE_FIGURE = "example-comparison.png"
WHEEL_PREFIX = f"gamma_analyzer-{__version__}-"


def build_wheel(target: Path) -> Path:
    """Build this package's wheel into ``target`` and return it."""
    subprocess.run([sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "-q", "-w", str(target)], check=True)
    wheels = sorted(target.glob(f"{WHEEL_PREFIX}*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one gamma_analyzer {__version__} wheel in {target}, "
                           f"found {[w.name for w in wheels]}")
    return wheels[0]


def render(template: str, **values: str) -> str:
    """Fill in ``{{name}}`` placeholders; every placeholder must be given."""
    page = (TEMPLATES / template).read_text(encoding="utf-8")
    for name, value in values.items():
        page = page.replace("{{" + name + "}}", value)
    if "{{" in page:
        start = page.index("{{")
        raise ValueError(f"{template}: unfilled placeholder {page[start:page.index('}}', start) + 2]}")
    return page


def example_comparison():
    """The first comparison of the shipped example: the FFF in-plane profile whose field is 3 mm wider."""
    from gamma_analyzer import compare, pair_scans, read_file

    pairs = pair_scans(read_file(EXAMPLES / "example_baseline.mcc").scans,
                       read_file(EXAMPLES / "example_measurement.mcc").scans)
    return compare(pairs[0].reference, pairs[0].measured)


def example_facts(c) -> dict[str, str]:
    """The numbers the home page quotes about the example, from the comparison itself."""
    row = next(r for r in c.rows if r.key == "ip_separation")
    if c.verdict != "fail" or row.status != "fail" or c.gamma.pass_rate is None:
        raise RuntimeError("the example no longer shows a field-size failure that gamma misses: update the home page")
    return {"example_gamma": f"{c.gamma.pass_rate:.1f}", "example_criteria": c.gamma.criteria.label.split(",")[0],
            "example_ip": f"{row.deviation:+.2f}".replace("-", "\u2212"),
            "example_tol": row.tolerance.text.replace("+/-", "\u00b1")}


def status_note() -> str:
    """A development build says so on the home page, with a pointer to the open points."""
    if ".dev" not in __version__:
        return ""
    return (f'This is a development version: the open points before clinical use are listed in '
            f'<a href="{REPO_URL}/blob/main/docs/RESEARCH.md">RESEARCH.md</a>.')


def build(out: Path, wheel: Path) -> Path:
    """Write the site into ``out`` (emptied first) using the given wheel of this package."""
    if not wheel.name.startswith(WHEEL_PREFIX) or wheel.suffix != ".whl":
        raise ValueError(f"{wheel.name} is not a wheel of gamma_analyzer {__version__}")
    from gamma_analyzer.plots import LIGHT, comparison_png

    if out.exists():
        shutil.rmtree(out)
    (out / "app").mkdir(parents=True)
    (out / "images").mkdir()

    c = example_comparison()
    (out / "images" / EXAMPLE_FIGURE).write_bytes(comparison_png(c, LIGHT, dpi=150))
    common = {"version": __version__, "site_url": SITE_URL, "repo_url": REPO_URL}
    (out / "index.html").write_text(render("index.html", figure=f"images/{EXAMPLE_FIGURE}", status=status_note(),
                                           **example_facts(c), **common), encoding="utf-8")
    shutil.copyfile(wheel, out / "app" / wheel.name)
    extra = "".join(f', "{name}"' for name in APP_REQUIREMENTS)
    (out / "app" / "index.html").write_text(
        render("app.html", stlite=STLITE_VERSION, wheel=wheel.name, requirements=extra, **common), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "_site", help="output folder, emptied first (default: _site)")
    parser.add_argument("--wheel", type=Path, help="wheel of this package to serve (default: build one with pip)")
    args = parser.parse_args(argv)
    if args.wheel:
        out = build(args.out, args.wheel)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = build(args.out, build_wheel(Path(tmp)))
    print(f"Site written to {out}")


if __name__ == "__main__":
    main()
