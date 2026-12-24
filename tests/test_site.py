"""The GitHub Pages site (tools/build_site.py) and the example files (tools/make_examples.py): every page is filled
in, the browser app installs this version with a pinned stlite, the home page quotes the example correctly, and the
shipped examples are the ones the generator writes."""

import importlib.util
import re
import zipfile
from pathlib import Path

import pytest

from gamma_analyzer import __version__

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_site = load("build_site")
WHEEL = f"gamma_analyzer-{__version__}-py3-none-any.whl"


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    pytest.importorskip("matplotlib")  # the example figure is drawn at build time
    tmp = tmp_path_factory.mktemp("site")
    wheel = tmp / WHEEL
    wheel.write_bytes(b"not a real wheel")  # the build only copies it
    return build_site.build(tmp / "_site", wheel)


def test_site_has_every_page(site):
    for path in ("index.html", "app/index.html", f"app/{WHEEL}", f"images/{build_site.EXAMPLE_FIGURE}",
                 ".nojekyll"):
        assert (site / path).is_file(), path
    for page in ("index.html", "app/index.html"):
        assert "{{" not in (site / page).read_text(encoding="utf-8"), page
    assert (site / "images" / build_site.EXAMPLE_FIGURE).read_bytes().startswith(b"\x89PNG")


def test_home_page_quotes_the_example_as_computed(site):
    page = (site / "index.html").read_text(encoding="utf-8")
    assert f"Version {__version__}" in page
    facts = build_site.example_facts(build_site.example_comparison())
    assert facts["example_ip"] == "+2.98" and facts["example_tol"] == "\u00b12 mm"
    flat = " ".join(page.split())
    assert (f"Gamma at {facts['example_criteria']} passes {facts['example_gamma']} % of the points" in flat
            and f"differs from the baseline by {facts['example_ip']} mm, outside the {facts['example_tol']} tolerance"
            in flat)
    assert ("development version" in page) == (".dev" in __version__)


def test_app_installs_this_version_with_a_pinned_stlite(site):
    page = (site / "app" / "index.html").read_text(encoding="utf-8")
    assert 'requirements: [wheel, "matplotlib"]' in page
    assert f'new URL("./{WHEEL}", window.location.href)' in page
    assert re.fullmatch(r"\d+\.\d+\.\d+", build_site.STLITE_VERSION)
    assert page.count(f"@stlite/browser@{build_site.STLITE_VERSION}/build/") == 2
    assert 'run_module("gamma_analyzer.app", run_name="__main__")' in page


def test_home_page_links_lead_to_files_in_the_site(site):
    page = (site / "index.html").read_text(encoding="utf-8")
    links = set(re.findall(r'(?:href|src)="(?!https?:|data:|#)([^"]+)"', page))
    assert {"app/", f"images/{build_site.EXAMPLE_FIGURE}", "./"} <= links
    for link in links:
        target = site / link.split("#")[0]
        assert (target / "index.html" if link.endswith("/") else target).is_file(), link
    anchors = set(re.findall(r'href="#([^"]+)"', page))
    assert {"example", "methods", "install"} <= anchors <= set(re.findall(r'id="([^"]+)"', page))
    for doc in re.findall(r'href="https://github\.com/Roentgen-Labs/gamma-analyzer/blob/main/([^"]+)"', page):
        assert (ROOT / doc).is_file(), doc


def test_download_links_name_the_windows_program(site):
    link = f"https://github.com/Roentgen-Labs/gamma-analyzer/releases/latest/download/{load('build_exe').NAME}.exe"
    assert (site / "index.html").read_text(encoding="utf-8").count(f'href="{link}"') == 2
    assert link in (ROOT / "README.md").read_text(encoding="utf-8")


def test_refuses_a_wheel_of_another_version(tmp_path):
    wheel = tmp_path / "gamma_analyzer-0.0.1-py3-none-any.whl"
    wheel.write_bytes(b"")
    with pytest.raises(ValueError, match="not a wheel of gamma_analyzer"):
        build_site.build(tmp_path / "_site", wheel)


@pytest.mark.slow
def test_wheel_carries_the_examples(tmp_path):
    """The browser app installs the wheel: it must contain the example files and declare its dependencies."""
    pytest.importorskip("setuptools")
    wheel = build_site.build_wheel(tmp_path)
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta = z.read(next(n for n in names if n.endswith("/METADATA"))).decode()
    assert {"gamma_analyzer/examples/example_baseline.mcc", "gamma_analyzer/examples/example_measurement.mcc",
            "gamma_analyzer/app.py", "gamma_analyzer/appdata.py"} <= set(names)
    assert "Requires-Dist: numpy>=1.24" in meta and "Requires-Dist: scipy>=1.10" in meta


def test_shipped_examples_are_reproducible():
    make_examples = load("make_examples")
    for name, text in make_examples.texts().items():
        shipped = (ROOT / "src" / "gamma_analyzer" / "examples" / name).read_bytes().replace(b"\r\n", b"\n")
        assert shipped == text.encode("utf-8"), name
