"""Build gamma-analyzer.exe, the Windows program, with PyInstaller.

    python -m pip install pyinstaller streamlit matplotlib scipy
    python tools/build_exe.py                     # dist/gamma-analyzer.exe and dist/THIRD_PARTY_LICENSES.txt

Use an environment that holds nothing else: everything installed there is listed in the licences. The workflow
``windows-exe.yml`` builds the released program this way, on GitHub, and ``tools/check_exe.py`` tests it.
"""

from __future__ import annotations

import argparse
import platform
import re
import sys
from importlib.metadata import Distribution, distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from gamma_analyzer import __version__  # noqa: E402
from gamma_analyzer.export import DISCLAIMER  # noqa: E402

NAME = "gamma-analyzer"
TITLE = "Gamma analyzer: check and verify your linac beam data"
BUILD_ONLY = {"pip", "setuptools", "wheel", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes", NAME}
LICENCE_FILE = re.compile(r"(^|/)(licen[cs]es?|copying|notice|copyright)[^/]*$", re.IGNORECASE)
#: Installed with the libraries but never used by the app; without them the program is smaller and starts faster.
UNUSED = ["tkinter", "matplotlib.tests", "numpy.tests", "scipy.tests", "pandas.tests", "pyarrow.tests", "IPython", "pytest"]


def icon(path: Path) -> Path:
    """A white gamma on a blue square."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    size = 256
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, size - 8, size - 8), radius=48, fill=(28, 92, 171, 255))
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 190)
    left, top, right, bottom = draw.textbbox((0, 0), "\u03b3", font=font)
    draw.text(((size - left - right) / 2, (size - top - bottom) / 2), "\u03b3", font=font, fill="white")
    image.save(path, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    return path


def version_info(path: Path) -> Path:
    """What Windows shows under Properties, Details."""
    numbers = tuple(int(n) for n in (re.findall(r"\d+", __version__) + ["0"] * 4)[:4])
    strings = {"CompanyName": "Roentgen Labs", "FileDescription": TITLE, "FileVersion": __version__, "InternalName": NAME,
               "LegalCopyright": "Copyright (c) 2026 Roentgen Labs, MIT licence", "OriginalFilename": f"{NAME}.exe",
               "ProductName": "Gamma analyzer", "ProductVersion": __version__, "Comments": DISCLAIMER}
    table = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in strings.items())
    path.write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=[StringFileInfo([StringTable("
        f"'040904B0', [{table}])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n", encoding="utf-8")
    return path


def _licence(dist: Distribution) -> str:
    meta = dist.metadata
    short = meta.get("License-Expression") or (meta.get("License") or "").strip().split("\n")[0][:80]
    if not short:
        short = "; ".join(c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License"))
    texts = []
    for file in dist.files or []:
        if LICENCE_FILE.search(file.as_posix()) and file.suffix.lower() not in (".py", ".pyc", ".pyi", ".js", ".json"):
            text = Path(str(file.locate())).read_text(encoding="utf-8", errors="replace").strip()
            if text and text not in texts:
                texts.append(text)
    return f"{meta['Name']} {dist.version}\nLicence: {short or 'see below'}\n\n" + "\n\n".join(texts)


def licences(path: Path) -> Path:
    """The licence texts of Python and of every package in the program."""
    found = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d for d in distributions()}
    parts = [f"{TITLE}, version {__version__}, is published under the MIT licence:\n\n{(ROOT / 'LICENSE').read_text(encoding='utf-8')}",
             f"The Windows program {NAME}.exe also contains Python and the packages below, each under its own licence.",
             f"Python {platform.python_version()}\n\n{(Path(sys.base_prefix) / 'LICENSE.txt').read_text(encoding='utf-8')}"]
    parts += [_licence(found[name]) for name in sorted(found) if name not in BUILD_ONLY]
    path.write_text(("\n\n" + "=" * 100 + "\n\n").join(p.strip() for p in parts) + "\n", encoding="utf-8", newline="\n")
    return path


def build(out: Path, work: Path) -> Path:
    import PyInstaller.__main__

    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    start = work / "start.py"
    start.write_text("from gamma_analyzer.desktop import main\n\nraise SystemExit(main())\n", encoding="utf-8")
    package = SRC / "gamma_analyzer"
    options = [
        str(start), "--name", NAME, "--onefile", "--console", "--clean", "--noconfirm", "--noupx",
        "--distpath", str(out), "--workpath", str(work / "pyinstaller"), "--specpath", str(work),
        "--icon", str(icon(work / "icon.ico")), "--version-file", str(version_info(work / "version.txt")),
        "--paths", str(SRC), "--collect-submodules", "gamma_analyzer",
        "--add-data", f"{package / 'app.py'}:gamma_analyzer",  # Streamlit runs the app from its source file
        "--add-data", f"{package / 'examples'}:gamma_analyzer/examples",
        "--add-data", f"{licences(out / 'THIRD_PARTY_LICENSES.txt')}:.",
        "--collect-submodules", "streamlit", "--collect-data", "streamlit", "--copy-metadata", "streamlit",
    ]
    for module in UNUSED:
        options += ["--exclude-module", module]
    PyInstaller.__main__.run(options)
    return out / f"{NAME}.exe"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--work", type=Path, default=ROOT / "build" / "exe")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("PyInstaller builds a Windows program on Windows only")
    exe = build(args.out.resolve(), args.work.resolve())
    print(f"{exe}: {exe.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
