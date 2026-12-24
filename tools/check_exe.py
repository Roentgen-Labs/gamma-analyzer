"""Test a built gamma-analyzer.exe against the code in this repository.

    python tools/check_exe.py dist/gamma-analyzer.exe
    python tools/check_exe.py dist/gamma-analyzer.exe --pair baseline.mcc measurement.mcc --beam fff

1. ``compare``: the program and this repository must give the same numbers and texts, for the examples and for each
   ``--pair`` (any number; ``--beam`` applies to the pairs), and the program must write the PDF report.
2. The app: it must start, answer on this computer only, and draw the example without an error. The check speaks to it the
   way the page in the browser does.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gamma_analyzer import __version__, cli, compare, pair_scans, read_file  # noqa: E402
from gamma_analyzer.desktop import HOST, free_port  # noqa: E402
from gamma_analyzer.report import overall_verdict  # noqa: E402

EXAMPLES = ROOT / "src" / "gamma_analyzer" / "examples"
EXAMPLE = (EXAMPLES / "example_baseline.mcc", EXAMPLES / "example_measurement.mcc")


def differences(a: Any, b: Any, path: str = "") -> tuple[int, list[str]]:
    """How many values two results hold, and where they differ (numbers: by more than a millionth)."""
    if isinstance(a, dict) and isinstance(b, dict):
        parts = [differences(a.get(k), b.get(k), f"{path}.{k}") for k in sorted({*a, *b} - {"created"})]
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        parts = [differences(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b, strict=True))]
    elif isinstance(a, float | int) and isinstance(b, float | int):
        return 1, [] if abs(a - b) <= 1e-6 * max(1.0, abs(b)) else [f"{path}: {a} instead of {b}"]
    else:
        return 1, [] if a == b else [f"{path}: {a!r} instead of {b!r}"]
    return sum(n for n, _ in parts), [d for _, found in parts for d in found]


def check_results(exe: Path, reference: Path, measured: Path, beam: str | None, folder: Path) -> list[str]:
    files = ["compare", "-r", str(reference), "-m", str(measured), *(["--beam", beam] if beam else [])]
    with contextlib.redirect_stdout(io.StringIO()):
        code = cli.main([*files, "--json", str(folder / "here.json")])
    start = time.monotonic()
    run = subprocess.run([str(exe), *files, "--json", str(folder / "exe.json"), "--pdf", str(folder / "exe.pdf")],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    seconds = time.monotonic() - start
    if run.returncode != code:
        return [f"exit code {run.returncode} instead of {code}: {run.stderr[-2000:]}"]
    here, there = (json.loads((folder / f"{n}.json").read_text(encoding="utf-8")) for n in ("here", "exe"))
    n, found = differences(there, here)
    pdf = (folder / "exe.pdf").read_bytes()
    if not (pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")):
        found.append("the PDF report is incomplete")
    print(f"{measured.name}: {len(here['items'])} comparisons, {n} values, {len(found)} differences, "
          f"PDF {len(pdf) / 1000:.0f} kB, {seconds:.0f} s")
    return found


class Page:
    """The part of the browser: a session with the app that receives what it draws."""

    def __init__(self, connection: Any) -> None:
        self.socket = connection
        self.switches: dict[str, bool] = {}
        self.toolbar = -1

    def run(self) -> list[Any]:
        """One run of the app with the present switches: the elements it draws."""
        from streamlit.proto.BackMsg_pb2 import BackMsg
        from streamlit.proto.ForwardMsg_pb2 import ForwardMsg

        request = BackMsg()
        request.rerun_script.query_string = ""
        for name, value in self.switches.items():
            request.rerun_script.widget_states.widgets.add(id=name, bool_value=value)
        self.socket.send(request.SerializeToString())
        elements = []
        while True:
            message = ForwardMsg()
            message.ParseFromString(self.socket.recv(timeout=300))
            kind = message.WhichOneof("type")
            if kind == "delta" and message.delta.WhichOneof("type") == "new_element":
                elements.append(message.delta.new_element)
            elif kind == "new_session":
                self.toolbar = message.new_session.config.toolbar_mode
            elif kind == "script_finished":
                return elements


def texts(elements: list[Any]) -> str:
    return "\n".join(str(getattr(e, e.WhichOneof("type"))) for e in elements)


def listens_elsewhere(port: int) -> list[str]:
    """Addresses of this computer in the network under which the app can be reached: there should be none."""
    found = []
    for address in {str(a[4][0]) for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {HOST}:
        with contextlib.suppress(OSError), socket.create_connection((address, port), timeout=1):
            found.append(f"other computers can open the app under {address}:{port}")
    return found


def wait_until_ready(program: subprocess.Popen, opener: urllib.request.OpenerDirector, address: str) -> bool:
    end = time.monotonic() + 180
    while program.poll() is None and time.monotonic() < end:
        try:
            with opener.open(f"{address}/_stcore/health", timeout=2) as answer:
                return answer.read() == b"ok"
        except OSError:
            time.sleep(0.2)
    return False


def look_at_app(port: int, page: str) -> list[str]:
    """The start page and the example, without an error and with the verdict of this repository."""
    from streamlit.proto.NewSession_pb2 import Config
    from websockets.sync.client import connect

    found = listens_elsewhere(port) + ([] if '<div id="root">' in page else ["the page is not delivered"])
    with connect(f"ws://{HOST}:{port}/_stcore/stream", subprotocols=["streamlit"], max_size=None, proxy=None,
                 origin=f"http://{HOST}:{port}", open_timeout=60) as connection:
        session = Page(connection)
        first = session.run()
        switch = next(e.checkbox.id for e in first
                      if e.WhichOneof("type") == "checkbox" and e.checkbox.label == "Show the example")
        session.switches[switch] = True
        second = session.run()
    pairs = pair_scans(*(read_file(p).scans for p in EXAMPLE))
    verdict = overall_verdict([compare(p.reference, p.measured) for p in pairs if p.reference],
                              sum(p.reference is None for p in pairs))[1]
    found += [f"error in the app: {e.exception.type}: {e.exception.message}" for e in (*first, *second)
              if e.WhichOneof("type") == "exception"]
    for sign, drawn in ((f"v{__version__}", first), ("runs on your computer", first), (verdict.partition(": ")[2], second)):
        if sign not in texts(drawn):
            found.append(f"the app does not show {sign!r}")
    if session.toolbar != Config.ToolbarMode.VIEWER:
        found.append("the app shows Streamlit's Deploy button")
    if not any("vega" in str(e.WhichOneof("type")) for e in second):
        found.append("the app draws no chart")
    print(f"app: example {verdict!r}, {len(second)} elements, {len(found)} problems")
    return found


def check_app(exe: Path) -> list[str]:
    port = free_port(8650)
    address = f"http://{HOST}:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    with tempfile.TemporaryFile() as log:
        program = subprocess.Popen([str(exe), "app", "--server.port", str(port), "--server.headless", "true"], stdout=log,
                                   stderr=log, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            if not wait_until_ready(program, opener, address):
                log.seek(0)
                return [f"the app did not start: {log.read().decode('utf-8', 'replace')[-3000:]}"]
            print(f"app: ready after {time.monotonic() - start:.0f} s")
            unpacked = list(Path(tempfile.gettempdir()).glob(f"_MEI{program.pid:08x}*"))  # PyInstaller names it by the process
            with opener.open(address, timeout=10) as answer:
                found = look_at_app(port, answer.read().decode("utf-8"))
            if not unpacked:
                found.append("the temporary folder of the program was not found, so its removal cannot be checked")
            program.send_signal(signal.CTRL_BREAK_EVENT)  # an orderly end, as by closing the window
            try:
                program.wait(30)
                left = [p.name for p in unpacked if p.exists()]
                print(f"app: ended, temporary folders left: {len(left)} of {len(unpacked)}")
                found += [f"temporary folder left: {name}" for name in left]
            except subprocess.TimeoutExpired:
                found.append("the program did not end within 30 s")
            log.seek(0)
            if b"Traceback" in (text := log.read()):
                found.append(f"error message in the window: {text.decode('utf-8', 'replace')[-3000:]}")
            return found
        finally:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(program.pid)], capture_output=True, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", default=[], metavar=("BASELINE", "MEASUREMENT"))
    parser.add_argument("--beam")
    args = parser.parse_args()
    exe = args.exe.resolve()
    version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=180).stdout.strip()
    print(f"{exe.name}, {exe.stat().st_size / 1e6:.0f} MB: {version}")
    problems = [] if version.endswith(__version__) else [f"version {version!r} instead of {__version__}"]
    with tempfile.TemporaryDirectory() as folder:
        for (reference, measured), beam in [(EXAMPLE, None), *((pair, args.beam) for pair in args.pair)]:
            problems += check_results(exe, reference, measured, beam, Path(folder))
    problems += check_app(exe)
    for p in problems[:40]:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problems")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
