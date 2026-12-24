"""The Windows program ``gamma-analyzer.exe`` (built by ``tools/build_exe.py``).

A double click starts the web app on this computer and opens it in the browser. With arguments the program is the
command line: ``gamma-analyzer.exe compare --help``.
"""

from __future__ import annotations

import http.client
import socket
import sys
import threading
import time
import traceback
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from gamma_analyzer import __version__
from gamma_analyzer.export import DISCLAIMER

HOST = "127.0.0.1"
FIRST_PORT = 8501
#: Streamlit settings of the app on a user's computer: no other computer can open it, and no usage statistics are sent.
APP_SETTINGS = {"server.address": HOST, "browser.gatherUsageStats": False,
                "client.toolbarMode": "viewer"}  # without Streamlit's "Deploy" button, which offers to publish an app


def _ready(port: int) -> bool:
    connection = http.client.HTTPConnection(HOST, port, timeout=1)  # never through a proxy
    try:
        connection.request("GET", "/_stcore/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def free_port(first: int = FIRST_PORT) -> int:
    """The first port from ``first`` on that no program uses (a second start gets its own)."""
    for port in range(first, first + 100):
        with socket.socket() as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # else Windows gives the same port to two programs
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind(("", port))  # taken on any address? Nothing listens here, and the port is released at once
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port between {first} and {first + 99}")


def _open_when_ready(port: int, url: str, wait: float = 120.0) -> None:
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if _ready(port):
            webbrowser.open(url)
            return
        time.sleep(0.2)


def _options(args: Sequence[str]) -> dict[str, object]:
    """``--server.port 8600`` or ``--server.port=8600`` as Streamlit's settings."""
    options: dict[str, object] = {}
    rest = list(args)
    while rest:
        name, equals, value = rest.pop(0).partition("=")
        if not name.startswith("--") or not (equals or rest):
            raise ValueError(f"expected a Streamlit option and its value, such as --server.port 8600, not {name!r}")
        value = value if equals else rest.pop(0)
        options[name[2:]] = {"true": True, "false": False}.get(value.lower(), int(value) if value.isdigit() else value)
    return options


def run_app(streamlit_args: Sequence[str] = ()) -> int:
    """Run the web app in this process until the window is closed. ``--server.headless true`` opens no browser."""
    from streamlit.web import bootstrap

    given = _options(streamlit_args)
    port = int(str(given.get("server.port") or free_port()))
    url = f"http://{HOST}:{port}"
    options = {
        **APP_SETTINGS,
        "global.developmentMode": False,  # Streamlit takes a program built with PyInstaller for its own source tree
        "server.fileWatcherType": "none",
        "logger.hideWelcomeMessage": True,
        **given,
        "server.port": port,
        "server.headless": True,  # the browser is opened here, as soon as the app answers
    }
    print(f"\n  Gamma analyzer {__version__}: check and verify your linac beam data\n\n"
          f"  The app opens in your browser: {url}\n"
          "  Keep this window open while you work. Close it to stop the program.\n"
          "  Your files stay on this computer.\n\n"
          f"  {DISCLAIMER}\n", flush=True)
    if not given.get("server.headless"):
        threading.Thread(target=_open_when_ready, args=(port, url), daemon=True).start()
    bootstrap.load_config_options(options)
    bootstrap.run(str(Path(__file__).with_name("app.py")), False, [], options)
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        from gamma_analyzer.cli import main as command_line

        return command_line()
    try:
        return run_app()
    except Exception:  # after a double click the window would close with the message
        traceback.print_exc()
        print("\n  The app could not start. Please report the lines above:\n"
              "  https://github.com/Roentgen-Labs/gamma-analyzer/issues\n", flush=True)
        if sys.stdin is not None and sys.stdin.isatty():
            input("  Press Enter to close this window.")
        return 1
