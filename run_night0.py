"""Start a fresh service, replay Night 0 against it and stop the service again.

The service keeps every night's state for as long as it lives (§6), so a replay has
to run against a service that has never seen that session before. This script makes
that automatic:

    ./.venv/Scripts/python.exe run_night0.py
    ./.venv/Scripts/python.exe run_night0.py --port 8010
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PYTHON = HERE / ".venv" / "Scripts" / "python.exe"


def free_port() -> int:
    """A port nothing is listening on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_health(port: int, timeout: float = 30.0) -> bool:
    """Wait until the service answers GET /health."""
    import httpx

    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=2.0)
            if response.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="port (default: a free one)")
    parser.add_argument("--keep", action="store_true", help="leave the service running")
    args = parser.parse_args(argv)

    port = args.port or free_port()
    base_url = f"http://127.0.0.1:{port}"

    print(f"Starting the service on {base_url}")
    server = subprocess.Popen(
        [
            str(PYTHON),
            "-m",
            "uvicorn",
            "main:app",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(HERE),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    try:
        if not wait_for_health(port):
            print("the service did not become ready")
            if server.poll() is not None:
                print(server.stdout.read().decode(errors="replace") if server.stdout else "")
            return 1

        env = dict(os.environ, NIGHT_WATCH_BASE_URL=base_url)
        result = subprocess.run(
            [str(PYTHON), "test_night0.py", "--base-url", base_url],
            cwd=str(HERE),
            env=env,
        )
        return result.returncode
    finally:
        if args.keep:
            print(f"The service is still running on {base_url}")
        else:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
            print("The service was stopped.")


if __name__ == "__main__":
    sys.exit(main())
