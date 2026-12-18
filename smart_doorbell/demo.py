"""Run an unseen day using the uploaded Team 28 firmware and local A1 server."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time

import requests
from serial.tools.list_ports import comports

from board_link import Board

ROOT = Path(__file__).resolve().parent
A1 = ROOT / ".battery" if (ROOT / ".battery").is_dir() else ROOT.parent
URL = "http://127.0.0.1:8001"
HUB = "http://127.0.0.1:8000"


def ensure_server(stack, url, module, folder):
    def health():
        try:
            response = requests.get(url + "/health", timeout=2)
        except requests.ConnectionError:
            return None
        response.raise_for_status()
        return response.json()

    info = health()
    if info is None:
        env = dict(os.environ, A1_URL=URL, A1_MOCK="0", A1_DIR="")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", module, "--port",
                                 url.split(":")[-1], "--log-level", "warning"], cwd=folder, env=env)
        stack.callback(proc.wait)
        stack.callback(proc.terminate)
        for _ in range(150):
            info = health()
            if info is not None or proc.poll() is not None:
                break
            time.sleep(.2)
    if not info:
        raise SystemExit(f"Server did not start at {url}")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=int)
    parser.add_argument("--port")
    parser.add_argument("--seconds", type=int, help="short rehearsal only")
    args = parser.parse_args()
    ports = [p.device for p in comports() if p.vid == 0x303A]
    if not args.port and len(ports) != 1:
        parser.error("Select the ESP32 native USB port with --port")
    port = args.port or ports[0]
    with ExitStack() as stack:
        if ensure_server(stack, URL, "app.main:app", A1).get("team") != 28:
            raise SystemExit("Expected the Team 28 battery service")
        if ensure_server(stack, HUB, "hub.app:app", ROOT).get("a1") != URL:
            raise SystemExit("Expected the local Assignment 1 server, check hub settings")
        board = Board(port)
        try:
            info = board.info()
            for model in ("word", "gesture"):
                if [info[f"{model}_{k}"] for k in ("model", "place", "kernel")] != ["qat8","sram","simd"]:
                    raise SystemExit(f"Check {model} firmware and placement: {info}")
        finally:
            board.close()
        common = ["--team", "28", "--day", str(args.day)]
        subprocess.run([sys.executable, "door_scene.py", *common], cwd=ROOT, check=True)
        extra = ["--seconds", str(args.seconds)] if args.seconds else []
        subprocess.run([sys.executable, "-u", "play_scene.py", *common, "--port", port,
                        "--hub", HUB, "--tag", "rehearsal" if extra else "demo", *extra,
                        "--set", "word_hop=10", "word_thr=0.8", "word_need=2", "word_cool=1",
                        "gest_hop=10", "gest_thr=0.88", "gest_need=2", "gest_cool=2", "awake=6"],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
