"""UCI relay used by lichess-bot.

Launches the native GOAT v1.0 engine as `engine.exe uci runs/final.bin` and relays
UCI traffic between lichess-bot and the engine over stdin/stdout.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine.exe"
WEIGHTS = ROOT / "runs" / "final.bin"


def main() -> int:
    if not ENGINE.is_file():
        print(f"Missing engine executable: {ENGINE}", file=sys.stderr)
        return 1
    if not WEIGHTS.is_file():
        print(f"Missing weights: {WEIGHTS}", file=sys.stderr)
        return 1

    proc = subprocess.Popen(
        [str(ENGINE), "uci", str(WEIGHTS)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    def pump_input() -> None:
        try:
            while True:
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    break
                proc.stdin.write(chunk)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    reader = threading.Thread(target=pump_input, daemon=True)
    reader.start()
    try:
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
    finally:
        try:
            proc.terminate()
        except OSError:
            pass
    return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
