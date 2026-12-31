#!/usr/bin/env python3
"""Scripted UCI engine used only by tools/tests/selftest.py.

This is NOT a chess bot.  It plays random legal moves quickly and can inject
failures at the Nth move request so the match harness's robustness paths can
be tested without GPU work.

Modes: normal, crash, hang, illegal, nomove.  --after N fails on request N.
FAKE_TAG in the environment is echoed in `id author` to test env handling.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

import chess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["normal", "crash", "hang", "illegal", "nomove"], default="normal"
    )
    parser.add_argument("--after", type=int, default=1)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    board = chess.Board()
    requested = 0
    tag = os.environ.get("FAKE_TAG", "none")

    def send(line: str) -> None:
        print(line, flush=True)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]

        if cmd == "uci":
            send(f"id name FakeUCI-{args.mode}")
            send(f"id author selftest-env={tag}")
            if args.mode == "normal":
                send("option name FakeTag type string default none")
                send("option name FakeSpin type spin default 1 min 0 max 10")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "setoption":
            name = value = ""
            if "name" in parts:
                i = parts.index("name")
                try:
                    j = parts.index("value", i + 1)
                except ValueError:
                    j = len(parts)
                name = " ".join(parts[i + 1 : j])
                value = " ".join(parts[j + 1 :]) if j < len(parts) else ""
            print(f"info string setoption {name}={value}", file=sys.stderr, flush=True)
        elif cmd == "position":
            if len(parts) < 2:
                continue
            moves_at = parts.index("moves") if "moves" in parts else len(parts)
            if parts[1] == "startpos":
                board = chess.Board()
            elif parts[1] == "fen":
                board = chess.Board(" ".join(parts[2:moves_at]))
            else:
                board = chess.Board()
            for token in parts[moves_at + 1 :]:
                board.push_uci(token)
        elif cmd == "go":
            requested += 1
            if requested >= args.after:
                if args.mode == "crash":
                    print("fake engine: crash requested", file=sys.stderr, flush=True)
                    os._exit(3)
                if args.mode == "hang":
                    # Ignore stop and never answer; the harness must kill us.
                    while True:
                        time.sleep(1.0)
                if args.mode == "illegal":
                    send("bestmove a1a1")
                    continue
                if args.mode == "nomove":
                    send("bestmove (none)")
                    continue
            if args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
            legal = list(board.legal_moves)
            if not legal:
                send("bestmove 0000")
                continue
            move = rng.choice(legal)
            send(f"bestmove {move.uci()}")
        elif cmd == "stop":
            # Synchronous random player: nothing to stop, except in hang mode.
            pass
        elif cmd == "quit":
            return


if __name__ == "__main__":
    main()
