#!/usr/bin/env python3
"""Run a full colour-balanced match in parallel chunks and aggregate the result.

Example (100 games, 4 workers, 100 ms per move):
  python tools/run_full_match.py --games 100 --workers 4 --seed 1000 \
      --out tools/results/final_100g
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--movetime", type=int, default=100)
    ap.add_argument("--opening-plies", type=int, default=8)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--timeout-grace", type=float, default=5.0)
    ap.add_argument("--a", default="v1/engine.exe uci v1/runs/latest.bin")
    ap.add_argument("--b", default=(ROOT / "engine.exe").as_posix() + " uci " + (ROOT / "runs" / "final.bin").as_posix())
    ap.add_argument("--a-name", default="v1")
    ap.add_argument("--b-name", default="goat-v1.0")
    ap.add_argument("--out", type=Path, default=ROOT / "tools" / "results" / "final_100g")
    args = ap.parse_args()

    match_py = ROOT / "tools" / "match.py"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base, rem = divmod(args.games, args.workers)
    chunks = [base + (1 if i < rem else 0) for i in range(args.workers) if base + (1 if i < rem else 0) > 0]
    procs = []
    csvs = []
    for i, n in enumerate(chunks):
        prefix = args.out.with_name(args.out.name + f"_part{i + 1}")
        cmd = [sys.executable, str(match_py),
               "--a", args.a, "--b", args.b,
               "--a-name", args.a_name, "--b-name", args.b_name,
               "--games", str(n), "--movetime", str(args.movetime),
               "--opening-plies", str(args.opening_plies), "--max-plies", str(args.max_plies),
               "--timeout-grace", str(args.timeout_grace), "--seed", str(args.seed + i * 1009),
               "--move-log", "--out", str(prefix)]
        print("starting:", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=str(ROOT)))
        csvs.append(str(prefix) + ".csv")
    for i, p in enumerate(procs):
        rc = p.wait()
        print(f"chunk {i + 1} exit={rc}", flush=True)
        if rc != 0:
            raise SystemExit(f"chunk {i + 1} failed with exit code {rc}")
    summary = str(args.out) + "_combined.json"
    subprocess.run([sys.executable, str(ROOT / "tools" / "aggregate.py"), *csvs,
                    "--out", summary, "--a-name", args.a_name, "--b-name", args.b_name], check=True)


if __name__ == "__main__":
    main()
