#!/usr/bin/env python3
"""Aggregate completed tools/match.py CSV game files into one full-match result."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def normal_ci(scores: list[float], z: float = 1.96):
    n = len(scores)
    if n == 0:
        return None, None
    mean = sum(scores) / n
    if n == 1:
        return mean, None
    var = sum((x - mean) ** 2 for x in scores) / (n - 1)
    se = math.sqrt(var / n)
    return max(0.0, mean - z * se), min(1.0, mean + z * se)


def elo_diff(score: float):
    if score <= 0.0 or score >= 1.0:
        return None
    return -400.0 * math.log10(1.0 / score - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    args = ap.parse_args()

    rows = []
    for pattern in args.csvs:
        for p in sorted(Path().glob(pattern)) if any(c in pattern for c in "*?[") else [Path(pattern)]:
            with p.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if not r.get("game"):
                        continue
                    r["_source"] = p.name
                    rows.append(r)
    if not rows:
        raise SystemExit("no game rows found")

    a_scores = [float(r["a_score"]) for r in rows]
    n = len(rows)
    a_wins = sum(1 for s in a_scores if s == 1.0)
    draws = sum(1 for s in a_scores if s == 0.5)
    b_wins = sum(1 for s in a_scores if s == 0.0)
    a_score = sum(a_scores) / n
    b_score = 1.0 - a_score
    lo, hi = normal_ci(a_scores)
    elo = elo_diff(a_score)
    elo_lo = elo_diff(lo) if lo and 0 < lo < 1 else None
    elo_hi = elo_diff(hi) if hi and 0 < hi < 1 else None
    forfeits = sum(1 for r in rows if (r.get("forfeit_by") or "").strip())

    summary = {
        "a": args.a_name,
        "b": args.b_name,
        "games": n,
        "a_wins": a_wins,
        "draws": draws,
        "b_wins": b_wins,
        "a_score": a_score,
        "b_score": b_score,
        "a_score_percent": round(100 * a_score, 2),
        "elo_a_minus_b": round(elo, 1) if elo is not None else None,
        "elo_ci95": [round(elo_lo, 1) if elo_lo is not None else None,
                     round(elo_hi, 1) if elo_hi is not None else None],
        "forfeits": forfeits,
        "sources": sorted({r["_source"] for r in rows}),
        "a_as_white": {
            "games": sum(1 for r in rows if r["a_color"] == "white"),
            "score": sum(float(r["a_score"]) for r in rows if r["a_color"] == "white"),
        },
        "a_as_black": {
            "games": sum(1 for r in rows if r["a_color"] == "black"),
            "score": sum(float(r["a_score"]) for r in rows if r["a_color"] == "black"),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{args.a_name} vs {args.b_name}: {n} games | W/D/L {a_wins}/{draws}/{b_wins} | "
          f"{args.a_name} score {a_score*100:.1f}% ({sum(a_scores):g}/{n})")
    if elo is not None:
        ci = f"95% CI {elo_lo:.0f}..{elo_hi:.0f}" if elo_lo is not None and elo_hi is not None else "95% CI not finite"
        print(f"Elo ({args.a_name} - {args.b_name}): {elo:+.0f} ({ci})")
    print(f"forfeits: {forfeits}; wrote {out}")


if __name__ == "__main__":
    main()
