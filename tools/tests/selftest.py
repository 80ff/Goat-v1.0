#!/usr/bin/env python3
"""Self-tests for tools/match.py using the scripted fake UCI engine.

No GPU and no real chess engine is used.  Run from anywhere:

    python tools/tests/selftest.py

Covered: command/JSON parsing, cwd/env/{python}/UCI options, paired openings,
PGN/CSV/move-log output, score arithmetic, and crash, hang/timeout, illegal
move, no-move and startup-failure handling.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import chess.pgn

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
ROOT = TOOLS.parent
MATCH = TOOLS / "match.py"
FAKE = HERE / "fake_uci.py"
RESULTS = TOOLS / "results" / "selftest"


def run_match(args: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(MATCH), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def summary(prefix: Path) -> dict:
    return json.loads(Path(f"{prefix}.summary.json").read_text(encoding="utf-8"))


def csv_rows(prefix: Path) -> list[dict[str, str]]:
    with open(f"{prefix}.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pgn_games(prefix: Path) -> list[chess.pgn.Game]:
    games: list[chess.pgn.Game] = []
    with open(f"{prefix}.pgn", encoding="utf-8") as handle:
        while True:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            games.append(game)
    return games


def fake_argv(mode: str, extra: list[str] | None = None) -> list[str]:
    return [sys.executable, str(FAKE), "--mode", mode, "--seed", "7", *(extra or [])]


def test_parsing() -> None:
    json_spec = json.dumps(
        {
            "cmd": ["python", "uci.py", "runs/final.pt"],
            "cwd": str(TOOLS),
            "name": "JsonA",
            "env": {"A": "1"},
            "options": {"Threads": 1},
        }
    )
    proc = run_match(
        ["--a", json_spec, "--b", "python uci.py", "--a-cwd", str(ROOT), "--dry-run"]
    )
    check(proc.returncode == 0, f"dry-run JSON failed: {proc.stderr}")
    parsed = json.loads(proc.stdout)
    check(parsed["a"]["label"] == "JsonA", "JSON name not used")
    check(parsed["a"]["argv"] == ["python", "uci.py", "runs/final.pt"], "JSON argv wrong")
    check(parsed["a"]["cwd"] == str(ROOT), "--a-cwd should override JSON cwd")
    check(parsed["a"]["cwd_explicit"] is True, "cwd_explicit should be true")
    check(parsed["a"]["env_overrides"] == {"A": "1"}, "env not parsed")
    check(parsed["a"]["options"] == {"Threads": 1}, "options not parsed")
    check(parsed["b"]["label"] == "B", "default B label should be 'B'")
    if os.name == "nt":
        proc = run_match(["--a", r"python C:\Users\foo\uci.py --sims 64", "--b", "python uci.py", "--dry-run"])
        check(proc.returncode == 0, f"dry-run Windows path failed: {proc.stderr}")
        parsed = json.loads(proc.stdout)
        check(
            parsed["a"]["argv"] == ["python", r"C:\Users\foo\uci.py", "--sims", "64"],
            f"Windows backslash path mangled: {parsed['a']['argv']!r}",
        )
    proc = run_match(["--a", "{python} x.py", "--b", "python y.py", "--dry-run"])
    parsed = json.loads(proc.stdout)
    check(parsed["a"]["argv"][0] == sys.executable, "{python} was not expanded")
    bad = run_match(["--a", "{not json", "--b", "python y.py", "--dry-run"])
    check(bad.returncode == 2, "malformed JSON spec should exit 2")
    print("PASS parsing: command string, JSON array/object, cwd override, {python}, Windows paths")


def test_normal() -> None:
    prefix = RESULTS / "normal"
    spec_path = RESULTS / "engine_a.json"
    spec = {
        "cmd": ["{python}", "tests/fake_uci.py", "--mode", "normal", "--seed", "11", "--delay-ms", "1"],
        "cwd": str(TOOLS),
        "name": "FakeA",
        "env": {"FAKE_TAG": "hello"},
        "options": {"FakeTag": "hello", "FakeSpin": 2},
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    proc = run_match(
        [
            "--a", f"@{spec_path}",
            "--b", "{python} tests/fake_uci.py --mode normal --seed 22 --delay-ms 1",
            "--b-cwd", str(TOOLS),
            "--b-name", "FakeB",
            "--games", "2",
            "--movetime", "30",
            "--opening-plies", "4",
            "--seed", "5",
            "--max-plies", "60",
            "--out", str(prefix),
            "--move-log",
            "--engine-logs",
        ]
    )
    check(proc.returncode == 0, f"normal match exit {proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    data = summary(prefix)
    check(data["match"]["complete"] and data["match"]["games_completed"] == 2, "normal: not complete")
    check(data["match"]["outcome"] == "complete" and data["match"]["exit_code"] == 0, "normal: status wrong")
    check(data["engines"]["a"]["uci_id"].get("author") == "selftest-env=hello", "env not passed to engine A")
    check(data["engines"]["a"]["cwd"] == str(TOOLS), "JSON cwd not respected")
    check(data["engines"]["a"]["command"][0] == sys.executable, "{python} not expanded in JSON list")
    check(data["engines"]["a"]["option_overrides"] == {"FakeTag": "hello", "FakeSpin": 2}, "options missing")
    check(data["engines"]["b"]["command"][0] == sys.executable, "{python} not expanded in plain string")
    check(data["engines"]["b"]["command"][1] == "tests/fake_uci.py", "plain string argv wrong")
    check(data["engines"]["b"]["cwd"] == str(TOOLS), "--b-cwd not respected")
    check(data["engines"]["a"]["process_starts"] == 1 and data["engines"]["b"]["process_starts"] == 1, "unexpected restarts")
    check(data["result"]["forfeits"]["a"] == 0 and data["result"]["forfeits"]["b"] == 0, "unexpected forfeit")
    check(data["latency_ms"]["a"]["moves"] > 0 and data["latency_ms"]["b"]["moves"] > 0, "latency missing")
    log = Path(f"{prefix}.A.stderr.log").read_text(encoding="utf-8", errors="replace")
    check("setoption FakeTag=hello" in log, f"UCI option FakeTag not applied; log={log!r}")
    check("setoption FakeSpin=2" in log, f"UCI option FakeSpin not applied; log={log!r}")
    rows = csv_rows(prefix)
    check(len(rows) == 2, "CSV should have 2 games")
    check(rows[0]["opening"] == rows[1]["opening"], "paired opening mismatch")
    check(rows[0]["a_color"] == "white" and rows[1]["a_color"] == "black", "colors not alternating")
    check(rows[0]["white"] == "FakeA" and rows[0]["black"] == "FakeB", "game 1 colors wrong")
    check(rows[1]["white"] == "FakeB" and rows[1]["black"] == "FakeA", "game 2 colors wrong")
    result = data["result"]
    expected_a = result["a_wins"] + 0.5 * result["draws"]
    check(abs(result["a_score"] - expected_a) < 1e-9, "a_score total mismatch")
    check(abs(result["b_score"] - (result["games"] - expected_a)) < 1e-9, "b_score total mismatch")
    check(abs(result["a_score_per_game"] - expected_a / result["games"]) < 1e-9, "a_score_per_game mismatch")
    for row in rows:
        check(int(row["plies"]) <= 60, "max_plies not enforced")
        check(abs(float(row["a_score_cum"]) - (float(row["a_wins_cum"]) + 0.5 * float(row["draws_cum"]))) < 1e-9, "cumulative score wrong")
    games = pgn_games(prefix)
    check(len(games) == 2, "PGN should contain 2 games")
    for game in games:
        check(game.headers["Result"] in ("1-0", "0-1", "1/2-1/2"), "PGN Result header missing")
        check(game.headers["White"] in ("FakeA", "FakeB"), "PGN White header wrong")
        check(len(list(game.mainline_moves())) <= 60, "PGN plies exceed max_plies")
    moves_lines = Path(f"{prefix}.moves.csv").read_text(encoding="utf-8").splitlines()
    check(len(moves_lines) > 1 and moves_lines[0].startswith("game,ply,side,engine,color,move,latency_ms,ok"), "move log header wrong")
    print("PASS normal: JSON/@file/cwd/env/options/{python}, paired openings, PGN/CSV/move-log, score math")


def check_forfeit_run(prefix: Path, kind: str, expected_starts: int = 2) -> dict:
    data = summary(prefix)
    check(data["match"]["complete"] and data["match"]["games_completed"] == 2, f"{kind}: match not complete")
    check(data["match"]["exit_code"] == 0 and data["match"]["outcome"] == "complete", f"{kind}: wrong status")
    check(data["result"]["forfeits"]["a"] == 2 and data["result"]["forfeits"]["b"] == 0, f"{kind}: forfeit counts wrong")
    check(data["result"]["terminations"].get(kind) == 2, f"{kind}: terminations={data['result']['terminations']}")
    check(data["engines"]["a"]["process_starts"] == expected_starts, f"{kind}: A starts={data['engines']['a']['process_starts']}")
    rows = csv_rows(prefix)
    check(len(rows) == 2, f"{kind}: CSV rows")
    check(all(row["forfeit_by"] == "A" and row["termination"] == kind for row in rows), f"{kind}: CSV forfeit fields")
    check(rows[0]["result"] == "0-1" and rows[1]["result"] == "1-0", f"{kind}: awarded results wrong")
    games = pgn_games(prefix)
    check(len(games) == 2, f"{kind}: PGN games")
    for game in games:
        check(game.headers["Termination"] == kind, f"{kind}: PGN Termination")
        check(game.headers["TerminationDetail"], f"{kind}: PGN TerminationDetail missing")
        check(game.headers["Result"] in ("0-1", "1-0"), f"{kind}: PGN result not decisive")
    return data


def test_crash() -> None:
    prefix = RESULTS / "crash"
    # Plain command string with quoted Windows paths (tests shlex handling too).
    a_cmd = f'"{sys.executable}" "{FAKE}" --mode crash --after 1 --seed 7'
    b_cmd = f'"{sys.executable}" "{FAKE}" --mode normal --seed 8'
    proc = run_match(
        [
            "--a", a_cmd, "--b", b_cmd,
            "--a-name", "CrashA", "--b-name", "FakeB",
            "--games", "2", "--movetime", "20", "--opening-plies", "0", "--seed", "7",
            "--max-plies", "40", "--timeout-grace", "0.5",
            "--out", str(prefix), "--move-log",
        ]
    )
    check(proc.returncode == 0, f"crash: exit {proc.returncode}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    data = check_forfeit_run(prefix, "crash")
    check(data["latency_ms"]["a"]["moves"] == 0, "crash: A should have no successful moves")
    print("PASS crash: forfeit, restart, match continues, PGN/CSV awarded correctly")


def test_timeout() -> None:
    prefix = RESULTS / "timeout"
    started = time.perf_counter()
    proc = run_match(
        [
            "--a", json.dumps(fake_argv("hang", ["--after", "1"])),
            "--b", json.dumps(fake_argv("normal")),
            "--a-name", "HangA", "--b-name", "FakeB",
            "--games", "2", "--movetime", "20", "--opening-plies", "0", "--seed", "7",
            "--max-plies", "40", "--timeout-grace", "0.4",
            "--out", str(prefix), "--move-log",
        ],
        timeout=60,
    )
    wall = time.perf_counter() - started
    check(proc.returncode == 0, f"timeout: exit {proc.returncode}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    data = check_forfeit_run(prefix, "timeout")
    check(wall < 20.0, f"timeout: match took too long ({wall:.1f}s); hung engine may not have been killed")
    details = " ".join(row["detail"] for row in csv_rows(prefix))
    check("hard timeout" in details, "timeout: detail missing hard timeout explanation")
    print(f"PASS timeout/hang: force-killed hung engine, forfeits, restarted, wall {wall:.1f}s")


def test_illegal_and_nomove() -> None:
    for mode, kind in (("illegal", "illegal_move"), ("nomove", "no_move")):
        prefix = RESULTS / mode
        proc = run_match(
            [
                "--a", json.dumps(fake_argv(mode, ["--after", "1"])),
                "--b", json.dumps(fake_argv("normal")),
                "--a-name", f"{mode}A", "--b-name", "FakeB",
                "--games", "2", "--movetime", "20", "--opening-plies", "0", "--seed", "7",
                "--max-plies", "40", "--timeout-grace", "0.5",
                "--out", str(prefix), "--move-log",
            ]
        )
        check(proc.returncode == 0, f"{mode}: exit {proc.returncode}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        check_forfeit_run(prefix, kind)
        print(f"PASS {mode}: classified as {kind}, forfeited and restarted")


def test_startup_failure() -> None:
    prefix = RESULTS / "startup_failure"
    proc = run_match(
        [
            "--a", "C:/nonexistent/definitely_not_an_engine.exe",
            "--b", json.dumps(fake_argv("normal")),
            "--games", "2", "--movetime", "20", "--opening-plies", "0",
            "--startup-timeout", "5",
            "--out", str(prefix),
        ],
        timeout=30,
    )
    check(proc.returncode == 2, f"startup failure: exit {proc.returncode}, stderr={proc.stderr[-800:]}")
    check("[fatal]" in proc.stderr, "startup failure: missing [fatal] message")
    check(not Path(f"{prefix}.summary.json").exists(), "startup failure should not write a summary")
    print("PASS startup failure: exit 2 with clear [fatal] error, no game output")


def main() -> int:
    if RESULTS.exists():
        resolved = RESULTS.resolve()
        check(resolved.is_relative_to((TOOLS / "results").resolve()), "refusing to clean unexpected path")
        shutil.rmtree(RESULTS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"selftest outputs: {RESULTS}")
    tests = [
        test_parsing,
        test_normal,
        test_crash,
        test_timeout,
        test_illegal_and_nomove,
        test_startup_failure,
    ]
    for test in tests:
        test()
    print(f"ALL {len(tests)} SELFTEST GROUPS PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as exc:
        print(f"SELFTEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
