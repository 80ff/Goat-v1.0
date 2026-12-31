#!/usr/bin/env python3
"""Head-to-head UCI chess match harness.

Drives two UCI engines with python-chess (one game at a time), alternating
colors, paired random openings, a per-move time limit and a hard timeout.
Writes PGN, per-game CSV, an optional per-move CSV, and a JSON/text summary
with W/D/L, score, approximate Elo difference and 95% confidence interval.

Run `python tools/match.py --help` or see tools/README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import shlex
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import chess
import chess.engine
import chess.pgn
from chess.engine import EngineError, EngineTerminatedError, Limit, SimpleEngine

VERSION = "1.0.0"
EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_CONFIG = 2
EXIT_ABORTED = 3
EXIT_INTERRUPTED = 130
Z95 = 1.959963984540054

CSV_FIELDS = [
    "game",
    "pair",
    "a_color",
    "white",
    "black",
    "opening",
    "result",
    "a_result",
    "a_score",
    "termination",
    "forfeit_by",
    "detail",
    "plies",
    "a_moves",
    "b_moves",
    "a_avg_ms",
    "a_max_ms",
    "b_avg_ms",
    "b_max_ms",
    "a_wins_cum",
    "draws_cum",
    "b_wins_cum",
    "a_score_cum",
    "elapsed_s",
]

MOVE_LOG_FIELDS = [
    "game",
    "ply",
    "side",
    "engine",
    "color",
    "move",
    "latency_ms",
    "ok",
    "failure",
    "detail",
]


class ConfigError(Exception):
    """Invalid command line / engine specification."""


class EngineStartError(Exception):
    """An engine could not be launched or initialised."""


class EngineMoveFailure(Exception):
    """A move request failed; the game is forfeited by the engine at fault."""

    def __init__(self, kind: str, detail: str, elapsed_ms: float | None = None):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.elapsed_ms = elapsed_ms


@dataclass
class EngineSpec:
    side: str
    argv: list[str]
    cwd: str | None
    label: str
    env: dict[str, str] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    source: str = ""


@dataclass
class GameResult:
    record: dict[str, Any]
    pgn_game: chess.pgn.Game
    a_latencies: list[float]
    b_latencies: list[float]


# ---------------------------------------------------------------------------
# Small text / formatting helpers


def one_line(text: Any, max_len: int = 800) -> str:
    s = " ".join(str(text).split())
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def clean_label(label: str) -> str:
    s = "".join(ch if ch.isprintable() else " " for ch in label)
    s = s.replace('"', "'").replace("\\", "/")
    return " ".join(s.split()).strip()


def pgn_header_value(value: Any) -> str:
    s = one_line(value, 240)
    return s.replace("\\", "/").replace('"', "'")


def pgn_comment_text(value: Any) -> str:
    s = one_line(value, 1200)
    return s.replace("{", "(").replace("}", ")")


def display_command(argv: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def fmt_elo(value: float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        if math.isinf(value):
            return "+inf" if value > 0 else "-inf"
        if abs(value) < 0.05:
            return "0.0"
    return f"{value:+.1f}"


def finite(value: Any, nd: int = 3) -> Any:
    """Return a JSON-safe rounded number (None for NaN/Inf)."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        rounded = round(value, nd)
        return 0.0 if rounded == 0 else rounded
    return value


def _uci_name(engine_id: dict[str, Any]) -> str:
    name = engine_id.get("name") if engine_id else None
    return one_line(name, 100) if name else "unknown"


# ---------------------------------------------------------------------------
# Command-line specification parsing


def split_command_string(text: str) -> list[str]:
    """Split a command template shell-style, keeping Windows paths intact.

    On Windows shlex runs in non-POSIX mode so backslashes are literal; paired
    surrounding quotes are removed.  On other platforms normal POSIX shlex
    splitting is used.  ``{python}`` expands to the running interpreter.
    """
    text = text.strip()
    if not text:
        return []
    try:
        if os.name == "nt":
            tokens = shlex.split(text, posix=False)
            argv: list[str] = []
            for token in tokens:
                if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
                    token = token[1:-1]
                argv.append(token.replace("{python}", sys.executable))
            return argv
        tokens = shlex.split(text, posix=True)
        return [token.replace("{python}", sys.executable) for token in tokens]
    except ValueError as exc:
        raise ConfigError(f"cannot parse command {text!r}: {exc}") from exc


def parse_engine_arg(
    raw: str,
    side: str,
    cwd_override: str | None,
    name_override: str | None,
) -> EngineSpec:
    """Parse --a / --b: a command string, a JSON array, or a JSON object.

    JSON object keys: cmd (string or string array; aliases command/argv),
    cwd, name, env (string->string), options (name->scalar).
    """
    original = raw
    text = raw.strip()
    if not text:
        raise ConfigError(f"--{side.lower()} command is empty")

    command: Any = None
    cwd: str | None = None
    name: str | None = None
    env: dict[str, str] = {}
    options: dict[str, Any] = {}
    lower_side = side.lower()

    # Convenience for Windows shells, which mangle quotes in JSON arguments:
    # --b "@tools/engine_b.json" reads the JSON specification from a file.
    if text.startswith("@"):
        spec_path = Path(text[1:].strip()).expanduser()
        try:
            text = spec_path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            raise ConfigError(
                f"--{lower_side} could not read JSON spec file {spec_path}: {exc}"
            ) from exc
        if not text:
            raise ConfigError(f"--{lower_side} JSON spec file {spec_path} is empty")

    # Note: "{python}" is the interpreter placeholder, not JSON.
    if text.startswith("[") or (text.startswith("{") and not text.startswith("{python}")):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"--{lower_side} looks like JSON but failed to parse: {exc}") from exc
        if isinstance(obj, list):
            if not obj or not all(isinstance(item, str) and item for item in obj):
                raise ConfigError(f"--{lower_side} JSON array must be a non-empty list of strings")
            command = [item.replace("{python}", sys.executable) for item in obj]
        elif isinstance(obj, dict):
            unknown = set(obj) - {"cmd", "command", "argv", "cwd", "name", "env", "options"}
            if unknown:
                raise ConfigError(f"--{lower_side} JSON has unknown key(s): {sorted(unknown)}")
            for key in ("cmd", "command", "argv"):
                if key in obj:
                    if command is not None:
                        raise ConfigError(
                            f"--{lower_side} JSON must not specify more than one of cmd/command/argv"
                        )
                    command = obj[key]
            if command is None:
                raise ConfigError(f"--{lower_side} JSON object needs 'cmd' (string or list)")
            if isinstance(command, str):
                command = split_command_string(command)
            elif isinstance(command, list):
                if not command or not all(isinstance(item, str) and item for item in command):
                    raise ConfigError(f"--{lower_side} JSON 'cmd' list must contain non-empty strings")
                command = [item.replace("{python}", sys.executable) for item in command]
            else:
                raise ConfigError(f"--{lower_side} JSON 'cmd' must be a string or a list of strings")
            if obj.get("cwd") is not None:
                if not isinstance(obj["cwd"], str) or not obj["cwd"].strip():
                    raise ConfigError(f"--{lower_side} JSON 'cwd' must be a non-empty string")
                cwd = obj["cwd"]
            if obj.get("name") is not None:
                if not isinstance(obj["name"], str) or not obj["name"].strip():
                    raise ConfigError(f"--{lower_side} JSON 'name' must be a non-empty string")
                name = obj["name"]
            if obj.get("env") is not None:
                if not isinstance(obj["env"], dict):
                    raise ConfigError(f"--{lower_side} JSON 'env' must be an object of string values")
                for key, value in obj["env"].items():
                    if not isinstance(key, str) or not key or not isinstance(value, str):
                        raise ConfigError(
                            f"--{lower_side} JSON 'env' must map non-empty strings to strings"
                        )
                env = dict(obj["env"])
            if obj.get("options") is not None:
                if not isinstance(obj["options"], dict):
                    raise ConfigError(f"--{lower_side} JSON 'options' must be an object")
                for key, value in obj["options"].items():
                    if not isinstance(key, str) or not key or not isinstance(value, (str, int, float, bool)):
                        raise ConfigError(
                            f"--{lower_side} JSON 'options' values must be strings, numbers or booleans"
                        )
                options = dict(obj["options"])
        else:
            raise ConfigError(f"--{lower_side} JSON must be an object or an array of strings")
    else:
        command = split_command_string(text)

    if not command or not isinstance(command[0], str) or not command[0]:
        raise ConfigError(f"--{lower_side} command is empty")

    if cwd_override is not None:
        cwd = cwd_override
    resolved_cwd: str | None = None
    if cwd is not None:
        cwd_path = Path(cwd).expanduser()
        if not cwd_path.is_absolute():
            cwd_path = Path.cwd() / cwd_path
        cwd_path = cwd_path.resolve()
        if not cwd_path.is_dir():
            raise ConfigError(f"--{lower_side} working directory does not exist: {cwd_path}")
        resolved_cwd = str(cwd_path)

    chosen_name = name_override if name_override is not None else (name if name is not None else side.upper())
    label = clean_label(chosen_name)
    if not label:
        raise ConfigError(f"--{lower_side} engine name is empty")

    return EngineSpec(
        side=side.upper(),
        argv=list(command),
        cwd=resolved_cwd,
        label=label,
        env=env,
        options=options,
        source=original,
    )


def spec_to_dict(spec: EngineSpec) -> dict[str, Any]:
    return {
        "label": spec.label,
        "argv": spec.argv,
        "command_text": display_command(spec.argv),
        "cwd": spec.cwd if spec.cwd is not None else os.getcwd(),
        "cwd_explicit": spec.cwd is not None,
        "env_overrides": spec.env,
        "options": spec.options,
    }


# ---------------------------------------------------------------------------
# Engine process management


class EngineHandle:
    """Owns one UCI engine process and makes every move request fail safely."""

    def __init__(
        self,
        side: str,
        spec: EngineSpec,
        startup_timeout: float,
        timeout_grace: float,
        stderr_path: Path | None = None,
    ):
        self.side = side
        self.spec = spec
        self.startup_timeout = float(startup_timeout)
        self.timeout_grace = float(timeout_grace)
        self.stderr_path = stderr_path
        self.engine: SimpleEngine | None = None
        self.id: dict[str, Any] = {}
        self.declared_options: list[str] = []
        self.start_count = 0
        self._stderr_file: Any = None
        self._stderr_started = False

    # -- lifecycle ---------------------------------------------------------

    def _child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        # Python engines writing UCI without an explicit flush would otherwise
        # block indefinitely on a buffered pipe.
        env["PYTHONUNBUFFERED"] = "1"
        env.update(self.spec.env)
        return env

    def _stderr_tail(self, limit: int = 1500) -> str:
        if self.stderr_path is None:
            return ""
        try:
            with open(self.stderr_path, "rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - limit))
                data = handle.read()
        except OSError:
            return ""
        return one_line(data.decode("utf-8", errors="replace"), limit)

    def _start_failure_message(self, exc: Exception, phase: str) -> str:
        detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        message = (
            f"engine {self.spec.label} [{self.side}] failed to {phase} "
            f"(startup timeout {self.startup_timeout:g}s, command: {display_command(self.spec.argv)})"
        )
        if self.spec.cwd:
            message += f", cwd: {self.spec.cwd}"
        message += f": {detail}"
        tail = self._stderr_tail()
        if tail:
            message += f" | stderr tail: {tail}"
        return one_line(message, 2000)

    def _close_stderr(self) -> None:
        handle, self._stderr_file = self._stderr_file, None
        if handle is not None:
            try:
                handle.flush()
            except Exception:
                pass
            try:
                handle.close()
            except Exception:
                pass

    def start(self) -> dict[str, Any]:
        if self.engine is not None:
            self.stop(force=True)

        popen_kwargs: dict[str, Any] = {}
        if self.stderr_path is not None:
            try:
                self.stderr_path.parent.mkdir(parents=True, exist_ok=True)
                mode = "ab" if self._stderr_started else "wb"
                self._stderr_file = open(self.stderr_path, mode, buffering=0)
                self._stderr_started = True
                popen_kwargs["stderr"] = self._stderr_file
            except OSError as exc:
                self._close_stderr()
                raise EngineStartError(
                    f"engine {self.spec.label} [{self.side}] could not open stderr log "
                    f"{self.stderr_path}: {exc}"
                ) from exc

        try:
            engine = SimpleEngine.popen_uci(
                self.spec.argv,
                cwd=self.spec.cwd,
                env=self._child_env(),
                timeout=self.startup_timeout,
                **popen_kwargs,
            )
        except Exception as exc:
            self._close_stderr()
            raise EngineStartError(self._start_failure_message(exc, "start")) from exc

        # SimpleEngine.play() uses engine.timeout + limit.time as its hard
        # deadline.  Setting timeout to the grace period therefore gives
        # movetime + grace for every move; ping()/quit() are bounded by grace.
        engine.timeout = self.timeout_grace
        self.engine = engine
        self.id = dict(engine.id)
        self.declared_options = sorted(engine.options.keys())

        if self.spec.options:
            try:
                engine.configure(self.spec.options)
                engine.ping()
            except Exception as exc:
                self.stop(force=True)
                raise EngineStartError(self._start_failure_message(exc, "apply UCI options")) from exc

        self.start_count += 1
        return self.id

    def stop(self, force: bool = False) -> None:
        """Stop the engine.  force=True kills immediately (needed after a hang)."""
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                already_dead = engine.returncode.done()
            except Exception:
                already_dead = False
            if force or already_dead:
                self._force_kill(engine)
            else:
                try:
                    engine.quit()
                except Exception:
                    self._force_kill(engine)
                else:
                    try:
                        engine.close()
                    except Exception:
                        pass
                    try:
                        engine.returncode.result(timeout=2.0)
                    except Exception:
                        pass
        self._close_stderr()

    @staticmethod
    def _force_kill(engine: SimpleEngine) -> None:
        transport = getattr(engine, "transport", None)
        if transport is not None:
            try:
                transport.kill()
            except Exception:
                pass
        try:
            engine.close()
        except Exception:
            pass
        try:
            engine.returncode.result(timeout=3.0)
        except Exception:
            pass

    def ensure_started(self) -> None:
        if self.engine is None:
            self.start()

    def new_game(self) -> None:
        """Send ucinewgame + isready; restart once if the engine is unhealthy."""
        self.ensure_started()
        engine = self.engine
        if engine is None:  # pragma: no cover - defensive
            raise EngineStartError(f"engine {self.spec.label} [{self.side}] is not running")
        try:
            engine.protocol._ucinewgame()  # SimpleEngine exposes no public ucinewgame()
            engine.ping()
            return
        except Exception as first_exc:
            self.stop(force=True)
        try:
            self.start()
            engine = self.engine
            if engine is None:  # pragma: no cover - defensive
                raise EngineStartError("engine did not start")
            engine.protocol._ucinewgame()
            engine.ping()
        except Exception as second_exc:
            self.stop(force=True)
            raise EngineStartError(
                f"engine {self.spec.label} [{self.side}] did not answer ucinewgame/isready; "
                f"first error: {one_line(first_exc, 400)}; after restart: {one_line(second_exc, 800)}"
            ) from second_exc

    # -- moves -------------------------------------------------------------

    def play(self, board: chess.Board, movetime_s: float) -> tuple[chess.Move, float]:
        """Ask for one move; return (move, wall_ms) or raise EngineMoveFailure."""
        engine = self.engine
        if engine is None:
            raise EngineMoveFailure("crash", "engine is not running", None)
        start = time.perf_counter()
        try:
            result = engine.play(board, Limit(time=movetime_s))
        except (TimeoutError, asyncio.TimeoutError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stop(force=True)
            hard_ms = (movetime_s + self.timeout_grace) * 1000.0
            detail = (
                f"no bestmove within hard timeout {hard_ms:.0f} ms "
                f"(movetime {movetime_s * 1000:.0f} ms + grace {self.timeout_grace * 1000:.0f} ms)"
            )
            raise EngineMoveFailure("timeout", detail, elapsed_ms) from exc
        except EngineTerminatedError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stop(force=True)
            raise EngineMoveFailure(
                "crash", f"engine process terminated unexpectedly: {exc}", elapsed_ms
            ) from exc
        except EngineError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stop(force=True)
            text = str(exc)
            low = text.lower()
            if "illegal" in low or "invalid" in low:
                kind = "illegal_move"
            elif "terminated" in low or "died" in low or "dead" in low:
                kind = "crash"
            else:
                kind = "protocol_error"
            raise EngineMoveFailure(kind, f"engine error: {one_line(text, 500)}", elapsed_ms) from exc
        except (BrokenPipeError, ConnectionError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stop(force=True)
            raise EngineMoveFailure(
                "crash", f"engine pipe/process error: {type(exc).__name__}: {exc}", elapsed_ms
            ) from exc
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.stop(force=True)
            raise EngineMoveFailure(
                "protocol_error", f"{type(exc).__name__}: {one_line(exc, 500)}", elapsed_ms
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        move = result.move
        if move is None:
            self.stop(force=True)
            raise EngineMoveFailure(
                "no_move", "engine returned no move although legal moves exist", elapsed_ms
            )
        if move not in board.legal_moves:
            self.stop(force=True)
            raise EngineMoveFailure(
                "illegal_move", f"engine returned illegal move {move.uci()}", elapsed_ms
            )
        return move, elapsed_ms


# ---------------------------------------------------------------------------
# Openings, PGN, statistics


def generate_opening(opening_plies: int, seed: int, pair_index: int) -> list[chess.Move]:
    """Deterministic random legal opening for one game pair."""
    if opening_plies <= 0:
        return []
    rng = random.Random(f"goat-match:{seed}:{pair_index}")
    board = chess.Board()
    moves: list[chess.Move] = []
    for _ in range(opening_plies):
        if board.outcome(claim_draw=True) is not None:
            break
        legal = list(board.legal_moves)
        if not legal:
            break
        move = rng.choice(legal)
        moves.append(move)
        board.push(move)
    return moves


def make_pgn_game(board: chess.Board, headers: dict[str, str], comment: str | None) -> chess.pgn.Game:
    game = chess.pgn.Game()
    for key, value in headers.items():
        game.headers[key] = pgn_header_value(value)
    node = game
    for move in board.move_stack:
        node = node.add_main_variation(move)
    if comment and board.move_stack:
        node.comment = pgn_comment_text(comment)
    return game


def elo_from_score(score: float) -> float:
    if score <= 0.0:
        return float("-inf")
    if score >= 1.0:
        return float("inf")
    return -400.0 * math.log10(1.0 / score - 1.0)


def wilson_interval(p: float, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def analyze_scores(scores: list[float]) -> dict[str, Any]:
    """Score, logistic Elo, and an approximate 95% CI for A's expected score.

    Normal approximation from the sample variance of per-game scores when the
    sample varies.  If every game has the identical score (variance zero), the
    normal CI degenerates, so a Wilson score interval is used as a fallback.
    """
    n = len(scores)
    mean = sum(scores) / n if n else 0.0
    out: dict[str, Any] = {
        "games": n,
        "score": mean,
        "elo": elo_from_score(mean) if n else None,
        "score_se": None,
        "score_ci95": None,
        "elo_ci95": None,
        "elo_se": None,
        "ci_method": None,
    }
    if n >= 2:
        variance = sum((score - mean) ** 2 for score in scores) / (n - 1)
        if variance > 0.0:
            se = math.sqrt(variance / n)
            lo_score = max(0.0, min(1.0, mean - Z95 * se))
            hi_score = min(1.0, max(0.0, mean + Z95 * se))
            method = "normal approximation from sample variance of per-game scores"
            elo_se = (
                (400.0 / math.log(10.0)) * se / (mean * (1.0 - mean))
                if 0.0 < mean < 1.0
                else None
            )
        else:
            se = 0.0
            lo_score, hi_score = wilson_interval(mean, n)
            method = "Wilson score interval fallback (zero sample variance: all game scores identical)"
            elo_se = None
        out["score_se"] = se
        out["score_ci95"] = [lo_score, hi_score]
        out["elo_ci95"] = [elo_from_score(lo_score), elo_from_score(hi_score)]
        out["elo_se"] = elo_se
        out["ci_method"] = method
    return out


def latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "moves": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
            "total_ms": 0.0,
        }
    ordered = sorted(values)
    n = len(ordered)
    position = 0.95 * (n - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    p95 = ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
    return {
        "moves": n,
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": p95,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "total_ms": sum(ordered),
    }


# ---------------------------------------------------------------------------
# One game


def play_game(
    *,
    game_no: int,
    pair_no: int,
    opening_moves: list[chess.Move],
    a_is_white: bool,
    engine_a: EngineHandle,
    engine_b: EngineHandle,
    prep_errors: dict[str, str],
    movetime_ms: int,
    max_plies: int,
    event_name: str,
    date_str: str,
    log_move: Callable[[dict[str, Any]], None] | None,
) -> GameResult:
    started = time.perf_counter()
    a_color = "white" if a_is_white else "black"
    b_color = "black" if a_is_white else "white"
    white_label = engine_a.spec.label if a_is_white else engine_b.spec.label
    black_label = engine_b.spec.label if a_is_white else engine_a.spec.label
    opening_uci = " ".join(move.uci() for move in opening_moves) if opening_moves else "startpos"

    board = chess.Board()
    for move in opening_moves:
        board.push(move)

    a_latencies: list[float] = []
    b_latencies: list[float] = []
    a_moves = 0
    b_moves = 0
    forfeit_by = ""
    termination = ""
    detail = ""
    result = ""

    def log_row(
        *,
        ply: int,
        side: str,
        label: str,
        color: str,
        move: str,
        latency_ms: float | None,
        ok: bool,
        failure: str = "",
        explanation: str = "",
    ) -> None:
        if log_move is None:
            return
        log_move(
            {
                "game": game_no,
                "ply": ply,
                "side": side,
                "engine": label,
                "color": color,
                "move": move,
                "latency_ms": "" if latency_ms is None else round(latency_ms, 3),
                "ok": "yes" if ok else "no",
                "failure": failure,
                "detail": one_line(explanation, 600),
            }
        )

    def award_forfeit(
        *,
        side: str,
        kind: str,
        explanation: str,
        elapsed_ms: float | None,
        ply: int,
        color: str,
    ) -> None:
        nonlocal result, termination, forfeit_by, detail
        forfeit_by = side
        termination = kind
        if side == "A":
            result = "0-1" if a_is_white else "1-0"
            winner = "B"
            label = engine_a.spec.label
        else:
            result = "1-0" if a_is_white else "0-1"
            winner = "A"
            label = engine_b.spec.label
        detail = (
            f"{label} ({side}, {color}) failed on ply {ply}: {explanation}; "
            f"game awarded to {winner}"
        )
        log_row(
            ply=ply,
            side=side,
            label=label,
            color=color,
            move="",
            latency_ms=elapsed_ms,
            ok=False,
            failure=kind,
            explanation=explanation,
        )

    if prep_errors:
        side = "A" if "A" in prep_errors else "B"
        color = "white" if ((side == "A") == a_is_white) else "black"
        award_forfeit(
            side=side,
            kind="startup_failure",
            explanation=f"engine could not be started/reset: {prep_errors[side]}",
            elapsed_ms=None,
            ply=len(opening_moves) + 1,
            color=color,
        )
    else:
        while True:
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                if outcome.winner is None:
                    result = "1/2-1/2"
                elif outcome.winner == chess.WHITE:
                    result = "1-0"
                else:
                    result = "0-1"
                termination = getattr(outcome.termination, "name", str(outcome.termination)).lower()
                if opening_moves and board.ply() == len(opening_moves):
                    detail = "the paired random opening ended the game"
                break
            if board.ply() >= max_plies:
                result = "1/2-1/2"
                termination = "max_plies"
                detail = f"move limit of {max_plies} plies reached; adjudicated as a draw"
                break

            white_to_move = board.turn == chess.WHITE
            mover_side = "A" if (white_to_move == a_is_white) else "B"
            mover = engine_a if mover_side == "A" else engine_b
            color = "white" if white_to_move else "black"
            ply_to_move = board.ply() + 1
            try:
                move, elapsed_ms = mover.play(board, movetime_ms / 1000.0)
            except EngineMoveFailure as exc:
                award_forfeit(
                    side=mover_side,
                    kind=exc.kind,
                    explanation=exc.detail,
                    elapsed_ms=exc.elapsed_ms,
                    ply=ply_to_move,
                    color=color,
                )
                break

            board.push(move)
            if mover_side == "A":
                a_moves += 1
                a_latencies.append(elapsed_ms)
            else:
                b_moves += 1
                b_latencies.append(elapsed_ms)
            log_row(
                ply=board.ply(),
                side=mover_side,
                label=mover.spec.label,
                color=color,
                move=move.uci(),
                latency_ms=elapsed_ms,
                ok=True,
            )

    elapsed_s = time.perf_counter() - started
    if result == "1/2-1/2":
        a_score = 0.5
        a_result = "draw"
    elif (result == "1-0") == a_is_white:
        a_score = 1.0
        a_result = "win"
    else:
        a_score = 0.0
        a_result = "loss"

    headers = {
        "Event": event_name,
        "Site": "local",
        "Date": date_str,
        "Round": str(game_no),
        "White": white_label,
        "Black": black_label,
        "Result": result,
        "TimeControl": f"{movetime_ms}ms/move",
        "Termination": termination,
        "PlyCount": str(board.ply()),
        "OpeningMoves": opening_uci,
        "AEngine": engine_a.spec.label,
        "BEngine": engine_b.spec.label,
        "Annotator": f"tools/match.py {VERSION}",
    }
    if detail:
        # Custom tag: also covers zero-move forfeits, where PGN writers may
        # omit a root comment.
        headers["TerminationDetail"] = detail
    pgn_game = make_pgn_game(board, headers, detail or None)

    record: dict[str, Any] = {
        "game": game_no,
        "pair": pair_no,
        "a_color": a_color,
        "white": white_label,
        "black": black_label,
        "opening": opening_uci,
        "result": result,
        "a_result": a_result,
        "a_score": a_score,
        "termination": termination,
        "forfeit_by": forfeit_by,
        "detail": one_line(detail),
        "plies": board.ply(),
        "a_moves": a_moves,
        "b_moves": b_moves,
        "a_avg_ms": round(statistics.fmean(a_latencies), 3) if a_latencies else "",
        "a_max_ms": round(max(a_latencies), 3) if a_latencies else "",
        "b_avg_ms": round(statistics.fmean(b_latencies), 3) if b_latencies else "",
        "b_max_ms": round(max(b_latencies), 3) if b_latencies else "",
        "elapsed_s": round(elapsed_s, 3),
    }
    return GameResult(
        record=record,
        pgn_game=pgn_game,
        a_latencies=a_latencies,
        b_latencies=b_latencies,
    )


# ---------------------------------------------------------------------------
# Summary building


def build_summary(
    *,
    records: list[dict[str, Any]],
    latencies: dict[str, list[float]],
    specs: dict[str, EngineSpec],
    engines: dict[str, EngineHandle],
    args: argparse.Namespace,
    paths: dict[str, Path],
    started_utc: str,
    finished_utc: str,
    elapsed_s: float,
    outcome: str,
    exit_code: int,
    interrupted: bool,
    abort_reason: str | None,
    fatal_error: BaseException | None,
) -> dict[str, Any]:
    n = len(records)
    scores = [float(record["a_score"]) for record in records]
    a_score_total = sum(scores)
    a_wins = sum(1 for record in records if record["a_result"] == "win")
    draws = sum(1 for record in records if record["a_result"] == "draw")
    b_wins = sum(1 for record in records if record["a_result"] == "loss")
    stats = analyze_scores(scores)
    elo_ci = stats.get("elo_ci95")
    elo_ci_text = [fmt_elo(value) for value in elo_ci] if elo_ci else None
    error_plusminus = None
    if elo_ci and all(value is not None and math.isfinite(value) for value in elo_ci):
        error_plusminus = finite((elo_ci[1] - elo_ci[0]) / 2.0)

    def split_color(color: str) -> dict[str, Any]:
        rows = [record for record in records if record["a_color"] == color]
        wins = sum(1 for row in rows if row["a_result"] == "win")
        drew = sum(1 for row in rows if row["a_result"] == "draw")
        lost = sum(1 for row in rows if row["a_result"] == "loss")
        score = sum(row["a_score"] for row in rows)
        return {
            "games": len(rows),
            "a_wins": wins,
            "draws": drew,
            "a_losses": lost,
            "a_score": finite(score, 2),
            "a_score_pct": finite(100.0 * score / len(rows), 2) if rows else None,
        }

    terminations = dict(sorted(Counter(record["termination"] for record in records).items()))
    forfeit_a_games = [record["game"] for record in records if record["forfeit_by"] == "A"]
    forfeit_b_games = [record["game"] for record in records if record["forfeit_by"] == "B"]

    def latency_json(side: str) -> dict[str, Any]:
        stats_lat = latency_stats(latencies[side])
        out: dict[str, Any] = {"moves": stats_lat["moves"]}
        for key in ("mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms", "total_ms"):
            out[key] = finite(stats_lat[key], 3)
        out["total_s"] = finite((stats_lat["total_ms"] or 0.0) / 1000.0, 3)
        return out

    def engine_json(side: str) -> dict[str, Any]:
        spec = specs[side]
        handle = engines[side]
        extra_keys = sorted(spec.env.keys())
        return {
            "label": spec.label,
            "command": spec.argv,
            "command_text": display_command(spec.argv),
            "cwd": spec.cwd if spec.cwd is not None else os.getcwd(),
            "cwd_source": "explicit" if spec.cwd is not None else "inherited from harness",
            "env_overrides": spec.env,
            "option_overrides": spec.options,
            "uci_id": dict(handle.id),
            "uci_declared_options": list(handle.declared_options),
            "process_starts": handle.start_count,
        }

    files = {
        key: str(path.resolve())
        for key, path in paths.items()
        if key in {"pgn", "csv", "summary_json", "summary_txt", "moves", "a_stderr", "b_stderr"}
    }

    summary: dict[str, Any] = {
        "harness": {
            "name": "tools/match.py",
            "version": VERSION,
            "python": sys.version.split()[0],
            "python_chess": chess.__version__,
            "platform": sys.platform,
        },
        "match": {
            "event": f"goat-v1.0 match {Path(args.out).name}",
            "games_requested": args.games,
            "games_completed": n,
            "complete": outcome == "complete",
            "outcome": outcome,
            "exit_code": exit_code,
            "interrupted": interrupted,
            "abort_reason": abort_reason,
            "error": None if fatal_error is None else f"{type(fatal_error).__name__}: {fatal_error}",
            "movetime_ms": args.movetime,
            "timeout_grace_s": args.timeout_grace,
            "per_move_hard_timeout_ms": round(args.movetime + args.timeout_grace * 1000.0, 1),
            "startup_timeout_s": args.startup_timeout,
            "opening_plies": args.opening_plies,
            "opening_scheme": (
                "paired random legal moves: the same opening is played twice, once with "
                "each color assignment; A plays White on odd-numbered games"
            ),
            "seed": args.seed,
            "max_plies": args.max_plies,
            "color_rule": "A plays White on odd-numbered games and Black on even-numbered games",
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "elapsed_s": finite(elapsed_s, 3),
        },
        "engines": {"a": engine_json("A"), "b": engine_json("B")},
        "result": {
            "games": n,
            "a_wins": a_wins,
            "draws": draws,
            "b_wins": b_wins,
            "a_score": finite(a_score_total, 4),
            "b_score": finite(n - a_score_total, 4),
            "a_score_pct": finite(100.0 * stats["score"], 3) if n else None,
            "b_score_pct": finite(100.0 * (1.0 - stats["score"]), 3) if n else None,
            "a_score_per_game": finite(stats["score"], 4) if n else None,
            "b_score_per_game": finite(1.0 - stats["score"], 4) if n else None,
            "a_score_se": finite(stats.get("score_se"), 5),
            "a_score_ci95": (
                [finite(value, 5) for value in stats["score_ci95"]]
                if stats.get("score_ci95")
                else None
            ),
            "a_score_ci95_pct": (
                [finite(100.0 * value, 3) for value in stats["score_ci95"]]
                if stats.get("score_ci95")
                else None
            ),
            "elo_diff": {
                "perspective": "A minus B",
                "point": finite(stats["elo"]),
                "text": fmt_elo(stats["elo"]),
                "ci95": [finite(value) for value in elo_ci] if elo_ci else None,
                "ci95_text": elo_ci_text,
                "error_plusminus": error_plusminus,
                "se": finite(stats.get("elo_se")),
                "ci_method": stats.get("ci_method"),
                "formula": (
                    "400*log10(score/(1-score)) where score is A's match score "
                    "(win=1, draw=0.5, loss=0); positive favors A"
                ),
            },
            "by_color": {
                "a_as_white": split_color("white"),
                "a_as_black": split_color("black"),
            },
            "terminations": terminations,
            "forfeits": {
                "a": len(forfeit_a_games),
                "b": len(forfeit_b_games),
                "a_games": forfeit_a_games,
                "b_games": forfeit_b_games,
            },
        },
        "latency_ms": {
            "measurement": (
                "wall-clock time around chess.engine.SimpleEngine.play(board, Limit(time=movetime/1000)); "
                "includes UCI IPC overhead; excludes opening moves and game setup; successful moves "
                "from completed games only; timeout/crash failures are excluded"
            ),
            "a": latency_json("A"),
            "b": latency_json("B"),
        },
        "files": files,
        "notes": [
            "a_score/b_score are total match points from A's perspective (win=1, draw=0.5, loss=0). "
            "a_score_per_game is A's mean score per game; a_score_ci95 and the Elo estimate are computed "
            "from that per-game scoring rate.",
            "Elo difference is a logistic estimate from the match score. The 95% CI is approximate and "
            "treats games as independent; paired openings and a fixed set of engines make this a "
            "useful but not exact error bar.",
            "If all game scores are identical, the normal CI degenerates and a Wilson score interval "
            "is used instead; when a bound reaches 0 or 1 the Elo bound is reported as +/-inf.",
            "Games ending in a claimable draw (threefold repetition or 50-move rule) are adjudicated "
            "via python-chess outcome(claim_draw=True). Games reaching --max-plies are adjudicated draws.",
            "Timeouts, crashes, illegal/no-move responses and startup/reset failures forfeit the game "
            "for the engine at fault; the engine process is killed and restarted for the next game.",
            "Opening moves are generated from the fixed seed and pair index; engine play itself may be "
            "non-deterministic depending on the engine.",
        ],
    }
    return summary


def format_summary_text(summary: dict[str, Any]) -> str:
    match = summary["match"]
    engines = summary["engines"]
    result = summary["result"]
    latency = summary["latency_ms"]
    lines: list[str] = []
    bar = "=" * 24
    lines.append(f"{bar} MATCH SUMMARY {bar}")
    status = "COMPLETE" if match["complete"] else f"INCOMPLETE ({match['outcome']})"
    lines.append(
        f"Status: {status} | games: {match['games_completed']}/{match['games_requested']} | "
        f"elapsed: {match['elapsed_s']:.1f}s | exit code: {match['exit_code']}"
    )
    if match.get("error"):
        lines.append(f"Error: {match['error']}")
    if match.get("abort_reason"):
        lines.append(f"Abort reason: {match['abort_reason']}")
    for key, tag in (("a", "A"), ("b", "B")):
        engine = engines[key]
        lines.append(
            f"{tag} = {engine['label']} | UCI id: {_uci_name(engine['uci_id'])} | "
            f"process starts: {engine['process_starts']} | cwd: {engine['cwd']}"
        )
        lines.append(f"    cmd: {engine['command_text']}")
    lines.append(
        f"Settings: movetime={match['movetime_ms']}ms | opening_plies={match['opening_plies']} | "
        f"seed={match['seed']} | max_plies={match['max_plies']} | "
        f"timeout_grace={match['timeout_grace_s']}s | startup_timeout={match['startup_timeout_s']}s"
    )
    lines.append("")
    if result["games"] > 0:
        lines.append(
            f"Games: {result['games']} | A wins: {result['a_wins']} | Draws: {result['draws']} | "
            f"B wins: {result['b_wins']}"
        )
        lines.append(
            f"A score: {result['a_score']:g}/{result['games']} = {result['a_score_pct']:.1f}% | "
            f"B score: {result['b_score']:g}/{result['games']} = {result['b_score_pct']:.1f}%"
        )
        ed = result["elo_diff"]
        if ed["ci95_text"]:
            ci_text = f"95% CI {ed['ci95_text'][0]} .. {ed['ci95_text'][1]}"
        else:
            ci_text = "95% CI n/a"
        lines.append(f"Elo difference (A - B): {ed['text']}  ({ci_text})")
        lines.append(f"  method: {ed['ci_method'] or 'n/a'}")
        if result["a_score_ci95_pct"]:
            ci = result["a_score_ci95_pct"]
            lines.append(f"A score 95% CI: {ci[0]:.1f}% .. {ci[1]:.1f}%")

        def fmt_split(label: str, split: dict[str, Any]) -> str:
            if split["games"] == 0:
                return f"{label}: 0 games"
            return (
                f"{label}: {split['a_wins']}W {split['draws']}D {split['a_losses']}L, "
                f"{split['a_score']:g}/{split['games']} ({split['a_score_pct']:.1f}%)"
            )

        lines.append(
            fmt_split("A as White", result["by_color"]["a_as_white"])
            + " | "
            + fmt_split("A as Black", result["by_color"]["a_as_black"])
        )
        terms = ", ".join(f"{key}={value}" for key, value in result["terminations"].items()) or "none"
        lines.append(f"Terminations: {terms}")
        forfeits = result["forfeits"]
        forfeit_text = f"A={forfeits['a']}, B={forfeits['b']}"
        if forfeits["a_games"]:
            forfeit_text += f" (A games: {forfeits['a_games']})"
        if forfeits["b_games"]:
            forfeit_text += f" (B games: {forfeits['b_games']})"
        lines.append(f"Forfeits (counted as losses): {forfeit_text}")
        lines.append("Latency of successful moves (wall clock, ms):")
        for key, engine in (("a", engines["a"]), ("b", engines["b"])):
            stats = latency[key]
            if stats["moves"]:
                lines.append(
                    f"  {key.upper()} {engine['label']}: n={stats['moves']}, mean={stats['mean_ms']:.1f}, "
                    f"median={stats['median_ms']:.1f}, p95={stats['p95_ms']:.1f}, max={stats['max_ms']:.1f}"
                )
            else:
                lines.append(f"  {key.upper()} {engine['label']}: n=0")
    else:
        lines.append("No games completed.")
    lines.append("")
    lines.append("Files:")
    for key, path in summary["files"].items():
        lines.append(f"  {key}: {path}")
    lines.append(
        "Note: Elo/CI are approximate; forfeits count as losses; claimable draws are adjudicated. "
        "See the JSON summary for exact conventions."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a head-to-head UCI chess match between two engines with paired random openings, "
            "alternating colors, per-move wall-clock limits, hard timeouts, crash forfeits, "
            "PGN/CSV/move-log output and an approximate Elo difference with 95% CI."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Engine arguments (--a / --b):\n"
            "  * a command string, split shell-style (use forward slashes or quote paths with spaces);\n"
            "  * a JSON array of argv strings; or\n"
            "  * a JSON object: {\"cmd\": str|list, \"cwd\": str, \"name\": str, \"env\": {..}, \"options\": {..}}.\n"
            "  * @path/to/spec.json reads a JSON object/array from a file (easiest on Windows).\n"
            "  {python} in any command token expands to the interpreter running this script.\n"
            "  --a-cwd/--b-cwd override the JSON cwd. Relative cwd is resolved from this process's cwd.\n"
            "  PYTHONUNBUFFERED=1 is set for child engines (override in JSON env if needed).\n"
            "\n"
            "Examples:\n"
            "  python tools/match.py --a \"v1/engine.exe uci v1/runs/latest.bin\" \\\n"
            "      --b \"{python} uci.py runs/final.pt\" --b-cwd \".\" \\\n"
            "      --a-name v1 --b-name GOAT v1.0 --games 20 --movetime 100 --opening-plies 8 --seed 42 --out tools/results/v2_vs_v1\n"
        ),
    )
    parser.add_argument(
        "--a",
        required=True,
        metavar="SPEC",
        help="engine A: command string or JSON (see below); A plays White on odd games",
    )
    parser.add_argument("--b", required=True, metavar="SPEC", help="engine B: command string or JSON")
    parser.add_argument("--a-cwd", default=None, metavar="DIR", help="working directory for engine A (overrides JSON)")
    parser.add_argument("--b-cwd", default=None, metavar="DIR", help="working directory for engine B (overrides JSON)")
    parser.add_argument("--a-name", default=None, metavar="NAME", help="label for engine A (default: JSON name or 'A')")
    parser.add_argument("--b-name", default=None, metavar="NAME", help="label for engine B (default: JSON name or 'B')")
    parser.add_argument("--games", type=int, default=20, metavar="N", help="number of games (default: 20)")
    parser.add_argument(
        "--movetime", type=int, default=100, metavar="MS", help="per-move time limit in milliseconds (default: 100)"
    )
    parser.add_argument(
        "--opening-plies",
        type=int,
        default=8,
        metavar="N",
        help="random legal opening plies, paired across colors; 0 = start from the initial position (default: 8)",
    )
    parser.add_argument("--seed", type=int, default=42, metavar="INT", help="RNG seed for openings (default: 42)")
    parser.add_argument(
        "--max-plies", type=int, default=400, metavar="N", help="adjudicate as draw after N total plies (default: 400)"
    )
    parser.add_argument(
        "--timeout-grace",
        type=float,
        default=5.0,
        metavar="SEC",
        help="hard timeout = movetime + grace; a late bestmove forfeits the game (default: 5.0)",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=60.0,
        metavar="SEC",
        help="seconds allowed for UCI startup/handshake (default: 60)",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PREFIX",
        help="output path prefix; writes PREFIX.pgn, PREFIX.csv, PREFIX.summary.json, PREFIX.summary.txt",
    )
    parser.add_argument(
        "--move-log",
        action="store_true",
        help="also write PREFIX.moves.csv with every move/attempt, latency, ok/failure and detail",
    )
    parser.add_argument(
        "--engine-logs",
        action="store_true",
        help="redirect engine stderr to PREFIX.A.stderr.log and PREFIX.B.stderr.log",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="parse and print the two engine specs, then exit without running"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser


def validate_runtime_args(args: argparse.Namespace) -> None:
    errors: list[str] = []
    if args.games < 1:
        errors.append("--games must be >= 1")
    if args.movetime < 1:
        errors.append("--movetime must be >= 1 (milliseconds)")
    if args.opening_plies < 0:
        errors.append("--opening-plies must be >= 0")
    if args.max_plies < 2:
        errors.append("--max-plies must be >= 2")
    if args.opening_plies >= args.max_plies:
        errors.append("--opening-plies must be smaller than --max-plies")
    if not math.isfinite(args.timeout_grace) or args.timeout_grace <= 0:
        errors.append("--timeout-grace must be a finite number > 0 seconds")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        errors.append("--startup-timeout must be a finite number > 0 seconds")
    if not args.out:
        errors.append("--out is required unless --dry-run is used")
    else:
        if args.out.endswith(("/", "\\")):
            errors.append("--out must be a file prefix, not a directory path")
        elif Path(args.out).is_dir():
            errors.append("--out must be a file prefix, not an existing directory")
    if errors:
        raise ConfigError("; ".join(errors))


def close_quietly(handle: Any) -> None:
    if handle is not None:
        try:
            handle.flush()
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        spec_a = parse_engine_arg(args.a, "A", args.a_cwd, args.a_name)
        spec_b = parse_engine_arg(args.b, "B", args.b_cwd, args.b_name)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    specs = {"A": spec_a, "B": spec_b}

    if args.dry_run:
        print(json.dumps({"a": spec_to_dict(spec_a), "b": spec_to_dict(spec_b)}, indent=2, ensure_ascii=False))
        return EXIT_OK

    try:
        validate_runtime_args(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    out_prefix = Path(args.out)
    try:
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create output directory {out_prefix.parent}: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    paths: dict[str, Path] = {
        "pgn": Path(f"{out_prefix}.pgn"),
        "csv": Path(f"{out_prefix}.csv"),
        "summary_json": Path(f"{out_prefix}.summary.json"),
        "summary_txt": Path(f"{out_prefix}.summary.txt"),
    }
    if args.move_log:
        paths["moves"] = Path(f"{out_prefix}.moves.csv")
    if args.engine_logs:
        paths["a_stderr"] = Path(f"{out_prefix}.A.stderr.log")
        paths["b_stderr"] = Path(f"{out_prefix}.B.stderr.log")

    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        print(f"[warn] overwriting existing output file(s): {', '.join(existing)}", flush=True)

    started_dt = datetime.now(timezone.utc)
    started_utc = started_dt.isoformat(timespec="seconds").replace("+00:00", "Z")
    date_str = started_dt.strftime("%Y.%m.%d")
    event_name = f"goat-v1.0 match {out_prefix.name}"
    match_start = time.perf_counter()

    engine_a = EngineHandle(
        "A", spec_a, args.startup_timeout, args.timeout_grace, paths.get("a_stderr")
    )
    engine_b = EngineHandle(
        "B", spec_b, args.startup_timeout, args.timeout_grace, paths.get("b_stderr")
    )
    engines = {"A": engine_a, "B": engine_b}

    records: list[dict[str, Any]] = []
    latencies: dict[str, list[float]] = {"A": [], "B": []}
    pgn_f = csv_f = moves_f = None
    csv_writer = moves_writer = None
    completed_cleanly = False
    interrupted = False
    fatal: BaseException | None = None
    abort_reason: str | None = None
    exit_code = EXIT_OK
    outcome = "partial"
    game_no = 0

    try:
        try:
            engine_a.start()
            engine_b.start()
        except EngineStartError as exc:
            print(f"[fatal] {exc}", file=sys.stderr, flush=True)
            exit_code = EXIT_CONFIG
            return EXIT_CONFIG

        print("=" * 78, flush=True)
        print(f"chess match: A = {spec_a.label} | B = {spec_b.label}", flush=True)
        for key, handle in (("A", engine_a), ("B", engine_b)):
            spec = specs[key]
            cwd_text = spec.cwd if spec.cwd is not None else os.getcwd() + " (inherited)"
            print(
                f"{key}: {spec.label} | UCI id: {_uci_name(handle.id)} | starts: {handle.start_count} | "
                f"cmd: {display_command(spec.argv)} | cwd: {cwd_text}",
                flush=True,
            )
        print(
            f"settings: games={args.games}, movetime={args.movetime}ms, "
            f"opening_plies={args.opening_plies} (paired random, seed={args.seed}), "
            f"max_plies={args.max_plies}, hard_timeout={args.movetime + args.timeout_grace * 1000:.0f}ms/move, "
            f"startup_timeout={args.startup_timeout:g}s",
            flush=True,
        )
        print(
            "outputs: "
            + ", ".join(str(paths[key]) for key in ("pgn", "csv", "summary_json", "summary_txt"))
            + (f", {paths['moves']}" if "moves" in paths else "")
            + (f", {paths['a_stderr']}, {paths['b_stderr']}" if "a_stderr" in paths else ""),
            flush=True,
        )
        print("=" * 78, flush=True)

        try:
            pgn_f = open(paths["pgn"], "w", encoding="utf-8", newline="\n")
            csv_f = open(paths["csv"], "w", encoding="utf-8", newline="")
            csv_writer = csv.DictWriter(csv_f, fieldnames=CSV_FIELDS, restval="", extrasaction="ignore")
            csv_writer.writeheader()
            csv_f.flush()
            if args.move_log:
                moves_f = open(paths["moves"], "w", encoding="utf-8", newline="")
                moves_writer = csv.DictWriter(
                    moves_f, fieldnames=MOVE_LOG_FIELDS, restval="", extrasaction="ignore"
                )
                moves_writer.writeheader()
                moves_f.flush()
        except OSError as exc:
            print(f"[fatal] cannot open output files: {exc}", file=sys.stderr, flush=True)
            exit_code = EXIT_CONFIG
            return EXIT_CONFIG

        def log_move(row: dict[str, Any]) -> None:
            if moves_writer is None or moves_f is None:
                return
            moves_writer.writerow({key: row.get(key, "") for key in MOVE_LOG_FIELDS})
            moves_f.flush()

        width = len(str(args.games))
        cum_wins = cum_draws = cum_losses = 0
        cum_score = 0.0

        for game_no in range(1, args.games + 1):
            pair_index = (game_no - 1) // 2
            pair_no = pair_index + 1
            a_is_white = game_no % 2 == 1
            opening_moves = generate_opening(args.opening_plies, args.seed, pair_index)
            opening_uci = " ".join(move.uci() for move in opening_moves) if opening_moves else "startpos"
            white_label = spec_a.label if a_is_white else spec_b.label
            black_label = spec_b.label if a_is_white else spec_a.label

            # Reset both engines for a new game.  Failures are retried once
            # inside new_game(); if still broken, that engine forfeits.
            prep_errors: dict[str, str] = {}
            for side, handle in (("A", engine_a), ("B", engine_b)):
                try:
                    handle.ensure_started()
                    handle.new_game()
                except Exception as exc:
                    prep_errors[side] = one_line(exc, 800)
                    handle.stop(force=True)
            if len(prep_errors) == 2:
                abort_reason = (
                    f"both engines failed before game {game_no}: "
                    f"A: {prep_errors['A']} | B: {prep_errors['B']}"
                )
                print(f"[abort] {abort_reason}", file=sys.stderr, flush=True)
                exit_code = EXIT_ABORTED
                break

            print(
                f"[{game_no:>{width}}/{args.games}] {white_label} (W) vs {black_label} (B) | "
                f"opening: {opening_uci}",
                flush=True,
            )
            game_result = play_game(
                game_no=game_no,
                pair_no=pair_no,
                opening_moves=opening_moves,
                a_is_white=a_is_white,
                engine_a=engine_a,
                engine_b=engine_b,
                prep_errors=prep_errors,
                movetime_ms=args.movetime,
                max_plies=args.max_plies,
                event_name=event_name,
                date_str=date_str,
                log_move=log_move if args.move_log else None,
            )
            record = game_result.record

            if record["a_result"] == "win":
                cum_wins += 1
            elif record["a_result"] == "draw":
                cum_draws += 1
            else:
                cum_losses += 1
            cum_score += float(record["a_score"])
            played = len(records) + 1
            record.update(
                {
                    "a_wins_cum": cum_wins,
                    "draws_cum": cum_draws,
                    "b_wins_cum": cum_losses,
                    "a_score_cum": cum_score,
                }
            )

            # Incremental output: a completed game survives later failures.
            assert pgn_f is not None and csv_f is not None and csv_writer is not None
            csv_writer.writerow({key: record.get(key, "") for key in CSV_FIELDS})
            csv_f.flush()
            pgn_f.write(str(game_result.pgn_game).rstrip() + "\n\n")
            pgn_f.flush()

            records.append(record)
            latencies["A"].extend(game_result.a_latencies)
            latencies["B"].extend(game_result.b_latencies)

            forfeit_text = f" ({record['forfeit_by']} forfeits)" if record["forfeit_by"] else ""
            running_elo = elo_from_score(cum_score / played)
            print(
                f"          -> {record['result']} {record['termination']}{forfeit_text} | "
                f"{record['plies']} plies | {record['elapsed_s']:.1f}s | "
                f"running A: {cum_wins}W {cum_draws}D {cum_losses}L = {cum_score:g}/{played} "
                f"({100.0 * cum_score / played:.1f}%) Elo {fmt_elo(running_elo)}",
                flush=True,
            )
            if record["detail"] and record["forfeit_by"]:
                print(f"          detail: {one_line(record['detail'], 500)}", flush=True)
        else:
            completed_cleanly = True

    except KeyboardInterrupt:
        interrupted = True
        print("\n[interrupted] stopping match; partial results will be recorded", file=sys.stderr, flush=True)
    except Exception as exc:  # harness bug or unexpected I/O failure
        fatal = exc
        traceback.print_exc()
    finally:
        for handle in (pgn_f, csv_f, moves_f):
            close_quietly(handle)
        force_cleanup = not completed_cleanly
        for handle in (engine_a, engine_b):
            try:
                handle.stop(force=force_cleanup)
            except Exception:
                pass

    finished_dt = datetime.now(timezone.utc)
    finished_utc = finished_dt.isoformat(timespec="seconds").replace("+00:00", "Z")
    elapsed_s = time.perf_counter() - match_start

    if interrupted:
        outcome, exit_code = "interrupted", EXIT_INTERRUPTED
    elif fatal is not None:
        outcome, exit_code = "error", EXIT_RUNTIME
    elif abort_reason is not None:
        outcome, exit_code = "aborted", EXIT_ABORTED
    elif completed_cleanly and len(records) == args.games:
        outcome, exit_code = "complete", EXIT_OK
    else:
        outcome, exit_code = "partial", EXIT_RUNTIME

    summary = build_summary(
        records=records,
        latencies=latencies,
        specs=specs,
        engines=engines,
        args=args,
        paths=paths,
        started_utc=started_utc,
        finished_utc=finished_utc,
        elapsed_s=elapsed_s,
        outcome=outcome,
        exit_code=exit_code,
        interrupted=interrupted,
        abort_reason=abort_reason,
        fatal_error=fatal,
    )
    summary_text = format_summary_text(summary)
    summary_ok = True
    try:
        paths["summary_json"].write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        paths["summary_txt"].write_text(summary_text + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        summary_ok = False
        print(f"[error] failed to write summary files: {exc}", file=sys.stderr, flush=True)
        if exit_code == EXIT_OK:
            exit_code = EXIT_RUNTIME
    print("", flush=True)
    print(summary_text, flush=True)
    return exit_code if summary_ok else EXIT_RUNTIME


def _run_cli() -> int:
    """Run main() and always return an exit code, even on unexpected errors."""
    try:
        return main()
    except SystemExit as exc:
        # argparse --help/--version/errors raise SystemExit after printing.
        if exc.code is None:
            return EXIT_OK
        if isinstance(exc.code, int):
            return exc.code
        print(exc.code, file=sys.stderr)
        return EXIT_RUNTIME
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except BaseException:
        traceback.print_exc()
        return EXIT_RUNTIME


if __name__ == "__main__":
    _exit_code = _run_cli()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    # python-chess runs each engine's asyncio loop in a non-daemon thread.  On
    # Windows a finished engine thread can occasionally hang in
    # ProactorEventLoop.close() after every game and summary file is complete,
    # which would otherwise leave the whole harness process alive forever.
    # All outputs are flushed and closed (and engines stopped) before this
    # point, so exit the process directly instead of waiting on that thread.
    os._exit(_exit_code)
