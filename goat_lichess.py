"""Launch the existing lichess-bot bridge with goat-v1.0 as the engine."""
from __future__ import annotations

import argparse
import json
import os
import ssl
import subprocess
import sys
from getpass import getpass
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DEFAULT_BRIDGE = ROOT / ".lichess-bot"
TOKEN_VAR = "LICHESS_BOT_TOKEN"


def find_bridge() -> Path:
    override = os.environ.get("LICHESS_BOT_BRIDGE", "").strip()
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.extend([DEFAULT_BRIDGE, Path.home() / ".lichess-bot"])
    for candidate in candidates:
        bridge = candidate.expanduser().resolve()
        if (bridge / "lichess-bot.py").is_file() and (bridge / "lib" / "config.py").is_file():
            return bridge
    raise FileNotFoundError(
        "Could not find a lichess-bot bridge. Clone lichess-bot into "
        f"{DEFAULT_BRIDGE} or set LICHESS_BOT_BRIDGE to the folder containing lichess-bot.py."
    )


def bridge_config(matchmaking: bool) -> dict:
    return {
        "token": "provided_in_environment",
        "url": "https://lichess.org/",
        "engine": {
            "dir": str(ROOT),
            "name": "goat_uci.py",
            "interpreter": sys.executable,
            "interpreter_options": ["-B"],
            "protocol": "uci",
            "ponder": False,
            # Keep searches capped even when lichess-bot supplies long clocks.
            "go_commands": {"movetime": 3000},
        },
        "correspondence": {"move_time": 3},
        "challenge": {
            "variants": ["standard"],
            "time_controls": ["bullet", "blitz", "rapid", "classical"],
            "modes": ["casual"],
            "concurrency": 1,
            "accept_bot": True,
        },
        "matchmaking": {
            "allow_matchmaking": matchmaking,
            "challenge_timeout": 15,
            "challenge_variant": "standard",
            "challenge_mode": "casual",
            "challenge_initial_time": [180],
            "challenge_increment": [2],
        },
    }


def use_windows_certificates(env: dict[str, str], directory: Path) -> None:
    if os.name != "nt" or env.get("REQUESTS_CA_BUNDLE") or env.get("CURL_CA_BUNDLE"):
        return
    bundle = directory / "ca-bundle.pem"
    windows_roots = ssl.create_default_context().get_ca_certs(binary_form=True)
    import requests.certs  # noqa: PLC0415

    bundle.write_text(
        Path(requests.certs.where()).read_text(encoding="ascii")
        + "\n"
        + "".join(ssl.DER_cert_to_PEM_cert(cert) for cert in windows_roots),
        encoding="ascii",
    )
    env["REQUESTS_CA_BUNDLE"] = str(bundle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upgrade", action="store_true", help="permanently upgrade a dedicated Lichess account to a bot")
    parser.add_argument("--matchmaking", action="store_true", help="automatically challenge other bots")
    parser.add_argument("--check", action="store_true", help="check GOAT v1.0 and the bridge offline")
    args = parser.parse_args()

    try:
        bridge = find_bridge()
        engine = ROOT / "engine.exe"
        weights = ROOT / "runs" / "final.bin"
        wrapper = ROOT / "goat_uci.py"
        for path in (engine, weights, wrapper):
            if not path.is_file():
                parser.exit(1, f"Missing required file: {path}\n")

        env = os.environ.copy()
        if not args.check:
            token = env.get(TOKEN_VAR, "").strip()
            if not token and sys.stdin.isatty():
                token = getpass("Paste your Lichess bot token (hidden): ").strip()
            if not token:
                parser.exit(
                    1,
                    "A Lichess bot token is required. Create one with bot:play scope at "
                    "https://lichess.org/account/oauth/token/create\n",
                )
            env[TOKEN_VAR] = token

        with TemporaryDirectory(prefix="goat-lichess-") as directory:
            work = Path(directory)
            config = work / "config.yml"
            config.write_text(json.dumps(bridge_config(args.matchmaking)), encoding="ascii")
            command = [sys.executable, "-B", str(bridge / "lichess-bot.py"), "--config", str(config)]
            if args.check:
                check = (
                    "import sys, chess, chess.engine; "
                    "from lib.config import load_config; from lib.engine_wrapper import create_engine; "
                    "engine = create_engine(load_config(sys.argv[1])); "
                    "board = chess.Board(); result = engine.engine.play(board, chess.engine.Limit(depth=1)); "
                    "assert result.move in board.legal_moves; engine.engine.quit()"
                )
                subprocess.run([sys.executable, "-B", "-c", check, str(config)], cwd=bridge, check=True)
                print("GOAT v1.0 and the Lichess bridge passed the offline check.")
                return
            if args.upgrade:
                command.append("-u")
            use_windows_certificates(env, work)
            print(f"Starting Lichess bot with GOAT v1.0. Bridge: {bridge}", flush=True)
            print("Keep this window open. Challenge the bot account on lichess.org to play.", flush=True)
            raise SystemExit(subprocess.call(command, cwd=bridge, env=env))
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"GOAT v1.0 Lichess launcher: {error}\n")


if __name__ == "__main__":
    main()
