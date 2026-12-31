"""GOAT v1.0 UCI engine.

The bot uses a 492,801-parameter value network and a depth-2 search:

* all legal root moves are ranked with one-ply value-network evaluations;
* the best `topk` root candidates (default 16) are searched to depth 2 by
  enumerating every legal opponent reply and taking the minimizing leaf;
* leaves are evaluated by the value network, with real checkmate, stalemate,
  insufficient-material, 75-move/fivefold and 50-move handling via python-chess.

`topk=0` searches every root move (full-width exact depth 2); it is also
available as `--exact` but can be much slower in positions with many pieces.
Training uses the same depth-2 shape with topk=2.

Usage: python uci.py [checkpoint.pt] [topk]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import torch

from model import PAD, ValueNet, load_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = ROOT / "runs" / "final.pt"
DEFAULT_TOPK = 16


def encode_features(board: chess.Board) -> list[int]:
    """Canonical 768-feature sparse encoding, side-to-move perspective."""
    feats = [PAD] * 32
    m = 0 if board.turn == chess.WHITE else 56
    i = 0
    for sq, piece in board.piece_map().items():
        rel = sq ^ m
        if piece.color == board.turn:
            f = (piece.piece_type - 1) * 64 + rel
        else:
            f = (piece.piece_type + 5) * 64 + rel
        feats[i] = f
        i += 1
    return feats


def terminal_root_score(board: chess.Board, root_color: bool) -> float:
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return 0.0  # auto draw or 50-move claim handled by caller
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == root_color else -1.0


def quick_terminal_score(board: chess.Board, root_color: bool) -> float | None:
    """Fast terminal check: automatic endings + claimable 50-move.

    Claimable threefold repetitions at depth-2 leaves are left to the game
    layer (checking them in python-chess is ~30x more expensive than all other
    leaf handling and they are rarely decisive for an individual move).
    """
    if board.is_game_over(claim_draw=False):
        return terminal_root_score(board, root_color)
    if board.halfmove_clock >= 100:
        return 0.0
    return None


def _eval_features(net: ValueNet, feats: list[list[int]], device: torch.device,
                   batch_size: int = 4096) -> list[float]:
    out: list[float] = []
    for start in range(0, len(feats), batch_size):
        chunk = feats[start:start + batch_size]
        t = torch.tensor(chunk, dtype=torch.long, device=device)
        out.extend(net(t).float().reshape(-1).cpu().tolist())
    return out


@torch.inference_mode()
def depth2_search(board: chess.Board, net: ValueNet, device: torch.device,
                  topk: int = DEFAULT_TOPK, batch_size: int = 4096):
    """Depth-2 search; returns (best_move, root_value, stats)."""
    root_moves = list(board.legal_moves)
    if not root_moves:
        return None, 0.0, {"nodes": 0, "root_moves": 0, "selected": 0, "leaves": 0}
    root_color = board.turn
    nodes = 0

    # Pass 1: one-ply value of each root move, used to rank root candidates.
    candidates: list[dict] = []
    pending_children: list[tuple[int, list[int]]] = []
    for mv in root_moves:
        board.push(mv)
        nodes += 1
        score = quick_terminal_score(board, root_color)
        if score is not None:
            candidates.append({"move": mv, "terminal": True, "d1": score, "values": [score]})
        else:
            idx = len(candidates)
            candidates.append({"move": mv, "terminal": False, "d1": 0.0, "values": []})
            pending_children.append((idx, encode_features(board)))
        board.pop()
    if pending_children:
        vals = _eval_features(net, [f for _, f in pending_children], device, batch_size)
        for (idx, _), v in zip(pending_children, vals):
            # Child side to move: negate to get the root player's perspective.
            candidates[idx]["d1"] = -float(v)

    order = sorted(range(len(candidates)), key=lambda i: candidates[i]["d1"], reverse=True)
    selected = order if topk <= 0 else order[:min(topk, len(order))]

    # Pass 2: full opponent reply set for each selected candidates.
    pending_leaves: list[tuple[int, int, list[int]]] = []
    leaves = 0
    for idx in selected:
        cand = candidates[idx]
        if cand["terminal"]:
            continue
        board.push(cand["move"])
        replies = list(board.legal_moves)
        if not replies:
            # Defensive: should have been caught as terminal above.
            cand["terminal"] = True
            cand["values"] = [0.0]
            board.pop()
            continue
        local: list[float | None] = []
        for reply in replies:
            board.push(reply)
            nodes += 1
            score = quick_terminal_score(board, root_color)
            if score is not None:
                local.append(score)
            else:
                local.append(None)
                pending_leaves.append((idx, len(local) - 1, encode_features(board)))
            board.pop()
        cand["values"] = local
        board.pop()

    if pending_leaves:
        leaf_vals = _eval_features(net, [f for _, _, f in pending_leaves], device, batch_size)
        for (idx, slot, _), v in zip(pending_leaves, leaf_vals):
            candidates[idx]["values"][slot] = float(v)
        leaves = len(pending_leaves)

    best_move = candidates[selected[0]]["move"]
    best_value = float("-inf")
    for idx in selected:
        cand = candidates[idx]
        v = min(float(x) for x in cand["values"])
        if v > best_value:
            best_value = v
            best_move = cand["move"]
    stats = {"nodes": nodes, "root_moves": len(root_moves), "selected": len(selected),
             "leaves": leaves}
    return best_move, best_value, stats


class UCIEngine:
    def __init__(self, checkpoint: Path, device: str | None = None, topk: int = DEFAULT_TOPK):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.net, self.meta = load_checkpoint(checkpoint, map_location=self.device)
        self.net.to(self.device).eval()
        self.board = chess.Board()
        self.topk = int(topk)
        self.last_stats: dict = {}

    def handle(self, line: str) -> list[str]:
        w = line.strip().split()
        if not w:
            return []
        cmd = w[0]
        if cmd == "uci":
            return ["id name GOAT v1.0", "id author goat-v1.0", "uciok"]
        if cmd == "isready":
            return ["readyok"]
        if cmd == "quit":
            raise SystemExit(0)
        if cmd in ("ucinewgame", "debug", "setoption"):
            if cmd == "ucinewgame":
                self.board = chess.Board()
            return []
        if cmd == "position":
            if len(w) < 2:
                return []
            i = w.index("moves") if "moves" in w else len(w)
            if w[1] == "startpos":
                self.board = chess.Board()
            elif w[1] == "fen":
                self.board = chess.Board(" ".join(w[2:i]))
            else:
                self.board = chess.Board()
            for m in w[i + 1:]:
                self.board.push_uci(m)
            return []
        if cmd == "go":
            t0 = time.perf_counter()
            move, score, stats = depth2_search(self.board, self.net, self.device, topk=self.topk)
            self.last_stats = stats
            if move is None:
                return ["bestmove 0000"]
            elapsed = max(1e-6, time.perf_counter() - t0)
            nps = int(stats["nodes"] / elapsed)
            cp = int(round(max(-1.0, min(1.0, score)) * 1000))
            return [
                f"info depth 2 score cp {cp} nodes {stats['nodes']} nps {nps} time {int(elapsed * 1000)} pv {move.uci()}",
                f"bestmove {move.uci()}",
            ]
        if cmd == "stop":
            return []
        return []

    def run(self):
        for line in sys.stdin:
            try:
                out = self.handle(line)
            except SystemExit:
                break
            except Exception as exc:
                print(f"info string error {exc}", file=sys.stderr, flush=True)
                if line.strip().split()[:1] == ["go"]:
                    print("bestmove 0000", flush=True)
                continue
            for msg in out:
                print(msg, flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    exact = "--exact" in sys.argv[1:]
    checkpoint = Path(args[0]) if args else DEFAULT_CKPT
    topk = 0 if exact else (int(args[1]) if len(args) > 1 else DEFAULT_TOPK)
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    UCIEngine(checkpoint, topk=topk).run()


if __name__ == "__main__":
    main()
