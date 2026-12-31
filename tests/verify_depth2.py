"""Verify gpu_depth2.py depth-2 scores/moves against an independent Python reference.

Injects a FEN into the simulator, runs 1 kernel step with deterministic selection
(eps=0, temp=1e-6), and compares:
  * history eval (root TD target = best combined depth-2/depth-1 value)
  * resulting child position (chosen root move)
against a Python implementation using python-chess + the same NNUE formula.
"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import chess

from gpu_search import GPUChessSim, _load_fen


def encode_side(board: chess.Board):
    """Kernel POV: side to move is always 'own' (+1..+6) and the board is mirrored
    vertically whenever Black is to move (so own pieces are on ranks 1-2)."""
    feats = []
    stm = board.turn
    flip = 56 if stm == chess.BLACK else 0
    for sq, piece in board.piece_map().items():
        p = piece.piece_type
        s = sq ^ flip
        if piece.color == stm:
            feats.append((p - 1) * 64 + s)
        else:
            feats.append((p + 5) * 64 + s)
    return feats


def make_ref(w1, b1, w2, b2):
    def V(board):
        acc = b1 + w1[encode_side(board)].sum(0)
        return math.tanh(float(np.clip(acc, 0.0, 1.0) @ w2 + b2))
    return V


def ref_search(fen, w1, b1, w2, b2, topk, halfmove=None):
    board = chess.Board(fen)
    if halfmove is not None:
        board.halfmove_clock = halfmove
    V = make_ref(w1, b1, w2, b2)
    legal = list(board.legal_moves)

    def child(b, m):
        c = b.copy(stack=False)
        c.push(m)
        return c

    s1 = []
    for m in legal:
        c = child(board, m)
        s1.append(-V(c))
    order = sorted(range(len(legal)), key=lambda i: (-s1[i], i))
    cand = order[:topk] if topk > 0 else []
    scores = list(s1)
    for ci in cand:
        c = child(board, legal[ci])
        replies = list(c.legal_moves)
        if len(replies) == 0:
            scores[ci] = 1.0 if c.is_check() else 0.0
        elif c.halfmove_clock >= 100 or c.is_insufficient_material():
            scores[ci] = 0.0
        else:
            best_leaf = 1e30
            for r in replies:
                g = child(c, r)
                lv = V(g)          # root side to move after 2 plies
                if lv < best_leaf:
                    best_leaf = lv
            scores[ci] = best_leaf
    bi = max(range(len(legal)), key=lambda i: (scores[i], -i))
    return best_board_after(board, legal[bi]), max(scores), s1, scores, cand, legal[bi]


def best_board_after(board, move):
    """Mirror + piece-id flip exactly like apply_move_board_bb."""
    c = board.copy(stack=False)
    c.push(move)
    out = [0] * 64
    for sq, piece in c.piece_map().items():
        p = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
        # after mirror: new_board[sq] = flip_piece_id(old_board[sq^56])
        out[sq ^ 56] = (p - 6) if p > 6 else (p + 6)
    return out


def run_case(sim, w1, b1, w2, b2, fen, topk, halfmove=None):
    bb, b, st = _load_fen(fen, sim.device)
    sim.bb[0].copy_(bb[0]); sim.board[0].copy_(b[0]); sim.state[0].copy_(st[0])
    if halfmove is not None:
        sim.state[0, 2] = halfmove
    sim.recompute_live_accumulators()
    sim.hist_evals[0, 0] = 0.0
    sim.step_many(1)
    torch.cuda.synchronize()
    got_eval = float(sim.hist_evals[0, 0].item())
    got_board = sim.board[0].cpu().tolist()
    exp_board, exp_eval, s1, scores, cand, best_move = ref_search(fen, w1, b1, w2, b2, topk, halfmove)
    eval_err = abs(got_eval - exp_eval)
    move_ok = got_board == exp_board
    return eval_err, move_ok, got_eval, exp_eval, best_move, s1, scores, cand


def main():
    torch.manual_seed(1234)
    HID = GPUChessSim.HID
    w1 = (torch.randn(768, HID) * 0.05).cpu().numpy().astype(np.float64)
    b1 = (torch.full((HID,), 0.1)).cpu().numpy().astype(np.float64)
    w2 = (torch.randn(HID) * 0.05).cpu().numpy().astype(np.float64)
    b2 = 0.0
    wt = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device="cuda")

    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",                    # Ra8# mate in 1
        "7k/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",                      # quiet K+P endgame
        "8/8/8/8/8/8/4k3/4K2R w - - 0 1",                          # K+R vs K
    ]
    for topk in (0, 2, 4):
        sim = GPUChessSim(batch_size=1, max_plies=320, topk=topk, eps_early=0.0, eps_late=0.0,
                          temp_early=1e-6, temp_late=1e-6, early_plies=0, replay_capacity=4096)
        sim.sync_weights(wt(w1), wt(b1), wt(w2), wt(np.float64(b2)), recompute_live=True)
        print(f"=== topk={topk} ===")
        all_ok = True
        for fen in fens:
            err, mok, ge, ee, bm, s1, scores, cand = run_case(sim, w1, b1, w2, b2, fen, topk)
            ok = err < 5e-4 and mok
            all_ok &= ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {fen[:44]:44s} eval_err={err:.2e} move_ok={mok} "
                  f"best={bm.uci()} got={ge:+.5f} exp={ee:+.5f}")
        # halfmove=99: child quiet moves become 50-move draws (top-K candidates likely quiet)
        fen = "7k/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"
        err, mok, ge, ee, bm, s1, scores, cand = run_case(sim, w1, b1, w2, b2, fen, topk, halfmove=99)
        ok = err < 5e-4 and mok
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] halfmove=99 child terminal draw check    eval_err={err:.2e} move_ok={mok} "
              f"best={bm.uci()} got={ge:+.5f} exp={ee:+.5f}")
        print(f"  => topk={topk}: {'ALL PASS' if all_ok else 'FAILURES'}")
        del sim
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

