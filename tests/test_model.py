"""Fast checks for the 500k value network and depth-2 UCI search."""
import sys
from pathlib import Path

import chess
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import HID, PAD, ValueNet, parameter_counts  # noqa: E402
from uci import depth2_search, encode_features, quick_terminal_score  # noqa: E402


def test_parameter_budget():
    counts = parameter_counts(HID)
    assert counts["used"] == 492_801
    assert counts["including_padding_row"] == 493_441
    assert sum(p.numel() for p in ValueNet(HID).parameters()) == counts["including_padding_row"]
    assert counts["used"] <= 500_000


def test_feature_encoding_symmetry():
    white = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    black = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1")
    assert sorted(f for f in encode_features(white) if f < PAD) == sorted(f for f in encode_features(black) if f < PAD)
    assert all(0 <= f <= PAD for f in encode_features(white))


def test_forward_shapes_and_parameter_grad():
    torch.manual_seed(0)
    net = ValueNet(HID).eval()
    feats = torch.tensor([encode_features(chess.Board()), [PAD] * 32], dtype=torch.long)
    out = net(feats)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()
    single = net(feats[:1])
    assert single.shape == (1,)
    # Padding row must stay exactly zero.
    assert torch.count_nonzero(net.W.weight[PAD]) == 0


def test_mate_in_one_found():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    net = ValueNet(HID).to(device).eval()
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
    move, value, stats = depth2_search(board, net, device, topk=16)
    assert move == chess.Move.from_uci("f3f7"), move
    assert value == 1.0
    assert stats["root_moves"] > 0


def test_only_legal_move_position():
    """Regression: a one-legal-move position (only h7h8) used to crash a batch-of-one forward."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    net = ValueNet(HID).to(device).eval()
    board = chess.Board("r1r5/pqB2Q1k/7p/5p2/8/N6N/1PP1PPPP/4KBR1 b - - 2 23")
    assert list(board.legal_moves) == [chess.Move.from_uci("h7h8")]
    move, value, stats = depth2_search(board, net, device, topk=16)
    assert move == chess.Move.from_uci("h7h8")
    assert stats["root_moves"] == 1


def test_quick_terminal_50_move():
    board = chess.Board("8/8/8/8/8/8/K6k/8 w - - 100 1")
    # Not an automatic draw, but a claimable 50-move draw at depth-2 leaves.
    assert quick_terminal_score(board, chess.WHITE) == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("all model/search tests passed")
