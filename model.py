"""Compact value network used by goat-v1.0.

Architecture: 768 sparse piece features -> HID (clamp01) -> 1 (tanh).
With HID=640 the network has 492,801 used parameters (493,441 including
the never-updated padding row), comfortably under the 500k budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HID = 640
N_FEATURES = 768
PAD = 768


class ValueNet(nn.Module):
    def __init__(self, hid: int = HID):
        super().__init__()
        self.hid = hid
        self.W = nn.Embedding(N_FEATURES + 1, hid, padding_idx=PAD)
        self.b1 = nn.Parameter(torch.zeros(hid))
        self.w2 = nn.Parameter(torch.zeros(hid))
        self.b2 = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.W.weight[:N_FEATURES], std=0.05)
        with torch.no_grad():
            self.W.weight[PAD].zero_()

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (N, 32) long, entries 0..767 plus sentinel 768 padding."""
        acc = F.embedding_bag(feats.long(), self.W.weight, mode="sum", padding_idx=PAD) + self.b1
        return torch.tanh(acc.clamp(0.0, 1.0) @ self.w2 + self.b2).reshape(-1)


def parameter_counts(hid: int = HID) -> dict[str, int]:
    used = N_FEATURES * hid + hid + hid + 1
    total = (N_FEATURES + 1) * hid + hid + hid + 1
    return {"used": used, "including_padding_row": total}


def save_checkpoint(path, net: ValueNet, **extra):
    payload = {
        "hid": net.hid,
        "w1": net.W.weight[:N_FEATURES].detach().cpu(),
        "b1": net.b1.detach().cpu(),
        "w2": net.w2.detach().cpu(),
        "b2": net.b2.detach().cpu(),
    }
    payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, map_location="cpu") -> tuple[ValueNet, dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    hid = int(payload["hid"])
    net = ValueNet(hid)
    with torch.no_grad():
        net.W.weight[:N_FEATURES].copy_(payload["w1"].to(net.W.weight.device))
        net.W.weight[PAD].zero_()
        net.b1.copy_(payload["b1"])
        net.w2.copy_(payload["w2"])
        net.b2.copy_(payload["b2"].reshape(1))
    return net, {k: v for k, v in payload.items() if k not in {"w1", "b1", "w2", "b2", "hid"}}


if __name__ == "__main__":
    counts = parameter_counts()
    net = ValueNet()
    n = sum(p.numel() for p in net.parameters())
    assert n == counts["including_padding_row"], (n, counts)
    assert counts["used"] < 500_000
    print(counts)
