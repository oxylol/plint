"""net2's network: each stock's figures through a small encoder, then (depth > 0) attention across all the
day's stocks, so a score can depend on what the rest of the market looks like that evening; one score each.
Plain PyTorch only: the same file trains on the PC (AMD's PyTorch for Windows) and decides on Plint (CPU)."""
from __future__ import annotations

import torch
import torch.nn as nn

N_SIGNALS, ACCOUNTS = 50, range(28, 50)       # signal columns; the accounts signals among them (registry order)
SEQ_COLS = range(51, 76)                      # the 20 recent days and 5 volume days


def feature_mask(F: int, which: str) -> torch.Tensor:
    m = torch.ones(F)
    if which in ("no_accounts", "prices_only"):
        m[list(ACCOUNTS)] = 0
        m[N_SIGNALS] = 0
    if which in ("no_seq", "prices_only_noseq"):
        m[list(SEQ_COLS)] = 0
    if which == "seq_only":
        m[:N_SIGNALS + 1] = 0
    return m


class Net2(nn.Module):
    def __init__(self, F: int, width: int = 128, depth: int = 2, heads: int = 4, dropout: float = 0.1,
                 features: str = "all"):
        super().__init__()
        self.register_buffer("mask", feature_mask(F, features))
        self.enc = nn.Sequential(nn.Linear(F, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width),
                                 nn.LayerNorm(width))
        self.att = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=dropout,
                                                                    batch_first=True, norm_first=True),
                                         depth, enable_nested_tensor=False) if depth > 0 else None
        self.out = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """x [B, M, F], pad [B, M] (True = no stock there) -> scores [B, M]."""
        h = self.enc(x * self.mask)
        if self.att is not None:
            h = self.att(h, src_key_padding_mask=pad)
        return self.out(h).squeeze(-1)
