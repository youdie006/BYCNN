from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from third_party.tslib.models import MICN as TSLibMICN


@dataclass
class MICNConfig:
    task_name: str
    seq_len: int
    label_len: int
    pred_len: int
    enc_in: int
    c_out: int
    d_model: int
    n_heads: int
    d_layers: int
    embed: str
    freq: str
    dropout: float
    # Placeholders to satisfy internals
    top_k: int = 5
    num_kernels: int = 3
    d_ff: int = 2048


class MICNWrapper(nn.Module):
    """
    Thin wrapper to adapt the TSLib MICN interface to (x -> y) for our pipeline.
    """

    def __init__(self, cfg: MICNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.label_len = cfg.label_len
        self.model = TSLibMICN.Model(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TSLib MICN expects (x_enc, x_mark_enc, x_dec, x_mark_dec)
        # We omit time features; provide zeroed decoder input of length label_len.
        b, t, c = x.shape
        label_len = max(self.label_len, 0)
        if label_len > 0:
            x_dec = torch.zeros(b, label_len, c, device=x.device, dtype=x.dtype)
        else:
            x_dec = torch.zeros(b, 1, c, device=x.device, dtype=x.dtype)
        return self.model(x, None, x_dec, None)
