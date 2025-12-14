from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from third_party.tslib.models import TimesNet as TSLibTimesNet


@dataclass
class TimesNetConfig:
    task_name: str
    seq_len: int
    label_len: int
    pred_len: int
    enc_in: int
    c_out: int
    d_model: int
    d_ff: int
    top_k: int
    num_kernels: int
    e_layers: int
    dropout: float
    embed: str = "fixed"
    freq: str = "h"
    # Unused placeholders to satisfy model expectations
    d_layers: int = 1
    n_heads: int = 8


class TimesNetWrapper(nn.Module):
    """
    Thin wrapper to adapt the TSLib TimesNet interface to (x -> y) for our pipeline.
    """

    def __init__(self, cfg: TimesNetConfig) -> None:
        super().__init__()
        self.model = TSLibTimesNet.Model(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TSLib TimesNet expects (x_enc, x_mark_enc, x_dec, x_mark_dec)
        # We omit time features and decoder inputs; the model does not use them for forecasting.
        return self.model(x, None, None, None)
