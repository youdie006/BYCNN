from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from third_party.tslib.models import TimeMixer as TSLibTimeMixer


@dataclass
class TimeMixerConfig:
    task_name: str
    seq_len: int
    label_len: int
    pred_len: int
    enc_in: int
    c_out: int
    d_model: int
    d_ff: int
    e_layers: int
    top_k: int
    down_sampling_window: int
    down_sampling_method: str
    down_sampling_layers: int
    channel_independence: bool
    moving_avg: int
    decomp_method: str
    use_norm: int
    dropout: float
    embed: str = "timeF"
    freq: str = "h"
    num_class: int = 0  # unused for forecasting
    out_res: bool = False  # placeholder; not used in code path we call


class TimeMixerWrapper(nn.Module):
    """
    Wrapper to adapt TimeMixer to (x, x_mark) -> y for forecasting.
    """

    requires_time_features = True
    requires_dec_time_features = True

    def __init__(self, cfg: TimeMixerConfig) -> None:
        super().__init__()
        self.model = TSLibTimeMixer.Model(cfg)

    def forward(
        self, x: torch.Tensor, x_mark: torch.Tensor | None = None, x_mark_dec: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x_dec is not used; pass None. TimeMixer uses enc/dec time features internally.
        return self.model(x, x_mark, None, x_mark_dec)
