from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.moving_avg = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, C)
        trend = self.moving_avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


class OperatorBank(nn.Module):
    def __init__(self, operator_cfg: dict) -> None:
        super().__init__()
        self.diff1 = operator_cfg.get("diff1", False)
        self.diff2 = operator_cfg.get("diff2", False)
        self.moving_average = operator_cfg.get("moving_average", False)
        self.seasonal_diff = operator_cfg.get("seasonal_diff", False)
        self.seasonal_period = operator_cfg.get("seasonal_period", 24)
        self.avg_pool = None
        if self.moving_average:
            kernel = operator_cfg.get("moving_average_kernel", 5)
            pad = kernel // 2
            self.avg_pool = nn.AvgPool1d(kernel_size=kernel, stride=1, padding=pad, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        features: List[torch.Tensor] = [x]
        if self.diff1:
            diff = x[:, 1:, :] - x[:, :-1, :]
            diff = torch.cat([torch.zeros_like(diff[:, :1, :]), diff], dim=1)
            features.append(diff)
        if self.diff2:
            diff2 = x[:, 2:, :] - 2 * x[:, 1:-1, :] + x[:, :-2, :]
            diff2 = torch.cat([torch.zeros_like(diff2[:, :2, :]), diff2], dim=1)
            features.append(diff2)
        if self.seasonal_diff:
            if x.size(1) <= self.seasonal_period:
                seasonal = torch.zeros_like(x)
            else:
                seasonal = x[:, self.seasonal_period :, :] - x[:, :-self.seasonal_period, :]
                seasonal = torch.cat(
                    [torch.zeros_like(seasonal[:, : self.seasonal_period, :]), seasonal],
                    dim=1,
                )
            features.append(seasonal)
        if self.moving_average and self.avg_pool is not None:
            smoothed = self.avg_pool(x.permute(0, 2, 1)).permute(0, 2, 1)
            features.append(smoothed)
        return torch.cat(features, dim=-1)


class CausalConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.padding = padding
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        out = F.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        res = x if self.downsample is None else self.downsample(x)
        if res.size(-1) != out.size(-1):
            res = res[..., -out.size(-1):]
        out = F.relu(out + res)
        out = self.dropout(out)
        return out


class DecompOpTCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        horizon: int,
        backbone_cfg: dict,
        decomposition_cfg: dict | None = None,
        target_indices: Sequence[int] | None = None,
        output_dim: int | None = None,
        input_length: int = 96,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.input_length = input_length
        self.horizon = horizon
        self.target_indices = list(target_indices) if target_indices is not None else list(range(input_dim))
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.decomposition_enabled = decomposition_cfg.get("enabled", False) if decomposition_cfg else False
        kernel_size = decomposition_cfg.get("kernel_size", 25) if decomposition_cfg else 25
        self.decomposition = SeriesDecomposition(kernel_size) if self.decomposition_enabled else None

        self.operator_bank = OperatorBank(backbone_cfg.get("operator_bank", {}))
        tcn_in_channels = input_dim * self._operator_multiplier(backbone_cfg.get("operator_bank", {}))

        channels = backbone_cfg.get("channels", 512)
        kernel_size = backbone_cfg.get("kernel_size", 3)
        dilation_schedule: Sequence[int] = backbone_cfg.get("dilation_schedule", [1, 2, 4, 8])
        dropout = backbone_cfg.get("dropout", 0.1)

        layers: List[nn.Module] = []
        in_ch = tcn_in_channels
        for dilation in dilation_schedule:
            layers.append(CausalConvBlock(in_ch, channels, kernel_size, dilation=dilation, dropout=dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*layers)

        # Prediction head: 1x1 conv for per-position prediction
        self.head = nn.Conv1d(channels, self.output_dim, kernel_size=1)

        # AR component for stable baseline signal
        self.ar_proj = nn.Linear(input_dim, self.output_dim)

    @staticmethod
    def _operator_multiplier(op_cfg: dict) -> int:
        count = 1  # raw series
        for key in ("diff1", "diff2", "seasonal_diff", "moving_average"):
            if op_cfg.get(key, False):
                count += 1
        return count

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        B, T, C = x.shape

        # 1. Decomposition
        if self.decomposition_enabled and self.decomposition is not None:
            seasonal, trend = self.decomposition(x)
        else:
            seasonal, trend = x, torch.zeros_like(x)

        # 2. Feature extraction via operator bank
        features = self.operator_bank(seasonal)

        # 3. TCN processing
        tcn_input = features.permute(0, 2, 1)  # (B, C', T)
        tcn_output = self.tcn(tcn_input)  # (B, channels, T)

        # 4. Prediction via 1x1 conv on tail positions
        tail_len = min(self.horizon, tcn_output.size(-1))
        tail = tcn_output[:, :, -tail_len:]  # (B, channels, tail_len)
        pred = self.head(tail)  # (B, output_dim, tail_len)
        pred = pred.transpose(1, 2)  # (B, tail_len, output_dim)

        # Pad if needed
        if tail_len < self.horizon:
            pad = pred[:, -1:, :].expand(-1, self.horizon - tail_len, -1)
            pred = torch.cat([pred, pad], dim=1)

        # 5. Trend baseline from last trend value
        trend_baseline = trend[:, -1:, self.target_indices]  # (B, 1, output_dim)
        trend_baseline = trend_baseline.expand(-1, self.horizon, -1)  # (B, horizon, output_dim)

        # 6. AR component for stable baseline
        ar = self.ar_proj(x[:, -1, :])  # (B, output_dim)
        ar = ar.unsqueeze(1).expand(-1, self.horizon, -1)  # (B, horizon, output_dim)

        return pred + trend_baseline + ar
