from __future__ import annotations

from typing import Dict, Optional

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999, start_step: int = 0):
        self.decay = decay
        self.start_step = start_step
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self.step = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if self.step < self.start_step:
                self.shadow[name] = param.data.clone()
                continue
            new_avg = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
            self.shadow[name] = new_avg.clone()

    @torch.no_grad()
    def apply_shadow(self, model: torch.nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
        self.backup = {}
