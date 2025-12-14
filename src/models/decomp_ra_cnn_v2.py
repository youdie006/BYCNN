"""
DecompRA-CNN v2: Enhanced Decomposition + Retrieval-Augmented CNN

Novel contributions:
1. RevIN (Reversible Instance Normalization) for non-stationary series
2. Direct Linear Path - ensures DLinear-level baseline performance
3. Gated Fusion - learns when to trust retrieval vs direct prediction
4. Adaptive Retrieval Confidence - dynamic weighting based on similarity

This combination is unique: no existing work combines retrieval-augmented
prediction with gated fusion and adaptive confidence in a CNN framework.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """
    Reversible Instance Normalization for non-stationary time series.
    From: "Reversible Instance Normalization for Accurate Time-Series Forecasting"
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Args:
            x: (B, L, C) input
            mode: 'norm' or 'denorm'
        """
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self.stdev + self.mean
        return x


class SeriesDecomposition(nn.Module):
    """Decompose time series into trend and seasonal components."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        padding = kernel_size // 2
        self.moving_avg = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


class ModernConvBlock(nn.Module):
    """ConvNeXt-style block for time series."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 51,
        expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model
        )
        self.norm = nn.LayerNorm(d_model)
        self.pwconv1 = nn.Linear(d_model, d_model * expansion)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(d_model * expansion, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.ones(d_model) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.pwconv2(x)
        x = x * self.layer_scale
        x = x.permute(0, 2, 1)
        return residual + self.dropout(x)


class SeasonalEncoder(nn.Module):
    """Encode seasonal patterns with multi-scale capability."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        kernel_size: int = 51,
        num_blocks: int = 3,
        patch_size: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model

        self.patch_embed = nn.Conv1d(
            input_dim, d_model,
            kernel_size=patch_size, stride=patch_size
        )
        self.blocks = nn.ModuleList([
            ModernConvBlock(d_model, kernel_size, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.embed_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        for block in self.blocks:
            x = block(x)
        features = x
        embedding = self.pool(x).squeeze(-1)
        embedding = self.embed_proj(embedding)
        embedding = F.normalize(embedding, p=2, dim=-1)
        return embedding, features


class RetrievalModule(nn.Module):
    """Retrieve similar patterns with adaptive confidence."""

    def __init__(self, top_k: int = 5, temperature: float = 1.0) -> None:
        super().__init__()
        self.top_k = top_k
        self.temperature = nn.Parameter(torch.tensor(temperature))
        self.register_buffer('index_embeddings', None)
        self.register_buffer('index_futures', None)
        self.index_built = False

    def build_index(self, embeddings: torch.Tensor, futures: torch.Tensor) -> None:
        self.index_embeddings = embeddings.detach()
        self.index_futures = futures.detach()
        self.index_built = True

    def retrieve(
        self,
        query_embedding: torch.Tensor,
        exclude_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            retrieved_futures: (B, K, H, C)
            similarities: (B, K)
            confidence: (B, 1) - how much to trust retrieval
        """
        if not self.index_built:
            raise RuntimeError("Index not built")

        sim = torch.mm(query_embedding, self.index_embeddings.t())

        if exclude_indices is not None:
            batch_size = query_embedding.size(0)
            for i in range(batch_size):
                if exclude_indices[i] < sim.size(1):
                    sim[i, exclude_indices[i]] = -float('inf')

        similarities, indices = sim.topk(self.top_k, dim=-1)

        # Adaptive confidence based on max similarity
        max_sim = similarities[:, 0]  # Best match similarity
        mean_sim = similarities.mean(dim=-1)
        confidence = torch.sigmoid(max_sim * 2 - 0.5).unsqueeze(-1)  # (B, 1)

        B, K = indices.shape
        H, C = self.index_futures.shape[1], self.index_futures.shape[2]
        indices_expanded = indices.unsqueeze(-1).unsqueeze(-1).expand(B, K, H, C)
        index_futures_expanded = self.index_futures.unsqueeze(0).expand(B, -1, H, C)
        retrieved_futures = torch.gather(index_futures_expanded, 1, indices_expanded)

        return retrieved_futures, similarities, confidence


class GatedFusionHead(nn.Module):
    """
    Gated fusion of retrieval prediction and direct prediction.
    Novel: learns when to trust retrieval vs direct prediction.
    """

    def __init__(
        self,
        d_model: int,
        input_dim: int,
        horizon: int,
        num_patches: int,
        top_k: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.input_dim = input_dim
        self.top_k = top_k
        self.d_model = d_model

        # Retrieval path
        self.retrieval_encoder = nn.Sequential(
            nn.Conv1d(input_dim * top_k, d_model, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )

        # Gated fusion (novel component)
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )

        # Prediction from fused features
        self.pred_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * num_patches, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, horizon * input_dim),
        )

    def forward(
        self,
        current_features: torch.Tensor,
        retrieved_futures: torch.Tensor,
        similarities: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        B, K, H, C = retrieved_futures.shape
        N = current_features.size(-1)

        # Temperature-scaled weighted average of retrieved futures
        weights = F.softmax(similarities * 2.0, dim=-1)
        weighted_futures = torch.einsum('bk,bkhc->bhc', weights, retrieved_futures)

        # Encode retrieved context
        ret_flat = retrieved_futures.permute(0, 1, 3, 2).reshape(B, K * C, H)
        ret_encoded = self.retrieval_encoder(ret_flat)
        ret_context = F.adaptive_avg_pool1d(ret_encoded, N)

        # Gated fusion (novel)
        current_global = current_features.mean(dim=-1)  # (B, D)
        ret_global = ret_context.mean(dim=-1)  # (B, D)
        gate_input = torch.cat([current_global, ret_global], dim=-1)
        gate = self.gate_net(gate_input).unsqueeze(-1)  # (B, D, 1)

        # Fused features
        fused = gate * ret_context + (1 - gate) * current_features

        # Prediction
        pred = self.pred_head(fused)
        pred = pred.view(B, H, C)

        # Adaptive residual from retrieval (confidence-weighted)
        pred = pred + confidence.unsqueeze(-1) * 0.3 * weighted_futures

        return pred


class DecompRACNNv2(nn.Module):
    """
    DecompRA-CNN v2: Enhanced architecture with novel components.

    Novel combination (not in existing literature):
    1. RevIN + Retrieval-Augmented CNN
    2. Gated Fusion for retrieval/direct prediction balance
    3. Adaptive Retrieval Confidence
    4. Direct Linear Path (DLinear-style) for trend
    """

    def __init__(
        self,
        input_dim: int,
        input_length: int,
        horizon: int,
        d_model: int = 128,
        kernel_size: int = 51,
        num_blocks: int = 3,
        patch_size: int = 8,
        top_k: int = 5,
        decomp_kernel: int = 25,
        dropout: float = 0.1,
        use_revin: bool = True,
        target_indices: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.input_length = input_length
        self.horizon = horizon
        self.d_model = d_model
        self.top_k = top_k
        self.use_revin = use_revin
        self.target_indices = target_indices if target_indices else list(range(input_dim))
        self.output_dim = len(self.target_indices)
        self.num_patches = input_length // patch_size

        # RevIN for non-stationary handling
        if use_revin:
            self.revin = RevIN(input_dim)

        # Series decomposition
        self.decomposition = SeriesDecomposition(decomp_kernel)

        # Seasonal encoder
        self.seasonal_encoder = SeasonalEncoder(
            input_dim=input_dim,
            d_model=d_model,
            kernel_size=kernel_size,
            num_blocks=num_blocks,
            patch_size=patch_size,
            dropout=dropout,
        )

        # Retrieval with adaptive confidence
        self.retrieval = RetrievalModule(top_k=top_k)

        # Gated fusion prediction head
        self.fusion_pred = GatedFusionHead(
            d_model=d_model,
            input_dim=self.output_dim,
            horizon=horizon,
            num_patches=self.num_patches,
            top_k=top_k,
            dropout=dropout,
        )

        # Direct Linear Path for trend (DLinear-style)
        self.trend_linear = nn.Linear(input_length, horizon)

        # Direct Linear Path for seasonal (novel: parallel path)
        self.seasonal_linear = nn.Linear(input_length, horizon)

        # Learnable blend weight
        self.blend_weight = nn.Parameter(torch.tensor(0.5))

    def encode_seasonal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seasonal, trend = self.decomposition(x)
        embedding, features = self.seasonal_encoder(seasonal)
        return embedding, features, seasonal, trend

    def forward(
        self,
        x: torch.Tensor,
        sample_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, C = x.shape

        # RevIN normalization
        if self.use_revin:
            x = self.revin(x, mode='norm')

        # Encode
        embedding, features, seasonal, trend = self.encode_seasonal(x)

        # Retrieval with confidence
        if self.retrieval.index_built:
            retrieved_futures, similarities, confidence = self.retrieval.retrieve(
                embedding, exclude_indices=sample_indices
            )
        else:
            retrieved_futures = torch.zeros(
                B, self.top_k, self.horizon, self.output_dim, device=x.device
            )
            similarities = torch.ones(B, self.top_k, device=x.device) / self.top_k
            confidence = torch.zeros(B, 1, device=x.device)

        # Gated fusion prediction (seasonal part via retrieval)
        seasonal_pred_retrieval = self.fusion_pred(
            features, retrieved_futures, similarities, confidence
        )

        # Direct linear path for seasonal (parallel path)
        seasonal_target = seasonal[:, :, self.target_indices]
        seasonal_pred_direct = self.seasonal_linear(seasonal_target.permute(0, 2, 1))
        seasonal_pred_direct = seasonal_pred_direct.permute(0, 2, 1)

        # Blend retrieval and direct seasonal predictions
        blend = torch.sigmoid(self.blend_weight)
        seasonal_pred = blend * seasonal_pred_retrieval + (1 - blend) * seasonal_pred_direct

        # Trend prediction (DLinear-style)
        trend_target = trend[:, :, self.target_indices]
        trend_pred = self.trend_linear(trend_target.permute(0, 2, 1))
        trend_pred = trend_pred.permute(0, 2, 1)

        # Combine
        prediction = seasonal_pred + trend_pred

        # RevIN denormalization
        if self.use_revin:
            # Need to handle output dimension properly
            prediction_full = torch.zeros(B, self.horizon, C, device=x.device)
            prediction_full[:, :, self.target_indices] = prediction
            prediction_full = self.revin(prediction_full, mode='denorm')
            prediction = prediction_full[:, :, self.target_indices]

        return prediction

    def build_retrieval_index(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
    ) -> None:
        self.eval()
        all_embeddings = []
        all_futures = []

        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(device)
                y = batch[1].to(device)

                # Apply RevIN for consistent encoding
                if self.use_revin:
                    x = self.revin(x, mode='norm')

                embedding, _, seasonal, _ = self.encode_seasonal(x)

                # Future seasonal
                y_seasonal, _ = self.decomposition(
                    F.pad(y, (0, 0, self.decomposition.kernel_size // 2, 0), mode='replicate')[:, :y.size(1), :]
                )
                y_seasonal = y_seasonal[:, :, self.target_indices]

                all_embeddings.append(embedding.cpu())
                all_futures.append(y_seasonal.cpu())

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_futures = torch.cat(all_futures, dim=0)

        self.retrieval.build_index(
            all_embeddings.to(device),
            all_futures.to(device),
        )
        self.train()
        print(f"Retrieval index built with {all_embeddings.size(0)} samples")
