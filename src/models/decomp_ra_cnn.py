"""
DecompRA-CNN: Decomposition + Retrieval-Augmented CNN for Time Series Forecasting

A novel architecture that combines:
1. Series Decomposition (Trend/Seasonal separation)
2. Retrieval-Augmented prediction (similar pattern lookup)
3. Modern CNN backbone (ConvNeXt-style blocks)

Key innovation: Using retrieval on decomposed seasonal patterns with pure CNN,
unlike existing retrieval methods that use Transformer/Diffusion/LLM.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        """
        Args:
            x: (B, L, C) input time series
        Returns:
            seasonal: (B, L, C) seasonal component
            trend: (B, L, C) trend component
        """
        # x: (B, L, C) -> (B, C, L) for pooling
        trend = self.moving_avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


class ModernConvBlock(nn.Module):
    """
    ConvNeXt-style block for time series.
    DWConv -> LayerNorm -> PWConv (expand) -> GELU -> PWConv (reduce)
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 51,
        expansion: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Depthwise conv with large kernel
        self.dwconv = nn.Conv1d(
            d_model, d_model, kernel_size,
            padding=kernel_size // 2, groups=d_model
        )

        # LayerNorm (applied on channel dimension)
        self.norm = nn.LayerNorm(d_model)

        # Pointwise convs (inverted bottleneck)
        self.pwconv1 = nn.Linear(d_model, d_model * expansion)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(d_model * expansion, d_model)
        self.dropout = nn.Dropout(dropout)

        # Layer scale (from ConvNeXt)
        self.layer_scale = nn.Parameter(torch.ones(d_model) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, D, N) input features
        Returns:
            (B, D, N) output features
        """
        residual = x

        # Depthwise conv
        x = self.dwconv(x)

        # (B, D, N) -> (B, N, D) for LayerNorm and Linear
        x = x.permute(0, 2, 1)
        x = self.norm(x)

        # FFN
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.pwconv2(x)

        # Layer scale
        x = x * self.layer_scale

        # (B, N, D) -> (B, D, N)
        x = x.permute(0, 2, 1)

        return residual + self.dropout(x)


class SeasonalEncoder(nn.Module):
    """Encode seasonal patterns into embeddings for retrieval."""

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

        # Patch embedding via strided conv
        self.patch_embed = nn.Conv1d(
            input_dim, d_model,
            kernel_size=patch_size, stride=patch_size
        )

        # Modern conv blocks
        self.blocks = nn.ModuleList([
            ModernConvBlock(d_model, kernel_size, dropout=dropout)
            for _ in range(num_blocks)
        ])

        # Global average pooling for embedding
        self.pool = nn.AdaptiveAvgPool1d(1)

        # Embedding projection (for retrieval)
        self.embed_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, C) seasonal component
        Returns:
            embedding: (B, D) for retrieval
            features: (B, D, N) for prediction
        """
        # (B, L, C) -> (B, C, L)
        x = x.permute(0, 2, 1)

        # Patch embedding
        x = self.patch_embed(x)  # (B, D, N)

        # Modern conv blocks
        for block in self.blocks:
            x = block(x)

        features = x  # (B, D, N) - preserve for prediction

        # Global pooling for embedding
        embedding = self.pool(x).squeeze(-1)  # (B, D)
        embedding = self.embed_proj(embedding)
        embedding = F.normalize(embedding, p=2, dim=-1)  # L2 normalize

        return embedding, features


class RetrievalModule(nn.Module):
    """
    Retrieve similar seasonal patterns from training set.
    Uses cosine similarity for efficient retrieval.
    """

    def __init__(self, top_k: int = 5) -> None:
        super().__init__()
        self.top_k = top_k

        # Stored index (will be built during training)
        self.register_buffer('index_embeddings', None)
        self.register_buffer('index_futures', None)
        self.index_built = False

    def build_index(
        self,
        embeddings: torch.Tensor,
        futures: torch.Tensor,
    ) -> None:
        """
        Build retrieval index from training data.

        Args:
            embeddings: (N, D) seasonal embeddings from training set
            futures: (N, H, C) future seasonal values
        """
        self.index_embeddings = embeddings.detach()
        self.index_futures = futures.detach()
        self.index_built = True

    def retrieve(
        self,
        query_embedding: torch.Tensor,
        exclude_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve top-k similar patterns.

        Args:
            query_embedding: (B, D) query embeddings
            exclude_indices: (B,) indices to exclude (for training)
        Returns:
            retrieved_futures: (B, K, H, C) retrieved future patterns
            similarities: (B, K) similarity scores
        """
        if not self.index_built:
            raise RuntimeError("Index not built. Call build_index first.")

        # Cosine similarity (embeddings are already L2 normalized)
        # query: (B, D), index: (N, D) -> sim: (B, N)
        sim = torch.mm(query_embedding, self.index_embeddings.t())

        # Exclude self during training
        if exclude_indices is not None:
            batch_size = query_embedding.size(0)
            for i in range(batch_size):
                if exclude_indices[i] < sim.size(1):
                    sim[i, exclude_indices[i]] = -float('inf')

        # Top-K retrieval
        similarities, indices = sim.topk(self.top_k, dim=-1)  # (B, K)

        # Gather futures
        # indices: (B, K) -> need to gather from index_futures: (N, H, C)
        B, K = indices.shape
        H, C = self.index_futures.shape[1], self.index_futures.shape[2]

        # Expand indices for gathering
        indices_expanded = indices.unsqueeze(-1).unsqueeze(-1).expand(B, K, H, C)
        index_futures_expanded = self.index_futures.unsqueeze(0).expand(B, -1, H, C)
        retrieved_futures = torch.gather(index_futures_expanded, 1, indices_expanded)

        return retrieved_futures, similarities


class FusionPredictionHead(nn.Module):
    """
    Fuse current features with retrieved patterns and predict.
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

        # Encode retrieved futures
        self.retrieval_encoder = nn.Sequential(
            nn.Conv1d(input_dim * top_k, d_model, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )

        # Cross-attention style fusion (simplified with conv)
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(d_model * 2, d_model, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=1),
        )

        # Prediction head
        self.pred_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d_model * num_patches, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, horizon * input_dim),
        )

        # Weighted aggregation of retrieved futures (learnable)
        self.retrieval_weights = nn.Linear(top_k, 1, bias=False)

    def forward(
        self,
        current_features: torch.Tensor,
        retrieved_futures: torch.Tensor,
        similarities: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            current_features: (B, D, N) from encoder
            retrieved_futures: (B, K, H, C) retrieved patterns
            similarities: (B, K) similarity scores
        Returns:
            prediction: (B, H, C)
        """
        B, K, H, C = retrieved_futures.shape
        N = current_features.size(-1)

        # Weighted average of retrieved futures based on similarity
        weights = F.softmax(similarities, dim=-1)  # (B, K)
        weighted_futures = torch.einsum('bk,bkhc->bhc', weights, retrieved_futures)
        # weighted_futures: (B, H, C)

        # Also encode all retrieved futures for richer context
        ret_flat = retrieved_futures.permute(0, 1, 3, 2).reshape(B, K * C, H)  # (B, K*C, H)
        ret_encoded = self.retrieval_encoder(ret_flat)  # (B, D, H)

        # Adaptive pooling to match current features' sequence length
        ret_context = F.adaptive_avg_pool1d(ret_encoded, N)  # (B, D, N)

        # Fusion
        fused = torch.cat([current_features, ret_context], dim=1)  # (B, 2D, N)
        fused = self.fusion_conv(fused)  # (B, D, N)

        # Prediction
        pred = self.pred_head(fused)  # (B, H*C)
        pred = pred.view(B, H, C)

        # Residual from weighted retrieved futures
        pred = pred + 0.1 * weighted_futures

        return pred


class DecompRACNN(nn.Module):
    """
    DecompRA-CNN: Decomposition + Retrieval-Augmented CNN

    A novel architecture combining:
    - Series decomposition for trend/seasonal separation
    - Retrieval-augmented prediction using similar historical patterns
    - Modern CNN backbone (ConvNeXt-style)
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
        target_indices: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.input_length = input_length
        self.horizon = horizon
        self.d_model = d_model
        self.top_k = top_k
        self.target_indices = target_indices if target_indices else list(range(input_dim))
        self.output_dim = len(self.target_indices)

        # Number of patches
        self.num_patches = input_length // patch_size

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

        # Retrieval module
        self.retrieval = RetrievalModule(top_k=top_k)

        # Fusion and prediction
        self.fusion_pred = FusionPredictionHead(
            d_model=d_model,
            input_dim=self.output_dim,
            horizon=horizon,
            num_patches=self.num_patches,
            top_k=top_k,
            dropout=dropout,
        )

        # Trend projection (simple linear like DLinear)
        self.trend_proj = nn.Linear(input_length, horizon)

    def encode_seasonal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode input and get seasonal embedding.

        Args:
            x: (B, L, C) input
        Returns:
            embedding: (B, D) for retrieval
            features: (B, D, N) for prediction
            seasonal: (B, L, C)
            trend: (B, L, C)
        """
        seasonal, trend = self.decomposition(x)
        embedding, features = self.seasonal_encoder(seasonal)
        return embedding, features, seasonal, trend

    def forward(
        self,
        x: torch.Tensor,
        sample_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with retrieval.

        Args:
            x: (B, L, C) input time series
            sample_indices: (B,) indices in training set (to exclude self)
        Returns:
            prediction: (B, H, output_dim)
        """
        B, L, C = x.shape

        # Encode
        embedding, features, seasonal, trend = self.encode_seasonal(x)

        # Retrieval
        if self.retrieval.index_built:
            retrieved_futures, similarities = self.retrieval.retrieve(
                embedding, exclude_indices=sample_indices
            )
        else:
            # Fallback: use zeros if index not built
            retrieved_futures = torch.zeros(
                B, self.top_k, self.horizon, self.output_dim, device=x.device
            )
            similarities = torch.ones(B, self.top_k, device=x.device) / self.top_k

        # Fusion and prediction (seasonal part)
        seasonal_pred = self.fusion_pred(features, retrieved_futures, similarities)

        # Trend prediction (simple linear projection)
        trend_target = trend[:, :, self.target_indices]  # (B, L, output_dim)
        trend_pred = self.trend_proj(trend_target.permute(0, 2, 1))  # (B, output_dim, H)
        trend_pred = trend_pred.permute(0, 2, 1)  # (B, H, output_dim)

        # Combine
        prediction = seasonal_pred + trend_pred

        return prediction

    def build_retrieval_index(
        self,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device,
    ) -> None:
        """
        Build retrieval index from training data.

        Args:
            dataloader: Training dataloader
            device: Device to use
        """
        self.eval()

        all_embeddings = []
        all_futures = []

        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(device)  # (B, L, C)
                y = batch[1].to(device)  # (B, H, C)

                # Get seasonal embedding
                embedding, _, seasonal, _ = self.encode_seasonal(x)

                # Future seasonal (from y)
                # Decompose y to get future seasonal
                y_seasonal, _ = self.decomposition(
                    F.pad(y, (0, 0, self.decomposition.kernel_size // 2, 0), mode='replicate')[:, :y.size(1), :]
                )
                y_seasonal = y_seasonal[:, :, self.target_indices]

                all_embeddings.append(embedding.cpu())
                all_futures.append(y_seasonal.cpu())

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_futures = torch.cat(all_futures, dim=0)

        # Move to device and build index
        self.retrieval.build_index(
            all_embeddings.to(device),
            all_futures.to(device),
        )

        self.train()
        print(f"Retrieval index built with {all_embeddings.size(0)} samples")
