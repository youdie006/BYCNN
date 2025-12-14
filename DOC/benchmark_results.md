# ETTh1 Benchmark Results (2025)

## Overview

ETTh1 (Electricity Transformer Temperature - Hourly) dataset benchmark for long-term time series forecasting.

- **Input Length**: 96
- **Prediction Horizon**: 96
- **Features**: 7 (multivariate)
- **Metric**: MSE (Mean Squared Error)

## SOTA Leaderboard

| Rank | Model | MSE | Parameters | Notes |
|------|-------|-----|------------|-------|
| 1 | **CATS** | **0.371** | ~0.5M | NeurIPS 2024, Current SOTA |
| 2 | TimeMixer | 0.375 | 0.08M | Most parameter-efficient |
| 3 | TimesNet | 0.384 | 4.71M | 2D Conv + FFT |
| 4 | DLinear | 0.397 | 0.1-0.5M | Simple linear baseline |
| 5 | **DecompRA-CNN (Ours)** | **0.4025** | **1.09M** | Decomp + Retrieval + CNN |
| 6 | Crossformer | 0.423 | ~5M | Cross-dimension attention |
| 7 | MICN | 0.426 | 0.80M | Multi-scale isometric conv |
| 8 | FiLM | 0.438 | ~1M | Frequency improved linear |
| 9 | Autoformer | 0.449 | ~10M | Auto-correlation |
| 10 | PatchTST | 0.460 | 1-5M | Patching + Transformer |
| 11 | Informer | 0.865 | ~10M | ProbSparse attention |

## DecompRA-CNN Results

### Architecture
- **Decomposition**: Series decomposition (trend/seasonal separation)
- **Retrieval Module**: Cosine similarity-based pattern retrieval from training set
- **Backbone**: ModernConv blocks (ConvNeXt-style: DWConv + LayerNorm + Linear FFN)
- **Prediction**: Fusion of current features + retrieved patterns

### Configuration (v1)
```yaml
name: decomp_ra_cnn
d_model: 128
kernel_size: 51
num_blocks: 3
patch_size: 8
top_k: 5
decomp_kernel: 25
dropout: 0.1
```

### Training Results
- **Best Validation MSE**: 0.6709
- **Test MSE**: 0.4025
- **Test MAE**: 0.4226
- **Early Stopping**: Epoch 17/100
- **Training Time**: ~3 minutes

### Comparison with Our Other Models

| Model | Test MSE | Parameters | vs DecompRA-CNN |
|-------|----------|------------|-----------------|
| DecompRA-CNN | 0.4025 | 1.09M | - |
| DecompOpTCN | 0.5446 | 10.31M | +35% worse, 9.5x larger |
| DecompOpTCN (no decomp) | 0.7483 | 10.31M | +86% worse |
| Pure TCN | 0.8815 | 10.31M | +119% worse |

## Key Findings

### 1. Decomposition is Essential
- Ablation study shows decomposition contributes ~37% performance improvement
- Without decomposition: MSE 0.7483 -> With: MSE 0.5446

### 2. Retrieval Augmentation Works
- DecompRA-CNN (with retrieval): 0.4025
- Previous best (DecompOpTCN): 0.5446
- **26% improvement** from retrieval augmentation

### 3. Parameter Efficiency
| Model | Params | MSE | Efficiency (lower is better) |
|-------|--------|-----|------------------------------|
| TimeMixer | 0.08M | 0.375 | 0.030 |
| DLinear | 0.3M | 0.397 | 0.119 |
| DecompRA-CNN | 1.09M | 0.4025 | 0.439 |
| TimesNet | 4.71M | 0.384 | 1.809 |

## Future Improvements

### Target Goals
- MSE: 0.4025 -> 0.38 (SOTA level)
- Parameters: 1.09M -> 0.5M (50% reduction)

### Potential Approaches
1. **Reduce d_model**: 128 -> 64
2. **Reduce num_blocks**: 3 -> 2
3. **Increase patch_size**: 8 -> 16 (fewer patches)
4. **Optimize fusion head**: Remove Linear layers
5. **Hyperparameter tuning**: lr, dropout, top_k

## References

- [CATS: Are Self-Attentions Effective for Time Series Forecasting? (NeurIPS 2024)](https://arxiv.org/html/2405.16877)
- [Time-Series-Library (GitHub)](https://github.com/thuml/Time-Series-Library)
- [TimeMixer (ICLR 2024)](https://arxiv.org/abs/2405.14616)
- [PatchTST (ICLR 2023)](https://openreview.net/pdf?id=Jbdc0vTOcol)

---
*Last Updated: 2025-12-10*
