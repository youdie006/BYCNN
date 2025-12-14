from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Sequence

import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from src.data.etth1 import DataModuleConfig, ETThDataModule
from src.models.decomp_optcn import DecompOpTCN
from src.models.decomp_ra_cnn import DecompRACNN
from src.models.decomp_ra_cnn_v2 import DecompRACNNv2
from src.models.micn import MICNConfig, MICNWrapper
from src.models.timemixer import TimeMixerConfig, TimeMixerWrapper
from src.models.timesnet import TimesNetConfig, TimesNetWrapper
from src.utils.ema import EMA
from src.utils.seed import setup_seed


logger = logging.getLogger("train")


def build_data_module(cfg: DictConfig) -> ETThDataModule:
    dm_cfg = DataModuleConfig(
        data_path=cfg.experiment.data_path,
        input_length=cfg.experiment.input_length,
        horizon=cfg.train.horizon,
        train_val_test_months=cfg.experiment.train_val_test_months,
        scaling_method=cfg.experiment.scaling.method,
        num_workers=cfg.train.num_workers,
        batch_size=cfg.train.batch_size,
        seed=cfg.seed,
        target_cols=cfg.experiment.target_cols,
        use_time_features=cfg.experiment.get("use_time_features", False),
        time_feature_freq=cfg.experiment.get("time_feature_freq", "h"),
        use_time_features_dec=cfg.experiment.get("use_time_features_dec", False),
    )
    data_module = ETThDataModule(dm_cfg)
    data_module.setup()
    return data_module


def build_model(
    cfg: DictConfig, input_dim: int, horizon: int, target_dim: int, target_indices: Sequence[int]
) -> nn.Module:
    model_name = cfg.model.name.lower()
    if model_name == "decomp_optcn":
        backbone_cfg: Dict = OmegaConf.to_container(cfg.model.backbone, resolve=True)
        decomposition_cfg: Dict = OmegaConf.to_container(cfg.model.get("decomposition", {}), resolve=True)
        return DecompOpTCN(
            input_dim=input_dim,
            horizon=horizon,
            backbone_cfg=backbone_cfg,
            decomposition_cfg=decomposition_cfg,
            target_indices=target_indices,
            output_dim=target_dim,
        )
    if model_name == "timesnet":
        mcfg = cfg.model.backbone
        times_cfg = TimesNetConfig(
            task_name="long_term_forecast",
            seq_len=cfg.experiment.input_length,
            label_len=mcfg.label_len,
            pred_len=horizon,
            enc_in=input_dim,
            c_out=target_dim,
            d_model=mcfg.d_model,
            d_ff=mcfg.d_ff,
            top_k=mcfg.top_k,
            num_kernels=mcfg.num_kernels,
            e_layers=mcfg.e_layers,
            dropout=mcfg.dropout,
            embed=mcfg.embed,
            freq=mcfg.freq,
        )
        return TimesNetWrapper(times_cfg)
    if model_name == "micn":
        mcfg = cfg.model.backbone
        micn_cfg = MICNConfig(
            task_name="long_term_forecast",
            seq_len=cfg.experiment.input_length,
            label_len=mcfg.label_len,
            pred_len=horizon,
            enc_in=input_dim,
            c_out=target_dim,
            d_model=mcfg.d_model,
            n_heads=mcfg.n_heads,
            d_layers=mcfg.d_layers,
            embed=mcfg.embed,
            freq=mcfg.freq,
            dropout=mcfg.dropout,
        )
        return MICNWrapper(micn_cfg)
    if model_name == "timemixer":
        mcfg = cfg.model.backbone
        tm_cfg = TimeMixerConfig(
            task_name="long_term_forecast",
            seq_len=cfg.experiment.input_length,
            label_len=mcfg.label_len,
            pred_len=horizon,
            enc_in=input_dim,
            c_out=target_dim,
            d_model=mcfg.d_model,
            d_ff=mcfg.d_ff,
            e_layers=mcfg.e_layers,
            top_k=mcfg.top_k,
            down_sampling_window=mcfg.down_sampling_window,
            down_sampling_method=mcfg.down_sampling_method,
            down_sampling_layers=mcfg.down_sampling_layers,
            channel_independence=mcfg.channel_independence,
            moving_avg=mcfg.moving_avg,
            decomp_method=mcfg.decomp_method,
            use_norm=mcfg.use_norm,
            dropout=mcfg.dropout,
            embed=mcfg.embed,
            freq=mcfg.freq,
        )
        return TimeMixerWrapper(tm_cfg)
    if model_name == "decomp_ra_cnn":
        return DecompRACNN(
            input_dim=input_dim,
            input_length=cfg.experiment.input_length,
            horizon=horizon,
            d_model=cfg.model.d_model,
            kernel_size=cfg.model.kernel_size,
            num_blocks=cfg.model.num_blocks,
            patch_size=cfg.model.patch_size,
            top_k=cfg.model.top_k,
            decomp_kernel=cfg.model.decomp_kernel,
            dropout=cfg.model.dropout,
            target_indices=target_indices,
        )
    if model_name == "decomp_ra_cnn_v2":
        return DecompRACNNv2(
            input_dim=input_dim,
            input_length=cfg.experiment.input_length,
            horizon=horizon,
            d_model=cfg.model.d_model,
            kernel_size=cfg.model.kernel_size,
            num_blocks=cfg.model.num_blocks,
            patch_size=cfg.model.patch_size,
            top_k=cfg.model.top_k,
            decomp_kernel=cfg.model.decomp_kernel,
            dropout=cfg.model.dropout,
            use_revin=cfg.model.get("use_revin", True),
            target_indices=target_indices,
        )
    raise ValueError(f"Unsupported model: {cfg.model.name}")


def build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    opt_name = cfg.train.optimizer.name.lower()
    if opt_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=cfg.train.optimizer.lr,
            weight_decay=cfg.train.optimizer.weight_decay,
        )
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.train.optimizer.lr,
            weight_decay=cfg.train.optimizer.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {cfg.train.optimizer.name}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig):
    sched_name = cfg.train.scheduler.name.lower()
    if sched_name == "none":
        return None
    if sched_name == "steplr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.train.scheduler.step_size, gamma=cfg.train.scheduler.gamma
        )
    raise ValueError(f"Unsupported scheduler: {cfg.train.scheduler.name}")


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    ema: Optional[EMA],
    ema_cfg: DictConfig,
    loss_fn: nn.Module,
    requires_time_features: bool = False,
    requires_dec_time_features: bool = False,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for step, batch in enumerate(loader, start=1):
        x_mark = None
        x_mark_dec = None
        if isinstance(batch, (tuple, list)):
            if len(batch) == 4:
                x, y, x_mark, x_mark_dec = batch
            elif len(batch) == 3:
                x, y, x_mark = batch
            else:
                x, y = batch
        else:
            x, y = batch
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        if requires_time_features and x_mark is not None:
            preds = model(x, x_mark.to(device), x_mark_dec.to(device) if requires_dec_time_features else None)
        else:
            preds = model(x)
        loss = loss_fn(preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if ema is not None and step % ema_cfg.update_interval == 0:
            ema.update(model)
        total_loss += loss.item()
        steps += 1
    return total_loss / max(1, steps)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    ema: Optional[EMA] = None,
    use_ema: bool = False,
    target_mean: Optional[torch.Tensor] = None,
    target_std: Optional[torch.Tensor] = None,
    requires_time_features: bool = False,
    requires_dec_time_features: bool = False,
) -> Dict[str, float]:
    if ema is not None and use_ema:
        ema.apply_shadow(model)
    model.eval()
    mse_total, mae_total = 0.0, 0.0
    mse_orig_total, mae_orig_total = 0.0, 0.0
    count = 0
    for batch in loader:
        x_mark = None
        x_mark_dec = None
        if isinstance(batch, (tuple, list)):
            if len(batch) == 4:
                x, y, x_mark, x_mark_dec = batch
            elif len(batch) == 3:
                x, y, x_mark = batch
            else:
                x, y = batch
        else:
            x, y = batch
        x, y = x.to(device), y.to(device)
        if requires_time_features and x_mark is not None:
            preds = model(x, x_mark.to(device), x_mark_dec.to(device) if requires_dec_time_features else None)
        else:
            preds = model(x)
        mse_total += F.mse_loss(preds, y, reduction="sum").item()
        mae_total += F.l1_loss(preds, y, reduction="sum").item()
        if target_mean is not None and target_std is not None:
            tm = target_mean.view(1, 1, -1)
            ts = target_std.view(1, 1, -1)
            preds_orig = preds * ts + tm
            y_orig = y * ts + tm
            mse_orig_total += F.mse_loss(preds_orig, y_orig, reduction="sum").item()
            mae_orig_total += F.l1_loss(preds_orig, y_orig, reduction="sum").item()
        count += y.numel()
    if ema is not None and use_ema:
        ema.restore(model)
    if count == 0:
        return {"mse": float("nan"), "mae": float("nan")}
    metrics: Dict[str, float] = {"mse": mse_total / count, "mae": mae_total / count}
    if target_mean is not None and target_std is not None:
        metrics["mse_orig"] = mse_orig_total / count
        metrics["mae_orig"] = mae_orig_total / count
    return metrics


def maybe_save_checkpoint(
    model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, path: Path, ema: Optional[EMA] = None
) -> None:
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }
    if ema is not None:
        ckpt["ema_shadow"] = {k: v.clone() for k, v in ema.shadow.items()}
    torch.save(ckpt, path)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logger.info("\n%s", OmegaConf.to_yaml(cfg))
    setup_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wandb_run = None
    if cfg.wandb.enabled:
        try:
            import wandb
        except ImportError as exc:  # pragma: no cover - defensive
            raise ImportError("Please install wandb to enable logging.") from exc
        wandb_run = wandb.init(
            project=cfg.wandb.project,
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
            name=cfg.wandb.run_name,
        )

    data_module = build_data_module(cfg)
    model = build_model(
        cfg,
        input_dim=data_module.num_features,
        horizon=cfg.train.horizon,
        target_dim=data_module.target_dim,
        target_indices=data_module.target_indices,
    ).to(device)
    requires_time_features = getattr(model, "requires_time_features", False)
    requires_dec_time_features = getattr(model, "requires_dec_time_features", False)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn = nn.MSELoss()

    # target stats for inverse scaling to original units (target columns only)
    target_mean = None
    target_std = None
    if data_module.scaler.mean is not None and data_module.scaler.std is not None:
        target_mean = torch.tensor(
            data_module.scaler.mean.squeeze()[data_module.target_indices], device=device, dtype=torch.float32
        )
        target_std = torch.tensor(
            data_module.scaler.std.squeeze()[data_module.target_indices], device=device, dtype=torch.float32
        )

    ema = EMA(model, decay=cfg.ema.decay, start_step=cfg.ema.start_step) if cfg.ema.enabled else None

    # Build retrieval index for DecompRA-CNN
    if hasattr(model, "build_retrieval_index"):
        logger.info("Building retrieval index from training data...")
        index_loader = data_module.train_dataloader()
        model.build_retrieval_index(index_loader, device)

    best_val = float("inf")
    patience = cfg.train.early_stopping.patience
    min_delta = cfg.train.early_stopping.min_delta
    stale_epochs = 0
    best_path = Path("best.ckpt")

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    for epoch in range(1, cfg.train.max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            ema,
            cfg.ema,
            loss_fn,
            requires_time_features=requires_time_features,
            requires_dec_time_features=requires_dec_time_features,
        )
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            loss_fn,
            ema=ema,
            use_ema=cfg.ema.enabled and cfg.ema.use_ema_for_eval,
            target_mean=target_mean,
            target_std=target_std,
            requires_time_features=requires_time_features,
            requires_dec_time_features=requires_dec_time_features,
        )
        if scheduler is not None:
            scheduler.step()

        val_mse = val_metrics["mse"]
        improved = val_mse + min_delta < best_val
        if improved:
            best_val = val_mse
            stale_epochs = 0
            maybe_save_checkpoint(model, optimizer, epoch, best_path, ema=ema)
        else:
            stale_epochs += 1

        logger.info(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
            f"val_mse={val_metrics['mse']:.4f} | val_mae={val_metrics['mae']:.4f} | "
            f"val_mse_orig={val_metrics.get('mse_orig', float('nan')):.4f} | "
            f"val_mae_orig={val_metrics.get('mae_orig', float('nan')):.4f} | "
            f"best_val={best_val:.4f} | stale={stale_epochs}/{patience}"
        )
        if wandb_run is not None:
            lr = optimizer.param_groups[0]["lr"]
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_mse": val_metrics["mse"],
                    "val_mae": val_metrics["mae"],
                    "val_mse_orig": val_metrics.get("mse_orig"),
                    "val_mae_orig": val_metrics.get("mae_orig"),
                    "lr": lr,
                    "best_val_mse": best_val,
                }
            )

        if stale_epochs > patience:
            logger.info("Early stopping triggered.")
            break

    test_loader = data_module.test_dataloader()
    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if ema is not None and "ema_shadow" in checkpoint:
            ema.shadow = {k: v.to(device) for k, v in checkpoint["ema_shadow"].items()}
        test_metrics = evaluate(
            model,
            test_loader,
            device,
            loss_fn,
            ema=ema,
            use_ema=cfg.ema.enabled and cfg.ema.use_ema_for_eval,
            target_mean=target_mean,
            target_std=target_std,
            requires_time_features=requires_time_features,
            requires_dec_time_features=requires_dec_time_features,
        )
        logger.info(
            f"Test metrics | mse={test_metrics['mse']:.4f} | "
            f"mae={test_metrics['mae']:.4f} | "
            f"mse_orig={test_metrics.get('mse_orig', float('nan')):.4f} | "
            f"mae_orig={test_metrics.get('mae_orig', float('nan')):.4f} | "
            f"checkpoint={best_path.resolve()}"
        )
        if wandb_run is not None:
            wandb.log(
                {
                    "test_mse": test_metrics["mse"],
                    "test_mae": test_metrics["mae"],
                    "test_mse_orig": test_metrics.get("mse_orig"),
                    "test_mae_orig": test_metrics.get("mae_orig"),
                    "checkpoint": str(best_path.resolve()),
                }
            )
    else:
        logger.info("No checkpoint found; skipping test evaluation.")

    logger.info(
        "Training finished. Best validation MSE: %.4f. Checkpoint: %s",
        best_val,
        best_path.resolve(),
    )
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
