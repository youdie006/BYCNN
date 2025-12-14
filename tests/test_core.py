import pandas as pd
import torch

from src.data.etth1 import DataModuleConfig, ETThDataModule
from src.models.decomp_optcn import DecompOpTCN
from src.utils.ema import EMA


def test_data_module_setup(tmp_path):
    dates = pd.date_range("2021-01-01", "2021-03-31 23:00", freq="H")
    df = pd.DataFrame(
        {
            "date": dates,
            "target": torch.linspace(0, 1, steps=len(dates)).numpy(),
        }
    )
    csv_path = tmp_path / "etth1.csv"
    df.to_csv(csv_path, index=False)

    cfg = DataModuleConfig(
        data_path=str(csv_path),
        input_length=24,
        horizon=12,
        train_val_test_months=[1, 1, 1],
        scaling_method="standard",
        num_workers=0,
        batch_size=8,
        seed=2025,
    )
    dm = ETThDataModule(cfg)
    dm.setup()

    train_loader = dm.train_dataloader()
    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape[1] == cfg.input_length
    assert batch_y.shape[1] == cfg.horizon
    assert dm.num_features == 1


def test_decomp_optcn_forward():
    batch_size, seq_len, features, horizon = 2, 50, 3, 12
    x = torch.randn(batch_size, seq_len, features)
    model = DecompOpTCN(
        input_dim=features,
        horizon=horizon,
        backbone_cfg={
            "channels": 32,
            "num_layers": 2,
            "kernel_size": 3,
            "dilation_schedule": [1, 2],
            "dropout": 0.1,
            "operator_bank": {"diff1": True, "moving_average": True},
        },
        decomposition_cfg={"enabled": True, "kernel_size": 5},
    )
    out = model(x)
    assert out.shape == (batch_size, horizon, features)
    assert torch.isfinite(out).all()


def test_ema_shadow_restore():
    model = torch.nn.Linear(4, 2)
    ema = EMA(model, decay=0.5, start_step=0)
    original = {k: v.clone() for k, v in model.named_parameters()}
    for _ in range(2):
        ema.update(model)
    for param in model.parameters():
        param.data.add_(1.0)
    ema.apply_shadow(model)
    ema.restore(model)
    for name, param in model.named_parameters():
        assert torch.allclose(param, original[name])
