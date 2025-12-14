from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from hydra.utils import to_absolute_path
from src.utils.seed import seed_worker
from third_party.tslib.utils.timefeatures import time_features


class StandardScaler:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> None:
        self.mean = data.mean(axis=0, keepdims=True)
        self.std = data.std(axis=0, keepdims=True) + 1e-6

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler must be fit before transform.")
        return (data - self.mean) / self.std

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler must be fit before inverse_transform.")
        return data * self.std + self.mean


class SlidingWindowDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        data: np.ndarray,
        input_length: int,
        horizon: int,
        start: int,
        end: int,
        target_indices: Sequence[int] | None = None,
        time_features: np.ndarray | None = None,
        dec_time_features: np.ndarray | None = None,
    ) -> None:
        self.data = data
        self.input_length = input_length
        self.horizon = horizon
        self.start = start
        self.end = end
        self.target_indices = list(target_indices) if target_indices is not None else None
        self.time_features = time_features
        self.dec_time_features = dec_time_features
        self.window_length = input_length + horizon
        self.length = max(0, (end - start) - self.window_length + 1)
        if self.length <= 0:
            raise ValueError("Not enough data to create windows for the given split.")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        base = self.start + idx
        window = self.data[base : base + self.window_length]
        x = window[: self.input_length]
        y_full = window[self.input_length :]
        if self.target_indices is not None:
            y_full = y_full[:, self.target_indices]
        x_mark = None
        x_mark_dec = None
        if self.time_features is not None:
            tf = self.time_features[base : base + self.input_length]
            x_mark = torch.from_numpy(tf).float()
        if self.dec_time_features is not None:
            tf_dec = self.dec_time_features[base : base + self.input_length + self.horizon]
            x_mark_dec = torch.from_numpy(tf_dec).float()
        if x_mark is not None or x_mark_dec is not None:
            return torch.from_numpy(x).float(), torch.from_numpy(y_full).float(), x_mark, x_mark_dec
        return torch.from_numpy(x).float(), torch.from_numpy(y_full).float()


def _split_by_months(dates: pd.Series, month_lengths: Sequence[int]) -> Tuple[int, int, int]:
    if len(month_lengths) < 3:
        raise ValueError("train_val_test_months must have three entries: train, val, test.")
    month_periods = dates.dt.to_period("M")
    counts = month_periods.value_counts().sort_index()
    ordered_counts: List[int] = counts.to_list()
    if sum(month_lengths) > len(ordered_counts):
        raise ValueError("Month splits exceed available data.")
    offsets: List[int] = []
    cursor = 0
    total_rows = 0
    for months in month_lengths:
        span = sum(ordered_counts[cursor : cursor + months])
        total_rows += span
        offsets.append(total_rows)
        cursor += months
    train_end, val_end, test_end = offsets[0], offsets[1], offsets[2]
    return train_end, val_end, test_end


@dataclass
class DataModuleConfig:
    data_path: str
    input_length: int
    horizon: int
    train_val_test_months: Sequence[int]
    target_cols: Sequence[str] = ("OT",)
    scaling_method: str = "standard"
    num_workers: int = 0
    batch_size: int = 32
    seed: int = 2025
    use_time_features: bool = False
    time_feature_freq: str = "h"
    use_time_features_dec: bool = False


class ETThDataModule:
    def __init__(self, cfg: DataModuleConfig) -> None:
        self.cfg = cfg
        self.scaler = StandardScaler()
        self.num_features: int | None = None
        self.target_indices: List[int] = []
        self.target_dim: int | None = None
        self.time_features: np.ndarray | None = None
        self.dec_time_features: np.ndarray | None = None
        self._train: SlidingWindowDataset | None = None
        self._val: SlidingWindowDataset | None = None
        self._test: SlidingWindowDataset | None = None

    def _load_dataframe(self) -> pd.DataFrame:
        path = Path(to_absolute_path(self.cfg.data_path))
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at {path}")
        df = pd.read_csv(path)
        date_col = "date" if "date" in df.columns else df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        feature_cols = [col for col in df.columns if col != date_col]
        if not feature_cols:
            raise ValueError("No feature columns found in dataset.")
        df_features = df[feature_cols]
        df_features.index = pd.Index(range(len(df_features)))
        return pd.concat([df[date_col], df_features], axis=1)

    def setup(self) -> None:
        df = self._load_dataframe()
        date_col = df.columns[0]
        feature_cols = [col for col in df.columns if col != date_col]
        train_end, val_end, test_end = _split_by_months(df[date_col], self.cfg.train_val_test_months)
        values = df[feature_cols].to_numpy(dtype=np.float32)
        self.num_features = values.shape[1]
        if self.cfg.scaling_method == "standard":
            self.scaler.fit(values[:train_end])
            values = self.scaler.transform(values)
        if self.cfg.use_time_features:
            # time_features expects DatetimeIndex, not Series
            # time_features returns (n_features, len) -> transpose to (len, n_features)
            dates_index = pd.DatetimeIndex(df[date_col])
            feats = time_features(dates_index, freq=self.cfg.time_feature_freq).transpose(1, 0).astype(np.float32)
            self.time_features = feats
            if self.cfg.use_time_features_dec:
                self.dec_time_features = feats
        target_indices: List[int] = []
        for col in self.cfg.target_cols:
            if col not in feature_cols:
                raise ValueError(f"Target column '{col}' not found in dataset.")
            target_indices.append(feature_cols.index(col))
        self.target_indices = target_indices
        self.target_dim = len(target_indices)
        train_ds = SlidingWindowDataset(
            values,
            self.cfg.input_length,
            self.cfg.horizon,
            start=0,
            end=train_end,
            target_indices=target_indices,
            time_features=self.time_features if self.time_features is not None else None,
            dec_time_features=self.dec_time_features if self.dec_time_features is not None else None,
        )
        val_ds = SlidingWindowDataset(
            values,
            self.cfg.input_length,
            self.cfg.horizon,
            start=train_end,
            end=val_end,
            target_indices=target_indices,
            time_features=self.time_features if self.time_features is not None else None,
            dec_time_features=self.dec_time_features if self.dec_time_features is not None else None,
        )
        test_ds = SlidingWindowDataset(
            values,
            self.cfg.input_length,
            self.cfg.horizon,
            start=val_end,
            end=test_end,
            target_indices=target_indices,
            time_features=self.time_features if self.time_features is not None else None,
            dec_time_features=self.dec_time_features if self.dec_time_features is not None else None,
        )
        self._train, self._val, self._test = train_ds, val_ds, test_ds

    def train_dataloader(self) -> DataLoader:
        if self._train is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        generator = torch.Generator()
        generator.manual_seed(self.cfg.seed)
        return DataLoader(
            self._train,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=True,
            generator=generator,
            worker_init_fn=lambda worker_id: seed_worker(worker_id, self.cfg.seed),
        )

    def val_dataloader(self) -> DataLoader:
        if self._val is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        return DataLoader(
            self._val,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=False,
            worker_init_fn=lambda worker_id: seed_worker(worker_id, self.cfg.seed),
        )

    def test_dataloader(self) -> DataLoader:
        if self._test is None:
            raise RuntimeError("Call setup() before requesting dataloaders.")
        return DataLoader(
            self._test,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            drop_last=False,
            worker_init_fn=lambda worker_id: seed_worker(worker_id, self.cfg.seed),
        )
