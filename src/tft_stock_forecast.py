from __future__ import annotations

import argparse
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib-cache"))

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"Date", "Open"}


@dataclass(frozen=True)
class ForecastConfig:
    input_path: Path
    output_dir: Path = Path("outputs")
    prediction_days: int = 30
    encoder_length: int = 120
    batch_size: int = 64
    max_epochs: int = 30
    learning_rate: float = 0.03
    hidden_size: int = 32
    attention_head_size: int = 4
    dropout: float = 0.1
    random_seed: int = 42


def _missing_packages(packages: Iterable[str]) -> list[str]:
    return [package for package in packages if importlib.util.find_spec(package) is None]


def check_tft_dependencies() -> None:
    missing = _missing_packages(["torch", "lightning", "pytorch_forecasting"])
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            "Missing TFT dependencies: "
            f"{joined}. Install them with `pip install -r requirements.txt`."
        )


def load_stock_data(input_path: Path) -> pd.DataFrame:
    df = pd.read_excel(input_path)
    df.columns = [str(column).strip() for column in df.columns]

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Workbook is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df["Open"] = pd.to_numeric(df["Open"], errors="coerce")
    df = df.dropna(subset=["Date", "Open"]).sort_values("Date")
    df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    if len(df) < 250:
        raise ValueError("At least one year of daily observations is recommended for TFT training.")

    return add_time_features(df)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["series"] = "RELIANCE"
    enriched["time_idx"] = np.arange(len(enriched), dtype=np.int64)
    enriched["day_of_week"] = enriched["Date"].dt.dayofweek.astype(np.int64)
    enriched["day_of_month"] = enriched["Date"].dt.day.astype(np.int64)
    enriched["week_of_year"] = enriched["Date"].dt.isocalendar().week.astype(np.int64)
    enriched["month"] = enriched["Date"].dt.month.astype(np.int64)
    enriched["year"] = enriched["Date"].dt.year.astype(np.int64)
    return enriched


def make_future_frame(history: pd.DataFrame, prediction_days: int) -> pd.DataFrame:
    last_date = history["Date"].max()
    future_dates = pd.bdate_range(last_date + pd.offsets.BDay(1), periods=prediction_days)
    # PyTorch Forecasting requires finite values in the target column even
    # for decoder rows. The model ignores these placeholders while predicting.
    future = pd.DataFrame({"Date": future_dates, "Open": float(history["Open"].iloc[-1])})
    future = add_time_features(future)
    future["time_idx"] = np.arange(
        int(history["time_idx"].max()) + 1,
        int(history["time_idx"].max()) + 1 + prediction_days,
        dtype=np.int64,
    )
    return future


def train_and_predict(config: ForecastConfig) -> pd.DataFrame:
    check_tft_dependencies()

    import torch
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss

    pl.seed_everything(config.random_seed, workers=True)

    history = load_stock_data(config.input_path)
    max_prediction_length = config.prediction_days
    max_encoder_length = min(config.encoder_length, max(30, len(history) // 3))
    training_cutoff = history["time_idx"].max() - max_prediction_length

    training = TimeSeriesDataSet(
        history[lambda x: x.time_idx <= training_cutoff],
        time_idx="time_idx",
        target="Open",
        group_ids=["series"],
        min_encoder_length=max_encoder_length // 2,
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        static_categoricals=["series"],
        time_varying_known_reals=[
            "time_idx",
            "day_of_week",
            "day_of_month",
            "week_of_year",
            "month",
            "year",
        ],
        time_varying_unknown_reals=["Open"],
        target_normalizer=GroupNormalizer(groups=["series"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        history,
        predict=True,
        stop_randomization=True,
    )

    train_loader = training.to_dataloader(
        train=True,
        batch_size=config.batch_size,
        num_workers=0,
    )
    val_loader = validation.to_dataloader(
        train=False,
        batch_size=config.batch_size,
        num_workers=0,
    )

    checkpoint = ModelCheckpoint(
        dirpath=str(config.output_dir),
        filename="tft_reliance",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )
    early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=6, mode="min")

    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator="auto",
        gradient_clip_val=0.1,
        callbacks=[early_stop, checkpoint],
        enable_model_summary=True,
        logger=False,
    )

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=config.learning_rate,
        hidden_size=config.hidden_size,
        attention_head_size=config.attention_head_size,
        dropout=config.dropout,
        hidden_continuous_size=config.hidden_size,
        loss=QuantileLoss(),
        optimizer="adam",
        reduce_on_plateau_patience=4,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_model_path = checkpoint.best_model_path
    best_model = TemporalFusionTransformer.load_from_checkpoint(best_model_path)

    future = make_future_frame(history, config.prediction_days)
    prediction_input = pd.concat(
        [history.tail(max_encoder_length), future],
        ignore_index=True,
    )

    prediction_dataset = TimeSeriesDataSet.from_dataset(
        training,
        prediction_input,
        predict=True,
        stop_randomization=True,
    )
    prediction_loader = prediction_dataset.to_dataloader(
        train=False,
        batch_size=1,
        num_workers=0,
    )

    raw_predictions = best_model.predict(prediction_loader, mode="quantiles")
    if isinstance(raw_predictions, torch.Tensor):
        quantiles = raw_predictions.detach().cpu().numpy()[0]
    else:
        quantiles = raw_predictions.output.detach().cpu().numpy()[0]

    result = future[["Date"]].copy()
    result["Predicted_Open"] = quantiles[:, 3]
    result["P10_Open"] = quantiles[:, 1]
    result["P90_Open"] = quantiles[:, 5]
    result["Date"] = result["Date"].dt.date
    return result


def _scale(values: pd.Series, low: float, high: float, size: int, invert: bool = False) -> list[float]:
    span = high - low or 1.0
    scaled = ((values.astype(float) - low) / span * size).tolist()
    if invert:
        return [size - value for value in scaled]
    return scaled


def save_outputs(forecast: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "reliance_open_forecast_30d.csv"
    plot_path = output_dir / "reliance_open_forecast_30d.svg"

    forecast.to_csv(csv_path, index=False)

    width, height = 1000, 460
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 50, 70
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    y_min = float(forecast["P10_Open"].min()) * 0.995
    y_max = float(forecast["P90_Open"].max()) * 1.005
    x_values = np.linspace(0, chart_width, len(forecast))
    y_mid = _scale(forecast["Predicted_Open"], y_min, y_max, chart_height, invert=True)
    y_low = _scale(forecast["P10_Open"], y_min, y_max, chart_height, invert=True)
    y_high = _scale(forecast["P90_Open"], y_min, y_max, chart_height, invert=True)

    def point_pairs(y_values: list[float]) -> str:
        return " ".join(
            f"{margin_left + x:.1f},{margin_top + y:.1f}"
            for x, y in zip(x_values, y_values)
        )

    band_points = point_pairs(y_high) + " " + point_pairs(list(reversed(y_low)))
    line_points = point_pairs(y_mid)
    first_date = str(forecast["Date"].iloc[0])
    last_date = str(forecast["Date"].iloc[-1])

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{margin_left}" y="28" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#1f2937">Reliance next 30 trading days Open price forecast</text>
  <line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{margin_left + chart_width}" y2="{margin_top + chart_height}" stroke="#9ca3af"/>
  <line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="#9ca3af"/>
  <text x="{margin_left}" y="{height - 25}" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">{first_date}</text>
  <text x="{margin_left + chart_width - 80}" y="{height - 25}" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">{last_date}</text>
  <text x="12" y="{margin_top + 8}" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">{y_max:,.0f}</text>
  <text x="12" y="{margin_top + chart_height}" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">{y_min:,.0f}</text>
  <polygon points="{band_points}" fill="#93c5fd" opacity="0.35"/>
  <polyline points="{line_points}" fill="none" stroke="#1d4ed8" stroke-width="3"/>
  <text x="{width - 245}" y="30" font-family="Arial, sans-serif" font-size="13" fill="#1d4ed8">Median forecast with P10-P90 band</text>
</svg>
"""
    plot_path.write_text(svg, encoding="utf-8")

    return csv_path, plot_path


def parse_args() -> ForecastConfig:
    parser = argparse.ArgumentParser(description="Forecast Reliance Open price with TFT.")
    parser.add_argument("--input", dest="input_path", type=Path, default=Path("reliance-stock-data.xlsx"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--prediction-days", type=int, default=30)
    parser.add_argument("--encoder-length", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--attention-head-size", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()
    return ForecastConfig(**vars(args))


def main() -> None:
    config = parse_args()
    forecast = train_and_predict(config)
    csv_path, plot_path = save_outputs(forecast, config.output_dir)
    print(f"Forecast saved to: {csv_path}")
    print(f"Plot saved to: {plot_path}")
    print(forecast.to_string(index=False))


if __name__ == "__main__":
    main()
