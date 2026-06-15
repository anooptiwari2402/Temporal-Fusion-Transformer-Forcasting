# Reliance Open Price Forecasting with Temporal Fusion Transformer

This app trains a Temporal Fusion Transformer (TFT) on `reliance-stock-data.xlsx`
and forecasts the next 30 trading days of Reliance stock `Open` price.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run a 30-day forecast

```bash
python -m src.tft_stock_forecast --input reliance-stock-data.xlsx --output-dir outputs --max-epochs 30
```

The script writes:

- `outputs/reliance_open_forecast_30d.csv`
- `outputs/reliance_open_forecast_30d.svg`
- `outputs/tft_reliance.ckpt`

## Run the app

```bash
streamlit run app.py
```

## Notes

- The model predicts future trading days using business-day dates.
- Only calendar/time features are known in the future. Past `Open` prices are used as
  the target history for TFT.
- Stock prices are noisy and market-sensitive. Treat the forecast as a modeling
  exercise, not financial advice.
