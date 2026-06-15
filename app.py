from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st

from src.tft_stock_forecast import (
    ForecastConfig,
    check_tft_dependencies,
    load_stock_data,
    save_outputs,
    train_and_predict,
)


DEFAULT_INPUT = Path("reliance-stock-data.xlsx")


st.set_page_config(page_title="Reliance TFT Forecast", layout="wide")
st.title("Reliance Open Price Forecast")

with st.sidebar:
    st.header("Model")
    prediction_days = st.number_input("Forecast trading days", 1, 90, 30)
    encoder_length = st.number_input("Encoder history length", 30, 365, 120)
    max_epochs = st.number_input("Training epochs", 1, 100, 30)
    batch_size = st.number_input("Batch size", 8, 256, 64)
    hidden_size = st.number_input("Hidden size", 8, 128, 32)
    learning_rate = st.number_input("Learning rate", 0.0001, 0.2, 0.03, format="%.4f")

uploaded_file = st.file_uploader("Upload stock Excel file", type=["xlsx"])

input_path = DEFAULT_INPUT
if uploaded_file is not None:
    with NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(uploaded_file.getbuffer())
        input_path = Path(tmp.name)

try:
    history = load_stock_data(input_path)
except Exception as exc:
    st.error(f"Could not load stock data: {exc}")
    st.stop()

left, right = st.columns([2, 1])
with left:
    st.line_chart(history.set_index("Date")["Open"], height=360)
with right:
    st.metric("Rows", f"{len(history):,}")
    st.metric("Last date", str(history["Date"].max().date()))
    st.metric("Last open", f"{history['Open'].iloc[-1]:,.2f}")

st.dataframe(history[["Date", "Open"]].tail(10), width="stretch")

try:
    check_tft_dependencies()
except RuntimeError as exc:
    st.warning(str(exc))
    st.code("pip install -r requirements.txt", language="bash")
    st.stop()

if st.button("Train TFT and Forecast", type="primary"):
    with st.spinner("Training Temporal Fusion Transformer and forecasting..."):
        config = ForecastConfig(
            input_path=input_path,
            output_dir=Path("outputs"),
            prediction_days=int(prediction_days),
            encoder_length=int(encoder_length),
            batch_size=int(batch_size),
            max_epochs=int(max_epochs),
            learning_rate=float(learning_rate),
            hidden_size=int(hidden_size),
        )
        forecast = train_and_predict(config)
        csv_path, plot_path = save_outputs(forecast, config.output_dir)

    st.success("Forecast complete")
    st.dataframe(forecast, width="stretch")
    st.image(str(plot_path))
    st.download_button(
        "Download forecast CSV",
        data=csv_path.read_bytes(),
        file_name=csv_path.name,
        mime="text/csv",
    )
