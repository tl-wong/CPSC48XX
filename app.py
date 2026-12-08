import gradio as gr
import numpy as np
import pandas as pd

from db import (
    get_history_df,
    get_latest_observation,
    get_recent_errors,
    init_db,
    insert_observation,
)
from ingestion import (
    DEFAULT_LAT,
    DEFAULT_LON,
    fetch_live_observation,
    load_public_historical_dataset,
)
from model import OnlinePM25Predictor

init_db()
predictor = OnlinePM25Predictor(learning_rate=0.04)


def bootstrap_if_empty() -> None:
    existing = get_history_df(limit=5)
    hist_df = load_public_historical_dataset(n_rows=60)
    predictor.fit_initial_batch(hist_df)

    if existing.empty:
        # Seed initial rows into SQLite so the dashboard starts with history
        seed_slice = hist_df.iloc[-12:].reset_index(drop=True)
        prev_actual = float(seed_slice.loc[0, "actual_pm2_5"])
        for i, r in seed_slice.iterrows():
            row_dict = r.to_dict()
            pred = predictor.predict_next(row_dict, lag_pm25=prev_actual)
            abs_err = abs(float(row_dict["actual_pm2_5"]) - pred) if i > 0 else 0.0
            errs = get_recent_errors(window=10)
            if i > 0:
                errs.append(abs_err)
            roll_mae = predictor.compute_rolling_mae(errs[-10:])

            row_dict["predicted_pm2_5"] = pred
            row_dict["abs_error"] = round(abs_err, 3) if i > 0 else None
            row_dict["rolling_mae"] = roll_mae
            insert_observation(row_dict)

            if i > 0:
                predictor.update_online(
                    row_dict, lag_pm25=prev_actual, actual_y=float(row_dict["actual_pm2_5"])
                )
            prev_actual = float(row_dict["actual_pm2_5"])


bootstrap_if_empty()


def build_charts(df: pd.DataFrame):
    if df.empty:
        empty_pred = pd.DataFrame({"step": [], "value": [], "series": []})
        empty_err = pd.DataFrame({"step": [], "rolling_mae": []})
        return empty_pred, empty_err

    df = df.copy()
    df["step"] = np.arange(1, len(df) + 1)

    pred_vs_actual = pd.melt(
        df,
        id_vars=["step"],
        value_vars=["actual_pm2_5", "predicted_pm2_5"],
        var_name="series",
        value_name="pm2_5",
    )
    pred_vs_actual["series"] = pred_vs_actual["series"].replace(
        {
            "actual_pm2_5": "Actual PM2.5",
            "predicted_pm2_5": "Predicted PM2.5 (Pre-Update)",
        }
    )

    err_df = df[["step", "rolling_mae"]].dropna()
    return pred_vs_actual, err_df


def tick_step(
    lat: float,
    lon: float,
    shift_offset: float,
    learning_rate: float,
    paused: bool,
    force_tick: bool = False,
):
    if paused and not force_tick:
        df = get_history_df(limit=80)
        pred_chart, err_chart = build_charts(df)
        latest = get_latest_observation() or {}
        status = (
            f"Paused | Total online updates: {predictor.updates_count} | "
            f"Latest Rolling MAE: {latest.get('rolling_mae', 0.0)}"
        )
        return status, pred_chart, err_chart, df.tail(15)

    predictor.set_learning_rate(learning_rate)

    prev_obs = get_latest_observation()
    lag_pm25 = float(prev_obs["actual_pm2_5"]) if prev_obs else 10.0

    new_obs, ingest_msg = fetch_live_observation(
        lat=float(lat),
        lon=float(lon),
        shift_offset=float(shift_offset),
    )

    # 1. Predict BEFORE seeing the new observation's effect on model weights
    predicted_val = predictor.predict_next(new_obs, lag_pm25=lag_pm25)
    actual_val = float(new_obs["actual_pm2_5"])
    abs_err = round(abs(actual_val - predicted_val), 3)

    recent_errs = get_recent_errors(window=10)
    recent_errs.append(abs_err)
    rolling_mae = predictor.compute_rolling_mae(recent_errs[-10:])

    new_obs["predicted_pm2_5"] = predicted_val
    new_obs["abs_error"] = abs_err
    new_obs["rolling_mae"] = rolling_mae
    insert_observation(new_obs)

    # 2. Online self-correction step (partial_fit)
    predictor.update_online(new_obs, lag_pm25=lag_pm25, actual_y=actual_val)

    df = get_history_df(limit=80)
    pred_chart, err_chart = build_charts(df)

    status = (
        f"{ingest_msg} | Actual: {actual_val:.2f} vs Pred: {predicted_val:.2f} "
        f"(Err: {abs_err:.2f}) | Rolling MAE: {rolling_mae:.3f} | "
        f"Online Updates: {predictor.updates_count}"
    )
    return status, pred_chart, err_chart, df.tail(15)


def toggle_pause(current_paused: bool):
    new_state = not current_paused
    label = "Resume Live Timer" if new_state else "Pause Live Timer"
    return new_state, gr.update(value=label)


#with gr.Blocks(title="Live Self-Correcting AQI Prediction Demo") as demo:
with gr.Blocks(title="CPSC 48xx Demo") as demo:
    gr.Markdown(
        """
        # Live Self-Correcting Air Quality Prediction Demo
        Combines **Open-Meteo Weather API**, **Open-Meteo Air Quality API**, and a **Public Historical Dataset** in **SQLite**.
        Watch how **Predicted PM2.5** compares to **Actual PM2.5** and how **Rolling MAE** adapts online via `partial_fit`.
        """
    )

    paused_state = gr.State(False)
    timer = gr.Timer(10)

    with gr.Row():
        pause_btn = gr.Button("Pause Live Timer", variant="secondary")
        step_now_btn = gr.Button("Step Once Now", variant="primary")
        shift_slider = gr.Slider(
            minimum=-15.0,
            maximum=25.0,
            value=0.0,
            step=1.0,
            label="Simulated Regime Shift Offset (PM2.5 µg/m³)",
        )
        lr_slider = gr.Slider(
            minimum=0.005,
            maximum=0.15,
            value=0.04,
            step=0.005,
            label="Online Learning Rate (eta0)",
        )

    with gr.Accordion("Location Coordinates (Open-Meteo)", open=False):
        with gr.Row():
            lat_input = gr.Number(value=DEFAULT_LAT, label="Latitude")
            lon_input = gr.Number(value=DEFAULT_LON, label="Longitude")

    status_box = gr.Textbox(label="Live Pipeline Status", interactive=False)

    with gr.Row():
        pred_plot = gr.LinePlot(
            x="step",
            y="pm2_5",
            color="series",
            title="Predicted vs. Actual PM2.5 Over Time",
            height=340,
        )
        err_plot = gr.LinePlot(
            x="step",
            y="rolling_mae",
            title="Rolling 10-Step MAE (Self-Correction Metric)",
            height=340,
        )

    history_table = gr.Dataframe(label="Recent SQLite Observations", interactive=False)

    outputs = [status_box, pred_plot, err_plot, history_table]

    demo.load(
        fn=lambda lat, lon, shift, lr, p: tick_step(lat, lon, shift, lr, p, force_tick=True),
        inputs=[lat_input, lon_input, shift_slider, lr_slider, paused_state],
        outputs=outputs,
    )

    timer.tick(
        fn=lambda lat, lon, shift, lr, p: tick_step(lat, lon, shift, lr, p, force_tick=False),
        inputs=[lat_input, lon_input, shift_slider, lr_slider, paused_state],
        outputs=outputs,
    )

    step_now_btn.click(
        fn=lambda lat, lon, shift, lr, p: tick_step(lat, lon, shift, lr, p, force_tick=True),
        inputs=[lat_input, lon_input, shift_slider, lr_slider, paused_state],
        outputs=outputs,
    )

    pause_btn.click(
        fn=toggle_pause,
        inputs=[paused_state],
        outputs=[paused_state, pause_btn],
    )

if __name__ == "__main__":
    demo.launch()
