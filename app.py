"""
app.py
======

GlycoCast - Blood Glucose Forecast Assistant (Streamlit end-user application).

Run from the project root::

    streamlit run app.py

User-facing screens
-------------------
1. Glucose Forecast Calculator - the user enters three recent glucose readings,
   recent carbohydrates, recent insulin and the time of day, and receives
   30- and 60-minute forecasts with a risk status and a short guidance message.
2. 24-Hour Patient Monitoring Demo - playback of real recordings from the five
   held-out (unseen) test patients, shown as anonymized demo profiles.

Under the hood
--------------
The application reuses the modular research pipeline in ``src/``. On first launch
the Experiment 3 production model of each horizon (the lowest-MAE Experiment 3
model in ``outputs/tables/experiment_comparison.csv``) is trained on the 20
training patients with the protocol of ``src/main.py`` and cached. Calculator
inputs are converted into a synthetic CGM history and passed through the same
``feature_engineering.build_features`` routine used during training, so the model
sees features computed exactly as in development. The source CSV files are never
modified.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_loader  # noqa: E402
import experiments  # noqa: E402
import feature_engineering as fe  # noqa: E402

st.set_page_config(
    page_title="GlycoCast — Blood Glucose Forecast Assistant",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Visual language
# ---------------------------------------------------------------------------
INK = "#1d2433"
MUTED = "#5f6b7a"
BLUE = "#2a78d6"
LOW = "#d03b3b"
TARGET = "#0f9d58"
HIGH = "#e08a00"
GLUCOSE_MIN, GLUCOSE_MAX = 40, 400
TIME_OF_DAY = {"Morning": 8 * 60, "Afternoon": 14 * 60, "Evening": 19 * 60, "Night": 2 * 60}

st.markdown(
    f"""
    <style>
      .block-container {{padding-top: 1.6rem; max-width: 1280px;}}
      header[data-testid="stHeader"] {{background: transparent;}}
      .gc-brand {{display:flex; align-items:center; gap:14px; margin-bottom: 0.2rem;}}
      .gc-logo {{width:46px; height:46px; border-radius:12px; background:linear-gradient(135deg,{BLUE},#5aa2ef);
                 color:#fff; display:flex; align-items:center; justify-content:center; font-size:24px; font-weight:700;}}
      .gc-title {{font-size:1.75rem; font-weight:700; color:{INK}; line-height:1.1;}}
      .gc-sub {{color:{MUTED}; font-size:0.98rem;}}
      .gc-section {{font-size:1.08rem; font-weight:650; color:{INK}; margin: 0.1rem 0 0.6rem 0;}}
      .gc-card {{border:1px solid #e3e8ef; border-radius:16px; padding:18px 22px; background:#fff;
                 box-shadow:0 1px 3px rgba(16,24,40,0.06);}}
      .gc-card-label {{color:{MUTED}; font-size:0.92rem; font-weight:600; letter-spacing:0.02em; text-transform:uppercase;}}
      .gc-card-value {{font-size:3.1rem; font-weight:750; color:{INK}; line-height:1.1; margin-top:6px;}}
      .gc-card-unit {{font-size:1.05rem; font-weight:500; color:{MUTED}; margin-left:4px;}}
      .gc-card-delta {{font-size:1.05rem; color:{MUTED}; margin-top:2px;}}
      .gc-arrow {{font-size:1.6rem; font-weight:700; margin-right:6px; vertical-align:-2px;}}
      .gc-badge {{display:inline-block; margin-top:12px; padding:5px 12px; border-radius:999px; font-size:0.86rem;
                  font-weight:650;}}
      .gc-guide {{border-radius:14px; padding:16px 20px; font-size:1.02rem; line-height:1.55; color:{INK};}}
      .gc-guide b {{display:block; margin-bottom:2px;}}
      .gc-foot {{color:{MUTED}; font-size:0.82rem; margin-top:1.2rem; text-align:center;}}
      div[data-testid="stMetric"] {{border:1px solid #e3e8ef; border-radius:14px; padding:12px 16px; background:#fff;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Forecasting engine (cached; reuses src/)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_feature_frame() -> tuple[pd.DataFrame, list[str], list[str]]:
    cohort = data_loader.load_cohort()
    train_ids, test_ids = data_loader.patient_level_split(cohort)
    harmonized, _ = fe.harmonize_exogenous(cohort)
    return fe.build_features(harmonized), train_ids, test_ids


def _production_model_name(horizon: int) -> str:
    path = TABLE_DIR / "experiment_comparison.csv"
    if not path.exists():
        return "XGBoost"
    table = pd.read_csv(path)
    exp3 = table[table["Experiment"] == "Experiment 3"]
    return str(exp3.loc[exp3[f"MAE (mg/dL) @ t+{horizon} min"].idxmin(), "Model"])


@st.cache_resource(show_spinner=False)
def load_engine() -> dict:
    """Train the production model per horizon and score the held-out recordings."""
    frame, train_ids, test_ids = load_feature_frame()
    train = frame[frame["patient_id"].isin(train_ids)].reset_index(drop=True)
    test = frame[frame["patient_id"].isin(test_ids)].reset_index(drop=True)
    playback = test[["patient_id", "time", "glucose"]].copy()
    models = {}
    for horizon in fe.HORIZONS_MIN:
        result = experiments.train_and_evaluate(
            3, _production_model_name(horizon), fe.EXP3_FEATURES, horizon, train, test, train_ids
        )
        models[horizon] = result.estimator
        playback[f"target_{horizon}"] = test[fe.target_name(horizon)].to_numpy()
        playback[f"forecast_{horizon}"] = result.y_pred
    reference = train[["calories", "heart_rate", "basal_rate"]].median()
    demo_ids = {f"Demo Patient {i}": pid for i, pid in enumerate(sorted(test_ids), start=1)}
    return {"models": models, "playback": playback, "reference": reference, "demo_ids": demo_ids}


def build_history(g_now: float, g_15: float, g_30: float, carbs_g: float, insulin_u: float, minute_of_day: int,
                  reference: pd.Series) -> pd.DataFrame:
    """Convert the user's readings into a 5-minute CGM history compatible with the trained model.

    Glucose is interpolated linearly through the readings at -30, -15 and 0 min and
    extrapolated back to -60 min with the earlier slope (held constant beyond).
    Carbohydrates (grams -> 10-g servings, the training unit) and insulin are placed
    15 minutes before now, i.e. within the last 30 minutes.
    """
    minutes = np.arange(-180, 61, fe.SAMPLING_INTERVAL_MIN)
    early_slope = (g_15 - g_30) / 15.0
    glucose = np.interp(minutes, [-30, -15, 0], [g_30, g_15, g_now])
    before = minutes < -30
    glucose[before] = g_30 + early_slope * np.maximum(minutes[before], -60) - early_slope * -30
    glucose[minutes > 0] = g_now  # placeholders for target rows only; never used as features
    glucose = np.clip(glucose, GLUCOSE_MIN, GLUCOSE_MAX)
    carbs = np.where(minutes == -15, carbs_g / 10.0, 0.0)
    insulin = np.where(minutes == -15, insulin_u, 0.0)
    origin = pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=minute_of_day)
    return pd.DataFrame({
        "patient_id": "USER",
        "time": origin + pd.to_timedelta(minutes, unit="min"),
        "glucose": glucose,
        "calories": float(reference["calories"]),
        "heart_rate": float(reference["heart_rate"]),
        "steps": 0.0,
        "basal_rate": float(reference["basal_rate"]),
        "bolus_volume_delivered": insulin,
        "carb_input": carbs,
    }), origin


def forecast(engine: dict, g_now, g_15, g_30, carbs_g, insulin_u, minute_of_day) -> dict[int, float]:
    history, origin = build_history(g_now, g_15, g_30, carbs_g, insulin_u, minute_of_day, engine["reference"])
    features = fe.build_features(history)
    x = features.loc[features["time"] == origin, fe.EXP3_FEATURES]
    return {
        h: float(np.clip(g_now + engine["models"][h].predict(x)[0], GLUCOSE_MIN, GLUCOSE_MAX))
        for h in fe.HORIZONS_MIN
    }


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
def status_of(value: float) -> tuple[str, str]:
    if value < 70:
        return "Low Risk  <70", LOW
    if value > 180:
        return "High Risk  >180", HIGH
    return "Target Range  70–180", TARGET


def arrow_of(delta: float) -> str:
    if delta > 10:
        return "↑"
    if delta < -10:
        return "↓"
    return "→"


def forecast_card(title: str, value: float, now: float) -> str:
    delta = value - now
    label, color = status_of(value)
    return (
        f"<div class='gc-card'>"
        f"<div class='gc-card-label'>{title}</div>"
        f"<div class='gc-card-value'>{value:.0f}<span class='gc-card-unit'>mg/dL</span></div>"
        f"<div class='gc-card-delta'><span class='gc-arrow' style='color:{color}'>{arrow_of(delta)}</span>"
        f"{delta:+.0f} mg/dL from now</div>"
        f"<span class='gc-badge' style='background:{color}1f; color:{color}; border:1px solid {color}55'>{label}</span>"
        f"</div>"
    )


def guidance(f30: float, f60: float) -> tuple[str, str, str]:
    lowest, highest = min(f30, f60), max(f30, f60)
    if lowest < 70:
        when = "30" if f30 < 70 else "60"
        return (LOW, "Low glucose expected",
                f"Blood glucose is projected to fall below 70 mg/dL within about {when} minutes. "
                "Consider rechecking soon and follow your hypoglycemia plan.")
    if highest > 180:
        when = "30" if f30 > 180 else "60"
        return (HIGH, "High glucose expected",
                f"Blood glucose is projected to rise above 180 mg/dL within about {when} minutes. "
                "Consider rechecking later and follow your care plan for high readings.")
    if lowest < 80:
        return (HIGH, "Approaching the lower limit",
                "Blood glucose is projected to stay in range but close to 70 mg/dL. Keep an eye on the next readings.")
    return (TARGET, "Within target range",
            "Blood glucose is projected to remain within the healthy target range (70–180 mg/dL) over the next hour.")


def add_range_styling(fig: go.Figure) -> None:
    fig.add_hrect(y0=70, y1=180, fillcolor=TARGET, opacity=0.08, line_width=0)
    fig.add_hline(y=70, line=dict(color=LOW, width=1.4, dash="dash"),
                  annotation_text="70 mg/dL", annotation_position="bottom right", annotation_font_color=LOW)
    fig.add_hline(y=180, line=dict(color=HIGH, width=1.4, dash="dash"),
                  annotation_text="180 mg/dL", annotation_position="top right", annotation_font_color=HIGH)


def base_layout(fig: go.Figure, height: int, y_range: list[float]) -> None:
    fig.update_layout(
        height=height, template="plotly_white", margin=dict(l=10, r=10, t=36, b=10),
        font=dict(color=INK), hovermode="x unified",
        yaxis=dict(title="Blood glucose (mg/dL)", range=y_range, gridcolor="#eef1f5"),
        xaxis=dict(gridcolor="#eef1f5"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='gc-brand'><div class='gc-logo'>G</div><div>"
    "<div class='gc-title'>GlycoCast</div>"
    "<div class='gc-sub'>Blood Glucose Forecast Assistant · predicts your glucose 30 and 60 minutes ahead</div>"
    "</div></div>",
    unsafe_allow_html=True,
)

with st.spinner("Preparing the forecasting engine…"):
    engine = load_engine()

tab_calc, tab_demo = st.tabs(["Glucose Forecast Calculator", "24-Hour Patient Monitoring Demo"])

# ---------------------------------------------------------------------------
# Tab 1 - Forecast calculator
# ---------------------------------------------------------------------------
with tab_calc:
    left, right = st.columns([1.25, 2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("<div class='gc-section'>Enter Recent Readings & Meal Info</div>", unsafe_allow_html=True)
            g_now = st.number_input("Current blood glucose (mg/dL)", GLUCOSE_MIN, GLUCOSE_MAX, 125, step=1)
            g_15 = st.number_input("Blood glucose 15 minutes ago (mg/dL)", GLUCOSE_MIN, GLUCOSE_MAX, 118, step=1)
            g_30 = st.number_input("Blood glucose 30 minutes ago (mg/dL)", GLUCOSE_MIN, GLUCOSE_MAX, 110, step=1)
            st.divider()
            carbs_g = st.slider("Carbohydrates eaten in the last 30 min (g)", 0, 120, 30, step=5)
            insulin_u = st.slider("Insulin taken in the last 30 min (units)", 0.0, 15.0, 2.0, step=0.5)
            period = st.segmented_control("Time of day", list(TIME_OF_DAY), default="Afternoon") or "Afternoon"

    f = forecast(engine, g_now, g_15, g_30, carbs_g, insulin_u, TIME_OF_DAY[period])

    with right:
        st.markdown("<div class='gc-section'>Predicted Blood Glucose</div>", unsafe_allow_html=True)
        if max(abs(g_now - g_15), abs(g_15 - g_30)) > 60:
            st.warning("The entered readings change unusually fast (more than 60 mg/dL in 15 minutes). "
                       "Please double-check them.")
        c30, c60 = st.columns(2)
        c30.markdown(forecast_card("In 30 minutes", f[30], g_now), unsafe_allow_html=True)
        c60.markdown(forecast_card("In 60 minutes", f[60], g_now), unsafe_allow_html=True)

        x_past, y_past = [-30, -15, 0], [g_30, g_15, g_now]
        x_fut, y_fut = [0, 30, 60], [g_now, f[30], f[60]]
        values = y_past + y_fut[1:]
        fig = go.Figure()
        add_range_styling(fig)
        fig.add_trace(go.Scatter(x=x_past, y=y_past, name="Your readings", mode="lines+markers",
                                 line=dict(color=INK, width=3, shape="spline"), marker=dict(size=10),
                                 hovertemplate="%{y:.0f} mg/dL<extra>Reading</extra>"))
        fig.add_trace(go.Scatter(x=x_fut, y=y_fut, name="GlycoCast forecast", mode="lines+markers+text",
                                 line=dict(color=BLUE, width=3, dash="dot", shape="spline"),
                                 marker=dict(size=[0, 13, 13], color=BLUE),
                                 text=["", f"{f[30]:.0f}", f"{f[60]:.0f}"], textposition="top center",
                                 textfont=dict(size=14, color=BLUE),
                                 hovertemplate="%{y:.0f} mg/dL<extra>Forecast</extra>"))
        fig.add_vline(x=0, line=dict(color="#c7ced8", width=1))
        base_layout(fig, 360, [min(50, min(values) - 20), max(220, max(values) + 30)])
        fig.update_xaxes(tickmode="array", tickvals=[-30, -15, 0, 30, 60],
                         ticktext=["−30 min", "−15 min", "Now", "+30 min", "+60 min"], range=[-34, 66])
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        color, headline, message = guidance(f[30], f[60])
        st.markdown(
            f"<div class='gc-guide' style='background:{color}14; border-left:5px solid {color};'>"
            f"<b style='color:{color}'>{headline}</b>{message}</div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Tab 2 - Monitoring demo (real held-out recordings)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def most_eventful_start(patient_id: str, hours: int) -> pd.Timestamp:
    """Start of the window with the largest glucose variability (a representative demo segment)."""
    rec = load_engine()["playback"]
    rec = rec[rec["patient_id"] == patient_id].reset_index(drop=True)
    n = hours * 12
    variability = rec["glucose"].diff().abs().rolling(n).sum()
    end_idx = int(variability.idxmax()) if variability.notna().any() else len(rec) - 1
    return rec.loc[max(end_idx - n + 1, 0), "time"].floor("h")


with tab_demo:
    st.markdown("<div class='gc-section'>Replay a real sensor recording and compare it with GlycoCast forecasts</div>",
                unsafe_allow_html=True)
    ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1, 1])
    demo_name = ctrl1.selectbox("Demo profile", list(engine["demo_ids"]))
    hours = ctrl2.segmented_control("Window", [24, 48], default=24, format_func=lambda h: f"{h} hours") or 24
    horizon = ctrl3.segmented_control("Forecast", [30, 60], default=30, format_func=lambda h: f"{h}-minute") or 30

    pid = engine["demo_ids"][demo_name]
    rec = engine["playback"][engine["playback"]["patient_id"] == pid].reset_index(drop=True)
    first = rec["time"].min().to_pydatetime()
    last = (rec["time"].max() - pd.Timedelta(hours=hours)).to_pydatetime()
    default = min(max(most_eventful_start(pid, hours).to_pydatetime(), first), last)
    start = st.slider("Recording period", min_value=first, max_value=last, value=default,
                      step=pd.Timedelta(hours=1).to_pytimedelta(), format="MMM D, YYYY · HH:mm",
                      key=f"start_{pid}_{hours}")
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(hours=hours)

    shift = pd.Timedelta(minutes=horizon)
    actual = rec[(rec["time"] >= start) & (rec["time"] <= end)]
    issued = rec[(rec["time"] + shift >= start) & (rec["time"] + shift <= end)]
    y_true, y_pred = issued[f"target_{horizon}"].to_numpy(), issued[f"forecast_{horizon}"].to_numpy()

    mae = float(np.mean(np.abs(y_true - y_pred)))
    tir = float(100 * actual["glucose"].between(70, 180).mean())
    clarke = experiments.clarke_percentages(y_true, y_pred)
    safety = clarke["Zone A (%)"] + clarke["Zone B (%)"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Average Forecast Error", f"{mae:.1f} mg/dL", help="Mean absolute difference between forecast and sensor.")
    m2.metric("Time in Target Range", f"{tir:.0f}%", help="Share of sensor readings between 70 and 180 mg/dL.")
    m3.metric("Clinical Safety Accuracy", f"{safety:.1f}%",
              help="Share of forecasts in the clinically acceptable zones (A + B) of the Clarke Error Grid.")

    fig = go.Figure()
    add_range_styling(fig)
    fig.add_trace(go.Scatter(x=actual["time"], y=actual["glucose"], name="Actual sensor glucose",
                             line=dict(color=INK, width=2.4), hovertemplate="%{y:.0f} mg/dL<extra>Sensor</extra>"))
    fig.add_trace(go.Scatter(x=issued["time"] + shift, y=y_pred, name=f"GlycoCast {horizon}-min forecast",
                             line=dict(color=BLUE, width=2, dash="dot"),
                             hovertemplate="%{y:.0f} mg/dL<extra>Forecast</extra>"))
    y_hi = max(220.0, float(np.nanmax([actual["glucose"].max(), np.max(y_pred)])) + 25)
    base_layout(fig, 460, [40, y_hi])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(f"Each forecast is shown at the time it predicts, made {horizon} minutes in advance.")

st.markdown(
    "<div class='gc-foot'>GlycoCast is an educational demonstration and is not a medical device. "
    "Do not use it to make treatment decisions.</div>",
    unsafe_allow_html=True,
)
