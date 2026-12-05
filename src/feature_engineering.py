r"""
feature_engineering.py
======================

Leakage-free construction of sliding-window predictors and forecasting targets.

All temporal operators (lags, differences, rolling windows, exponential decays and
target shifts) are computed **within each patient** via ``groupby('patient_id')``,
so that no window ever spans two individuals. Every predictor at time index
:math:`t` depends exclusively on observations at indices :math:`\le t`; only the
targets look forward.

Notation
--------
Let :math:`y_t` denote the CGM glucose concentration (mg/dL) of a given patient at
sampling index :math:`t`, with a uniform sampling interval :math:`\Delta t = 5`
minutes. A lag of :math:`m` minutes corresponds to :math:`k = m / \Delta t` steps.

(1) Forecasting target
~~~~~~~~~~~~~~~~~~~~~~
For a prediction horizon of :math:`H` minutes (:math:`h = H/\Delta t` steps):

.. math::

    \text{target}_t^{(H)} = y_{t+h}, \qquad H \in \{30, 60\}\ \text{min}
    \;\Rightarrow\; h \in \{6, 12\}.

(2) Sliding-window lag features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

    \text{lag}_{m}(t) = y_{t-k}, \qquad m \in \{5, 15, 30, 60\}\ \text{min},
    \; k = m / \Delta t.

(3) Rate-of-change (first difference) and acceleration features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

    \Delta_{m} y_t = y_t - y_{t-k}\ \ [\text{mg/dL per } m \text{ min}],
    \qquad
    \Delta^{2} y_t = (y_t - y_{t-1}) - (y_{t-1} - y_{t-2}).

(4) Rolling one-hour window statistics (:math:`W = 12` samples)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

    \mu_t = \frac{1}{W}\sum_{i=0}^{W-1} y_{t-i}, \qquad
    \sigma_t = \sqrt{\frac{1}{W-1}\sum_{i=0}^{W-1}\left(y_{t-i}-\mu_t\right)^2},

.. math::

    \min_t = \min_{0 \le i < W} y_{t-i}, \qquad \max_t = \max_{0 \le i < W} y_{t-i}.

(5) Cumulative exogenous inputs over a trailing window of :math:`w` samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. math::

    S^{(w)}_t(x) = \sum_{i=0}^{w-1} x_{t-i},

applied to bolus insulin :math:`b`, carbohydrate intake :math:`c`, steps and calories.

(6) Exponentially decaying "on-board" activity (insulin and carbohydrates)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A first-order approximation of insulin-on-board (IOB) and carbohydrates-on-board
(COB) with decay time constant :math:`\tau`:

.. math::

    \mathrm{IOB}_t = \sum_{k=0}^{\infty} b_{t-k}\, e^{-k\Delta t/\tau_I}, \qquad
    \mathrm{COB}_t = \sum_{k=0}^{\infty} c_{t-k}\, e^{-k\Delta t/\tau_C},

implemented recursively as :math:`s_t = x_t + \lambda s_{t-1}` with
:math:`\lambda = e^{-\Delta t/\tau}` (:math:`\tau_I = 75` min, :math:`\tau_C = 45` min).

(7) Cyclical time-of-day encoding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With :math:`\phi_t` the minute of the day (:math:`0 \le \phi_t < 1440`):

.. math::

    \text{tod}_{\sin}(t) = \sin\!\left(\frac{2\pi\phi_t}{1440}\right), \qquad
    \text{tod}_{\cos}(t) = \cos\!\left(\frac{2\pi\phi_t}{1440}\right),

which maps 23:55 and 00:00 to neighbouring points on the unit circle.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("glycocast.features")

SAMPLING_INTERVAL_MIN = 5
HORIZONS_MIN = (30, 60)
LAG_MINUTES = (5, 15, 30, 60)
ROLLING_WINDOW = 12  # 12 x 5 min = 1 hour
TAU_INSULIN_MIN = 75.0
TAU_CARB_MIN = 45.0

# ---------------------------------------------------------------------------
# Feature sets for the three experiments
# ---------------------------------------------------------------------------
EXP1_FEATURES = ["glucose"]

GLUCOSE_FEATURES = [
    "glucose",
    "glucose_lag_5",
    "glucose_lag_15",
    "glucose_lag_30",
    "glucose_lag_60",
    "glucose_roc_5",
    "glucose_roc_15",
    "glucose_roc_30",
    "glucose_acceleration",
    "glucose_roll_mean_60",
    "glucose_roll_std_60",
    "glucose_roll_min_60",
    "glucose_roll_max_60",
]

EXOGENOUS_FEATURES = [
    # Insulin
    "basal_rate",
    "basal_mean_60",
    "bolus_volume_delivered",
    "bolus_sum_60",
    "bolus_sum_120",
    "bolus_sum_180",
    "insulin_on_board",
    # Carbohydrates
    "carb_input",
    "carb_sum_60",
    "carb_sum_120",
    "carb_sum_180",
    "carbs_on_board",
    # Physical activity and physiology
    "steps",
    "steps_sum_30",
    "steps_sum_60",
    "heart_rate",
    "heart_rate_mean_30",
    "calories_sum_60",
    # Circadian encoding
    "tod_sin",
    "tod_cos",
]

EXP2_FEATURES = GLUCOSE_FEATURES
EXP3_FEATURES = GLUCOSE_FEATURES + EXOGENOUS_FEATURES


def target_name(horizon_min: int) -> str:
    """Return the column name of the target for a given horizon (minutes)."""
    return f"target_t_plus_{horizon_min}"


def _steps(minutes: int) -> int:
    return minutes // SAMPLING_INTERVAL_MIN


def _rolling(grouped: pd.core.groupby.SeriesGroupBy, window: int, how: str) -> pd.Series:
    """Trailing rolling aggregate computed independently for every patient."""
    return grouped.transform(lambda s: getattr(s.rolling(window, min_periods=window), how)())


def _decayed_sum(grouped: pd.core.groupby.SeriesGroupBy, tau_min: float) -> pd.Series:
    r"""Recursive exponentially decaying sum :math:`s_t = x_t + \lambda s_{t-1}`."""
    lam = np.exp(-SAMPLING_INTERVAL_MIN / tau_min)
    alpha = 1.0 - lam
    # ewm(adjust=False) yields s'_t = alpha x_t + (1 - alpha) s'_{t-1}; hence s_t = s'_t / alpha.
    return grouped.transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean() / alpha)


GRAM_LOGGING_THRESHOLD = 20.0  # median positive carbohydrate entry above this => grams
GRAMS_PER_SERVING = 10.0


def harmonize_exogenous(cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Harmonize heterogeneous carbohydrate and bolus logging conventions per patient.

    The HUPA-UCM patients did not log exogenous events consistently:

    * most patients record carbohydrates in servings (1 serving = 10 g), whereas a
      few record grams (median positive entry > 20). Gram entries are converted:
      :math:`c^{\text{serv}}_t = c^{\text{g}}_t / 10`;
    * some patients only record a binary event flag (every positive entry equals
      1.0), or never record the channel at all. In both cases the magnitude is
      unknown, so the channel is set to *missing* (NaN) instead of the misleading
      value 0 ("no intake"). Tree ensembles route missing values natively.

    The rules use only each patient's own logging metadata (entry magnitudes), never
    glucose values or targets, and can therefore be applied to unseen patients.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The harmonized cohort and an audit table describing every decision.
    """
    df = cohort.copy()
    audit = []
    for pid, grp in df.groupby("patient_id", sort=True):
        row = {"Patient": pid}
        for column, label in (("carb_input", "Carbohydrates"), ("bolus_volume_delivered", "Bolus insulin")):
            positive = grp.loc[grp[column] > 0, column]
            if positive.empty:
                decision = "Not recorded -> missing"
                df.loc[grp.index, column] = np.nan
            elif np.allclose(positive.to_numpy(), 1.0):
                decision = "Binary event flag only -> missing"
                df.loc[grp.index, column] = np.nan
            elif column == "carb_input" and positive.median() > GRAM_LOGGING_THRESHOLD:
                decision = "Grams -> converted to 10-g servings"
                df.loc[grp.index, column] = grp[column] / GRAMS_PER_SERVING
            else:
                decision = "Retained"
            row[f"{label} events"] = int(len(positive))
            row[f"{label} median entry"] = round(float(positive.median()), 2) if len(positive) else None
            row[f"{label} decision"] = decision
        audit.append(row)
    audit_df = pd.DataFrame(audit)
    changed = audit_df.filter(like="decision").ne("Retained").to_numpy().sum()
    LOGGER.info("Exogenous harmonization: %d patient-channel corrections applied.", changed)
    return df, audit_df


def build_features(cohort: pd.DataFrame) -> pd.DataFrame:
    """Engineer all predictors and forecasting targets for the full cohort.

    Parameters
    ----------
    cohort : pd.DataFrame
        Long-format data (raw or harmonized via :func:`harmonize_exogenous`).

    Returns
    -------
    pd.DataFrame
        Original columns, engineered predictors and the two targets. Rows whose
        glucose windows or targets are incomplete (patient boundaries or irregular
        time steps) are removed, yielding one common evaluation frame shared by all
        three experiments. Exogenous features of unrecorded channels stay NaN.
    """
    df = cohort.sort_values(["patient_id", "time"]).reset_index(drop=True).copy()
    by_patient = df.groupby("patient_id", sort=False)
    g = by_patient["glucose"]

    # (2) Lag features
    for minutes in LAG_MINUTES:
        df[f"glucose_lag_{minutes}"] = g.shift(_steps(minutes))

    # (3) Rate of change and acceleration
    for minutes in (5, 15, 30):
        df[f"glucose_roc_{minutes}"] = df["glucose"] - df[f"glucose_lag_{minutes}"]
    df["glucose_acceleration"] = df["glucose_roc_5"] - df.groupby("patient_id", sort=False)["glucose_roc_5"].shift(1)

    # (4) Rolling one-hour statistics
    for how in ("mean", "std", "min", "max"):
        df[f"glucose_roll_{how}_60"] = _rolling(g, ROLLING_WINDOW, how)

    # (5) Cumulative exogenous inputs
    bolus = by_patient["bolus_volume_delivered"]
    carbs = by_patient["carb_input"]
    df["basal_mean_60"] = _rolling(by_patient["basal_rate"], ROLLING_WINDOW, "mean")
    for minutes in (60, 120, 180):
        df[f"bolus_sum_{minutes}"] = _rolling(bolus, _steps(minutes), "sum")
        df[f"carb_sum_{minutes}"] = _rolling(carbs, _steps(minutes), "sum")
    df["steps_sum_30"] = _rolling(by_patient["steps"], _steps(30), "sum")
    df["steps_sum_60"] = _rolling(by_patient["steps"], _steps(60), "sum")
    df["heart_rate_mean_30"] = _rolling(by_patient["heart_rate"], _steps(30), "mean")
    df["calories_sum_60"] = _rolling(by_patient["calories"], _steps(60), "sum")

    # (6) On-board activity
    df["insulin_on_board"] = _decayed_sum(bolus, TAU_INSULIN_MIN)
    df["carbs_on_board"] = _decayed_sum(carbs, TAU_CARB_MIN)

    # (7) Cyclical time-of-day encoding
    minute_of_day = df["time"].dt.hour * 60 + df["time"].dt.minute
    df["tod_sin"] = np.sin(2.0 * np.pi * minute_of_day / 1440.0)
    df["tod_cos"] = np.cos(2.0 * np.pi * minute_of_day / 1440.0)

    # (1) Targets, with a temporal-consistency guard against irregular sampling
    valid = pd.Series(True, index=df.index)
    for horizon in HORIZONS_MIN:
        h = _steps(horizon)
        df[target_name(horizon)] = g.shift(-h)
        future_time = by_patient["time"].shift(-h)
        valid &= (future_time - df["time"]) == pd.Timedelta(minutes=horizon)
    past_time = by_patient["time"].shift(ROLLING_WINDOW)
    valid &= (df["time"] - past_time) == pd.Timedelta(minutes=max(LAG_MINUTES))

    # Exogenous channels may legitimately be missing (unrecorded); only the glucose
    # window and the targets must be complete.
    required = GLUCOSE_FEATURES + [target_name(h) for h in HORIZONS_MIN]
    before = len(df)
    df = df[valid & df[required].notna().all(axis=1)].reset_index(drop=True)
    LOGGER.info(
        "Feature matrix: %d rows x %d predictors (%d boundary rows removed).",
        len(df),
        len(EXP3_FEATURES),
        before - len(df),
    )
    return df
