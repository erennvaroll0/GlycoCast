r"""
experiments.py
==============

Model definitions, the three-stage experimental protocol, regression metrics and
Clarke Error Grid Analysis for the GlycoCast forecasting system.

Experimental protocol
---------------------
* **Experiment 1 - Naive baselines.** Persistence (:math:`\hat{y}_{t+h} = y_t`) and
  a Ridge regression whose sole input is the current glucose value :math:`y_t`.
* **Experiment 2 - Univariate windowed learning.** Ridge, Random Forest and XGBoost
  trained on glucose-only lags, rates of change and one-hour rolling statistics.
* **Experiment 3 - Multimodal feature-engineered ensembles.** Random Forest,
  XGBoost and LightGBM trained on glucose dynamics plus exogenous insulin,
  carbohydrate, physical-activity and circadian features.

**Residual (persistence-anchored) target.** Every learned model estimates the
glycemic excursion over the horizon rather than the absolute level:

.. math::

    \hat{y}_{t+h} = y_t + \hat{f}(\mathbf{x}_t), \qquad
    \hat{f} \approx \arg\min_f \sum_i \ell\!\left(y_{i,t+h} - y_{i,t},\, f(\mathbf{x}_{i,t})\right).

This removes the dominant level component (already captured by persistence), so
the models concentrate their capacity on the dynamics, and tree ensembles are no
longer limited to the range of absolute glucose levels observed in training.

**Physiological monotonicity constraints.** The XGBoost and LightGBM ensembles are
constrained so that the forecast is non-decreasing in every carbohydrate feature
(:math:`\mathcal{C}`: intake, 1/2/3-h sums, carbohydrates on board) and non-increasing
in every bolus-insulin feature (:math:`\mathcal{I}`: dose, 1/2/3-h sums, insulin on board):

.. math::

    \frac{\partial \hat{f}}{\partial x_j} \ge 0 \;\; (j \in \mathcal{C}), \qquad
    \frac{\partial \hat{f}}{\partial x_j} \le 0 \;\; (j \in \mathcal{I}).

Tree ensembles enforce this by rejecting splits whose child-leaf weights would violate
the ordering. The Random Forest remains unconstrained, because scikit-learn does not
support monotonic constraints together with missing values.

All models are fitted on the 20 training patients and evaluated on the 5 unseen
test patients. Gradient-boosting models select their number of boosting rounds by
early stopping on an *inner, patient-level validation cohort* (the last three
training patients); they are then refitted on all 20 training patients with that
number of rounds. The test cohort is never used for any model-selection decision.

Mathematical foundations
------------------------

**Ridge regression** (:math:`L_2`-penalized least squares). Given standardized
predictors :math:`\mathbf{x}_i \in \mathbb{R}^p` and targets :math:`y_i`:

.. math::

    \hat{\boldsymbol\beta}, \hat\beta_0 = \arg\min_{\boldsymbol\beta,\beta_0}
    \sum_{i=1}^{n}\left(y_i - \beta_0 - \mathbf{x}_i^{\top}\boldsymbol\beta\right)^2
    + \alpha \lVert \boldsymbol\beta \rVert_2^2,
    \qquad
    \hat{\boldsymbol\beta} = (\mathbf{X}^{\top}\mathbf{X} + \alpha\mathbf{I})^{-1}\mathbf{X}^{\top}\mathbf{y}.

**Random Forest** (bootstrap aggregation of decorrelated regression trees). With
:math:`B` trees :math:`T_b` grown on bootstrap samples :math:`\mathcal{D}_b` drawn with
replacement from the training set, each split considering a random subset of
:math:`m_{\text{try}} < p` features:

.. math::

    \hat{f}_{\mathrm{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x};\, \mathcal{D}_b, \Theta_b).

**XGBoost** (regularized gradient boosting). The ensemble is additive,
:math:`\hat{y}_i^{(K)} = \sum_{k=1}^{K} f_k(\mathbf{x}_i)`, and at round :math:`k` the
objective is approximated by a second-order Taylor expansion:

.. math::

    \mathcal{L}^{(k)} \simeq \sum_{i=1}^{n}\left[g_i f_k(\mathbf{x}_i)
    + \tfrac{1}{2} h_i f_k^2(\mathbf{x}_i)\right] + \Omega(f_k),
    \qquad
    \Omega(f) = \gamma T + \tfrac{1}{2}\lambda \sum_{j=1}^{T} w_j^2,

with :math:`g_i = \partial_{\hat{y}^{(k-1)}} \ell(y_i, \hat{y}_i^{(k-1)})` and
:math:`h_i = \partial^2_{\hat{y}^{(k-1)}} \ell(y_i, \hat{y}_i^{(k-1)})`. For leaf
:math:`j` with instance set :math:`I_j`, the optimal weight and structure score are

.. math::

    w_j^{*} = -\frac{\sum_{i\in I_j} g_i}{\sum_{i\in I_j} h_i + \lambda},
    \qquad
    \tilde{\mathcal{L}}^{(k)} = -\frac{1}{2}\sum_{j=1}^{T}
    \frac{\left(\sum_{i\in I_j} g_i\right)^2}{\sum_{i\in I_j} h_i + \lambda} + \gamma T.

LightGBM optimizes the same second-order objective with histogram-based,
leaf-wise tree growth.

**Evaluation metrics** over :math:`n` test predictions:

.. math::

    \mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}\lvert y_i - \hat{y}_i\rvert, \qquad
    \mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2},

.. math::

    \mathrm{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left\lvert\frac{y_i - \hat{y}_i}{y_i}\right\rvert, \qquad
    R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}.

**Clarke Error Grid zones** (reference :math:`y`, prediction :math:`\hat{y}`, mg/dL),
evaluated in the following order of precedence:

* Zone A (clinically accurate): :math:`(y \le 70 \wedge \hat{y} \le 70)` or
  :math:`0.8\,y \le \hat{y} \le 1.2\,y`.
* Zone E (erroneous treatment): :math:`(y \ge 180 \wedge \hat{y} \le 70)` or
  :math:`(y \le 70 \wedge \hat{y} \ge 180)`.
* Zone C (overcorrection): :math:`(70 \le y \le 290 \wedge \hat{y} \ge y + 110)` or
  :math:`(130 \le y \le 180 \wedge \hat{y} \le \tfrac{7}{5}y - 182)`.
* Zone D (failure to detect): :math:`(y \ge 240 \wedge 70 \le \hat{y} \le 180)` or
  :math:`(y \le 175/3 \wedge 70 \le \hat{y} \le 180)` or
  :math:`(175/3 \le y \le 70 \wedge \hat{y} \ge \tfrac{6}{5}y)`.
* Zone B (benign error): all remaining points.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from feature_engineering import (
    EXP1_FEATURES,
    EXP2_FEATURES,
    EXP3_FEATURES,
    HORIZONS_MIN,
    target_name,
)

try:  # LightGBM is optional.
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation

    LIGHTGBM_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    LIGHTGBM_AVAILABLE = False

LOGGER = logging.getLogger("glycocast.experiments")

RANDOM_STATE = 42
N_INNER_VALIDATION_PATIENTS = 3
EXPERIMENT_LABELS = {
    1: "Experiment 1: Naive baselines",
    2: "Experiment 2: Glucose-only windowed ML",
    3: "Experiment 3: Multimodal feature-engineered ensemble",
}
FEATURE_SET_LABELS = {
    1: "Current glucose y(t) only",
    2: "Glucose lags, rates of change, 1-h rolling statistics",
    3: "Glucose dynamics + insulin, carbohydrates, activity, time of day",
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class ModelResult:
    """Test-set outcome of one model at one forecasting horizon."""

    experiment: int
    model: str
    horizon: int
    features: list[str]
    y_true: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]
    estimator: object = None
    n_estimators_used: int | None = None
    fit_seconds: float = 0.0
    importances: pd.Series | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE (mg/dL), MAPE (%) and the coefficient of determination."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE (mg/dL)": float(np.mean(np.abs(err))),
        "RMSE (mg/dL)": float(np.sqrt(np.mean(err**2))),
        "MAPE (%)": float(100.0 * np.mean(np.abs(err / y_true))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def clarke_zones(reference: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Assign each (reference, prediction) pair to a Clarke Error Grid zone (A-E)."""
    y = np.asarray(reference, dtype=float)
    p = np.asarray(prediction, dtype=float)
    zone_a = ((y <= 70) & (p <= 70)) | ((p <= 1.2 * y) & (p >= 0.8 * y))
    zone_e = ((y >= 180) & (p <= 70)) | ((y <= 70) & (p >= 180))
    zone_c = ((y >= 70) & (y <= 290) & (p >= y + 110)) | (
        (y >= 130) & (y <= 180) & (p <= (7.0 / 5.0) * y - 182)
    )
    zone_d = (
        ((y >= 240) & (p >= 70) & (p <= 180))
        | ((y <= 175.0 / 3.0) & (p <= 180) & (p >= 70))
        | ((y >= 175.0 / 3.0) & (y <= 70) & (p >= (6.0 / 5.0) * y))
    )
    return np.select([zone_a, zone_e, zone_c, zone_d], ["A", "E", "C", "D"], default="B")


def clarke_percentages(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Percentage of predictions in each Clarke zone."""
    zones = clarke_zones(reference, prediction)
    return {f"Zone {z} (%)": float(100.0 * np.mean(zones == z)) for z in "ABCDE"}


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def make_ridge() -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=10,
        max_features=0.33,
        bootstrap=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


# Physiological monotonicity priors for the gradient-boosting ensembles: carbohydrate
# features may only raise the predicted glycemic excursion, insulin features may only
# lower it. All other features are unconstrained (0).
CARB_FEATURES = ("carb_input", "carb_sum_60", "carb_sum_120", "carb_sum_180", "carbs_on_board")
INSULIN_FEATURES = ("bolus_volume_delivered", "bolus_sum_60", "bolus_sum_120", "bolus_sum_180", "insulin_on_board")


def monotone_constraints(features: list[str]) -> list[int]:
    r"""Constraint vector :math:`c_j \in \{-1, 0, +1\}` aligned with ``features``."""
    return [1 if f in CARB_FEATURES else -1 if f in INSULIN_FEATURES else 0 for f in features]


def make_xgboost(n_estimators: int = 2000, features: list[str] | None = None) -> XGBRegressor:
    constraints = monotone_constraints(features) if features else None
    return XGBRegressor(
        monotone_constraints=tuple(constraints) if constraints and any(constraints) else None,
        n_estimators=n_estimators,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        gamma=0.0,
        objective="reg:squarederror",
        tree_method="hist",
        importance_type="gain",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def make_lightgbm(n_estimators: int = 2000, features: list[str] | None = None):
    constraints = monotone_constraints(features) if features else None
    return LGBMRegressor(
        monotone_constraints=constraints if constraints and any(constraints) else None,
        monotone_constraints_method="advanced",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        importance_type="gain",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=-1,
    )


# ---------------------------------------------------------------------------
# Training routines
# ---------------------------------------------------------------------------
def _fit_boosting(kind: str, train: pd.DataFrame, features: list[str], y: pd.Series, train_ids: list[str]):
    """Early-stop on an inner patient-level validation cohort, then refit on all training patients."""
    inner_val_ids = train_ids[-N_INNER_VALIDATION_PATIENTS:]
    is_val = train["patient_id"].isin(inner_val_ids).to_numpy()
    x_tr, y_tr = train.loc[~is_val, features], y[~is_val]
    x_va, y_va = train.loc[is_val, features], y[is_val]

    if kind == "XGBoost":
        probe = make_xgboost(features=features)
        probe.set_params(early_stopping_rounds=100, eval_metric="mae")
        probe.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
        best_rounds = int(probe.best_iteration) + 1
        final = make_xgboost(n_estimators=best_rounds, features=features)
    else:
        probe = make_lightgbm(features=features)
        probe.fit(
            x_tr,
            y_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="l1",
            callbacks=[early_stopping(100, verbose=False), log_evaluation(0)],
        )
        best_rounds = int(probe.best_iteration_ or probe.n_estimators)
        final = make_lightgbm(n_estimators=best_rounds, features=features)

    final.fit(train[features], y)
    return final, best_rounds


def _importances(estimator, features: list[str]) -> pd.Series | None:
    model = estimator
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        total = values.sum()
        return pd.Series(values / total if total > 0 else values, index=features).sort_values(ascending=False)
    return None


def train_and_evaluate(
    experiment: int,
    model_name: str,
    features: list[str],
    horizon: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_ids: list[str],
) -> ModelResult:
    """Fit one model for one horizon and evaluate it on the unseen test cohort."""
    target = target_name(horizon)
    start = time.perf_counter()
    estimator, rounds = None, None

    if model_name == "Persistence":
        y_pred = test["glucose"].to_numpy(dtype=float)
    else:
        # Residual (persistence-anchored) formulation: learn the glycemic excursion.
        y_resid = (train[target] - train["glucose"]).reset_index(drop=True)
        x_train = train.reset_index(drop=True)
        if model_name == "Ridge":
            estimator = make_ridge()
            estimator.fit(x_train[features], y_resid)
        elif model_name == "Random Forest":
            estimator = make_random_forest()
            estimator.fit(x_train[features], y_resid)
        elif model_name in ("XGBoost", "LightGBM"):
            estimator, rounds = _fit_boosting(model_name, x_train, features, y_resid, train_ids)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        y_pred = test["glucose"].to_numpy(dtype=float) + estimator.predict(test[features])

    elapsed = time.perf_counter() - start
    y_true = test[target].to_numpy(dtype=float)
    metrics = regression_metrics(y_true, y_pred)
    LOGGER.info(
        "Exp %d | %-13s | t+%2d min | MAE %6.2f | RMSE %6.2f | MAPE %5.2f%% | R2 %.4f | %5.1fs%s",
        experiment,
        model_name,
        horizon,
        metrics["MAE (mg/dL)"],
        metrics["RMSE (mg/dL)"],
        metrics["MAPE (%)"],
        metrics["R2"],
        elapsed,
        f" | rounds {rounds}" if rounds else "",
    )
    return ModelResult(
        experiment=experiment,
        model=model_name,
        horizon=horizon,
        features=list(features),
        y_true=y_true,
        y_pred=np.asarray(y_pred, dtype=float),
        metrics=metrics,
        estimator=estimator,
        n_estimators_used=rounds,
        fit_seconds=elapsed,
        importances=_importances(estimator, features) if estimator is not None else None,
    )


def experiment_plan() -> list[tuple[int, str, list[str]]]:
    """Return the ordered list of (experiment, model, feature set) configurations."""
    plan = [
        (1, "Persistence", EXP1_FEATURES),
        (1, "Ridge", EXP1_FEATURES),
        (2, "Ridge", EXP2_FEATURES),
        (2, "Random Forest", EXP2_FEATURES),
        (2, "XGBoost", EXP2_FEATURES),
        (3, "Random Forest", EXP3_FEATURES),
        (3, "XGBoost", EXP3_FEATURES),
    ]
    if LIGHTGBM_AVAILABLE:
        plan.append((3, "LightGBM", EXP3_FEATURES))
    else:
        LOGGER.warning("LightGBM is not installed; Experiment 3 will omit it.")
    return plan


def run_all_experiments(
    frame: pd.DataFrame, train_ids: list[str], test_ids: list[str]
) -> list[ModelResult]:
    """Execute the full three-experiment protocol for both horizons."""
    train = frame[frame["patient_id"].isin(train_ids)].reset_index(drop=True)
    test = frame[frame["patient_id"].isin(test_ids)].reset_index(drop=True)
    LOGGER.info("Training samples: %d | Test samples: %d", len(train), len(test))

    results: list[ModelResult] = []
    for experiment, model_name, features in experiment_plan():
        LOGGER.info("--- %s | %s (%d features) ---", EXPERIMENT_LABELS[experiment], model_name, len(features))
        for horizon in HORIZONS_MIN:
            results.append(train_and_evaluate(experiment, model_name, features, horizon, train, test, train_ids))
    return results


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------
def best_result(results: list[ModelResult], experiment: int, horizon: int) -> ModelResult:
    """Lowest-MAE model of an experiment at a horizon (the experiment's representative)."""
    candidates = [r for r in results if r.experiment == experiment and r.horizon == horizon]
    return min(candidates, key=lambda r: r.metrics["MAE (mg/dL)"])


def comparison_table(results: list[ModelResult]) -> pd.DataFrame:
    """Side-by-side metrics for every experiment/model across both horizons."""
    rows: dict[tuple[int, str], dict] = {}
    for r in results:
        key = (r.experiment, r.model)
        row = rows.setdefault(
            key,
            {
                "Experiment": f"Experiment {r.experiment}",
                "Model": r.model,
                "Feature set": FEATURE_SET_LABELS[r.experiment],
                "Number of features": 0 if r.model == "Persistence" else len(r.features),
            },
        )
        for metric, value in r.metrics.items():
            row[f"{metric} @ t+{r.horizon} min"] = round(value, 4 if metric == "R2" else 3)
    table = pd.DataFrame(rows.values())
    ordered = ["Experiment", "Model", "Feature set", "Number of features"]
    for horizon in HORIZONS_MIN:
        ordered += [f"{m} @ t+{horizon} min" for m in ("MAE (mg/dL)", "RMSE (mg/dL)", "MAPE (%)", "R2")]
    return table[ordered]


def clarke_table(results: list[ModelResult], experiments: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    """Clarke Error Grid zone percentages for the selected experiments."""
    rows = []
    for r in results:
        if r.experiment not in experiments:
            continue
        rep = best_result(results, r.experiment, r.horizon)
        rows.append(
            {
                "Experiment": f"Experiment {r.experiment}",
                "Model": r.model,
                "Horizon": f"t+{r.horizon} min",
                "Representative model": "Yes" if rep is r else "No",
                **{k: round(v, 3) for k, v in clarke_percentages(r.y_true, r.y_pred).items()},
            }
        )
        rows[-1]["Zone A+B (%)"] = round(rows[-1]["Zone A (%)"] + rows[-1]["Zone B (%)"], 3)
    return pd.DataFrame(rows).sort_values(["Horizon", "Experiment", "Model"]).reset_index(drop=True)


def per_patient_table(results: list[ModelResult], test: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE per test patient for each experiment's representative model."""
    patient_ids = test["patient_id"].to_numpy()
    rows = []
    for horizon in HORIZONS_MIN:
        for experiment in (1, 2, 3):
            rep = best_result(results, experiment, horizon)
            for pid in sorted(np.unique(patient_ids)):
                mask = patient_ids == pid
                m = regression_metrics(rep.y_true[mask], rep.y_pred[mask])
                rows.append(
                    {
                        "Horizon": f"t+{horizon} min",
                        "Experiment": f"Experiment {experiment}",
                        "Model": rep.model,
                        "Patient": pid,
                        "Samples": int(mask.sum()),
                        **{k: round(v, 4 if k == "R2" else 3) for k, v in m.items()},
                    }
                )
    return pd.DataFrame(rows)


GLYCEMIC_RANGES = [
    ("Hypoglycemia (<70)", -np.inf, 70),
    ("Target range (70-180)", 70, 180.0001),
    ("Hyperglycemia (>180)", 180.0001, np.inf),
]
TREND_CLASSES = [
    ("Rapid fall (< -2 mg/dL/min)", -np.inf, -2),
    ("Moderate fall (-2 to -1 mg/dL/min)", -2, -1),
    ("Stable (-1 to +1 mg/dL/min)", -1, 1),
    ("Moderate rise (+1 to +2 mg/dL/min)", 1, 2),
    ("Rapid rise (> +2 mg/dL/min)", 2, np.inf),
]


def conditional_error_table(results: list[ModelResult], test: pd.DataFrame) -> pd.DataFrame:
    """MAE of each experiment's representative model stratified by glycemic condition.

    Strata are defined on the *realized* outcome (used for error analysis only):
    the reference glucose range at :math:`t+H`, and the mean rate of change over the
    horizon, :math:`(y_{t+h} - y_t)/H` in mg/dL/min (CGM trend-arrow thresholds).
    """
    rows = []
    current = test["glucose"].to_numpy(dtype=float)
    for horizon in HORIZONS_MIN:
        reps = {e: best_result(results, e, horizon) for e in (1, 2, 3)}
        y_true = reps[1].y_true
        rate = (y_true - current) / horizon
        strata = [("Glucose range at t+H", name, (y_true >= lo) & (y_true < hi)) for name, lo, hi in GLYCEMIC_RANGES]
        strata += [("Glucose trend over horizon", name, (rate >= lo) & (rate < hi)) for name, lo, hi in TREND_CLASSES]
        for family, name, mask in strata:
            row = {
                "Horizon": f"t+{horizon} min",
                "Stratification": family,
                "Condition": name,
                "Samples": int(mask.sum()),
                "Share (%)": round(100.0 * mask.mean(), 2),
                "Representative models (Exp 1 / 2 / 3)": " / ".join(reps[e].model for e in (1, 2, 3)),
            }
            for e, rep in reps.items():
                err = np.abs(rep.y_true[mask] - rep.y_pred[mask])
                row[f"MAE Exp {e} (mg/dL)"] = round(float(err.mean()), 3) if mask.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def feature_importance_table(results: list[ModelResult]) -> pd.DataFrame:
    """Normalized importances of every Experiment 3 tree ensemble."""
    rows = []
    for r in results:
        if r.experiment == 3 and r.importances is not None:
            for rank, (feature, value) in enumerate(r.importances.items(), start=1):
                rows.append(
                    {"Model": r.model, "Horizon": f"t+{r.horizon} min", "Rank": rank, "Feature": feature, "Normalized importance": round(float(value), 6)}
                )
    return pd.DataFrame(rows)
