"""
visualize.py
============

Publication-quality figures (300 DPI) for the GlycoCast project report.

Figures
-------
fig1_system_pipeline.png         System architecture block diagram (Chapter 4)
fig2_glucose_distribution.png    Glycemic distribution of the cohort (Chapter 4)
fig3_correlation_heatmap.png     Correlation structure of engineered features (Chapter 4)
fig4_exp1_vs_exp3_trajectory.png 48-hour trajectory, Experiment 1 vs Experiment 3 (Chapter 7)
fig5_extra_case_studies.png      Clinical case studies on three test patients (Chapter 8)
fig6_feature_importance.png      Top-15 features of the production model (Chapter 7)
fig7_clarke_error_grid.png       Clarke Error Grid, Experiment 1 vs Experiment 3 (Chapter 7)

Plotting convention: a prediction issued at time t for horizon H is drawn at its
*target* time t + H, so that horizontal offsets between the reference and the
predicted curve directly expose forecasting lag.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from experiments import ModelResult, best_result, clarke_percentages  # noqa: E402
from feature_engineering import HORIZONS_MIN  # noqa: E402

LOGGER = logging.getLogger("glycocast.visualize")
DPI = 350

# Palette (validated categorical slots + reserved clinical status colours)
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
COLOR_EXP1 = "#eb6834"
COLOR_EXP2 = "#1baf7a"
COLOR_EXP3 = "#2a78d6"
COLOR_HYPO = "#d03b3b"
COLOR_TARGET = "#0ca30c"
COLOR_HYPER = "#eda100"

FEATURE_LABELS = {
    "glucose": "Glucose y(t)",
    "glucose_lag_5": "Glucose lag 5 min",
    "glucose_lag_15": "Glucose lag 15 min",
    "glucose_lag_30": "Glucose lag 30 min",
    "glucose_lag_60": "Glucose lag 60 min",
    "glucose_roc_5": "Rate of change, 5 min",
    "glucose_roc_15": "Rate of change, 15 min",
    "glucose_roc_30": "Rate of change, 30 min",
    "glucose_acceleration": "Glucose acceleration",
    "glucose_roll_mean_60": "1-h rolling mean",
    "glucose_roll_std_60": "1-h rolling std",
    "glucose_roll_min_60": "1-h rolling min",
    "glucose_roll_max_60": "1-h rolling max",
    "basal_rate": "Basal rate",
    "basal_mean_60": "Basal rate, 1-h mean",
    "bolus_volume_delivered": "Bolus dose",
    "bolus_sum_60": "Bolus sum, 1 h",
    "bolus_sum_120": "Bolus sum, 2 h",
    "bolus_sum_180": "Bolus sum, 3 h",
    "insulin_on_board": "Insulin on board",
    "carb_input": "Carbohydrate intake",
    "carb_sum_60": "Carbohydrate sum, 1 h",
    "carb_sum_120": "Carbohydrate sum, 2 h",
    "carb_sum_180": "Carbohydrate sum, 3 h",
    "carbs_on_board": "Carbohydrates on board",
    "steps": "Steps",
    "steps_sum_30": "Steps sum, 30 min",
    "steps_sum_60": "Steps sum, 1 h",
    "heart_rate": "Heart rate",
    "heart_rate_mean_30": "Heart rate, 30-min mean",
    "calories_sum_60": "Calories sum, 1 h",
    "tod_sin": "Time of day (sin)",
    "tod_cos": "Time of day (cos)",
    "target_t_plus_30": "TARGET y(t+30 min)",
    "target_t_plus_60": "TARGET y(t+60 min)",
}


def set_style() -> None:
    """Apply a consistent academic plotting style."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.edgecolor": INK_SECONDARY,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": DPI,
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    LOGGER.info("Saved figure: %s", path.name)


def _label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature)


# ---------------------------------------------------------------------------
# Figure 1 - system pipeline
# ---------------------------------------------------------------------------
def plot_system_pipeline(path: Path, n_records: int, n_patients: int) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, body, face, edge, title_color=INK):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6", linewidth=1.2, facecolor=face, edgecolor=edge)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 7.6, body, ha="center", va="top", fontsize=7.8, color=INK, linespacing=1.45)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, linewidth=1.3, color=INK_SECONDARY))

    neutral_face, neutral_edge = "#f4f3ef", "#8a8984"
    box(1, 8, 21, 36, "1. Raw Data", f"HUPA-UCM cohort\n{n_patients} Type 1 Diabetes patients\n{n_records:,} records, 5-min grid\n\nCGM glucose (mg/dL)\nBasal & bolus insulin (U)\nCarbohydrate intake\nSteps, heart rate, calories", neutral_face, neutral_edge)
    box(27, 8, 23, 36, "2. Patient-Grouped\nSliding Window", "\ngroupby(patient_id)\n\nLags: 5, 15, 30, 60 min\nRate of change, acceleration\n1-h rolling mean/std/min/max\nCumulative insulin & carbs\nInsulin / carbs on board\nsin/cos time-of-day\n\nTargets: y(t+30), y(t+60)", neutral_face, neutral_edge)
    box(55, 8, 18, 36, "3. Patient-Level\nSplit", "\n\nTraining cohort:\n20 patients\n\nUnseen test cohort:\n5 patients\n\nNo shuffling;\ninner validation on\nlast 3 training patients", neutral_face, neutral_edge)

    # Three-stage modelling
    ax.text(89, 47.5, "4. Three-Stage Modelling", ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    stage_specs = [
        (33.5, "Experiment 1: Naive baselines", "Persistence; Ridge on y(t)", COLOR_EXP1, "#fdeee7"),
        (20.5, "Experiment 2: Glucose-only ML", "Ridge, Random Forest, XGBoost", COLOR_EXP2, "#e6f6f0"),
        (7.5, "Experiment 3: Multimodal ensemble", "Random Forest, XGBoost, LightGBM", COLOR_EXP3, "#e7f0fb"),
    ]
    for y, title, body, edge, face in stage_specs:
        patch = FancyBboxPatch((77.5, y), 23, 9.5, boxstyle="round,pad=0.4,rounding_size=1.4", linewidth=1.4, facecolor=face, edgecolor=edge)
        ax.add_patch(patch)
        title_main, title_sub = title.split(": ")
        ax.text(89, y + 8.0, title_main, ha="center", va="top", fontsize=8.2, fontweight="bold", color=INK)
        ax.text(89, y + 5.4, title_sub, ha="center", va="top", fontsize=7.8, fontstyle="italic", color=INK)
        ax.text(89, y + 2.6, body, ha="center", va="top", fontsize=6.9, color=INK_SECONDARY)
    for y_top, y_bot in ((33.5, 30.4), (20.5, 17.4)):
        arrow(89, y_top - 0.4, 89, y_bot)

    box(105, 8, 23, 36, "5. Clinical\nEvaluation", "\nHorizons: t+30, t+60 min\n\nMAE, RMSE (mg/dL)\nMAPE (%), R²\n\nClarke Error Grid\nzones A–E\n\nStratified error analysis\n& case studies", neutral_face, neutral_edge)

    for x0, x1 in ((22.8, 26.2), (50.8, 54.2), (73.8, 77.2), (100.8, 104.2)):
        arrow(x0, 26, x1, 26)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 2 - glucose distribution
# ---------------------------------------------------------------------------
def plot_glucose_distribution(cohort: pd.DataFrame, test_ids: list[str], path: Path) -> None:
    glucose = cohort["glucose"].to_numpy()
    shares = {
        "Hypoglycemia (<70 mg/dL)": 100 * np.mean(glucose < 70),
        "Target range (70–180 mg/dL)": 100 * np.mean((glucose >= 70) & (glucose <= 180)),
        "Hyperglycemia (>180 mg/dL)": 100 * np.mean(glucose > 180),
    }
    colors = [COLOR_HYPO, COLOR_TARGET, COLOR_HYPER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.5), gridspec_kw={"width_ratios": [1.15, 1]})
    bins = np.arange(38, 452, 6)
    counts, edges = np.histogram(glucose, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    bar_colors = np.where(centers < 70, COLOR_HYPO, np.where(centers <= 180, COLOR_TARGET, COLOR_HYPER))
    ax1.bar(centers, 100 * counts / counts.sum(), width=5.0, color=bar_colors, edgecolor="white", linewidth=0.4)
    for x in (70, 180):
        ax1.axvline(x, color=INK_SECONDARY, linestyle="--", linewidth=0.9)
    ax1.set_xlabel("CGM glucose (mg/dL)")
    ax1.set_ylabel("Share of all records (%)")
    ax1.set_title("(a) Cohort glucose distribution (n = {:,} readings)".format(len(glucose)))
    ax1.set_xlim(35, 450)
    handles = [Patch(color=c, label=f"{name}: {share:.1f}%") for (name, share), c in zip(shares.items(), colors)]
    ax1.legend(handles=handles, loc="upper right")
    ax1.text(0.99, 0.62, f"Mean {glucose.mean():.1f} mg/dL\nMedian {np.median(glucose):.0f} mg/dL\nSD {glucose.std():.1f} mg/dL",
             transform=ax1.transAxes, ha="right", va="top", fontsize=10, color=INK_SECONDARY)

    per_patient = cohort.groupby("patient_id")["glucose"].agg(
        below=lambda s: 100 * (s < 70).mean(),
        target=lambda s: 100 * s.between(70, 180).mean(),
        above=lambda s: 100 * (s > 180).mean(),
    )
    y = np.arange(len(per_patient))
    left = np.zeros(len(per_patient))
    for col, color in zip(("below", "target", "above"), colors):
        ax2.barh(y, per_patient[col], left=left, color=color, edgecolor="white", linewidth=0.8, height=0.8)
        left += per_patient[col].to_numpy()
    labels = [f"{pid}{'  (test)' if pid in test_ids else ''}" for pid in per_patient.index]
    ax2.set_yticks(y, labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Time in glycemic range (%)")
    ax2.set_title("(b) Per-patient time below / in / above range")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 3 - correlation heatmap
# ---------------------------------------------------------------------------
HEATMAP_FEATURES = [
    "glucose", "glucose_lag_15", "glucose_lag_30", "glucose_lag_60",
    "glucose_roc_5", "glucose_roc_15", "glucose_roc_30", "glucose_acceleration",
    "glucose_roll_mean_60", "glucose_roll_std_60", "glucose_roll_min_60", "glucose_roll_max_60",
    "basal_mean_60", "bolus_sum_120", "insulin_on_board", "carb_sum_120", "carbs_on_board",
    "steps_sum_60", "heart_rate_mean_30", "calories_sum_60", "tod_sin", "tod_cos",
    "target_t_plus_30", "target_t_plus_60",
]


def plot_correlation_heatmap(train_frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    corr = train_frame[HEATMAP_FEATURES].corr(method="pearson")
    labels = [_label(f) for f in HEATMAP_FEATURES]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    data = np.ma.masked_array(corr.to_numpy(), mask=mask)

    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    annot_kws = {"size": 8.5, "weight": "bold"}
    im = ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
    n = len(labels)
    for i in range(n):
        for j in range(i + 1):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=annot_kws["size"],
                    fontweight=annot_kws["weight"], color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(n), labels, rotation=60, ha="right", fontsize=10)
    ax.set_yticks(range(n), labels, fontsize=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Pearson correlation coefficient")
    ax.set_title("Correlation matrix of engineered features and forecasting targets (training cohort)")
    _save(fig, path)
    return corr


# ---------------------------------------------------------------------------
# Helpers for trajectory figures
# ---------------------------------------------------------------------------
def build_prediction_frame(test: pd.DataFrame, results: list[ModelResult]) -> pd.DataFrame:
    """Attach the representative Exp 1 / Exp 3 predictions to the test frame."""
    frame = test[["patient_id", "time", "glucose", "carb_input", "bolus_volume_delivered"]].copy()
    for horizon in HORIZONS_MIN:
        for experiment in (1, 3):
            rep = best_result(results, experiment, horizon)
            frame[f"pred_exp{experiment}_{horizon}"] = rep.y_pred
    return frame


def _window_panel(ax, patient_frame: pd.DataFrame, start, end, horizon: int, names: dict[int, str], show_legend: bool):
    """Draw reference glucose and target-time-aligned predictions within [start, end]."""
    in_window = patient_frame[(patient_frame["time"] >= start) & (patient_frame["time"] <= end)]
    shift = pd.Timedelta(minutes=horizon)
    target_time = patient_frame["time"] + shift
    aligned = patient_frame[(target_time >= start) & (target_time <= end)]
    reference = patient_frame.set_index("time")["glucose"]

    ax.axhspan(70, 180, color=COLOR_TARGET, alpha=0.07, linewidth=0)
    ax.axhline(70, color=COLOR_HYPO, linewidth=0.7, linestyle=":")
    ax.axhline(180, color=COLOR_HYPER, linewidth=0.7, linestyle=":")
    ax.plot(in_window["time"], in_window["glucose"], color=INK, linewidth=1.6, label="Reference CGM glucose")

    mae = {}
    for experiment, color, style in ((1, COLOR_EXP1, "--"), (3, COLOR_EXP3, "-")):
        pred = aligned[f"pred_exp{experiment}_{horizon}"].to_numpy()
        times = aligned["time"] + shift
        truth = reference.reindex(times).to_numpy()
        mae[experiment] = float(np.nanmean(np.abs(truth - pred)))
        ax.plot(times, pred, color=color, linewidth=1.4, linestyle=style,
                label=f"Exp {experiment}: {names[experiment]} (MAE {mae[experiment]:.1f} mg/dL)")

    carbs = in_window[in_window["carb_input"] > 0]
    if len(carbs):
        ax.scatter(carbs["time"], np.full(len(carbs), 46), marker="^", s=36, color=INK_SECONDARY, zorder=5,
                   label="Carbohydrate intake")
    ax.set_ylabel("Glucose (mg/dL)")
    if show_legend:
        ax.legend(loc="upper left", fontsize=9.5, ncol=1)
    return mae


# ---------------------------------------------------------------------------
# Figure 4 - 48-hour trajectory
# ---------------------------------------------------------------------------
def select_trajectory_window(pred_frame: pd.DataFrame, hours: int = 48) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """Pick the test-patient 48-h window with the highest glycemic variability (total variation)."""
    n = hours * 12
    best = (None, None, -np.inf)
    for pid, grp in pred_frame.groupby("patient_id"):
        if len(grp) <= n:
            continue
        tv = grp["glucose"].diff().abs().rolling(n).sum()
        meals = (grp["carb_input"] > 0).astype(int).rolling(n).sum()
        score = tv.where(meals >= 3)
        if score.notna().any() and score.max() > best[2]:
            idx = score.idxmax()
            best = (pid, grp.loc[idx, "time"] - pd.Timedelta(hours=hours), score.max())
    pid, start, _ = best
    return pid, start, start + pd.Timedelta(hours=hours)


def plot_trajectory(pred_frame: pd.DataFrame, results: list[ModelResult], path: Path) -> dict:
    pid, start, end = select_trajectory_window(pred_frame)
    patient = pred_frame[pred_frame["patient_id"] == pid]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    info = {"patient": pid, "start": start, "end": end}
    for ax, horizon, tag in zip(axes, HORIZONS_MIN, ("(a)", "(b)")):
        names = {e: best_result(results, e, horizon).model for e in (1, 3)}
        mae = _window_panel(ax, patient, start, end, horizon, names, show_legend=True)
        info[horizon] = mae
        ax.set_title(f"{tag} {horizon}-minute-ahead forecast (t+{horizon} min)", loc="left")
        ax.set_ylim(35, max(320, patient[(patient['time'] >= start) & (patient['time'] <= end)]["glucose"].max() + 30))
    axes[-1].set_xlabel("Date and time")
    fig.suptitle(f"48-hour glucose trajectory of unseen test patient {pid}: Experiment 1 baseline vs. Experiment 3 production model",
                 fontsize=10.5, y=0.995)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, path)
    return info


# ---------------------------------------------------------------------------
# Figure 5 - clinical case studies
# ---------------------------------------------------------------------------
def _scenario_candidates(pred_frame: pd.DataFrame) -> dict[str, list[tuple[float, str, pd.Timestamp, pd.Timestamp]]]:
    """Score candidate 6-h windows per patient for each clinical scenario."""
    out = {"spike": [], "drop": [], "stable": []}
    for pid, grp in pred_frame.groupby("patient_id"):
        g = grp.reset_index(drop=True)
        glucose = g["glucose"].to_numpy()
        times = g["time"]
        n = len(g)
        # (i) Rapid post-meal spike: largest 2-h rise after a carbohydrate event.
        best_spike = None
        for i in np.flatnonzero(g["carb_input"].to_numpy() > 0):
            if i - 12 < 0 or i + 60 >= n:
                continue
            rise = glucose[i:i + 25].max() - glucose[i]
            if best_spike is None or rise > best_spike[0]:
                best_spike = (rise, pid, times[i] - pd.Timedelta(hours=1), times[i] + pd.Timedelta(hours=5))
        if best_spike:
            out["spike"].append(best_spike)
        # (ii) Nocturnal drop: largest 2-h fall starting between 00:00 and 04:00.
        drop = pd.Series(glucose) - pd.Series(glucose).shift(-24)
        hours = times.dt.hour
        night = drop.where((hours >= 0) & (hours < 4))
        if night.notna().any():
            i = int(night.idxmax())
            if i - 24 >= 0 and i + 48 < n:
                out["drop"].append((float(night.max()), pid, times[i] - pd.Timedelta(hours=2), times[i] + pd.Timedelta(hours=4)))
        # (iii) Stable period: lowest 6-h standard deviation with mean in target range.
        # The preprocessed series is linearly upsampled from ~15-min CGM readings, so
        # short runs of zero second difference are expected. Windows containing a
        # *long* linear run (> 30 min) reflect sensor gaps filled during preprocessing
        # rather than physiology and are excluded.
        linear = pd.Series(glucose).diff().diff().abs() < 1e-6
        run_length = linear.groupby((~linear).cumsum()).cumsum()
        genuine = run_length.rolling(72).max() <= 6
        roll_std = pd.Series(glucose).rolling(72).std()
        roll_mean = pd.Series(glucose).rolling(72).mean()
        stable = roll_std.where(roll_mean.between(90, 160) & genuine)
        if stable.notna().any():
            i = int(stable.idxmin())
            out["stable"].append((-float(stable.min()), pid, times[i] - pd.Timedelta(hours=6), times[i]))
    return out


def plot_case_studies(pred_frame: pd.DataFrame, results: list[ModelResult], path: Path) -> list[dict]:
    candidates = _scenario_candidates(pred_frame)
    titles = {
        "spike": "Rapid post-meal glucose spike",
        "drop": "Nocturnal glucose drop",
        "stable": "Stable glycemic period",
    }
    used: set[str] = set()
    chosen = []
    for key in ("spike", "drop", "stable"):
        for score, pid, start, end in sorted(candidates[key], key=lambda c: c[0], reverse=True):
            if pid not in used:
                used.add(pid)
                chosen.append({"scenario": titles[key], "patient": pid, "start": start, "end": end, "score": score})
                break

    fig, axes = plt.subplots(len(HORIZONS_MIN), len(chosen), figsize=(15, 8), sharey="row")
    axes = np.atleast_2d(axes)
    for col, case in enumerate(chosen):
        patient = pred_frame[pred_frame["patient_id"] == case["patient"]]
        for row, horizon in enumerate(HORIZONS_MIN):
            ax = axes[row, col]
            names = {e: best_result(results, e, horizon).model for e in (1, 3)}
            mae = _window_panel(ax, patient, case["start"], case["end"], horizon, names, show_legend=False)
            case[f"mae_exp1_{horizon}"], case[f"mae_exp3_{horizon}"] = mae[1], mae[3]
            ax.set_title(f"({chr(97 + row * len(chosen) + col)}) {case['scenario']}\n{case['patient']}, t+{horizon} min", fontsize=11.5)
            ax.text(0.98, 0.97, f"MAE Exp 1: {mae[1]:.1f}\nMAE Exp 3: {mae[3]:.1f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID))
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
            ax.set_xlabel(f"Time of day ({case['start']:%Y-%m-%d})" if row == len(HORIZONS_MIN) - 1 else "")
            if col > 0:
                ax.set_ylabel("")
        axes[0, col].set_ylim(35, 400)
        axes[1, col].set_ylim(35, 400)

    handles = [
        Line2D([], [], color=INK, linewidth=1.6, label="Reference CGM glucose"),
        Line2D([], [], color=COLOR_EXP1, linewidth=1.4, linestyle="--", label="Experiment 1 representative (naive baseline)"),
        Line2D([], [], color=COLOR_EXP3, linewidth=1.4, label="Experiment 3 representative (production model)"),
        Line2D([], [], color=INK_SECONDARY, marker="^", linestyle="", label="Carbohydrate intake"),
        Patch(color=COLOR_TARGET, alpha=0.15, label="Target range 70–180 mg/dL"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=10.5)
    fig.suptitle("Clinical case studies on three distinct unseen test patients", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    _save(fig, path)
    return chosen


# ---------------------------------------------------------------------------
# Figure 6 - feature importance
# ---------------------------------------------------------------------------
def plot_feature_importance(results: list[ModelResult], path: Path, top_k: int = 15) -> None:
    fig, axes = plt.subplots(1, len(HORIZONS_MIN), figsize=(14, 6.4))
    for ax, horizon, tag in zip(axes, HORIZONS_MIN, ("(a)", "(b)")):
        rep = best_result(results, 3, horizon)
        imp = rep.importances.head(top_k)[::-1]
        bars = ax.barh([_label(f) for f in imp.index], 100 * imp.to_numpy(), color=COLOR_EXP3, height=0.68)
        for bar, value in zip(bars, imp.to_numpy()):
            ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f"{100 * value:.1f}%",
                    va="center", fontsize=9.5, color=INK_SECONDARY)
        ax.set_xlabel("Normalized gain importance (%)")
        ax.set_title(f"{tag} {rep.model}, t+{horizon} min", loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 100 * imp.max() * 1.18)  # +18% headroom for the value labels
        ax.tick_params(axis="y", labelsize=10)
    fig.suptitle(f"Top {top_k} most influential features of the Experiment 3 production model", fontsize=10.5)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Figure 7 - Clarke Error Grid
# ---------------------------------------------------------------------------
def _draw_clarke_grid(ax, lim: float = 400) -> None:
    k = dict(color=INK, linewidth=0.9)
    ax.plot([0, lim], [0, lim], color=INK_SECONDARY, linewidth=0.7, linestyle=":")
    ax.plot([0, 175 / 3], [70, 70], **k)
    ax.plot([175 / 3, lim / 1.2], [70, lim], **k)
    ax.plot([70, 70], [84, lim], **k)
    ax.plot([0, 70], [180, 180], **k)
    ax.plot([70, 290], [180, lim], **k)
    ax.plot([70, 70], [0, 56], **k)
    ax.plot([70, lim], [56, 0.8 * lim], **k)
    ax.plot([180, 180], [0, 70], **k)
    ax.plot([180, lim], [70, 70], **k)
    ax.plot([240, 240], [70, 180], **k)
    ax.plot([240, lim], [180, 180], **k)
    ax.plot([130, 180], [0, 70], **k)
    for text, (x, y) in {"A": (30, 15), "A ": (370, 340), "B": (370, 260), "B ": (280, 370), "C": (160, 370),
                         "C ": (160, 15), "D": (30, 140), "D ": (370, 120), "E": (30, 370), "E ": (370, 15)}.items():
        ax.text(x, y, text.strip(), fontsize=12, fontweight="bold", color=INK_SECONDARY, ha="center", va="center")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.grid(False)


def plot_clarke_grid(results: list[ModelResult], path: Path, max_points: int = 25000) -> None:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(HORIZONS_MIN), 2, figsize=(11, 11))
    for row, horizon in enumerate(HORIZONS_MIN):
        for col, (experiment, color) in enumerate(((1, COLOR_EXP1), (3, COLOR_EXP3))):
            ax = axes[row, col]
            rep = best_result(results, experiment, horizon)
            idx = rng.choice(len(rep.y_true), size=min(max_points, len(rep.y_true)), replace=False)
            ax.scatter(rep.y_true[idx], rep.y_pred[idx], s=1.2, alpha=0.25, color=color, linewidths=0, rasterized=True)
            _draw_clarke_grid(ax)
            pct = clarke_percentages(rep.y_true, rep.y_pred)
            summary = "\n".join(f"Zone {z}: {pct[f'Zone {z} (%)']:.2f}%" for z in "ABCDE")
            ax.text(0.03, 0.97, summary, transform=ax.transAxes, ha="left", va="top", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID), zorder=6)
            ax.set_title(f"({chr(97 + 2 * row + col)}) Experiment {experiment}: {rep.model}, t+{horizon} min")
            ax.set_xlabel("Reference glucose concentration (mg/dL)")
            ax.set_ylabel("Predicted glucose concentration (mg/dL)")
    fig.suptitle("Clarke Error Grid Analysis on the unseen test cohort: Experiment 1 vs. Experiment 3", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


if __name__ == "__main__":
    # Figures depend on the trained models, so the standalone entry point re-runs the full,
    # deterministic pipeline (data, features, experiments, tables) and then renders every figure.
    import main as pipeline

    pipeline.main()
