"""
main.py
=======

End-to-end entry point of the GlycoCast blood glucose forecasting system.

Usage (from the project root)::

    python src/main.py

Pipeline stages
---------------
1. Load the HUPA-UCM cohort and audit the sampling grid.
2. Produce the dataset summary tables.
3. Engineer patient-grouped sliding-window features and t+30 / t+60 min targets.
4. Split patients (20 training / 5 unseen test) and run Experiments 1-3.
5. Export benchmark, Clarke Error Grid and error-analysis tables.
6. Render all publication-ready figures at 300 DPI.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data_loader  # noqa: E402
import experiments  # noqa: E402
import feature_engineering  # noqa: E402
import visualize  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"


def configure_logging() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(PROJECT_ROOT / "outputs" / "glycocast_run.log", mode="w", encoding="utf-8"),
        ],
    )


def save_table(frame, name: str) -> None:
    path = TABLE_DIR / name
    frame.to_csv(path, index=False)
    logging.getLogger("glycocast.main").info("Saved table: %s (%d rows)", name, len(frame))


def main() -> None:
    configure_logging()
    log = logging.getLogger("glycocast.main")
    np.random.seed(experiments.RANDOM_STATE)
    t0 = time.perf_counter()
    log.info("=== GlycoCast: Time-Series Blood Glucose Forecasting System ===")

    # 1-2. Data ingestion and descriptive statistics
    cohort = data_loader.load_cohort()
    train_ids, test_ids = data_loader.patient_level_split(cohort)
    dataset_summary, patient_summary = data_loader.summarize_dataset(cohort, test_ids)
    save_table(dataset_summary, "dataset_summary.csv")
    save_table(patient_summary, "patient_summary.csv")

    # 3. Exogenous harmonization and feature engineering
    harmonized, harmonization_audit = feature_engineering.harmonize_exogenous(cohort)
    save_table(harmonization_audit, "exogenous_harmonization_audit.csv")
    frame = feature_engineering.build_features(harmonized)
    train_frame = frame[frame["patient_id"].isin(train_ids)].reset_index(drop=True)
    test_frame = frame[frame["patient_id"].isin(test_ids)].reset_index(drop=True)

    # 4. Experiments
    results = experiments.run_all_experiments(frame, train_ids, test_ids)

    # 5. Tables
    save_table(experiments.comparison_table(results), "experiment_comparison.csv")
    save_table(experiments.clarke_table(results), "clarke_zone_summary.csv")
    save_table(experiments.per_patient_table(results, test_frame), "per_patient_metrics.csv")
    save_table(experiments.conditional_error_table(results, test_frame), "error_by_glycemic_condition.csv")
    save_table(experiments.feature_importance_table(results), "feature_importance.csv")

    # 6. Figures
    visualize.set_style()
    visualize.plot_system_pipeline(FIGURE_DIR / "fig1_system_pipeline.png", len(cohort), cohort["patient_id"].nunique())
    visualize.plot_glucose_distribution(cohort, test_ids, FIGURE_DIR / "fig2_glucose_distribution.png")
    corr = visualize.plot_correlation_heatmap(train_frame, FIGURE_DIR / "fig3_correlation_heatmap.png")
    save_table(corr.round(4).reset_index().rename(columns={"index": "Feature"}), "correlation_matrix.csv")

    pred_frame = visualize.build_prediction_frame(test_frame, results)
    trajectory = visualize.plot_trajectory(pred_frame, results, FIGURE_DIR / "fig4_exp1_vs_exp3_trajectory.png")
    log.info("Trajectory window: %s, %s to %s", trajectory["patient"], trajectory["start"], trajectory["end"])
    cases = visualize.plot_case_studies(pred_frame, results, FIGURE_DIR / "fig5_extra_case_studies.png")
    case_rows = [
        {
            "Scenario": c["scenario"],
            "Patient": c["patient"],
            "Window start": c["start"],
            "Window end": c["end"],
            **{k: round(v, 2) for k, v in c.items() if k.startswith("mae_")},
        }
        for c in cases
    ]
    case_rows.append(
        {
            "Scenario": "48-hour trajectory (Figure 4)",
            "Patient": trajectory["patient"],
            "Window start": trajectory["start"],
            "Window end": trajectory["end"],
            **{f"mae_exp{e}_{h}": round(trajectory[h][e], 2) for h in feature_engineering.HORIZONS_MIN for e in (1, 3)},
        }
    )
    save_table(pd.DataFrame(case_rows), "case_study_summary.csv")
    visualize.plot_feature_importance(results, FIGURE_DIR / "fig6_feature_importance.png")
    visualize.plot_clarke_grid(results, FIGURE_DIR / "fig7_clarke_error_grid.png")

    log.info("Pipeline completed in %.1f s. Outputs written to %s", time.perf_counter() - t0, "outputs/")  # relative path: no machine-specific directories in logs


if __name__ == "__main__":
    main()
