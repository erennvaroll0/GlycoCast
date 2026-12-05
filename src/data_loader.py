"""
data_loader.py
==============

Data ingestion and patient-level partitioning for the GlycoCast forecasting system.

The HUPA-UCM Diabetes Dataset (preprocessed release) stores one semicolon-delimited
CSV file per Type 1 Diabetes patient. Each row corresponds to one 5-minute sampling
interval and contains the following fields:

    time                    ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SS), 5-minute grid
    glucose                 Continuous Glucose Monitoring (CGM) reading [mg/dL]
    calories                Energy expenditure within the interval [kcal]
    heart_rate              Mean heart rate within the interval [beats/min]
    steps                   Step count within the interval
    basal_rate              Basal insulin delivered within the interval [U]
    bolus_volume_delivered  Bolus insulin delivered within the interval [U]
    carb_input              Declared carbohydrate intake (as logged)

Partitioning protocol
---------------------
To measure generalization to *unseen individuals*, the cohort is split at the
patient level rather than at the sample level. Patient files are sorted by their
identifier; the first 20 patients form the training cohort and the remaining 5
patients form the held-out test cohort. No random shuffling is performed at any
stage, so the temporal ordering of every individual series is preserved.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("glycocast.data")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "Preprocessed"

RAW_COLUMNS = [
    "glucose",
    "calories",
    "heart_rate",
    "steps",
    "basal_rate",
    "bolus_volume_delivered",
    "carb_input",
]
SAMPLING_INTERVAL_MIN = 5
N_TRAIN_PATIENTS = 20


def load_patient_file(path: Path) -> pd.DataFrame:
    """Load a single patient CSV file and attach its patient identifier.

    Parameters
    ----------
    path : Path
        Location of a ``HUPAxxxxP.csv`` file.

    Returns
    -------
    pd.DataFrame
        Chronologically sorted records with a ``patient_id`` column.
    """
    frame = pd.read_csv(path, sep=";", parse_dates=["time"])
    frame["patient_id"] = path.stem
    frame = frame.sort_values("time").reset_index(drop=True)
    return frame


def load_cohort(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load every patient file into a single long-format DataFrame.

    The original files are opened read-only and are never modified.

    Returns
    -------
    pd.DataFrame
        Concatenated records ordered by ``patient_id`` and ``time``.
    """
    files = sorted(data_dir.glob("HUPA*.csv"))
    if not files:
        raise FileNotFoundError(f"No HUPA-UCM CSV files were found in {data_dir}.")
    frames = [load_patient_file(path) for path in files]
    cohort = pd.concat(frames, ignore_index=True)
    cohort = cohort[["patient_id", "time", *RAW_COLUMNS]]
    LOGGER.info(
        "Loaded %d records from %d patient files (%s to %s).",
        len(cohort),
        cohort["patient_id"].nunique(),
        cohort["time"].min().date(),
        cohort["time"].max().date(),
    )
    _validate_sampling_grid(cohort)
    return cohort


def _validate_sampling_grid(cohort: pd.DataFrame) -> None:
    """Report irregular sampling intervals and missing values per patient."""
    deltas = cohort.groupby("patient_id")["time"].diff().dt.total_seconds() / 60.0
    irregular = int((deltas.dropna() != SAMPLING_INTERVAL_MIN).sum())
    missing = int(cohort[RAW_COLUMNS].isna().sum().sum())
    LOGGER.info(
        "Sampling-grid audit: %d irregular intervals, %d missing values.",
        irregular,
        missing,
    )


def patient_level_split(
    cohort: pd.DataFrame, n_train: int = N_TRAIN_PATIENTS
) -> tuple[list[str], list[str]]:
    """Partition patient identifiers into training and test cohorts.

    Parameters
    ----------
    cohort : pd.DataFrame
        Long-format cohort data containing ``patient_id``.
    n_train : int
        Number of (sorted) patients assigned to the training cohort.

    Returns
    -------
    tuple[list[str], list[str]]
        Training and test patient identifiers.
    """
    patients = sorted(cohort["patient_id"].unique())
    train_ids, test_ids = patients[:n_train], patients[n_train:]
    LOGGER.info("Training cohort (%d patients): %s", len(train_ids), ", ".join(train_ids))
    LOGGER.info("Test cohort (%d patients): %s", len(test_ids), ", ".join(test_ids))
    return train_ids, test_ids


def summarize_dataset(cohort: pd.DataFrame, test_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the dataset summary and the per-patient summary tables.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``dataset_summary`` (cohort overview + descriptive statistics per variable)
        and ``patient_summary`` (one row per patient).
    """
    n_patients = cohort["patient_id"].nunique()
    overview = [
        ("Total records", len(cohort)),
        ("Number of patients", n_patients),
        ("Training patients", n_patients - len(test_ids)),
        ("Test patients", len(test_ids)),
        ("Training records", int((~cohort["patient_id"].isin(test_ids)).sum())),
        ("Test records", int(cohort["patient_id"].isin(test_ids).sum())),
        ("Sampling interval (min)", SAMPLING_INTERVAL_MIN),
        ("Start date", cohort["time"].min().strftime("%Y-%m-%d")),
        ("End date", cohort["time"].max().strftime("%Y-%m-%d")),
        ("Monitored days (sum over patients)", round(len(cohort) * SAMPLING_INTERVAL_MIN / 1440.0, 1)),
        ("Total missing values", int(cohort[RAW_COLUMNS].isna().sum().sum())),
    ]
    overview_rows = [
        {"Section": "Cohort overview", "Variable": name, "Value": value} for name, value in overview
    ]

    stats_rows = []
    for column in RAW_COLUMNS:
        series = cohort[column]
        desc = series.describe(percentiles=[0.25, 0.5, 0.75])
        stats_rows.append(
            {
                "Section": "Descriptive statistics",
                "Variable": column,
                "Value": None,
                "Count": int(desc["count"]),
                "Missing": int(series.isna().sum()),
                "Missing (%)": round(100.0 * series.isna().mean(), 3),
                "Zero-valued (%)": round(100.0 * (series == 0).mean(), 2),
                "Mean": round(desc["mean"], 3),
                "Std": round(desc["std"], 3),
                "Min": round(desc["min"], 3),
                "25%": round(desc["25%"], 3),
                "50%": round(desc["50%"], 3),
                "75%": round(desc["75%"], 3),
                "Max": round(desc["max"], 3),
            }
        )
    dataset_summary = pd.DataFrame(overview_rows + stats_rows)

    grouped = cohort.groupby("patient_id")
    glucose = grouped["glucose"]
    patient_summary = pd.DataFrame(
        {
            "Records": grouped.size(),
            "Start date": grouped["time"].min().dt.strftime("%Y-%m-%d"),
            "End date": grouped["time"].max().dt.strftime("%Y-%m-%d"),
            "Days": (grouped.size() * SAMPLING_INTERVAL_MIN / 1440.0).round(1),
            "Mean glucose (mg/dL)": glucose.mean().round(1),
            "Std glucose (mg/dL)": glucose.std().round(1),
            "Time below range <70 (%)": glucose.apply(lambda s: 100 * (s < 70).mean()).round(2),
            "Time in range 70-180 (%)": glucose.apply(lambda s: 100 * s.between(70, 180).mean()).round(2),
            "Time above range >180 (%)": glucose.apply(lambda s: 100 * (s > 180).mean()).round(2),
            "Carbohydrate events": grouped["carb_input"].apply(lambda s: int((s > 0).sum())),
            "Bolus events": grouped["bolus_volume_delivered"].apply(lambda s: int((s > 0).sum())),
        }
    )
    patient_summary.insert(0, "Split", ["Test" if pid in test_ids else "Train" for pid in patient_summary.index])
    patient_summary = patient_summary.reset_index().rename(columns={"patient_id": "Patient"})
    return dataset_summary, patient_summary
