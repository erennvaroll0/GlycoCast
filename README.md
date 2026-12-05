# GlycoCast

**Multi-horizon blood glucose forecasting and clinical decision support for Type 1 Diabetes**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189FDD)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-2E8B57)](https://lightgbm.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.0%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

GlycoCast predicts the continuous glucose monitoring (CGM) value of people with Type 1 Diabetes (T1D)
**30 and 60 minutes ahead** ($t+30$ and $t+60$ min). Every model is trained on one group of patients and
evaluated on patients it has never seen. The repository contains the full data pipeline, three experiments
of increasing complexity, clinical evaluation with the Clarke Error Grid, and an interactive Streamlit
application.

---

## Table of Contents

1. [Overview and Clinical Motivation](#overview-and-clinical-motivation)
2. [System Architecture and Methodology](#system-architecture-and-methodology)
3. [Experimental Results](#experimental-results)
4. [Interactive Clinical Decision Support App](#interactive-clinical-decision-support-app)
5. [Repository Structure](#repository-structure)
6. [Quickstart](#quickstart)
7. [License, Dataset Attribution and Disclaimer](#license-dataset-attribution-and-disclaimer)

---

## Overview and Clinical Motivation

People with T1D adjust insulin, food and activity many times a day based on where their glucose is
heading. A reliable short-term forecast enables **earlier warnings of hypo- and hyperglycemia**, better
dosing decisions and, ultimately, the predictive core of automated insulin delivery. Because forecast errors
carry clinical risk, GlycoCast emphasizes evaluation on unseen patients, clinically grounded error metrics
and a transparent account of where the models fail.

| Item | Value |
|---|---|
| Dataset | Preprocessed HUPA-UCM Diabetes Dataset (Mendeley Data) |
| Cohort | 25 people with T1D, 309,392 raw records on a 5-minute grid (2018–2022) |
| Split | Patient-level, no shuffling: first 20 patients for training, last 5 held out |
| Windowed samples | 70,191 training / 238,601 test samples per horizon |
| Horizons | $t+30$ min and $t+60$ min |
| Metrics | MAE, RMSE, MAPE, $R^2$, Clarke Error Grid, error by glycemic condition |

---

## System Architecture and Methodology

![GlycoCast system architecture](assets/system-architecture.png)

**Residual target.** Instead of predicting the absolute future level, every learned model predicts the
glycemic excursion over the horizon $h$ and adds it back to the current reading:

$$
\Delta y_{t+h} = y_{t+h} - y_t, \qquad \hat{y}_{t+h} = y_t + \hat{f}(\mathbf{x}_t)
$$

This anchors every forecast to persistence, concentrates model capacity on the dynamics, and removes the
inability of tree ensembles to extrapolate beyond the glucose levels seen in training.

**Patient-grouped sliding windows.** All lags, differences, rolling statistics and target shifts are
computed with `groupby('patient_id')`, so no window or target ever spans two patients. A temporal guard
verifies that each window and target covers exactly the expected time span. Three of the 20 training
patients are held back as an inner validation set for early stopping.

**33 multimodal features** (Experiment 3):

| Group | Count | Features |
|---|---:|---|
| CGM dynamics | 13 | current glucose; lags at 5/15/30/60 min; rates of change over 5/15/30 min; acceleration; 1-hour rolling mean, std, min, max |
| Insulin | 7 | basal rate and its 1-hour mean; bolus volume and 60/120/180-min bolus sums; exponentially decaying insulin on board ($\tau_I = 75$ min) |
| Carbohydrates | 5 | carbohydrate input; 60/120/180-min sums; exponentially decaying carbohydrates on board ($\tau_C = 45$ min) |
| Activity | 6 | steps and 30/60-min sums; heart rate and its 30-min mean; 60-min calorie sum |
| Circadian | 2 | cyclical time of day, $\sin(2\pi\phi_t/1440)$ and $\cos(2\pi\phi_t/1440)$ |

Carbohydrate and insulin logs are harmonized per patient first, because their logging units were
inconsistent across patients; the audit is in `outputs/tables/exogenous_harmonization_audit.csv`.

**Monotonicity constraints.** The boosting models are constrained to physiological plausibility. The
forecast may only increase with carbohydrate features and only decrease with insulin features:

$$
\frac{\partial \hat{f}}{\partial x_j} \ge 0 \;\; (j \in \text{carbohydrates}), \qquad
\frac{\partial \hat{f}}{\partial x_j} \le 0 \;\; (j \in \text{insulin})
$$

**Experiments.**

| Experiment | Models | Inputs |
|---|---|---|
| 1. Naive baselines | Persistence, Ridge | current glucose only |
| 2. Glucose-only learning | Ridge, Random Forest, XGBoost | 13 CGM features |
| 3. Multimodal ensemble | Random Forest, XGBoost, LightGBM | 33 CGM + exogenous features |

---

## Experimental Results

All metrics are computed on the 5 unseen test patients (`outputs/tables/experiment_comparison.csv`).
The selected production models are in **bold**.

| Experiment | Model | Features | MAE @30 | RMSE @30 | $R^2$ @30 | MAE @60 | RMSE @60 | $R^2$ @60 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Persistence | 0 | 13.07 | 18.97 | 0.865 | 22.12 | 31.56 | 0.627 |
| 1 | Ridge | 1 | 13.33 | 18.72 | 0.869 | 22.63 | 30.36 | 0.655 |
| 2 | Ridge | 13 | 11.27 | 15.98 | 0.904 | 21.12 | 28.32 | 0.700 |
| 2 | Random Forest | 13 | 10.26 | 14.97 | 0.916 | 20.24 | 27.68 | 0.713 |
| 2 | XGBoost | 13 | 10.02 | 14.80 | 0.918 | 19.39 | 27.20 | 0.723 |
| 3 | Random Forest | 33 | 10.20 | 14.83 | 0.918 | 20.59 | 27.90 | 0.709 |
| 3 | **XGBoost** (production, $t+30$) | 33 | **9.86** | **14.62** | **0.920** | 19.38 | 27.28 | 0.721 |
| 3 | **LightGBM** (production, $t+60$) | 33 | 10.01 | 14.78 | 0.918 | **19.31** | **26.94** | **0.728** |

MAE and RMSE are in mg/dL.

**Key findings**

- Glucose-only feature engineering gives the largest gain: the 30-minute MAE falls by 23% compared with
  persistence (13.07 → 10.02 mg/dL).
- The multimodal models are the best at both horizons: **XGBoost** at 30 minutes (9.86 mg/dL) and
  **LightGBM** at 60 minutes (19.31 mg/dL).
- Clinically accurate predictions (Clarke Zone A) rise from 85.9% to 91.2% at 30 minutes and from 69.1%
  to 73.0% at 60 minutes. Zones A+B exceed 95% for the production models at both horizons.
- **Limitation:** in the hypoglycemic range (< 70 mg/dL) the learned models are slightly worse than
  persistence, and Clarke Zone D rises at 60 minutes. Hypoglycemia-aware training is the most important
  next step.

<table>
  <tr>
    <td><img src="outputs/figures/fig4_exp1_vs_exp3_trajectory.png" alt="48-hour trajectory: persistence vs. Experiment 3"></td>
    <td><img src="outputs/figures/fig7_clarke_error_grid.png" alt="Clarke Error Grid analysis"></td>
  </tr>
  <tr>
    <td align="center"><em>48-hour forecast trajectory of an unseen patient</em></td>
    <td align="center"><em>Clarke Error Grid, Experiment 1 vs. Experiment 3</em></td>
  </tr>
  <tr>
    <td><img src="outputs/figures/fig6_feature_importance.png" alt="Feature importance"></td>
    <td><img src="outputs/figures/fig5_extra_case_studies.png" alt="Clinical case studies"></td>
  </tr>
  <tr>
    <td align="center"><em>Top-15 features of the production models</em></td>
    <td align="center"><em>Case studies: post-meal spike, nocturnal drop, stable period</em></td>
  </tr>
</table>

Further figures (glucose distribution, correlation heatmap) and all ten result tables are in
[`outputs/`](outputs/).

---

## Interactive Clinical Decision Support App

`app.py` is a Streamlit application built on the cached Experiment 3 production models.

- **Glucose Forecast Calculator.** Enter the current glucose value, the readings from 15 and 30 minutes
  earlier, and recent carbohydrates and insulin to get 30- and 60-minute forecasts with a risk status and a
  short guidance message.
- **24-Hour Patient Monitoring Demo.** Replays a recording period of one of the five unseen test patients
  (Demo Patient 1–5) and overlays the forecasts on the measured glucose trace.

| Forecast calculator | Monitoring demo |
|---|---|
| ![Glucose Forecast Calculator](assets/streamlit-forecast-calculator.png) | ![24-Hour Patient Monitoring Demo](assets/streamlit-monitoring-demo.png) |

---

## Repository Structure

```text
GlycoCast/
├── app.py                       # Streamlit clinical decision support app
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License (code)
├── assets/                      # Architecture diagram and app screenshots used in this README
├── data/
│   └── Preprocessed/            # HUPA-UCM preprocessed CSVs, one per patient (CC BY 4.0)
├── outputs/
│   ├── figures/                 # Result plots generated by the pipeline
│   ├── tables/                  # Ten CSV result tables
│   └── glycocast_run.log        # Log of the last pipeline run
└── src/
    ├── data_loader.py           # Loading, validation and patient-level split
    ├── feature_engineering.py   # Harmonization and the 33 sliding-window features
    ├── experiments.py           # Models, monotonic constraints, metrics, Clarke Error Grid
    ├── visualize.py             # Figure generation
    ├── main.py                  # End-to-end pipeline entry point
    ├── capture_snapshots.py     # Optional: renders code, terminal and app snapshots
    └── build_report.py          # Optional: builds a Word/PDF project report
```

---

## Quickstart

```bash
git clone https://github.com/erennvaroll0/GlycoCast.git
cd GlycoCast
pip install -r requirements.txt

# Run the full pipeline: data audit, three experiments, tables and figures (about 35 s)
python src/main.py

# Launch the interactive app
streamlit run app.py
```

The pipeline writes every table to `outputs/tables/` and every figure to `outputs/figures/`; results are
deterministic for a fixed environment. The optional report tooling (`src/build_report.py`) additionally
needs `python-docx`, `latex2mathml` and Microsoft Word on Windows.

---

## License, Dataset Attribution and Disclaimer

**Code.** Released under the [MIT License](LICENSE).

**Data.** The `data/Preprocessed/` files are the preprocessed release of the HUPA-UCM Diabetes Dataset,
redistributed unmodified under its original
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Please credit the original authors
when using the data:

> J. I. Hidalgo, J. Alvarado, M. Botella, A. Aramendi, J. M. Velasco, and O. Garnica,
> "HUPA-UCM Diabetes Dataset," Mendeley Data, V1, 2024. doi:
> [10.17632/3hbcscwz44.1](https://doi.org/10.17632/3hbcscwz44.1)
>
> Data descriptor: J. I. Hidalgo et al., "HUPA-UCM diabetes dataset," *Data in Brief*, vol. 55,
> Art. no. 110559, 2024.

**Clinical disclaimer.** GlycoCast is a research and educational project. It has **not** been clinically
validated, is not a medical device, and must not be used to make diagnosis or treatment decisions. Always
follow the guidance of a qualified healthcare professional.
