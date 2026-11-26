# SentinelGuard — Credit Card Fraud Detection & Transaction Analytics

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg?logo=fastapi&logoColor=white)](api/main.py)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB3C00.svg?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-0F172A.svg)](https://shap.readthedocs.io/)
[![SQLite](https://img.shields.io/badge/SQLite-Audit%20Store-003B57.svg?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License](https://img.shields.io/badge/License-MIT-16A34A.svg)](https://opensource.org/licenses/MIT)

## 🌐 Live Deployment & Quick Launch

[![Live App](https://img.shields.io/badge/🚀%20Live%20App-SentinelGuard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://shivanshi-27-credit-card-fraud-detection-app-oq4h2h.streamlit.app/)

👉 **[Open SentinelGuard Live →](https://shivanshi-27-credit-card-fraud-detection-app-oq4h2h.streamlit.app/)**

> [!NOTE]
> If the live link shows an older version, go to the Streamlit Cloud dashboard → find this app → click **Manage app → ⋮ → Reboot app** to load the latest code from `main`.

**Run locally:**
```bash
streamlit run app.py
```

---

## 1. Project Introduction

**SentinelGuard** is an end-to-end fraud detection, batch ETL, SQL audit logging, and transaction analytics platform built around a leakage-free Scikit-learn `Pipeline`, genuine `SHAP` explainability, SQLite relational persistence, and a modular multi-page Streamlit fintech interface.

> [!IMPORTANT]
> **Scope & Transparency Notice:** SentinelGuard is an academic and portfolio engineering project built on **anonymized historical European credit-card transaction data** from the ULB Machine Learning Group (`creditcard.csv`). It is **not** deployed in a real bank, does **not** process live payment rails, and is intended strictly for demonstration, experimentation, and engineering evaluation.

---

## 2. Problem Statement

Credit card fraud detection combines severe class imbalance with asymmetric business costs:

- **Class Imbalance:** In the ULB dataset (`284,807` raw transactions, `283,726` after exact deduplication), only `473` clean records (`0.167%`) are fraudulent. A trivial classifier predicting every transaction as legitimate achieves `99.83%` accuracy while detecting **zero** fraud.
- **Asymmetric Error Costs:**
  - **False Negative (Missed Fraud):** Direct capital loss plus chargeback overhead.
  - **False Positive (False Alarm):** Customer checkout friction and unnecessary step-up verification.
- **Engineering Need:** Beyond model training, a production-oriented fraud system requires consistent training/serving preprocessing (free of data leakage), structured batch ETL validation that isolates malformed records instead of silently altering them, relational SQL audit logging, explainable predictions, and automated tests.

---

## 3. Features

SentinelGuard is organized into four functional areas using Streamlit's grouped navigation:

- **Overview — Dashboard (`pages/dashboard.py`, `views/dashboard.py`):**
  - SQL-backed KPIs (total scored transactions, unique IDs, flagged High/Medium risk counts, fraud rate %, total volume $, capital at risk $) plus one-click synthetic demo seeding on an empty database.
  - Risk-tier count & dollar-volume distribution charts, ingestion channel breakdown (`Single` vs `Batch`), fraud probability histogram, SQL transaction amount statistics and box plots by risk tier, batch-wise processing summaries, and severity-ordered high-risk transaction tables.
- **Fraud Detection — Single Transaction Analysis (`pages/single_analysis.py`, `views/single_prediction.py`):**
  - Validated inputs across `Amount` and `V1`–`V28` with synchronized scenario presets (`Custom Transaction`, `Typical Normal Purchase`, `Borderline Anomaly` at `46.00%` Medium Risk, `High-Risk Pattern` at `93.00%` High Risk) and preset reset.
  - Persistent session results, fraud probability gauge, 3-tier operational decision playbook (`<=20%` Approve, `>20%–50%` 2FA Challenge, `>50%` Block), optional SQLite persistence, **genuine SHAP `TreeExplainer` local attributions** (`Base Rate + Sum(SHAP) == Predicted Probability`) with exact forest decision-path fallback, and single-transaction JSON audit export.
- **Fraud Detection — Batch Transaction Processing (`pages/batch_processing.py`, `views/batch_processing.py`):**
  - Downloadable 5-row sample CSV template (`sample_transactions.csv`), built-in 14-row mixed demo batch runner, and explicit schema rules.
  - Structured **Extract → Transform → Load (ETL)** execution (`pipeline/etl.py`) isolating duplicate rows, missing values, non-numeric entries, invalid IDs, and negative `Amount` rows into a separate downloadable rejection report.
  - Interactive **PSI Data Drift Monitor** (`services/drift_service.py`) comparing incoming batches against training-split deciles (`models/reference_baseline.json`), row-level **SHAP Drill-Down**, searchable/filterable scored results, and downloadable batch audit CSV (`services/report_service.py`).
- **Analytics — Model Performance (`pages/model_performance.py`, `views/model_performance.py`):**
  - Displays verified test-split evaluation metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC`), preprocessing leakage audit, interactive 2x2 Confusion Matrix synced live with the threshold slider (`0.05`–`0.95`), measured **ROC & Precision–Recall Curves**, interactive **FN/FP Cost-Benefit Simulator**, and Global Feature Importance.
- **Analytics — Audit & Reports (`pages/audit_reports.py`, `views/audit_reports.py`):**
  - Parameterized SQL queries over `prediction_results` and `batch_audit_logs` with summary KPIs, search, risk-tier, source, and batch-status filters plus CSV export.
- **System — Architecture & Documentation (`pages/architecture.py`, `views/architecture_docs.py`) & FastAPI Service (`api/main.py`):**
  - Interactive in-app component directory, SQLite schema reference, risk policy table, programmatic Python inference snippet, and versioned **FastAPI** REST endpoints (`/health`, `/v1/predict`, `/v1/predict/batch`).

---

## 4. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ (verified on Python 3.14.6) |
| **Frontend & UI** | Streamlit (`st.navigation`), custom minimal fintech CSS, Plotly |
| **REST API & CI** | FastAPI, Uvicorn, Pydantic v2, GitHub Actions (`pytest`) |
| **Machine Learning** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`, `RandomForestClassifier`, `MLPClassifier`), XGBoost, Joblib |
| **Explainability & Drift** | SHAP (`TreeExplainer`), pure-NumPy RF decision-path fallback, PSI feature drift monitor |
| **Data & ETL** | Pandas, NumPy, custom schema/type validators |
| **Database** | SQLite (`sqlite3` with foreign keys, WAL mode, parameterized SQL) |
| **Testing** | Pytest, Streamlit `AppTest` |

---

## 5. Architecture Diagram

```mermaid
flowchart TD
    subgraph Offline["Offline Training & Evaluation (pipeline/trainer.py)"]
        CSV["ULB Dataset (creditcard.csv)"] --> DEDUP["Deduplication (284,807 -> 283,726 rows)"]
        DEDUP --> SPLIT["Stratified 80/20 Split (Train: 226,980 / Test: 56,746)"]
        SPLIT --> PIPE["Sklearn Pipeline: ColumnTransformer (Amount StandardScaler) + Classifier"]
        PIPE --> EVAL["Test-Split Evaluation (models/evaluation_metrics.json)"]
        PIPE --> ART["Saved Artifacts (models/fraud_pipeline.joblib, model.joblib, scaler.joblib)"]
    end

    subgraph Runtime["Runtime Scoring, ETL & Persistence"]
        UI_SINGLE["Single Transaction UI"] --> VAL_S["Input Validator"]
        UI_BATCH["Batch CSV Upload UI"] --> ETL_E["Extract: CSV Format & Header Checks"]
        ETL_E --> ETL_T["Transform: Deduplicate, Null/Type/Amount Checks, Canonical Order"]
        ETL_T -->|Valid Rows| INF["Inference Service (fraud_pipeline.joblib)"]
        ETL_T -->|Invalid Rows| REJ["Rejected Records CSV Report"]
        VAL_S --> INF
        API["FastAPI Scoring API (api/main.py)"] --> INF
        INF --> SHAP["SHAP TreeExplainer Service"]
        INF --> DRIFT["PSI Data Drift Monitor (services/drift_service.py)"]
        INF --> DB["SQLite Repository (data/sentinelguard.db)"]
        DB --> ANALYTICS["SQL Analytics & Audit Views"]
    end
```

---

## 6. Data-Processing Workflow (Batch ETL)

Batch uploads flow through three explicit stages in [pipeline/etl.py](pipeline/etl.py) without modifying uploaded source bytes:

1. **Extract (`extract_csv`):**
   - Validates `.csv` file extension, non-empty payload, absence of binary NUL bytes, UTF-8/Latin-1 decoding, non-zero row count, and presence of all 29 required features (`V1`–`V28`, `Amount`).
   - Records `file_sha256` and surfaces any unexpected extra columns (`Time`, `Class`, `Transaction_ID` are recognized optional columns).
2. **Transform (`transform_transactions`, `utils/validators.py`):**
   - Preserves source `Transaction_ID` when provided (rejecting blank or duplicate IDs) or deterministically derives `BTX-<SHA256(V1..V28, Amount)[:10]>` when absent—explicitly documenting the ID generation rule in the ETL summary.
   - Identifies missing/blank values, non-numeric or non-finite entries, negative `Amount` values (`< 0`), and duplicate feature rows—isolating all invalid records into `rejected_df` with exact `Source_Row` numbers and semicolon-delimited `Rejection_Reason`s.
   - Orders valid rows in canonical `FEATURE_COLUMNS` order (`V1`–`V28`, `Amount`) and applies the saved preprocessing transformer.
3. **Load (`run_batch_etl`, `database/repository.py`, `services/report_service.py`):**
   - Scores valid transactions, assigns 3-tier risk levels and decisions, persists batch metadata (`COMPLETED`, `PARTIAL`, or `FAILED`), deduplicated transactions, and prediction rows atomically in SQLite, and builds downloadable scored & rejected CSV reports.

---

## 7. Database Schema

SentinelGuard uses a normalized 3-table SQLite schema ([database/schema.py](database/schema.py)) stored locally at `data/sentinelguard.db` (git-ignored):

```mermaid
erDiagram
    batch_audit_logs ||--o{ transactions : "groups"
    batch_audit_logs ||--o{ prediction_results : "tracks"
    transactions ||--o{ prediction_results : "scored_in"

    batch_audit_logs {
        TEXT batch_id PK
        TEXT filename
        TEXT file_sha256
        INTEGER total_records
        INTEGER valid_records
        INTEGER rejected_records
        INTEGER flagged_records
        REAL total_volume
        REAL capital_at_risk
        TEXT processing_timestamp
        TEXT processing_status
    }

    transactions {
        TEXT transaction_id PK
        TEXT source
        TEXT batch_id FK
        REAL v1_to_v28
        REAL amount
        REAL source_time
        TEXT feature_hash
        TEXT ingested_at
    }

    prediction_results {
        INTEGER prediction_id PK
        TEXT transaction_id FK
        TEXT batch_id FK
        REAL fraud_probability
        INTEGER predicted_class
        TEXT risk_level
        TEXT decision
        TEXT inference_mode
        TEXT prediction_timestamp
    }
```

Key SQL engineering safeguards in [database/repository.py](database/repository.py):
- **Parameterized SQL:** All inserts and `SELECT ... WHERE` filters use `?` bound parameters exclusively.
- **Deduplication & Idempotency:** `ON CONFLICT(transaction_id) DO NOTHING` avoids duplicate `transactions` rows, and partial unique index `idx_pred_unique_batch_tx` prevents duplicate `(transaction_id, batch_id)` records.
- **SQL Analytics:** Server-side `GROUP BY`, `CASE WHEN`, `JOIN`, and `CTE` queries power dashboard KPIs, risk-tier amount distributions, and batch rejection/fraud rate summaries.

---

## 8. Model-Training Methodology & Data Leakage Fix

### Data Leakage Identified & Fixed
In the original script and notebook, `StandardScaler().fit_transform(df["Amount"])` was applied **before** `train_test_split(...)`, allowing test-set `Amount` mean and variance to leak into the training set. Furthermore, the committed `model.joblib` was a 50-tree undersampled (`1:10`) fallback model rather than the benchmarked 100-tree model.

### Corrected Pipeline (`pipeline/trainer.py`)
1. Drop exact duplicates (`284,807` → `283,726` rows, `473` frauds) and exclude `Time`.
2. Perform stratified 80/20 `train_test_split(..., stratify=y, random_state=42)` **before** fitting any preprocessor (`226,980` train / `56,746` test).
3. Fit a Scikit-learn `ColumnTransformer` (`StandardScaler` on `["Amount"]`, passthrough on `V1`–`V28`, `set_output(transform="pandas")`) exclusively on `X_train` inside a unified `sklearn.pipeline.Pipeline` (`train_only_amount_mean = 88.3871`, `train_only_amount_std = 245.7665` vs. leaked full-dataset `mean = 88.4727`, `std = 250.3990`).
4. Serialize the winning `Pipeline` to `models/fraud_pipeline.joblib` (plus synced `model.joblib` and NumPy-compatible `scaler.joblib`), and save all test-split metrics, confusion matrices, and threshold sweeps (`0.05`–`0.95`) to [models/evaluation_metrics.json](models/evaluation_metrics.json).

---

## 9. Evaluation Metrics

All metrics below were measured on the **unseen stratified 20% test split (`56,746` transactions; `95` fraudulent, `56,651` legitimate)** after correcting preprocessing leakage:

| Model | Paradigm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Confusion (`TN / FP / FN / TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier (Selected)** | Bagging Ensemble | **0.9995** | **0.9722** | **0.7368** | **0.8383** | 0.9294 | 0.7936 | `56,649 / 2 / 25 / 70` |
| **XGBoost Classifier** | Gradient Boosting | 0.9994 | 0.9315 | 0.7158 | 0.8095 | **0.9695** | 0.7987 | `56,646 / 5 / 27 / 68` |
| **MLP Neural Network** | Neural Network (Sklearn) | 0.9994 | 0.9429 | 0.6947 | 0.8000 | 0.9598 | **0.8225** | `56,647 / 4 / 29 / 66` |

> [!NOTE]
> - **Random Forest** metrics remained numerically consistent with the earlier 100-tree benchmark because decision-tree split order is invariant to positive affine scaling (`(x - mean)/std`), while fixing the deployed artifact ensures production inference actually uses this 100-tree full-dataset model rather than the old 50-tree undersampled fallback.
> - **XGBoost** metrics shifted slightly (`F1: 0.8095`, `ROC-AUC: 0.9695`) due to training-only `Amount` scaling shifting histogram split boundaries alongside `xgboost 3.4.1`.
> - **TensorFlow Keras DNN** could not execute locally because Windows Application Control blocked `_pywrap_tf_session`; rather than retaining old hard-coded fallback metrics, [pipeline/trainer.py](pipeline/trainer.py) evaluated a genuine Scikit-learn `MLPClassifier` (`128-64-32`) `Pipeline` on the identical test split. The Keras DNN remains runnable in Google Colab via [credit-card-fraud-detection-colab.ipynb](credit-card-fraud-detection-colab.ipynb).

---

## 10. Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/SHIVANSHI-27/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

*(Optional for model retraining)* Download `creditcard.csv` from [Kaggle (ULB Credit Card Fraud Detection)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv` (git-ignored).

---

## 11. Application Walkthrough & UI Screens

Launch locally via `streamlit run app.py` to explore all six interactive views (`assets/` is ready to store optional UI screenshots):

| Screen | Navigation Section | What It Displays |
| :--- | :--- | :--- |
| **Dashboard** | `Overview -> Dashboard` | Real SQLite KPIs, one-click demo seeding, risk-tier count/volume & channel charts, probability histogram, amount box plot, batch outcomes, and severity-sorted high-risk log |
| **Single Transaction Analysis** | `Fraud Detection -> Single Transaction Analysis` | Scenario presets (`Low`, `46%` `Medium`, `93%` `High`), `Amount` + `V1`–`V28` inputs, probability gauge, 3-tier decision callout, SHAP `TreeExplainer` drivers, and JSON audit export |
| **Batch Transaction Processing** | `Fraud Detection -> Batch Transaction Processing` | Sample CSV download, built-in mixed demo batch runner, 3-stage Extract/Transform/Load table, PSI drift monitor, row-level SHAP drill-down, and downloadable scored/rejected CSVs |
| **Model Performance** | `Analytics -> Model Performance` | Test-split metrics, leakage audit, model comparison chart, threshold-synced confusion matrix, ROC & PR curves, FN/FP cost simulator, and global feature importance |
| **Audit & Reports** | `Analytics -> Audit & Reports` | SQL-filtered prediction & batch histories with summary KPIs, status filters, and CSV export |
| **Architecture & Docs** | `System -> Architecture & Documentation` | Architecture flow, module directory, SQLite schema reference, FastAPI endpoint usage, and Python API guide |

---

## 12. How to Run the Project

- **Launch the Streamlit Application:**
  ```bash
  streamlit run app.py
  ```
- **Start the FastAPI Scoring Service:**
  ```bash
  uvicorn api.main:app --host 127.0.0.1 --port 8000
  ```
- **Re-run Leakage-Free Training & Export Artifacts:**
  ```bash
  python train_models.py --data data/creditcard.csv
  ```
- **Run Automated `pytest` Suite (`36` Tests):**
  ```bash
  python -m pytest -v
  ```
- **Programmatic Python Inference (Unified Pipeline):**
  ```python
  import joblib
  import pandas as pd

  pipeline = joblib.load("models/fraud_pipeline.joblib")

  tx = {f"V{i}": 0.0 for i in range(1, 29)}
  tx["V14"] = -9.5
  tx["V4"] = 6.2
  tx["Amount"] = 1850.50  # Raw unscaled Amount; Pipeline scales automatically

  ordered_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
  prob = float(pipeline.predict_proba(pd.DataFrame([tx])[ordered_cols])[0][1])
  print(f"Fraud Probability: {prob * 100:.2f}%")
  ```

---

## 13. Known Limitations

- **Historical Anonymized Dataset:** Trained on 2013 anonymized European cardholder PCA features (`V1`–`V28`) from ULB/Kaggle; it does not reflect live payment networks, merchant metadata, or recent fraud patterns.
- **Not a Live Banking System:** SentinelGuard is an educational/portfolio application with local SQLite storage, not a real-time distributed payment gateway.
- **PCA Feature Interpretability:** While SHAP `TreeExplainer` accurately attributes predictions to `V1`–`V28` and `Amount`, the anonymized PCA components themselves do not expose raw merchant/cardholder semantics.
- **Threshold Calibration Under Severe Imbalance:** At the `0.167%` fraud base rate, borderline transactions require calibrated multi-feature anomaly signals to cross the `>20%` 2FA threshold (the calibrated `Borderline Anomaly` preset scores `46.00%` `MEDIUM RISK`, while `High-Risk Pattern` scores `93.00%` `HIGH RISK`).
- **Local TensorFlow Environment Constraint:** TensorFlow DLL loading was blocked by Windows Application Control on the local test host, so the Keras DNN must be run in Google Colab (`credit-card-fraud-detection-colab.ipynb`).

---

## 14. Future Improvements

- Support **PostgreSQL** via configurable connection strings for multi-user concurrent workloads.
- Add probability calibration (**isotonic / Platt scaling**) on top of Random Forest / XGBoost ensembles for finer-grained risk bands.
- Add user authentication, role-based access control (RBAC), and analyst feedback adjudication (`Confirmed Fraud` / `False Positive`) inside Audit & Reports.
- Bundle Docker / Compose deployment manifests for the Streamlit dashboard and FastAPI scoring service.

---

## Provenance, Acknowledgements & Contributions

1. **ULB Dataset Citation:**
   - Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE CIDM, 2015. Available on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) under ODbL.
2. **Adapted Baseline Benchmark:**
   - Initial multi-model exploration (Random Forest, XGBoost, Dense Neural Network) adapted from **[Axel Zaragoza](https://www.kaggle.com/code/axelzar/credit-card-fraud-detection-rf-xgb-nn)** (2025).
3. **Original SentinelGuard Engineering Contributions (`SHIVANSHI-27`):**
   - Modular multi-page fintech UI (`app.py`, `pages/`, `views/`, `components/`), leakage-free Scikit-learn `Pipeline` refactoring & real test-split evaluation (`pipeline/trainer.py`), SQLite relational schema & parameterized analytics repository (`database/`), structured batch ETL pipeline with isolated rejected-row reporting (`pipeline/etl.py`), genuine SHAP `TreeExplainer` integration (`services/explainability_service.py`), PSI data-drift monitor (`services/drift_service.py`), FastAPI scoring endpoint (`api/main.py`), CSV/JSON audit reporting (`services/report_service.py`), GitHub Actions CI (`.github/workflows/ci.yml`), and `pytest` test suite (`tests/`).

---

## License

Licensed under the [MIT License](https://opensource.org/licenses/MIT).
