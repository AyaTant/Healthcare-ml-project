# Healthcare Analytics & ML: Visit Risk and Claim Outcome Prediction

An end-to-end analytics and machine learning project on a simulated hospital dataset. It loads raw CSVs into a SQL database, runs operational and financial analytics, then trains and tracks two models:

- **Model A: visit risk.** Classifies each hospital visit as Low, Medium or High risk.
- **Model B: claim outcome.** Predicts whether an insurance claim will be Paid, Pending or Rejected.

**Headline result:** the visit-risk model (XGBoost) reaches **95.7% test accuracy** with **94% recall on High-risk visits**. The claim-outcome model is much weaker (see [Results](#results) and [Limitations](#limitations)); I report it as it is rather than hide it.

## Data

| Table | Rows | Contents |
|---|---|---|
| `patients` | 5,000 | age, gender, city, insurance provider, chronic-condition flag, registration date |
| `visits` | 25,000 | department, visit type (OPD / ER / ICU), length of stay, risk label, doctor |
| `billing` | 25,000 | billed and approved amounts, claim status, payment days, billing date |

Visits span January 2025 to January 2026. Raw CSVs are in `data/`, a cleaned version is in `data/Corrected-Data/`, and the modelling table built from the joined data is `outputs/model_table.csv`.

## Approach

| Phase | Notebook | What it does |
|---|---|---|
| 1. SQL analytics | `notebooks/Phase1-SQL*.ipynb` | Loads the CSVs into SQLite (`db/hospital.db`), then answers operational and financial questions in SQL: department workload, doctor high-risk caseload, visit frequency, claim values, and data-quality checks. Builds the joined modelling table. |
| 2. EDA | `notebooks/Phase2-EDA.ipynb` | Distributions, class balance, relationships between features and both targets, and engineered features such as visit frequency, average length of stay per patient, provider rejection rate and a high-cost-visit flag. |
| 3. Modelling | `notebooks/Phase3-Modeling.ipynb` | Scikit-learn pipelines (median imputation, one-hot encoding, `ColumnTransformer`) so preprocessing is saved with the model. Logistic regression baseline, random forest and XGBoost for each target. |
| 4. Experiment tracking | `notebooks/Phase4-MLflow.ipynb` | Logs parameters, metrics and the model to MLflow (SQLite backend). |

**Design choices worth noting**
- **Time-based split.** The earliest 80% of records train the model and the latest 20% test it, so the model is never evaluated on the past. The claim model splits on `billing_date`, since billing happens after the visit.
- **Leakage prevention.** `approved_amount` and `payment_days` are excluded from the claim model because they are only known after the claim outcome.
- **Single deployable artefact.** Each saved model includes its preprocessing pipeline, so no separate transform step is needed at inference. `outputs/feature_schema.json` records the expected input features, targets and split strategy for an API to use.

## Results

Test set: the latest 5,000 records by date.

**Model A: visit risk (Low / Medium / High)**

| Model | Test accuracy | Weighted F1 |
|---|---|---|
| Logistic regression (baseline) | 0.916 | 0.917 |
| Random forest | 0.933 | 0.933 |
| **XGBoost** | **0.957** | **0.957** |

XGBoost recall on High-risk visits is 0.939 (789 of 840 correctly identified).

**Model B: claim outcome (Paid / Pending / Rejected)**

| Model | Test accuracy | Weighted F1 |
|---|---|---|
| Majority-class guess ("always Paid") | 0.555 | n/a |
| Logistic regression (baseline) | 0.414 | 0.427 |
| Random forest | 0.532 | 0.499 |

## Limitations

- **The risk result partly reflects how the labels relate to the features.** Department, visit type and length of stay are strongly tied to the risk label (for example, 2,975 of 3,415 ICU visits are High risk, and 10,142 of 14,635 OPD visits are Low). The label construction is not documented, so I would not read 95.7% as how well this would perform on real hospital data. A depth-3 decision tree using only length of stay and visit type already reaches about 75%.
- **The claim model does not beat a majority-class guess on accuracy** (0.532 versus 0.555), although it improves on the logistic baseline and finds "Paid" claims better than the other two classes. Predicting claim outcome from these features is hard, and class imbalance makes accuracy a poor yardstick here.
- The claim XGBoost model is saved in `models/` but its test metrics are not recorded in the notebooks yet.
- The data is a single simulated year, so seasonal effects cannot be assessed.

## Next steps

- Serve both models behind a FastAPI endpoint using `outputs/feature_schema.json` as the request contract.
- Re-evaluate the claim model with PR-AUC, per-class recall and class weighting instead of accuracy.
- Add drift monitoring with Evidently and unit tests for the feature pipeline.
- Document how the simulated risk labels were generated and test the model with those inputs removed.

## Running it

```bash
git clone https://github.com/AyaTant/Healthcare-ml-project.git
cd Healthcare-ml-project
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order (Phase 1 to Phase 4); each reads the previous phase's outputs using relative paths, so start Jupyter from the repository root or the `notebooks/` folder as the paths expect. To browse tracked experiments after running Phase 4:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Tech stack

Python, pandas, NumPy, SQL (SQLite), scikit-learn, XGBoost, MLflow, Jupyter. Planned: FastAPI, Evidently, DVC.
