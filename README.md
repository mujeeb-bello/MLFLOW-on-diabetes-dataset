# Diabetes Model Comparison with MLflow

An experiment-tracking pipeline for binary diabetes classification on the Kaggle Diabetes dataset (`diabetes.csv`), comparing **scikit-learn** and **CatBoost** models under a single **MLflow** experiment (`diabetes-model-comparison`).

## Dataset
- **Source:** [Kaggle – Diabetes Dataset (`mragpavank/diabetes`)](https://www.kaggle.com/datasets/mragpavank/diabetes)
- **Target:** `Outcome` (binary classification)
- **Split:** Stratified 80/20 train/test split (`test_size=0.2`, `random_state=42`)

## Models & Runs Logged
All runs are grouped under the MLflow experiment **`diabetes-model-comparison`**:

| Run Name | Library / Flavor | Estimator / Pipeline | Logged Hyperparameters |
| :--- | :--- | :--- | :--- |
| `logreg_scaled_c1` | `mlflow.sklearn` | `StandardScaler` + `LogisticRegression` | `C=1.0`, `max_iter=1000` |
| `rf_depth6_trees200` | `mlflow.sklearn` | `RandomForestClassifier` | `n_estimators=200`, `max_depth=6` |
| `catboost_depth4_lr05` | `mlflow.catboost` | `CatBoostClassifier` | `iterations=300`, `depth=4`, `learning_rate=0.05` |
| `catboost_depth6_lr03` | `mlflow.catboost` | `CatBoostClassifier` | `iterations=400`, `depth=6`, `learning_rate=0.03` |

## What the Pipeline Logs
- **Parameters:** `model_family`, `model_name`, and each candidate's key hyperparameters.
- **Metrics:** `accuracy`, `f1`, and `roc_auc` computed on the held-out test set.
- **Model Signatures & Examples:** Converts integer feature columns in `X_test` to `float64` before calling `infer_signature`, and saves a 3-row `input_example` alongside each logged model.
- **Artifacts:** Logs scikit-learn models via `mlflow.sklearn.log_model` (passing `skops_trusted_types=["sklearn.tree._tree.Tree"]` for `RandomForestClassifier`) and CatBoost models via `mlflow.catboost.log_model`.

## Setup & Usage

1. **Create and activate a virtual environment** (Python 3.11 recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
