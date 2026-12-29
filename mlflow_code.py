import mlflow
import mlflow.catboost
import mlflow.sklearn
import pandas as pd
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load dataset and create a reproducible split
path = r'C:\Users\USER\Downloads\diabetes.csv'
df = pd.read_csv(path)
target_col = "Outcome"
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Group all runs under one experiment
mlflow.set_experiment("diabetes-model-comparison")

# 3. Define candidate configurations (models + key hyperparameters)
candidates = [
    {
        "run_name": "logreg_scaled_c1",
        "family": "sklearn",
        "model_name": "LogisticRegression",
        "params": {"C": 1.0, "max_iter": 1000},
        "pipeline": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
    },
    {
        "run_name": "rf_depth6_trees200",
        "family": "sklearn",
        "model_name": "RandomForestClassifier",
        "params": {"n_estimators": 200, "max_depth": 6},
        "pipeline": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
    },
    {
        "run_name": "catboost_depth4_lr05",
        "family": "catboost",
        "model_name": "CatBoostClassifier",
        "params": {"iterations": 300, "depth": 4, "learning_rate": 0.05},
        "pipeline": CatBoostClassifier(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            verbose=0,
            random_seed=42,
        ),
    },
    {
        "run_name": "catboost_depth6_lr03",
        "family": "catboost",
        "model_name": "CatBoostClassifier",
        "params": {"iterations": 400, "depth": 6, "learning_rate": 0.03},
        "pipeline": CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.03,
            verbose=0,
            random_seed=42,
        ),
    },
]

# 4. Run, evaluate, and log every candidate into MLflow
for cfg in candidates:
    with mlflow.start_run(run_name=cfg["run_name"]):
        model = cfg["pipeline"]
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds)),
            "roc_auc": float(roc_auc_score(y_test, probs)),
        }

        mlflow.log_param("model_family", cfg["family"])
        mlflow.log_param("model_name", cfg["model_name"])
        mlflow.log_params(cfg["params"])
        mlflow.log_metrics(metrics)

        # Optional: avoid the integer-column missing-value warning in MLflow schema inference
        X_test_sig = X_test.astype( #It makes a copy of X_test called X_test_sig where any integer columns
                               # are converted to float64 (decimal numbers), while leaving non-integer columns alone.
            {col: "float64" for col in X_test.select_dtypes(include="integer").columns}
        )    
        signature = infer_signature(X_test_sig, preds)
        input_example = X_test_sig.head(3)
        # infer_signature(X_test_sig, preds) records the expected input columns/types and output format 
        # so MLflow can validate future requests when the model is reloaded or served, 
        # also MLflow uses this contract to catch shape/type mismatches early and make validation errors clearer
        # while input_example = X_test_sig.head(3) saves three real rows alongside the artifact 
        # so you—and the MLflow UI—can immediately see what a valid payload looks like.
        
        if cfg["family"] == "catboost":
            mlflow.catboost.log_model(
                cb_model=model,
                name="model",
                signature=signature,
                input_example=input_example,
            )
        else:
            if cfg["model_name"] == "RandomForestClassifier":
                        # It is a separate open-source Python library (often installed alongside MLflow) 
                        # used to save and load scikit-learn models in a safer, pickle-free format.
                        # It tells MLflow: "It's safe to unpack decision-tree nodes from this saved file."
            
                skops_trusted_types = ["sklearn.tree._tree.Tree"]
            else:
                skops_trusted_types = None
            
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=input_example,
                skops_trusted_types=skops_trusted_types,
            )

        print(f"{cfg['run_name']} -> ROC-AUC: {metrics['roc_auc']:.4f}, F1: {metrics['f1']:.4f} -> Accuracy: {metrics['accuracy']:.4f}")
        
print(mlflow.get_tracking_uri())
print([e.name for e in mlflow.search_experiments()])