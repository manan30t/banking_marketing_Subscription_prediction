from pathlib import Path
import json
import warnings
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, precision_recall_curve)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bank-additional.csv"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "figures"
ARTIFACTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
RANDOM_STATE = 42
TARGET = "y"
LEAKAGE_FEATURES = ["duration"]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download bank-additional.zip from the UCI page and place "
            "bank-additional.csv in the data/ folder. The CSV is semicolon-delimited."
        )

    df = pd.read_csv(DATA_PATH, sep=";")
    print("\\n--- DATA OVERVIEW ---")
    print("Shape:", df.shape)
    print("\\nDtypes:\\n", df.dtypes)
    print("\\nMissing values:\\n", df.isna().sum())
    print("\\nTarget counts:\\n", df[TARGET].value_counts(dropna=False))
    print("\\nNumeric summary:\\n", df.select_dtypes(include="number").describe().T)
    print("\\nCategorical summary:\\n", df.select_dtypes(exclude="number").describe().T)

    if len(df) != 4119:
        warnings.warn(f"Expected 4,119 rows from the assignment; found {len(df)}.")
    if TARGET not in df.columns:
        raise ValueError("Target column 'y' is missing.")

    # 'unknown' is an explicit dataset category, not a blank; report it separately.
    unknown_counts = {
        col: int((df[col].astype(str).str.lower() == "unknown").sum())
        for col in df.select_dtypes(include="object").columns if col != TARGET
    }
    print("\\nCategorical 'unknown' counts:\\n", unknown_counts)
    print("\\nNumeric ranges:\\n", df.select_dtypes(include="number").agg(["min", "max"]).T)

    # EDA figures
    ax = df[TARGET].value_counts().reindex(["no", "yes"]).plot(
        kind="bar", title="Target class distribution", rot=0)
    ax.set_xlabel("Subscription"); ax.set_ylabel("Number of customers")
    plt.tight_layout(); plt.savefig(FIGURES / "class_distribution.png", dpi=160); plt.close()

    for feature in ["job", "month"]:
        rates = df.groupby(feature, dropna=False)[TARGET].apply(
            lambda s: (s == "yes").mean()).sort_values(ascending=False)
        ax = rates.plot(kind="bar", title=f"Subscription rate by {feature}", rot=45)
        ax.set_xlabel(feature); ax.set_ylabel("Share subscribed")
        plt.tight_layout(); plt.savefig(FIGURES / f"subscription_rate_by_{feature}.png", dpi=160); plt.close()

    # Remove post-call duration before any split/modeling.
    X = df.drop(columns=[TARGET] + LEAKAGE_FEATURES, errors="ignore")
    y = (df[TARGET].astype(str).str.lower() == "yes").astype(int)
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    print("\\nNumeric features:", numeric_features)
    print("Categorical features:", categorical_features)
    print("Excluded leakage feature(s):", LEAKAGE_FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])

    models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"average_precision": "average_precision", "f1": "f1",
               "recall": "recall", "precision": "precision", "accuracy": "accuracy"}
    cv_results = {}
    fitted_candidates = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring,
                                n_jobs=-1, error_score="raise")
        cv_results[name] = {
            metric: {"mean": float(scores[f"test_{metric}"].mean()),
                     "std": float(scores[f"test_{metric}"].std())}
            for metric in scoring
        }
        fitted_candidates[name] = pipe
        print(f"\\n{name} CV:", cv_results[name])

    # Select using mean average precision, appropriate for an imbalanced positive class.
    best_name = max(cv_results, key=lambda n: cv_results[n]["average_precision"]["mean"])
    best_model = fitted_candidates[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "selected_model": best_name,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision_yes": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall_yes": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1_yes": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_average_precision": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix_labels": ["no", "yes"],
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["no", "yes"], zero_division=0, output_dict=True
        ),
        "cv": cv_results,
        "threshold": 0.50,
        "excluded_features": LEAKAGE_FEATURES,
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train))
    }
    print("\\n--- FINAL HELD-OUT TEST METRICS ---")
    for k, v in metrics.items():
        if k not in ["cv", "classification_report", "confusion_matrix"]:
            print(f"{k}: {v}")
    print("\\nConfusion matrix (rows=true [no,yes], columns=predicted [no,yes]):\\n",
          metrics["confusion_matrix"])
    print("\\nClassification report:\\n",
          classification_report(y_test, y_pred, target_names=["no", "yes"], zero_division=0))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["no", "yes"])
    plt.title(f"Confusion matrix — {best_name}")
    plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrix.png", dpi=160); plt.close()

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.plot(recall, precision)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"Precision-recall curve — {best_name}")
    plt.tight_layout(); plt.savefig(FIGURES / "precision_recall_curve.png", dpi=160); plt.close()

    joblib.dump(best_model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ARTIFACTS / "feature_columns.json").write_text(json.dumps(X.columns.tolist(), indent=2))
    print(f"\\nSaved model and metrics under: {ARTIFACTS}")
    print("Training complete. Duration was not used.")

if __name__ == "__main__":
    main()
