from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LEGACY_MODEL_PATH = MODEL_DIR / "bank_marketing_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
COMPARISON_CSV_PATH = OUTPUT_DIR / "model_comparison.csv"
COMPARISON_PLOT_PATH = OUTPUT_DIR / "model_comparison.png"

MODEL_FILES = {
    "logistic_regression": "logistic_regression.joblib",
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
}


def find_dataset(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_DIR / path
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path.resolve()

    preferred = (
        PROJECT_DIR
        / "bank+marketing"
        / "bank-additional"
        / "bank-additional"
        / "bank-additional-full.csv"
    )
    candidates = [preferred]
    candidates.extend([
        PROJECT_DIR / name
        for name in (
            "bank.csv",
            "bank-full.csv",
            "bank-additional-full.csv",
            "bank_marketing.csv",
            "bank-marketing.csv",
        )
    ])
    candidates.extend(
        path
        for path in PROJECT_DIR.rglob("*.csv")
        if ".venv" not in path.parts and "deduplicated" not in path.name
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "No CSV dataset found. Pass --data path\\to\\bank-additional-full.csv."
    )


def read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not read dataset {path}: {exc}") from exc


def resolve_target(data: pd.DataFrame) -> str:
    aliases = {"y", "target", "subscription", "subscribed", "deposit"}
    for column in data.columns:
        if str(column).strip().lower() in aliases:
            return str(column)
    raise ValueError(
        "Could not find a target column. Expected one named y, target, "
        "subscription, subscribed, or deposit."
    )


def encode_target(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    positive = {"yes", "y", "true", "1", "subscribed", "success"}
    encoded = normalized.map(lambda value: 1 if value in positive else 0)
    unique = set(encoded.unique())
    if len(unique) != 2:
        raise ValueError(
            "Target must contain exactly two classes. "
            f"Detected values: {sorted(series.dropna().astype(str).unique().tolist())}"
        )
    return encoded


def build_classifier(model_name: str):
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(
    categorical_columns: list[str],
    numeric_columns: list[str],
    model_name: str,
) -> Pipeline:
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_columns),
            ("numeric", numeric_transformer, numeric_columns),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", build_classifier(model_name)),
        ]
    )


def save_comparison_plot(comparison: pd.DataFrame) -> None:
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_data = comparison.melt(
        id_vars="model",
        value_vars=metrics,
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=plot_data, x="metric", y="score", hue="model", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Bank Marketing Model Comparison")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(COMPARISON_PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train(data_arg: str | None = None) -> dict:
    data_path = find_dataset(data_arg)
    original_data = read_csv(data_path)
    original_data.columns = [str(column).strip() for column in original_data.columns]

    duplicate_count = int(original_data.duplicated().sum())
    data = original_data.drop_duplicates(keep="first").copy()

    target_column = resolve_target(data)
    y = encode_target(data[target_column])
    X = data.drop(columns=[target_column])
    if "duration" in X.columns:
        X = X.drop(columns=["duration"])

    categorical_columns = [
        column for column in X.columns if not pd.api.types.is_numeric_dtype(X[column])
    ]
    numeric_columns = [
        column for column in X.columns if pd.api.types.is_numeric_dtype(X[column])
    ]
    if not categorical_columns and not numeric_columns:
        raise ValueError("The dataset does not contain usable feature columns.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    trained_models = {}

    for model_name in ("logistic_regression", "decision_tree", "random_forest"):
        pipeline = build_pipeline(categorical_columns, numeric_columns, model_name)
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        matrix = confusion_matrix(y_test, predictions)
        metrics = {
            "model": model_name,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "training_time_seconds": float(training_time),
            "true_negative": int(matrix[0, 0]),
            "false_positive": int(matrix[0, 1]),
            "false_negative": int(matrix[1, 0]),
            "true_positive": int(matrix[1, 1]),
            "confusion_matrix": json.dumps(matrix.tolist()),
        }
        results.append(metrics)
        trained_models[model_name] = pipeline

        model_path = MODEL_DIR / MODEL_FILES[model_name]
        joblib.dump(pipeline, model_path)
        print(f"\n{model_name}")
        print(f"Training time: {training_time:.4f} seconds")
        print(f"Confusion matrix:\n{matrix}")
        print(classification_report(y_test, predictions, zero_division=0))

    comparison = pd.DataFrame(results)
    comparison.to_csv(COMPARISON_CSV_PATH, index=False)
    save_comparison_plot(comparison)

    # Selection criterion: highest F1; ROC-AUC breaks F1 ties; accuracy breaks
    # further ties. This prioritizes the minority-class F1 and ranking quality.
    best_model_name = comparison.sort_values(
        ["f1", "roc_auc", "accuracy"],
        ascending=False,
        kind="stable",
    ).iloc[0]["model"]
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, LEGACY_MODEL_PATH)

    selected_row = comparison.loc[comparison["model"] == best_model_name].iloc[0]
    categorical_options = {
        column: sorted(X[column].dropna().astype(str).unique().tolist())
        for column in categorical_columns
    }
    numeric_medians = {column: float(X[column].median()) for column in numeric_columns}
    metadata = {
        "dataset": str(data_path),
        "target": target_column,
        "model": best_model_name,
        "selected_model_file": MODEL_FILES[best_model_name],
        "feature_columns": X.columns.tolist(),
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "categorical_options": categorical_options,
        "numeric_medians": numeric_medians,
        "metrics": {
            name: float(selected_row[name])
            for name in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "confusion_matrix": json.loads(str(selected_row["confusion_matrix"])),
        "training_time_seconds": float(selected_row["training_time_seconds"]),
        "row_count": int(len(data)),
        "original_row_count": int(len(original_data)),
        "duplicate_rows_found": duplicate_count,
        "duplicate_policy": "Exact duplicate rows removed with keep='first'; original CSV unchanged.",
        "unknown_strategy": "Preserved as a separate categorical value, not converted to missing.",
        "duration_excluded": True,
        "train_test_split": {
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
        },
        "class_imbalance_handling": {
            "logistic_regression": "balanced class_weight",
            "decision_tree": "balanced class_weight",
            "random_forest": "balanced class_weight",
        },
        "selection_criterion": (
            "Lexicographic: maximize F1-score, then ROC-AUC, then accuracy."
        ),
        "model_files": MODEL_FILES,
        "comparison_csv": str(COMPARISON_CSV_PATH),
        "comparison_plot": str(COMPARISON_PLOT_PATH),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nDataset: {data_path}")
    print(f"Rows after duplicate removal: {len(data):,}; features: {len(X.columns)}")
    print(f"Selected best model: {best_model_name}")
    print(f"Comparison CSV: {COMPARISON_CSV_PATH}")
    print(f"Comparison plot: {COMPARISON_PLOT_PATH}")
    print(f"Metadata: {METADATA_PATH}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare three bank marketing models."
    )
    parser.add_argument("--data", help="Accepted for compatibility; default dataset is used.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        train(args.data)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
