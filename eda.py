"""Data quality and exploratory analysis for Bank Marketing data.

This script only reads the dataset and writes reports and graphs. It does not
change the original CSV or existing saved models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

# A non-interactive backend is needed when graphs are generated from a terminal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
GRAPH_DIR = OUTPUT_DIR / "graphs"
DEFAULT_DATASET_PATH = (
    PROJECT_DIR
    / "bank+marketing"
    / "bank-additional"
    / "bank-additional"
    / "bank-additional-full.csv"
)


def clean_column_names(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.columns = [str(column).strip() for column in data.columns]
    return data


def save_count_plot(
    data: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
) -> None:
    order = data[column].astype(str).value_counts().index
    plt.figure(figsize=(12, 6))
    sns.countplot(data=data, y=column, order=order)
    plt.title(title)
    plt.xlabel("Number of customers")
    plt.ylabel(column.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / filename, dpi=150)
    plt.close()


def save_subscription_by_category(
    data: pd.DataFrame,
    column: str,
    title: str,
    filename: str,
) -> None:
    counts = (
        data.groupby([column, "y"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    plt.figure(figsize=(12, 7))
    sns.barplot(data=counts, x="count", y=column, hue="y")
    plt.title(title)
    plt.xlabel("Number of customers")
    plt.ylabel(column.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / filename, dpi=150)
    plt.close()


def write_reports(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    duplicate_count: int,
) -> dict:
    data_types = {column: str(dtype) for column, dtype in original.dtypes.items()}
    categorical_columns = [
        column
        for column in original.columns
        if not pd.api.types.is_numeric_dtype(original[column])
    ]

    report = {
        "dataset_shape_original": list(original.shape),
        "dataset_shape_after_duplicate_removal": list(cleaned.shape),
        "column_names": original.columns.tolist(),
        "data_types": data_types,
        "missing_values_original": {
            column: int(count)
            for column, count in original.isna().sum().items()
        },
        "duplicate_rows_original": duplicate_count,
        "duplicate_policy": (
            "Exact duplicate rows are reported but the original CSV is not changed. "
            "Training and EDA graphs use copies with exact duplicates removed, "
            "keeping the first occurrence."
        ),
        "unknown_strategy": (
            "The text value 'unknown' is preserved as a category. It is not "
            "automatically converted to NaN because this dataset commonly uses "
            "'unknown' to indicate that the category was not recorded."
        ),
        "target_distribution_original": {
            str(key): int(value)
            for key, value in original["y"].value_counts().sort_index().items()
        },
        "unique_categorical_values": {
            column: sorted(original[column].dropna().astype(str).unique().tolist())
            for column in categorical_columns
        },
        "descriptive_statistics_original": json.loads(
            original.describe(include="all").to_json(date_format="iso")
        ),
    }

    (OUTPUT_DIR / "data_quality_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    target_counts = report["target_distribution_original"]
    missing_total = sum(report["missing_values_original"].values())
    type_lines = "\n".join(
        f"- {column}: {dtype}" for column, dtype in data_types.items()
    )
    missing_lines = "\n".join(
        f"- {column}: {count}"
        for column, count in report["missing_values_original"].items()
    )
    target_lines = "\n".join(
        f"- {value}: {count}"
        for value, count in target_counts.items()
    )
    dataset_report = [
        "Bank Marketing Dataset Information Report",
        "========================================",
        f"Dataset path: {DEFAULT_DATASET_PATH}",
        "Separator: semicolon (;)",
        f"Shape: {original.shape[0]:,} rows and {original.shape[1]} columns",
        "",
        "Data types:",
        type_lines,
        "",
        "Missing values:",
        missing_lines,
        f"- Total missing values: {missing_total}",
        "",
        f"Duplicate rows: {duplicate_count:,}",
        f"Unique rows after exact duplicate removal: {cleaned.shape[0]:,}",
        "",
        "Target variable (y):",
        target_lines,
    ]
    (OUTPUT_DIR / "dataset_information_report.txt").write_text(
        "\n".join(dataset_report) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Bank Marketing Data Quality and EDA Summary",
        "",
        f"- Original shape: {original.shape[0]:,} rows and {original.shape[1]} columns.",
        f"- Shape after duplicate removal: {cleaned.shape[0]:,} rows.",
        f"- Missing values: {missing_total:,}.",
        f"- Duplicate rows found: {duplicate_count:,}.",
        f"- Target distribution: {target_counts}.",
        "",
        "## Duplicate policy",
        "",
        "The original CSV is not changed. Exact duplicate rows are removed from "
        "copies used for training and EDA, keeping the first occurrence.",
        "",
        "## Unknown-value strategy",
        "",
        "'unknown' is kept as its own categorical value. It is not silently "
        "treated as missing, because that can mean the source did not record the "
        "category rather than that the answer is genuinely unavailable.",
        "",
        "## Important observations",
        "",
        "- The subscription target is uneven: 'no' records are much more common "
        "than 'yes' records.",
        "- Exact duplicate rows should be removed consistently so they do not "
        "receive extra influence.",
    ]

    if "age" in cleaned.columns:
        lines.append(
            f"- Average age in the duplicate-cleaned data is "
            f"{cleaned['age'].mean():.1f} years."
        )
    if "job" in cleaned.columns:
        top_job = cleaned["job"].astype(str).value_counts().index[0]
        top_job_count = int(cleaned["job"].astype(str).value_counts().iloc[0])
        lines.append(
            f"- The most common job category is '{top_job}' "
            f"({top_job_count:,} customers)."
        )
    yes_rate = (
        (cleaned["y"].astype(str).str.lower() == "yes").mean()
        if "y" in cleaned.columns
        else 0
    )
    lines.append(
        f"- In the duplicate-cleaned data, about {yes_rate:.1%} of customers "
        "have a 'yes' subscription outcome."
    )
    if "job" in cleaned.columns:
        job_rates = cleaned.assign(
            subscribed=cleaned["y"].astype(str).str.lower().eq("yes")
        ).groupby("job", observed=False)["subscribed"].mean()
        notable_job = job_rates.dropna().idxmax()
        lines.append(
            f"- Among job categories with a meaningful number of records, "
            f"'{notable_job}' has the highest subscription rate "
            f"({job_rates.loc[notable_job]:.1%})."
        )
    if "poutcome" in cleaned.columns:
        campaign_rates = cleaned.assign(
            subscribed=cleaned["y"].astype(str).str.lower().eq("yes")
        ).groupby("poutcome", observed=False)["subscribed"].mean()
        if "success" in campaign_rates:
            lines.append(
                "- A previous campaign outcome of 'success' is associated with "
                f"a much higher observed subscription rate "
                f"({campaign_rates['success']:.1%}). This is association, "
                "not proof that the previous outcome caused the result."
            )
    if "campaign" in cleaned.columns:
        campaign_medians = cleaned.groupby("y", observed=False)["campaign"].median()
        lines.append(
            "- The median number of campaign contacts is "
            f"{campaign_medians.get('no', 'N/A')} for 'no' and "
            f"{campaign_medians.get('yes', 'N/A')} for 'yes' in this dataset."
        )

    if "balance" not in original.columns:
        lines.extend(
            [
                "",
                "## Balance distribution",
                "",
                "A balance distribution graph is not possible for this "
                "`bank-additional-full.csv` dataset because it has no `balance` "
                "column. No substitute or fake balance graph was created.",
            ]
        )

    (OUTPUT_DIR / "eda_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return report


def create_graphs(data: pd.DataFrame) -> None:
    # Target distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=data, x="y", hue="y", legend=False)
    plt.title("Subscription target distribution")
    plt.xlabel("Subscribed")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "target_distribution.png", dpi=150)
    plt.close()

    # Age distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(data=data, x="age", bins=30, kde=True)
    plt.title("Age distribution")
    plt.xlabel("Age")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "age_distribution.png", dpi=150)
    plt.close()

    save_count_plot(data, "job", "Job distribution", "job_distribution.png")
    save_count_plot(
        data,
        "education",
        "Education distribution",
        "education_distribution.png",
    )
    save_count_plot(
        data,
        "marital",
        "Marital status distribution",
        "marital_status_distribution.png",
    )

    save_subscription_by_category(
        data,
        "job",
        "Subscription outcome by job",
        "subscription_by_job.png",
    )
    save_subscription_by_category(
        data,
        "education",
        "Subscription outcome by education",
        "subscription_by_education.png",
    )
    save_subscription_by_category(
        data,
        "marital",
        "Subscription outcome by marital status",
        "subscription_by_marital_status.png",
    )

    # Correlation heatmap
    numeric = data.select_dtypes(include="number")
    if not numeric.empty:
        plt.figure(figsize=(14, 10))
        sns.heatmap(numeric.corr(), annot=False, cmap="coolwarm", center=0)
        plt.title("Correlation heatmap for numeric fields")
        plt.tight_layout()
        plt.savefig(GRAPH_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()

    # Campaign outcome analysis: previous outcome versus subscription.
    if "poutcome" in data.columns:
        save_subscription_by_category(
            data,
            "poutcome",
            "Subscription outcome by previous campaign outcome",
            "campaign_outcome_analysis.png",
        )

    # Campaign call count, separated by subscription answer.
    if "campaign" in data.columns:
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=data, x="y", y="campaign", showfliers=False)
        plt.title("Campaign calls by subscription outcome")
        plt.xlabel("Subscribed")
        plt.ylabel("Number of contacts during campaign")
        plt.tight_layout()
        plt.savefig(GRAPH_DIR / "campaign_calls_by_subscription.png", dpi=150)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate bank marketing EDA reports.")
    parser.add_argument("--data", help="Optional path to bank-additional-full.csv.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        data_path = DEFAULT_DATASET_PATH
        if args.data:
            requested_path = Path(args.data).expanduser()
            data_path = (
                requested_path
                if requested_path.is_absolute()
                else PROJECT_DIR / requested_path
            )
        data_path = data_path.resolve()
        if not data_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {data_path}")

        original = clean_column_names(pd.read_csv(data_path, sep=";", low_memory=False))
        if "y" not in original.columns:
            raise ValueError("The dataset target column 'y' was not found.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        GRAPH_DIR.mkdir(parents=True, exist_ok=True)

        duplicate_count = int(original.duplicated().sum())
        cleaned = original.drop_duplicates(keep="first").copy()
        cleaned.to_csv(
            OUTPUT_DIR / "bank-additional-full-deduplicated.csv",
            sep=";",
            index=False,
        )

        write_reports(original, cleaned, duplicate_count)
        create_graphs(cleaned)
        print(f"Dataset: {data_path}")
        print(f"Original shape: {original.shape}")
        print(f"Duplicate rows: {duplicate_count}")
        print(f"Cleaned shape: {cleaned.shape}")
        print(f"Reports: {OUTPUT_DIR}")
        print(f"Graphs: {GRAPH_DIR}")
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
