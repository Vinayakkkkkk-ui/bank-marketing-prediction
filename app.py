from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "bank_marketing_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"
COMPARISON_PATH = PROJECT_DIR / "outputs" / "model_comparison.csv"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_comparison(path: str):
    return pd.read_csv(path)


def metric_label(name: str) -> str:
    labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "roc_auc": "ROC-AUC",
    }
    return labels.get(name, name.replace("_", " ").title())


def display_name(model_name: str) -> str:
    return {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
    }.get(model_name, model_name.replace("_", " ").title())


def render_metric_cards(metrics: dict) -> None:
    preferred = ("accuracy", "precision", "recall", "f1", "roc_auc")
    with st.container(horizontal=True):
        for name in preferred:
            if name not in metrics:
                continue
            st.metric(
                metric_label(name),
                f"{float(metrics[name]) * 100:.2f}%",
                border=True,
            )


st.set_page_config(
    page_title="Bank Marketing Subscription Prediction",
    page_icon=":material/account_balance:",
    layout="wide",
)

st.title("Bank Marketing subscription prediction", icon=":material/account_balance:")
st.caption("Customer likelihood analysis and model performance dashboard")

if not METADATA_PATH.exists():
    st.error("Model metadata is missing.")
    st.code("python Bank_Marketing_prediction.py")
    st.stop()

try:
    metadata = load_metadata()
except Exception as exc:
    st.error(f"Model metadata could not be read: {exc}")
    st.stop()

selected_model_file = metadata.get("selected_model_file")
selected_model_path = (
    PROJECT_DIR / "models" / selected_model_file
    if selected_model_file
    else MODEL_PATH
)
if not selected_model_path.exists():
    selected_model_path = MODEL_PATH
if not selected_model_path.exists():
    st.error("No trained model file was found.")
    st.stop()

try:
    model = load_model(str(selected_model_path))
except Exception as exc:
    st.error(f"The selected model could not be loaded: {exc}")
    st.stop()

with st.sidebar:
    st.header("Client details")
    st.caption("Enter information for a new customer.")

    input_values = {}
    categorical_columns = metadata.get("categorical_columns", [])
    numeric_columns = metadata.get("numeric_columns", [])
    categorical_options = metadata.get("categorical_options", {})

    for column in categorical_columns:
        options = categorical_options.get(column, [])
        if options:
            input_values[column] = st.selectbox(column, options=options)
        else:
            input_values[column] = st.text_input(column)

    numeric_medians = metadata.get("numeric_medians", {})
    for column in numeric_columns:
        median = float(numeric_medians.get(column, 0.0))
        input_values[column] = st.number_input(column, value=median, step=1.0)

    predict = st.button("Predict subscription", type="primary", width="stretch")

tabs = st.tabs(["Overview", "Model comparison", "EDA", "Prediction", "About"])

with tabs[0]:
    st.subheader("Selected model performance")
    render_metric_cards(metadata.get("metrics", {}))

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Selected model")
        st.write(f"**{display_name(metadata.get('model', 'Unknown'))}**")
        st.write(f"Dataset rows used: **{int(metadata.get('row_count', 0)):,}**")
        st.write(
            f"Training time: **{float(metadata.get('training_time_seconds', 0)):.4f} seconds**"
        )
        st.caption(
            "The selected model follows this criterion: highest F1-score, "
            "then ROC-AUC, then accuracy."
        )
    with right:
        st.subheader("Confusion matrix")
        matrix = metadata.get("confusion_matrix")
        if isinstance(matrix, list) and len(matrix) == 2:
            matrix_frame = pd.DataFrame(
                matrix,
                index=["Actual No", "Actual Yes"],
                columns=["Predicted No", "Predicted Yes"],
            )
            st.dataframe(matrix_frame, width="stretch", alt="Confusion matrix for the selected model")
        else:
            st.info("Confusion matrix is not available in model metadata.")

with tabs[1]:
    st.subheader("Model comparison")
    if not COMPARISON_PATH.exists():
        st.warning("Model comparison data was not found.")
    else:
        try:
            comparison = load_comparison(str(COMPARISON_PATH))
            display_comparison = comparison.copy()
            display_comparison["model"] = display_comparison["model"].map(display_name)
            percentage_columns = ["accuracy", "precision", "recall", "f1", "roc_auc"]
            for column in percentage_columns:
                if column in display_comparison:
                    display_comparison[column] = display_comparison[column].map(
                        lambda value: f"{float(value) * 100:.2f}%"
                    )
            if "training_time_seconds" in display_comparison:
                display_comparison["training_time_seconds"] = display_comparison[
                    "training_time_seconds"
                ].map(lambda value: f"{float(value):.4f}")
            st.dataframe(display_comparison, width="stretch", alt="Performance comparison for three bank marketing models")

            chart_data = comparison[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].copy()
            chart_data["model"] = chart_data["model"].map(display_name)
            chart_data = chart_data.set_index("model")
            st.bar_chart(chart_data)
        except Exception as exc:
            st.warning(f"Model comparison could not be loaded: {exc}")

with tabs[2]:
    st.subheader("Exploratory data analysis")
    graph_names = [
        "target_distribution.png",
        "age_distribution.png",
        "job_distribution.png",
        "education_distribution.png",
        "marital_status_distribution.png",
        "subscription_by_job.png",
        "subscription_by_education.png",
        "subscription_by_marital_status.png",
        "correlation_heatmap.png",
        "campaign_outcome_analysis.png",
    ]
    available_graphs = [name for name in graph_names if (GRAPH_DIR / name).exists()]
    if not available_graphs:
        st.info("No EDA graph files are available.")
    else:
        for index in range(0, len(available_graphs), 2):
            columns = st.columns(2)
            for column, name in zip(columns, available_graphs[index:index + 2]):
                column.image(
                    str(GRAPH_DIR / name),
                    caption=name.replace("_", " ").title(),
                    alt=name.replace("_", " ").replace(".png", ""),
                )

with tabs[3]:
    st.subheader("Customer prediction")
    if predict:
        try:
            feature_columns = metadata.get("feature_columns", [])
            input_frame = pd.DataFrame([input_values], columns=feature_columns)
            probability = float(model.predict_proba(input_frame)[0][1])
            likely = probability >= 0.5

            result_column, gauge_column = st.columns([1.3, 1])
            with result_column:
                if likely:
                    st.success("Prediction: Likely to subscribe")
                else:
                    st.warning("Prediction: Unlikely to subscribe")
                st.metric("Subscription probability", f"{probability * 100:.2f}%")
            with gauge_column:
                st.write("Subscription probability")
                st.progress(min(max(probability, 0.0), 1.0))
                st.caption(f"{probability * 100:.2f}% probability")
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")
    else:
        st.info("Complete the customer details in the sidebar, then select **Predict subscription**.")

with tabs[4]:
    st.subheader("About project")
    st.markdown(
        """
### Objective
This project predicts whether a bank customer is likely to subscribe to a term deposit.
It supports a data-informed marketing workflow while not replacing professional judgment.

### Dataset
The project uses the UCI Bank Marketing `bank-additional-full.csv` dataset. Exact duplicate
rows are removed for training and evaluation. The original CSV is not overwritten.

### Algorithms
The dashboard uses one of three evaluated models:

- Logistic Regression
- Decision Tree
- Random Forest

The best model is chosen using F1-score first, then ROC-AUC, then accuracy.

### Preprocessing
Categorical features are imputed with their most frequent value and one-hot encoded.
Numeric features are median-imputed and standardized. Unknown values remain separate
categorical values rather than being silently converted to missing values.

### Evaluation
Models use the same deduplicated data, identical stratified 80:20 split
(`random_state=42`), balanced class weights and test-set evaluation.
`duration` is excluded because it is known only after a marketing call ends.
        """
    )
