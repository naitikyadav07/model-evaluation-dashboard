from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report,
    accuracy_score, average_precision_score
)

st.set_page_config(page_title="Fraud Model Evaluation Dashboard", page_icon="📊", layout="wide")

DATA_PATH = Path("data/creditcard.csv")

@st.cache_data(show_spinner=False)
def load_data(path, uploaded_bytes=None):
    if uploaded_bytes is not None:
        import io
        return pd.read_csv(io.BytesIO(uploaded_bytes))
    return pd.read_csv(path)

@st.cache_resource(show_spinner="Training models and evaluating performance...")
def train_and_evaluate(df, test_size, random_state, rf_trees):
    if "Class" not in df.columns:
        raise ValueError("The dataset must contain a target column named 'Class'.")
    if df["Class"].nunique() != 2:
        raise ValueError("The Class column must contain exactly two classes: 0 and 1.")
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Class labels must be 0 (legitimate) and 1 (fraud).")
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) != X.shape[1]:
        raise ValueError("All feature columns must be numeric for this project.")
    X = X.replace([float("inf"), float("-inf")], pd.NA)
    X = X.fillna(X.median(numeric_only=True))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logistic = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=1500, solver="liblinear",
            random_state=random_state
        ))
    ])
    forest = RandomForestClassifier(
        n_estimators=rf_trees, class_weight="balanced_subsample",
        max_features="sqrt", min_samples_leaf=2,
        random_state=random_state, n_jobs=-1
    )
    models = {"Logistic Regression": logistic, "Random Forest": forest}
    output = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        output[name] = {
            "model": model, "pred": pred, "probability": probability,
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probability),
            "pr_auc": average_precision_score(y_test, probability),
            "accuracy": accuracy_score(y_test, pred),
            "matrix": confusion_matrix(y_test, pred, labels=[0, 1]),
            "report": classification_report(y_test, pred, zero_division=0)
        }
    return X_test, y_test, output, len(X), int(y.sum()), len(y) - int(y.sum())

st.title("📊 Model Evaluation Dashboard")
st.caption("Credit Card Fraud Detection | Imbalanced Classification | Model Card Comparison")
st.markdown("""
This dashboard compares **Logistic Regression** and **Random Forest** on a real-world,
highly imbalanced credit-card transaction dataset. The positive class (`1`) represents fraud.
""")

with st.sidebar:
    st.header("Dashboard settings")
    uploaded = st.file_uploader("Upload creditcard.csv (optional)", type=["csv"])
    test_size = st.slider("Test set proportion", 0.10, 0.40, 0.20, 0.05)
    rf_trees = st.select_slider("Random Forest trees", options=[50, 100, 150, 200], value=100)
    random_state = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
    st.caption("Class weighting is applied during training. The test set keeps the original class distribution.")

try:
    if uploaded is not None:
        df = load_data(None, uploaded.getvalue())
        data_source = "Uploaded CSV"
    elif DATA_PATH.exists():
        df = load_data(DATA_PATH)
        data_source = "data/creditcard.csv"
    else:
        st.warning("Dataset not found. Download the real dataset and place `creditcard.csv` inside the `data` folder, or upload it using the sidebar.")
        st.markdown("""
        **Dataset source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

        After downloading, extract `creditcard.csv` into the project's `data/` folder.
        """)
        st.stop()

    if "Class" not in df.columns:
        st.error("CSV must contain a target column named `Class`.")
        st.stop()

    st.subheader("1. Dataset overview")
    total = len(df)
    fraud_count = int((df["Class"] == 1).sum())
    legitimate_count = int((df["Class"] == 0).sum())
    fraud_rate = fraud_count / total * 100 if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total transactions", f"{total:,}")
    c2.metric("Legitimate", f"{legitimate_count:,}")
    c3.metric("Fraudulent", f"{fraud_count:,}")
    c4.metric("Fraud percentage", f"{fraud_rate:.3f}%")
    st.caption(f"Data source: {data_source} · Features: {df.shape[1]-1} · Missing values: {int(df.isna().sum().sum()):,}")

    distribution = pd.DataFrame({
        "Transaction type": ["Legitimate (0)", "Fraudulent (1)"],
        "Count": [legitimate_count, fraud_count]
    })
    fig_dist = px.bar(distribution, x="Transaction type", y="Count", color="Transaction type",
                      title="Class distribution (imbalanced target)", text="Count")
    st.plotly_chart(fig_dist, use_container_width=True)

    if fraud_count < 2 or legitimate_count < 2:
        st.error("At least two examples of each class are required for a stratified train/test split.")
        st.stop()

    st.subheader("2. Model training and evaluation")
    X_test, y_test, results, n_rows, n_fraud, n_legit = train_and_evaluate(
        df, test_size, int(random_state), rf_trees
    )
    rows = []
    for name, result in results.items():
        rows.append({
            "Model": name, "Precision": result["precision"], "Recall": result["recall"],
            "F1-score": result["f1"], "ROC-AUC": result["roc_auc"],
            "PR-AUC": result["pr_auc"], "Accuracy": result["accuracy"]
        })
    metrics = pd.DataFrame(rows).set_index("Model")
    st.dataframe(metrics.style.format("{:.4f}"), use_container_width=True)

    st.subheader("3. Performance metric comparison")
    metric_choice = st.selectbox("Choose a metric to compare", ["Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"])
    metric_column = {"F1-score": "f1", "ROC-AUC": "roc_auc", "PR-AUC": "pr_auc",
                     "Precision": "precision", "Recall": "recall"}[metric_choice]
    metric_df = pd.DataFrame({"Model": list(results.keys()),
                              metric_choice: [results[k][metric_column] for k in results]})
    fig_metric = px.bar(metric_df, x="Model", y=metric_choice, color="Model",
                        range_y=[0, 1], text_auto=".4f", title=f"{metric_choice} by model")
    st.plotly_chart(fig_metric, use_container_width=True)

    st.subheader("4. Confusion matrices")
    cm_cols = st.columns(2)
    for col, (name, result) in zip(cm_cols, results.items()):
        cm = result["matrix"]
        cm_fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                           x=["Predicted legitimate", "Predicted fraud"],
                           y=["Actual legitimate", "Actual fraud"],
                           labels=dict(x="Prediction", y="Actual", color="Count"),
                           title=name)
        col.plotly_chart(cm_fig, use_container_width=True)
        tn, fp, fn, tp = cm.ravel()
        col.caption(f"TN: {tn:,} · FP: {fp:,} · FN: {fn:,} · TP: {tp:,}")

    st.subheader("5. ROC curve comparison")
    roc_fig = go.Figure()
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result["probability"])
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                     name=f"{name} (AUC = {result['roc_auc']:.4f})"))
    roc_fig.add_trace(go.Scatter(x=[0,  1], y=[0, 1], mode="lines",
                                 name="Random classifier", line=dict(dash="dash")))
    roc_fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          title="Receiver Operating Characteristic (ROC)", yaxis=dict(range=[0, 1.02]),
                          xaxis=dict(range=[0, 1]))
    st.plotly_chart(roc_fig, use_container_width=True)

    st.subheader("6. Model cards")
    for name, result in results.items():
        with st.expander(f"{name} — model card"):
            st.markdown(f"""
            **Model purpose:** Classify transactions as legitimate or potentially fraudulent.

            **Training approach:** Stratified train/test split; class weighting is used to reduce
            the effect of class imbalance. Logistic Regression uses standardized features.

            **Evaluation:** Precision **{result['precision']:.4f}** · Recall **{result['recall']:.4f}** ·
            F1 **{result['f1']:.4f}** · ROC-AUC **{result['roc_auc']:.4f}** ·
            PR-AUC **{result['pr_auc']:.4f}**

            **Limitations:** Results depend on the dataset, split, decision threshold and changing
            fraud patterns. Human review and monitoring are important before production use.
            """)

    st.subheader("7. Model selection analysis")
    recall_winner = max(results, key=lambda k: results[k]["recall"])
    precision_winner = max(results, key=lambda k: results[k]["precision"])
    f1_winner = max(results, key=lambda k: results[k]["f1"])
    auc_winner = max(results, key=lambda k: results[k]["roc_auc"])
    st.markdown(
        f"- Higher recall: **{recall_winner}** ({results[recall_winner]['recall']:.4f}).\n"
        f"- Higher precision: **{precision_winner}** ({results[precision_winner]['precision']:.4f}).\n"
        f"- Higher F1-score: **{f1_winner}** ({results[f1_winner]['f1']:.4f}).\n"
        f"- Higher ROC-AUC: **{auc_winner}** ({results[auc_winner]['roc_auc']:.4f})."
    )
    st.info(
        "For fraud screening, recall is often especially important because a false negative is a "
        "fraudulent transaction that is missed. However, very low precision can create many false "
        "alarms and inconvenience legitimate customers. Select the model according to the cost of "
        "missed fraud versus the cost of investigating false alerts. F1-score balances precision "
        "and recall; PR-AUC is also useful when the positive class is rare."
    )
    st.markdown("**Automatic recommendation:** " +
                f"Based on F1-score, **{f1_winner}** is the stronger balanced choice in this test. "
                "If the business prioritizes catching as much fraud as possible, compare recall and "
                "false negatives before making the final decision.")

    st.subheader("8. Download evaluation results")
    csv = metrics.to_csv().encode("utf-8")
    st.download_button("Download metrics as CSV", csv, "model_metrics.csv", "text/csv")
    report = ["MODEL EVALUATION REPORT", "Dataset: Credit Card Fraud Detection",
              f"Rows: {total}", f"Fraud cases: {fraud_count}", f"Legitimate cases: {legitimate_count}", "",
              metrics.to_string(), "", "Classification reports:"]
    for name, result in results.items():
        report += [f"\n{name}\n{result['report']}"]
    st.download_button("Download evaluation report", "\n".join(report),
                       "evaluation_report.txt", "text/plain")

except Exception as exc:
    st.error(f"Could not evaluate this dataset: {exc}")
    st.exception(exc)
