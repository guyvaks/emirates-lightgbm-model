import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Emirates Recommendation Predictor", layout="wide")

DEFAULT_DATA_PATH = "Emirates Airways Reviews.csv"
TARGET = "Recommended"
NUMERIC_FEATURES = [
    "Seating Comfort",
    "Staff Service",
    "Food Quality",
    "Entertainment",
    "WiFi",
    "Ground Service",
    "Value for Money",
]
CATEGORICAL_FEATURES = ["Travel Type", "Travel Class", "Status", "Aircraft"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file) if file is not None else pd.read_csv(DEFAULT_DATA_PATH)
    df = df.dropna(subset=[TARGET])
    df["target"] = (df[TARGET].str.strip().str.lower() == "yes").astype(int)
    return df


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer(transformers=[
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    model = LGBMClassifier(random_state=42)
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


@st.cache_data
def train_and_evaluate(df: pd.DataFrame) -> dict:
    X = df[ALL_FEATURES]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }
    cm = confusion_matrix(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "confusion_matrix": cm,
        "importance_df": importance_df,
        "roc": {"fpr": fpr, "tpr": tpr, "auc": roc_auc},
    }


st.title("Emirates Recommendation Predictor")

st.sidebar.header("Data")
uploaded_file = st.sidebar.file_uploader("Upload updated reviews CSV", type="csv")

df = load_data(uploaded_file)
results = train_and_evaluate(df)
pipeline = results["pipeline"]

st.caption(
    f"Dataset: {len(df):,} reviews | "
    f"Recommended: {df['target'].mean():.1%}"
)

# KPI row
metrics = results["metrics"]
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
kpi2.metric("Precision", f"{metrics['precision']:.1%}")
kpi3.metric("Recall", f"{metrics['recall']:.1%}")
kpi4.metric("F1 Score", f"{metrics['f1']:.1%}")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Confusion Matrix")
    cm = results["confusion_matrix"]
    cm_fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted: No", "Predicted: Yes"],
        y=["Actual: No", "Actual: Yes"],
        color_continuous_scale="Blues",
        aspect="auto",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

with col2:
    st.subheader("Feature Importance")
    importance_df = results["importance_df"].head(15).iloc[::-1]
    importance_fig = px.bar(
        importance_df, x="importance", y="feature", orientation="h"
    )
    st.plotly_chart(importance_fig, use_container_width=True)

with col3:
    st.subheader("ROC Curve")
    roc = results["roc"]
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(
        x=roc["fpr"], y=roc["tpr"], mode="lines",
        name=f"AUC = {roc['auc']:.2f}",
    ))
    roc_fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(dash="dash", color="gray"), name="Random",
    ))
    roc_fig.update_layout(
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate"
    )
    st.plotly_chart(roc_fig, use_container_width=True)

st.divider()

# Exploratory Data Analysis
st.subheader("Exploratory Data Analysis")

eda_col1, eda_col2 = st.columns(2)

with eda_col1:
    rate_by_class = (
        df.groupby("Travel Class")["target"].mean().sort_values(ascending=False)
    )
    rate_fig = px.bar(
        rate_by_class,
        x=rate_by_class.index,
        y=rate_by_class.values,
        labels={"x": "Travel Class", "y": "Recommendation Rate"},
        title="Recommendation Rate by Travel Class",
    )
    rate_fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(rate_fig, use_container_width=True)

with eda_col2:
    rate_by_type = (
        df.groupby("Travel Type")["target"].mean().sort_values(ascending=False)
    )
    rate_fig2 = px.bar(
        rate_by_type,
        x=rate_by_type.index,
        y=rate_by_type.values,
        labels={"x": "Travel Type", "y": "Recommendation Rate"},
        title="Recommendation Rate by Travel Type",
    )
    rate_fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(rate_fig2, use_container_width=True)

ratings_long = df.melt(
    id_vars=["target"],
    value_vars=NUMERIC_FEATURES,
    var_name="Rating Category",
    value_name="Score",
).dropna()
ratings_long["Recommended"] = ratings_long["target"].map({1: "Yes", 0: "No"})
ratings_fig = px.box(
    ratings_long,
    x="Rating Category",
    y="Score",
    color="Recommended",
    title="Rating Distributions by Recommendation",
)
st.plotly_chart(ratings_fig, use_container_width=True)

# Prediction Simulator
st.sidebar.divider()
st.sidebar.header("Prediction Simulator")

sim_inputs = {}
for col in NUMERIC_FEATURES:
    default_value = int(round(df[col].median()))
    sim_inputs[col] = st.sidebar.slider(col, 1, 5, default_value)

for col in CATEGORICAL_FEATURES:
    options = sorted(df[col].dropna().unique().tolist())
    sim_inputs[col] = st.sidebar.selectbox(col, options)

sim_df = pd.DataFrame([sim_inputs])[ALL_FEATURES]
probability = pipeline.predict_proba(sim_df)[0][1]

st.sidebar.divider()
st.sidebar.metric("Recommendation probability", f"{probability:.1%}")
st.sidebar.progress(float(probability))
