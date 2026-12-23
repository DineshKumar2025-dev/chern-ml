"""Streamlit interface for customer churn prediction."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
TRAINING_PATH = PROJECT_ROOT / "data" / "training.csv"
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charge",
    "data_usage_gb",
    "support_tickets_90d",
    "late_payments_12m",
]
CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "autopay_enabled",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"


@st.cache_resource
def load_model() -> tuple[Pipeline, dict[str, list[str]]]:
    """Train and cache the prediction pipeline using the project training data."""
    if not TRAINING_PATH.is_file():
        raise FileNotFoundError(f"Training data not found: {TRAINING_PATH}")

    training_data = pd.read_csv(TRAINING_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = sorted(set(required_columns) - set(training_data.columns))
    if missing_columns:
        raise ValueError(
            "Training data is missing required columns: "
            + ", ".join(missing_columns)
        )
    if training_data.empty:
        raise ValueError("Training data contains no customer rows.")
    if training_data[TARGET].isna().any():
        raise ValueError(f"Training target '{TARGET}' contains missing values.")

    features = training_data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        if features[column].isna().any() or not np.isfinite(features[column]).all():
            raise ValueError(f"Training feature '{column}' must contain finite numbers.")
    for column in CATEGORICAL_FEATURES:
        values = features[column].astype("string").str.strip()
        features[column] = values.mask(values.eq(""), pd.NA).astype(object)
        features[column] = features[column].where(features[column].notna(), np.nan)
        if features[column].notna().sum() == 0:
            raise ValueError(f"Training feature '{column}' contains no usable values.")

    labels = pd.to_numeric(training_data[TARGET], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"Training target '{TARGET}' must contain only 0 and 1.")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Training data must include both churn classes (0 and 1).")

    category_options = {
        column: sorted(features[column].dropna().unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(features, labels.astype(int))
    return model, category_options


def validate_customers(
    customers: pd.DataFrame, category_options: dict[str, list[str]]
) -> pd.DataFrame:
    """Return ordered model features or raise a helpful validation error."""
    if customers.empty:
        raise ValueError("The uploaded CSV contains no customer rows.")

    missing_columns = sorted(set(FEATURES) - set(customers.columns))
    if missing_columns:
        raise ValueError(
            "CSV is missing required feature columns: " + ", ".join(missing_columns)
        )

    features = customers[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        if features[column].isna().any() or not np.isfinite(features[column]).all():
            raise ValueError(
                f"'{column}' must contain finite numbers in every customer row."
            )

    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("string").str.strip()
        values = features[column].mask(features[column].eq(""), pd.NA)
        features[column] = values.astype(object)
        features[column] = features[column].where(features[column].notna(), np.nan)
        unknown_values = sorted(
            set(features[column].dropna().tolist()) - set(category_options[column])
        )
        if unknown_values:
            allowed = ", ".join(category_options[column])
            raise ValueError(
                f"Unsupported value(s) for '{column}': "
                f"{', '.join(unknown_values)}. Allowed values: {allowed}."
            )

    return features


def churn_recommendation(is_churn_risk: bool) -> str:
    if is_churn_risk:
        return (
            "Prioritize a proactive retention conversation. Ask about the customer's "
            "service concerns, then consider a relevant support or plan option."
        )
    return (
        "Continue the standard customer experience and monitor for changes in "
        "service issues, payment behavior, or contract status."
    )


def churn_probability(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    churn_class_index = list(model.classes_).index(1)
    return model.predict_proba(features)[:, churn_class_index]


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")
st.title("Customer Churn Prediction")
st.write(
    "Estimate churn risk from customer tenure, billing, usage, support, payment, "
    "contract, and autopay information. Predictions are model estimates, not "
    "guarantees of future customer behavior."
)

try:
    model, category_options = load_model()
except (FileNotFoundError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Could not prepare the churn model: {error}")
    st.stop()

single_tab, bulk_tab = st.tabs(["Single customer", "Bulk CSV"])

with single_tab:
    st.subheader("Customer details")
    with st.form("customer_form"):
        col1, col2 = st.columns(2)
        with col1:
            tenure_months = st.number_input(
                "Tenure (months)", min_value=0, step=1, value=12
            )
            monthly_charge = st.number_input(
                "Monthly charge ($)", min_value=0.0, step=5.0, value=75.0
            )
            data_usage_gb = st.number_input(
                "Data usage (GB/month)", min_value=0.0, step=1.0, value=30.0
            )
            contract_type = st.selectbox(
                "Contract type", category_options["contract_type"]
            )
        with col2:
            support_tickets_90d = st.number_input(
                "Support tickets (last 90 days)", min_value=0, step=1, value=1
            )
            late_payments_12m = st.number_input(
                "Late payments (last 12 months)", min_value=0, step=1, value=0
            )
            internet_service = st.selectbox(
                "Internet service", category_options["internet_service"]
            )
            autopay_enabled = st.selectbox(
                "Autopay enabled", category_options["autopay_enabled"]
            )
        predict_customer = st.form_submit_button("Predict churn")

    if predict_customer:
        customer = pd.DataFrame(
            [
                {
                    "tenure_months": tenure_months,
                    "monthly_charge": monthly_charge,
                    "data_usage_gb": data_usage_gb,
                    "support_tickets_90d": support_tickets_90d,
                    "late_payments_12m": late_payments_12m,
                    "contract_type": contract_type,
                    "internet_service": internet_service,
                    "autopay_enabled": autopay_enabled,
                }
            ]
        )
        prediction = int(model.predict(customer)[0])
        probability = float(churn_probability(model, customer)[0])
        if prediction == 1:
            st.error("Prediction: At risk of churn")
        else:
            st.success("Prediction: Not currently at high risk of churn")
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.info(churn_recommendation(prediction == 1))

with bulk_tab:
    st.subheader("Predict from a CSV")
    st.write(
        "Upload a CSV with the customer feature columns listed below. "
        "An expected label column is optional and will be preserved. Blank "
        "categorical cells are imputed using the training data."
    )
    st.code(", ".join(FEATURES))
    uploaded_file = st.file_uploader("Choose a customer CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            customers = pd.read_csv(uploaded_file)
            bulk_features = validate_customers(customers, category_options)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            st.error("The uploaded file could not be read as a valid CSV.")
        except ValueError as error:
            st.error(str(error))
        else:
            churn_predictions = model.predict(bulk_features).astype(int)
            probabilities = churn_probability(model, bulk_features)
            results = customers.copy()
            results["predicted_churn"] = churn_predictions
            results["churn_probability"] = probabilities

            at_risk_count = int(churn_predictions.sum())
            st.metric("Customers at risk", f"{at_risk_count} / {len(results)}")
            st.dataframe(results, width="stretch")
            st.download_button(
                "Download predictions",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )
