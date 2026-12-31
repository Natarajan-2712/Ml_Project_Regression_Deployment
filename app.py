from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn import metrics
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

DATA_FILE = Path(__file__).parent / "india_odi_linear_regression_data.csv"

st.set_page_config(page_title="India ODI Score Prediction")
st.title("India ODI Total Score Prediction")


@st.cache_resource(show_spinner="Training the models...")
def train_models():
    """Run the same steps as the notebook, once per app start."""
    data = pd.read_csv(DATA_FILE)
    data.columns = data.columns.str.lower()
    raw = data.drop(columns=["match_id", "total_score"])
    X = pd.get_dummies(raw, dtype=int)
    y = data["total_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        results.append({
            "Model": name,
            "Mean absolute error": metrics.mean_absolute_error(y_test, predicted),
            "Mean squared error": metrics.mean_squared_error(y_test, predicted),
            "R2 score": metrics.r2_score(y_test, predicted),
        })
    return models, pd.DataFrame(results), raw, list(X.columns)


if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE.name}. Add it next to app.py.")
    st.stop()

models, results, raw, model_columns = train_models()

st.subheader("Enter the match details")
model_name = st.selectbox("Model", list(models))

values = {}
columns = st.columns(2)
for i, feature in enumerate(raw.columns):
    box = columns[i % 2]
    label = feature.replace("_", " ").title()
    if pd.api.types.is_numeric_dtype(raw[feature]):
        values[feature] = box.number_input(
            label,
            min_value=int(raw[feature].min()),
            max_value=int(raw[feature].max()),
            value=int(raw[feature].median()),
        )
    else:
        values[feature] = box.selectbox(label, sorted(raw[feature].unique()))

if st.button("Predict Score", type="primary"):
    # Build the same dummy columns that were used for training
    row = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    row = row.reindex(columns=model_columns, fill_value=0)
    score = models[model_name].predict(row)[0]
    st.success(f"Predicted total score: {score:.0f}")

st.subheader("Model comparison")
st.dataframe(results.round(3), hide_index=True)
