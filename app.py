
import streamlit as st
import pandas as pd
import joblib

from core.cleaning import DataCleaner

st.set_page_config(
    page_title="Smartphone Price Predictor",
    page_icon="📱"
)

st.title("📱 Smartphone Price Predictor")
st.write("Enter smartphone specifications to estimate its price.")

# Load dataset and model
@st.cache_resource
def load_resources():
    df = pd.read_csv("data/smartphones_data.csv")

    cleaner = DataCleaner()
    cleaned_df = cleaner.clean_data(df)

    model = joblib.load("smartphone_price_model.pkl")

    return cleaned_df, model

try:
    cleaned_df, model = load_resources()

    feature_columns = [
        col for col in cleaned_df.columns
        if col not in ["Price", "Name"]
    ]

    st.subheader("Enter Smartphone Details")

    user_data = {}

    with st.form("prediction_form"):

        for col in feature_columns:

            if col == "refresh_rate_missing":
                user_data[col] = 0
                continue

            if pd.api.types.is_numeric_dtype(cleaned_df[col]):

                default = float(cleaned_df[col].median())

                user_data[col] = st.number_input(
                    col,
                    value=default
                )

            else:
                options = (
                    cleaned_df[col]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if not options:
                    options = ["Unknown"]

                user_data[col] = st.selectbox(
                    col,
                    options
                )

        submitted = st.form_submit_button("Predict Price")

    if submitted:

        input_df = pd.DataFrame(
            [user_data],
            columns=feature_columns
        )

        predicted_price = model.predict(input_df)[0]

        st.success(
            f"Estimated Smartphone Price: {predicted_price:,.2f}"
        )

except Exception as error:
    st.error(f"Application error: {error}")

