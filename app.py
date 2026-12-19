import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from prediction import predict_csv_prices

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained model
model_path = os.path.join(BASE_DIR, "smartphone_price_model (2).pkl")
model = joblib.load(model_path)

# Load original dataset
dataset_path = os.path.join(BASE_DIR, "smartphones_data.csv")
original_data = pd.read_csv(dataset_path)

# Application title
st.title("Smartphone Price Predictor")
st.write("Predict the estimated price of a smartphone using its specifications.")
# ==============================
# CUSTOM DARK PURPLE THEME
# ==============================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #10091f, #1c1033, #10091f);
    color: #ffffff;
}

h1, h2, h3 {
    color: #c4a1ff !important;
    font-weight: 700;
}

p, label, span {
    color: #eee6ff;
}

div[data-testid="stForm"] {
    background-color: #24163b;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #59358a;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #7928ca, #a855f7);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 24px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #9333ea, #c084fc);
    color: white;
    border: none;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background-color: #302047;
    color: white;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background-color: #24163b;
    padding: 20px;
    border-radius: 15px;
    border: 1px dashed #a855f7;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)



st.header("Predict Price Manually")
st.write("Enter smartphone specifications to predict its estimated price.")

expected_columns = model.feature_names_in_
# Check columns required by the model
missing_columns = [
    col for col in expected_columns
    if col not in original_data.columns
]

if missing_columns:
    st.error(f"These columns are missing from the dataset: {missing_columns}")
    st.stop()

with st.form("manual_prediction_form"):

    manual_data = {}

    for col in expected_columns:

        if pd.api.types.is_numeric_dtype(original_data[col]):

            default_value = float(original_data[col].median())

            manual_data[col] = st.number_input(
                col,
                value=default_value
            )

        else:
            options = original_data[col].dropna().unique().tolist()

            manual_data[col] = st.selectbox(
                col,
                options
            )

    submit_manual = st.form_submit_button("Predict Price")

if submit_manual:

    input_data = pd.DataFrame(
        [manual_data],
        columns=expected_columns
    )

    predicted_price = predict_csv_prices(model, input_data)

    st.success(
        f"Estimated Smartphone Price: {predicted_price[0]:,.2f}"
    )

    # Graphs after manual prediction
    st.subheader("Price Analysis")

    # Average price by brand
    fig, ax = plt.subplots()
    avg_price = original_data.groupby("brand_name")["Price"].mean().sort_values()
    avg_price.plot(kind="bar", ax=ax)
    ax.set_title("Average Price by Brand")
    st.pyplot(fig)
    plt.close(fig)

    # RAM vs Price
    fig, ax = plt.subplots()
    sns.scatterplot(data=original_data, x="RAM", y="Price", ax=ax)
    ax.set_title("RAM vs Price")
    st.pyplot(fig)
    plt.close(fig)

    # Storage vs Price
    fig, ax = plt.subplots()
    sns.scatterplot(data=original_data, x="storage", y="Price", ax=ax)
    ax.set_title("Storage vs Price")
    st.pyplot(fig)
    plt.close(fig)



st.header("Upload Smartphone Dataset")

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    user_data = pd.read_csv(uploaded_file)

    st.success("CSV uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(user_data.head())

    if st.button("Predict Prices"):

        try:
            # Remove target and name columns if present
            input_data = user_data.drop(
                columns=["Price", "Name"],
                errors="ignore"
            )

            # Get model input columns
            expected_columns = model.feature_names_in_

            # Check missing columns
            missing_columns = [
                col for col in expected_columns
                if col not in input_data.columns
            ]

            if missing_columns:
                st.error(f"Missing columns: {missing_columns}")

            else:
                # Arrange columns in correct order
                input_data = input_data[expected_columns]

                # Predict prices
                predictions = predict_csv_prices(model, input_data)

                # Add predictions to uploaded dataset
                result = user_data.copy()
                result["Predicted Price"] = predictions

                st.success("Predictions generated successfully!")

                st.subheader("Prediction Results")
                st.dataframe(result)

                # Predicted prices graph
                st.subheader("Predicted Prices Graph")

                fig, ax = plt.subplots()
                ax.bar(range(len(predictions)), predictions)
                ax.set_xlabel("Smartphone Row")
                ax.set_ylabel("Predicted Price")
                st.pyplot(fig)
                plt.close(fig)

                # Download prediction results
                csv = result.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Predictions CSV",
                    data=csv,
                    file_name="mobile_price_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Prediction Error: {e}")


