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
# DATA VISUALIZATION
# ==============================

st.header("Smartphone Data Visualization")

# 1. Brand distribution
st.subheader("Smartphone Brand Distribution")

fig, ax = plt.subplots()
original_data["brand_name"].value_counts().plot(kind="bar", ax=ax)
ax.set_xlabel("Brand")
ax.set_ylabel("Number of Smartphones")
plt.xticks(rotation=45)
st.pyplot(fig)
plt.close(fig)

# 2. Average price by brand
st.subheader("Average Price by Brand")

avg_price = original_data.groupby("brand_name")["Price"].mean().sort_values()

fig, ax = plt.subplots()
avg_price.plot(kind="bar", ax=ax)
ax.set_xlabel("Brand")
ax.set_ylabel("Average Price")
plt.xticks(rotation=45)
st.pyplot(fig)
plt.close(fig)

# 3. RAM vs Price
st.subheader("RAM vs Price")

fig, ax = plt.subplots()
sns.scatterplot(data=original_data, x="RAM", y="Price", ax=ax)
ax.set_xlabel("RAM")
ax.set_ylabel("Price")
st.pyplot(fig)
plt.close(fig)

# 4. Storage vs Price
st.subheader("Storage vs Price")

fig, ax = plt.subplots()
sns.scatterplot(data=original_data, x="storage", y="Price", ax=ax)
ax.set_xlabel("Storage")
ax.set_ylabel("Price")
st.pyplot(fig)
plt.close(fig)

# 5. Correlation heatmap
st.subheader("Feature Correlation Heatmap")

numeric_data = original_data.select_dtypes(include="number")

fig, ax = plt.subplots(figsize=(12, 7))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)
plt.close(fig)

# ==============================
# CSV UPLOAD AND PREDICTION
# ==============================
# ==============================
# MANUAL SMARTPHONE PRICE PREDICTION
# ==============================

st.header("Predict Price Manually")
st.write("Enter smartphone specifications to predict its estimated price.")

expected_columns = model.feature_names_in_

st.write("Model Input Features:", list(expected_columns))
st.write("Dataset Columns:", list(original_data.columns))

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


