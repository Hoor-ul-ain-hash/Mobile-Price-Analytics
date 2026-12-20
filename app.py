
import streamlit as st
import pandas as pd
import joblib
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# PROJECT FILES
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Add project folder to Python path
sys.path.insert(0, BASE_DIR)

# Import prediction function
from core.prediction import predict_csv_prices

# Load updated trained model
model_path = os.path.join(BASE_DIR, "smartphone_price_model(2).pkl")
model = joblib.load(model_path)

# Load original dataset
dataset_path = os.path.join(
    BASE_DIR, "data", "smartphones_data.csv")
original_data = pd.read_csv(dataset_path)


# =====================================
# PREPARE ORIGINAL DATASET
# =====================================

# Add refresh rate missing indicator
if "refresh_rate_missing" not in original_data.columns:
    original_data["refresh_rate_missing"] = (
        original_data["refresh_rate(hz)"].isna().astype(int)
    )

# Add total camera count
if "total_camera_count" not in original_data.columns:
    original_data["total_camera_count"] = (
        pd.to_numeric(original_data["Num_Rear_Cameras"], errors="coerce")
        + pd.to_numeric(original_data["num_front_camera"], errors="coerce")
    )

# Add total camera megapixels
if "total_camera_mp" not in original_data.columns:
    original_data["total_camera_mp"] = (
        pd.to_numeric(original_data["primery_rear_camera"], errors="coerce")
        + pd.to_numeric(original_data["primery_front_camera"], errors="coerce")
    )

# Get model input columns AFTER feature engineering
expected_columns = list(model.feature_names_in_)


# =====================================
# APPLICATION TITLE
# =====================================

st.title("📱 Smartphone Price Predictor 💜")

st.write(
    "✨ Predict smartphone prices easily using their specifications!"
)


# =====================================
# CUSTOM DARK PURPLE THEME
# =====================================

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


# =====================================
# SMARTPHONE IMAGE BANNER
# =====================================

banner_path = os.path.join(
    BASE_DIR,
    "Smartphone Price Predictor Banner.png"
)

if os.path.exists(banner_path):

    st.image(
        banner_path,
        use_container_width=True
    )

else:

    st.warning(
        "Smartphone banner not found. "
        "Please add Smartphone Price Predictor Banner.png "
        "to your project folder."
    )


# =====================================
# MANUAL PRICE PREDICTION
# =====================================

st.header("🔍 Predict Price Manually")

st.write(
    "⚙️ Enter smartphone specifications to predict its estimated price."
)

with st.form("manual_prediction_form"):

    manual_data = {}

    for col in expected_columns:

        # Refresh rate missing indicator
        if col == "refresh_rate_missing":

            manual_data[col] = st.selectbox(
                "Refresh Rate Missing",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

        # Numeric columns
        elif pd.api.types.is_numeric_dtype(original_data[col]):

            median_value = original_data[col].median()

            default_value = (
                float(median_value)
                if pd.notna(median_value)
                else 0.0
            )

            manual_data[col] = st.number_input(
                col,
                value=default_value
            )

        # Categorical columns
        else:

            options = original_data[col].dropna().unique().tolist()

            if len(options) > 0:

                manual_data[col] = st.selectbox(
                    col,
                    options
                )

            else:

                manual_data[col] = st.text_input(col)

    submit_manual = st.form_submit_button(
        "✨ Predict Price"
    )


# =====================================
# SHOW MANUAL PREDICTION
# =====================================

if submit_manual:

    try:

        input_data = pd.DataFrame(
            [manual_data],
            columns=expected_columns
        )

        predicted_price = predict_csv_prices(
            model,
            input_data
        )

        # Estimated price card
        st.markdown(f"""
        <div style="
            background: linear-gradient(90deg, #7928ca, #a855f7);
            padding: 22px;
            border-radius: 15px;
            text-align: center;
            margin: 15px 0;
            box-shadow: 0 0 18px rgba(168, 85, 247, 0.5);
        ">
            <h3 style="
                color: #ffffff !important;
                margin: 0;
                font-size: 22px;
            ">
                💰 Estimated Smartphone Price
            </h3>
            <h1 style="
                color: #ffffff !important;
                font-size: 36px;
                margin: 8px 0 0 0;
                font-weight: bold;
            ">
                {predicted_price[0]:,.2f}
            </h1>
        </div>
        """, unsafe_allow_html=True)

        # =================================
        # PRICE ANALYSIS GRAPHS
        # =================================

        st.subheader("📊 Price Analysis")

        # Average price by brand
        fig, ax = plt.subplots()

        avg_price = (
            original_data.groupby("brand_name")["Price"]
            .mean()
            .sort_values()
        )

        avg_price.plot(kind="bar", ax=ax)

        ax.set_title("🏷️ Average Price by Brand")
        ax.set_xlabel("Brand")
        ax.set_ylabel("Average Price")

        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # RAM vs Price
        fig, ax = plt.subplots()

        sns.scatterplot(
            data=original_data,
            x="RAM",
            y="Price",
            ax=ax
        )

        ax.set_title("🚀 RAM vs Price")

        st.pyplot(fig)
        plt.close(fig)

        # Storage vs Price
        fig, ax = plt.subplots()

        sns.scatterplot(
            data=original_data,
            x="storage",
            y="Price",
            ax=ax
        )

        ax.set_title("💾 Storage vs Price")

        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:

        st.error(f"Manual Prediction Error: {e}")


# =====================================
# CSV DATASET UPLOAD
# =====================================

st.header("📂 Upload Smartphone Dataset")

st.write(
    "📁 Upload a CSV file to predict prices for multiple smartphones."
)

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    user_data = pd.read_csv(uploaded_file)

    st.success("✅ CSV uploaded successfully!")

    st.subheader("👀 Dataset Preview")

    st.dataframe(user_data.head())

    if st.button("🚀 Predict Prices"):

        try:

            # Remove target and name columns if present
            input_data = user_data.drop(
                columns=["Price", "Name"],
                errors="ignore"
            ).copy()

            # =================================
            # ADD REFRESH RATE MISSING
            # =================================

            if "refresh_rate_missing" not in input_data.columns:

                if "refresh_rate(hz)" not in input_data.columns:
                    st.error("Missing column: refresh_rate(hz)")
                    st.stop()

                input_data["refresh_rate_missing"] = (
                    input_data["refresh_rate(hz)"]
                    .isna()
                    .astype(int)
                )

            # =================================
            # ADD TOTAL CAMERA COUNT
            # =================================

            if "total_camera_count" not in input_data.columns:

                required_camera_columns = [
                    "Num_Rear_Cameras",
                    "num_front_camera"
                ]

                missing_camera_columns = [
                    col for col in required_camera_columns
                    if col not in input_data.columns
                ]

                if missing_camera_columns:
                    st.error(
                        f"Missing camera columns: {missing_camera_columns}"
                    )
                    st.stop()

                input_data["total_camera_count"] = (
                    pd.to_numeric(
                        input_data["Num_Rear_Cameras"],
                        errors="coerce"
                    )
                    +
                    pd.to_numeric(
                        input_data["num_front_camera"],
                        errors="coerce"
                    )
                )

            # =================================
            # ADD TOTAL CAMERA MEGAPIXELS
            # =================================

            if "total_camera_mp" not in input_data.columns:

                required_mp_columns = [
                    "primery_rear_camera",
                    "primery_front_camera"
                ]

                missing_mp_columns = [
                    col for col in required_mp_columns
                    if col not in input_data.columns
                ]

                if missing_mp_columns:
                    st.error(
                        f"Missing camera megapixel columns: {missing_mp_columns}"
                    )
                    st.stop()

                input_data["total_camera_mp"] = (
                    pd.to_numeric(
                        input_data["primery_rear_camera"],
                        errors="coerce"
                    )
                    +
                    pd.to_numeric(
                        input_data["primery_front_camera"],
                        errors="coerce"
                    )
                )

            # =================================
            # CHECK MISSING MODEL COLUMNS
            # =================================

            missing_columns = [
                col for col in expected_columns
                if col not in input_data.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing columns: {missing_columns}"
                )

            else:

                # Arrange columns in correct model order
                input_data = input_data[expected_columns]

                # Predict prices
                predictions = predict_csv_prices(
                    model,
                    input_data
                )

                # Add predictions to uploaded dataset
                result = user_data.copy()

                result["Predicted Price"] = predictions

                st.success(
                    "🎉 Predictions generated successfully!"
                )

                st.subheader("🎯 Prediction Results")

                st.dataframe(result)

                # =================================
                # PREDICTED PRICES GRAPH
                # =================================

                st.subheader("📈 Predicted Prices Graph")

                fig, ax = plt.subplots()

                ax.bar(
                    range(len(predictions)),
                    predictions
                )

                ax.set_xlabel("Smartphone Row")
                ax.set_ylabel("Predicted Price")
                ax.set_title("📱 Predicted Smartphone Prices")

                st.pyplot(fig)
                plt.close(fig)

                # =================================
                # DOWNLOAD PREDICTIONS
                # =================================

                csv = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=csv,
                    file_name="mobile_price_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:

            st.error(
                f"Prediction Error: {e}"
            )
