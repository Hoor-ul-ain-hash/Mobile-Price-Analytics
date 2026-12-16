
# Import required libraries
import pandas as pd
import os

# Create DatasetLoader class
class DatasetLoader:

    # Function to load and validate dataset
    def load_data(self, file_path):

        try:
            # Check whether file exists
            if not os.path.exists(file_path):
                raise FileNotFoundError("Dataset file not found!")

            # Check CSV format
            if not file_path.lower().endswith(".csv"):
                raise ValueError("Only CSV files are allowed!")

            # Load dataset
            df = pd.read_csv(file_path)

            # Check if dataset is empty
            if df.empty:
                raise ValueError("Dataset is empty!")

            # Check required columns
            required_columns = ["Price", "brand_name", "RAM", "Battery_cap"]

            for col in required_columns:
                if col not in df.columns:
                    raise ValueError(f"Missing column: {col}")

            print("Dataset loaded successfully!")

            return df

        except Exception as error:
            print("Loading Error:", error)
            raise
