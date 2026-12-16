
# Import pandas for data cleaning
import pandas as pd


# Create a class for cleaning smartphone data
class DataCleaner:

    # Initialize the class
    def __init__(self):
        # Columns containing categorical missing values
        self.categorical_columns = [
            'has_fingerprints',
            'has_nfc',
            'has_5g'
        ]

    # Define a method to clean the dataset
    def clean_data(self, df):

        try:
            # Create a copy to protect the original dataset
            cleaned_df = df.copy()

            # Fill missing categorical values with Unknown
            for col in self.categorical_columns:
                cleaned_df[col] = cleaned_df[col].fillna('Unknown')

            # Fill missing num_core values with the median
            cleaned_df['num_core'] = cleaned_df['num_core'].fillna(
                cleaned_df['num_core'].median()
            )

            # Create an indicator for missing refresh rate values
            cleaned_df['refresh_rate_missing'] = (
                cleaned_df['refresh_rate(hz)'].isnull().astype(int)
            )

            # Fill missing refresh rate values with the median
            cleaned_df['refresh_rate(hz)'] = (
                cleaned_df['refresh_rate(hz)'].fillna(
                    cleaned_df['refresh_rate(hz)'].median()
                )
            )

            # Remove duplicate records
            cleaned_df = cleaned_df.drop_duplicates()

            # Display a success message
            print("Data cleaning completed successfully!")

            # Return the cleaned dataset
            return cleaned_df

        except Exception as error:
            # Display an error if cleaning fails
            print("Error during data cleaning:", error)
            raise
