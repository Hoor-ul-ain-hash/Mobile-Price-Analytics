
# Import pandas for data analysis
import pandas as pd

# Import NumPy for numerical calculations
import numpy as np


# Create a class for smartphone data analysis
class DataAnalyzer:

    # Initialize the class
    def __init__(self):
        print("DataAnalyzer object created.")

    # Calculate descriptive statistics
    def descriptive_statistics(self, df):

        # Calculate statistics for numerical columns
        statistics = df.describe()

        # Return the statistics
        return statistics

    # Calculate correlation between numerical columns
    def correlation_analysis(self, df):

        # Select only numerical columns
        numeric_df = df.select_dtypes(include=np.number)

        # Calculate the correlation matrix
        correlation = numeric_df.corr()

        # Return the correlation matrix
        return correlation

    # Detect price outliers using the IQR method
    def detect_outliers(self, df):

        # Calculate first quartile
        Q1 = df['Price'].quantile(0.25)

        # Calculate third quartile
        Q3 = df['Price'].quantile(0.75)

        # Calculate interquartile range
        IQR = Q3 - Q1

        # Calculate lower and upper limits
        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        # Select potential outliers
        outliers = df[
            (df['Price'] < lower_limit) |
            (df['Price'] > upper_limit)
        ]

        # Return all results
        return lower_limit, upper_limit, outliers
