
# Import the three project classes
from core.loader import DatasetLoader
from core.cleaning import DataCleaner
from core.analysis import DataAnalyzer


# Create a class to manage the complete project workflow
class DataPipeline:

    # Initialize objects of the three classes
    def __init__(self):

        # Create loader object
        self.loader = DatasetLoader()

        # Create cleaner object
        self.cleaner = DataCleaner()

        # Create analyzer object
        self.analyzer = DataAnalyzer()

    # Define the complete data processing pipeline
    def run_pipeline(self, file_path):

        try:
            # Step 1: Load the original dataset
            df = self.loader.load_data(file_path)

            # Step 2: Clean the dataset
            cleaned_df = self.cleaner.clean_data(df)

            # Step 3: Calculate descriptive statistics
            statistics = self.analyzer.descriptive_statistics(
                cleaned_df
            )

            # Step 4: Perform correlation analysis
            correlation = self.analyzer.correlation_analysis(
                cleaned_df
            )

            # Step 5: Detect price outliers
            lower, upper, outliers = (
                self.analyzer.detect_outliers(cleaned_df)
            )

            # Display completion message
            print("Complete pipeline executed successfully!")

            # Return all important results
            return {
                "cleaned_data": cleaned_df,
                "statistics": statistics,
                "correlation": correlation,
                "lower_limit": lower,
                "upper_limit": upper,
                "outliers": outliers
            }

        except Exception as error:
            # Display pipeline errors
            print("Pipeline error:", error)
            raise
