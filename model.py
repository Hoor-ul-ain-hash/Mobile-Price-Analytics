
# Import required libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Create machine learning class
class SmartphonePriceModel:

    def train_model(self, df):

        # Separate input features and target column
        X = df.drop(columns=['Price', 'Name'])
        y = pd.to_numeric(df['Price'], errors='coerce')

        # Remove rows with missing target values
        valid_rows = y.notna()
        X = X.loc[valid_rows]
        y = y.loc[valid_rows]

        # Identify numerical and categorical columns
        numerical_columns = X.select_dtypes(include='number').columns
        categorical_columns = X.select_dtypes(exclude='number').columns

        # Prepare numerical data
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        # Prepare categorical data
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])

        # Combine preprocessing steps
        preprocessor = ColumnTransformer([
            ('num', numerical_pipeline, numerical_columns),
            ('cat', categorical_pipeline, categorical_columns)
        ])

        # Create machine learning pipeline
        model = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ))
        ])

        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train the model
        model.fit(X_train, y_train)

        # Make predictions
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, predictions)

        # Display results
        print("Model Training Completed!")
        print("Mean Absolute Error:", mae)
        print("Root Mean Squared Error:", rmse)
        print("R2 Score:", r2)

        return model, predictions, y_test
