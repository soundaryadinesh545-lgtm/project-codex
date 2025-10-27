import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing # Using California for a modern example
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# 1. Load the dataset (Using California Housing as Boston is deprecated in newer sklearn)
housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

# 2. Explore data distributions (briefly, usually done visually/with describe)
# print(X.describe())

# 3. Handle data and preprocess (Normalization/Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Train a regression model (Linear Regression)
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate predictions
y_pred = model.predict(X_test)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse) # Root Mean Squared Error
r2 = r2_score(y_test, y_pred)

print("--- House Price Prediction Results (California Housing) ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R²): {r2:.4f}")