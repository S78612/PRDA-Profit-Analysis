
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 45)
print("       PRDA - 01 PROFIT ANALYSIS")
print("=" * 45)

# 1. Load Dataset
df = pd.read_csv("startup_data.csv", encoding="utf-8-sig")

# 2. Clean Column Names
df.columns = df.columns.astype(str).str.strip()

print("\nOriginal Columns:")
print([repr(c) for c in df.columns])

# 3. Automatically Identify Columns
def clean_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())

column_map = {clean_name(c): c for c in df.columns}

required = {
    "rd": "rdspend",
    "admin": "administration",
    "marketing": "marketingspend",
    "profit": "profit"
}

missing = [name for name in required.values() if name not in column_map]

if missing:
    print("\nRequired columns not found:", missing)
    print("Please check the original CSV headers.")
    raise SystemExit

# 4. Prepare Input and Output
X = df[
    [
        column_map["rdspend"],
        column_map["administration"],
        column_map["marketingspend"]
    ]
].copy()

X.columns = ["R&D_Spend", "Administration", "Marketing_Spend"]

y = df[column_map["profit"]]

# Convert to Numeric
X = X.apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(y, errors="coerce")

# Remove Missing Rows
data = pd.concat([X, y.rename("Profit")], axis=1).dropna()

X = data[["R&D_Spend", "Administration", "Marketing_Spend"]]
y = data["Profit"]

print("\nDataset Loaded Successfully!")
print("Total Records:", len(data))

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predict Test Data
y_pred = model.predict(X_test)

# 8. Model Evaluation
print("\nMODEL EVALUATION")
print("-" * 30)

print("R2 Score:", round(r2_score(y_test, y_pred), 4))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("MSE:", round(mean_squared_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

# 9. Regression Coefficients
print("\nREGRESSION COEFFICIENTS")
print("-" * 30)

for name, value in zip(X.columns, model.coef_):
    print(name, ":", round(value, 4))

print("Intercept:", round(model.intercept_, 2))

# 10. Assignment Predictions
new_data = pd.DataFrame([
    [21892.92, 81910.77, 164270.7],
    [23940.93, 96489.63, 137001.1]
], columns=X.columns)

predictions = model.predict(new_data)

print("\nASSIGNMENT PROFIT PREDICTIONS")
print("-" * 30)

for i, prediction in enumerate(predictions, 1):
    print(f"Record {i}: Rs. {prediction:.2f}")

# 11. Save Results
results = pd.DataFrame({
    "Actual Profit": y_test.values,
    "Predicted Profit": y_pred
})

results.to_csv("regression_results.csv", index=False)

print("\nRegression Results Saved Successfully!")
print("PROJECT STEP COMPLETED!")
