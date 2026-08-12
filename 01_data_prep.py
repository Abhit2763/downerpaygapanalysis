"""
Part 1.3 Data Analysis - Data Preparation
Dataset: WGEA Employer Gender Pay Gaps Spreadsheet (2024-25)
Task: Classify whether an employer's average total remuneration GPG
      falls within the target range (-5% to +5%) or outside it.
"""
import pandas as pd
import numpy as np

# Load the employer-level sheet (header is on row index 3)
df = pd.read_excel(
    "Employer-Gender-Pay-Gaps-Spreadsheet.xlsx",
    sheet_name="2. Employers ",
    header=3,
)

# Columns we'll use
feature_cols = [
    "Sector",
    "Industry (ANZSIC Division)",
    "Employer size range   (# employees)",
    "Total workforce % women",
    "Upper quartile % women",
    "Upper-middle quartile % women",
    "Lower-middle quartile % women",
    "Lower quartile % women",
]
target_col = "Average total remuneration GPG (%)"

data = df[feature_cols + [target_col]].copy()

# Drop rows with missing target or features
data = data.dropna()
print(f"Rows after dropping missing values: {len(data)}")

# Create binary target: 1 = within target range (-5% to +5%), 0 = outside
data["in_target_range"] = data[target_col].between(-0.05, 0.05).astype(int)
print(data["in_target_range"].value_counts(normalize=True))

# One-hot encode categorical features
categorical_cols = ["Sector", "Industry (ANZSIC Division)", "Employer size range   (# employees)"]
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# Final feature matrix and target
X = data_encoded.drop(columns=[target_col, "in_target_range"])
y = data_encoded["in_target_range"]

print(f"\nFinal feature matrix shape: {X.shape}")
print(f"Feature columns: {list(X.columns)[:10]}... ({len(X.columns)} total)")

# Save prepared data for the next script
X.to_csv("X_features.csv", index=False)
y.to_csv("y_target.csv", index=False)
print("\nSaved X_features.csv and y_target.csv")
