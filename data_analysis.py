
import pandas as pd
import numpy as np

print("====================================")
print("       DATA CLEANING & EDA")
print("====================================")

# Load Dataset
df = pd.read_csv("startup_data.csv")

# 1. First 5 Records
print("\n1. First 5 Records:")
print(df.head())

# 2. Dataset Shape
print("\n2. Dataset Shape:")
print(df.shape)

# 3. Column Names
print("\n3. Column Names:")
print(df.columns.tolist())

# 4. Data Types
print("\n4. Data Types:")
print(df.dtypes)

# 5. Missing Values
print("\n5. Missing Values:")
print(df.isnull().sum())

# 6. Duplicate Records
print("\n6. Duplicate Records:")
print(df.duplicated().sum())

# 7. Statistical Summary
print("\n7. Statistical Summary:")
print(df.describe())

# 8. State Wise Startup Count
print("\n8. State Wise Startup Count:")
print(df["State"].value_counts())

print("\nData Analysis Completed!")
