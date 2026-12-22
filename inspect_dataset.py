
import pandas as pd

# Load our downloaded dataset
df = pd.read_csv("data/phishing_dataset.csv")

# Display dataset information
print("\n========== DATASET INFORMATION ==========")

print("Shape:", df.shape)

print("\nAll column names:")
for column in df.columns:
    print(column)

# Display first five records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# Check target distribution
print("\n========== LABEL DISTRIBUTION ==========")
print(df["label"].value_counts())

# Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())