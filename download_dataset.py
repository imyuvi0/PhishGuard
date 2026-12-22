
from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Create data folder if it does not exist
os.makedirs("data", exist_ok=True)

print("Downloading phishing URL dataset...")

# Fetch dataset from UCI
dataset = fetch_ucirepo(id=967)

# Get URL features and target labels
X = dataset.data.features
y = dataset.data.targets

# Combine features and labels
df = pd.concat([X, y], axis=1)

# Save dataset as CSV
df.to_csv("data/phishing_dataset.csv", index=False)

print("\nDataset downloaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nAvailable columns:")
print(df.columns.tolist())
