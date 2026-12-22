
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from feature_extraction import extract_url_features

# Load dataset
df = pd.read_csv("data/phishing_dataset.csv")

# Get original URL and label
df = df[["URL", "label"]].dropna()
df = df.drop_duplicates(subset=["URL"])

# Extract all 18 URL features
X = np.array([
    extract_url_features(str(url))
    for url in df["URL"]
], dtype=float)

y = df["label"].astype(int).to_numpy()

# Remove the last feature: IsHTTPS
X = X[:, :-1]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("Training model without IsHTTPS...")

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nAccuracy without HTTPS:")
print(round(accuracy_score(y_test, predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Phishing", "Legitimate"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nExperiment completed!")
