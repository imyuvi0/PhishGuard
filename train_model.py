
import pandas as pd
import numpy as np
import joblib
import os
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from feature_extraction import extract_url_features


# STEP 1: Load original dataset
print("Loading dataset...")

df = pd.read_csv("data/phishing_dataset.csv")

# Find original URL and target columns
url_column = next(
    (c for c in ["URL", "url"] if c in df.columns),
    None
)

label_column = next(
    (c for c in ["label", "Label"] if c in df.columns),
    None
)

if url_column is None or label_column is None:
    raise ValueError(
        f"Could not find URL and label columns. "
        f"Available columns: {df.columns.tolist()}"
    )

# Remove missing and duplicate URLs
df = df[[url_column, label_column]].dropna()
df = df.drop_duplicates(subset=[url_column])

# Keep only binary labels
df = df[df[label_column].isin([0, 1])].copy()

print("Dataset records:", len(df))
print("\nLabel distribution:")
print(df[label_column].value_counts())


# STEP 2: Extract features from original URLs
print("\nExtracting URL features...")

start_time = time.time()

X = np.array([
    extract_url_features(str(url))
    for url in df[url_column]
], dtype=float)

y = df[label_column].astype(int).to_numpy()

print("Feature extraction completed!")
print("Feature matrix shape:", X.shape)
print("Time taken:", round(time.time() - start_time, 2), "seconds")


# STEP 3: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# STEP 4: Create Random Forest model
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")


# STEP 5: Evaluate the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# STEP 6: Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/phishing_model.pkl")

print("\nModel saved successfully!")
print("Location: models/phishing_model.pkl")


# STEP 7: Display feature importance
feature_names = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 10 IMPORTANT FEATURES ==========")
print(importance.head(10).to_string(index=False))
