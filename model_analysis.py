
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load trained model
model = joblib.load("models/phishing_model.pkl")

# Feature names in the exact training order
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

# Extract feature importance
importance = model.feature_importances_

# Create DataFrame
df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort from highest to lowest
df = df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========\n")

print(df.to_string(index=False))

# Plot top 10 features
top_features = df.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("URL Features")
plt.title("PhishGuard 2.0 - Top 10 Important ML Features")

plt.tight_layout()

os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/feature_importance.png",
    dpi=300
)

plt.show()

print("\nGraph saved at results/feature_importance.png")
