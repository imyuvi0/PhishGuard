
import pandas as pd

# Load dataset
df = pd.read_csv("data/phishing_dataset.csv")

# Features available directly from URL text
url_features = [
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

# Check if selected columns exist
missing = [
    feature for feature in url_features
    if feature not in df.columns
]

if missing:
    print("Missing features:", missing)
else:
    print("All 18 URL features are available!")

    # Select features and target
    selected_df = df[url_features + ["label"]].copy()

    # Save cleaned dataset
    selected_df.to_csv(
        "data/url_features_dataset.csv",
        index=False
    )

    print("\nSelected dataset shape:", selected_df.shape)
    print("\nLabel distribution:")
    print(selected_df["label"].value_counts())

    print("\nFeature selection completed!")
