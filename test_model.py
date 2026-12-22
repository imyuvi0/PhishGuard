
import joblib

from feature_extraction import extract_url_features

# Load trained model
model = joblib.load("models/phishing_model.pkl")

# URLs for testing
test_urls = [
    "https://www.google.com",
    "https://www.wikipedia.org",
    "http://192.168.1.10/login",
    "http://secure-login-verify-account.xyz/signin?id=12345"
]

print("\n========== PHISHGUARD TESTING ==========")

for url in test_urls:

    # Extract numerical features
    features = extract_url_features(url)

    # Predict URL category
    prediction = model.predict([features])[0]

    # Get model probability
    probabilities = model.predict_proba([features])[0]

    phishing_probability = probabilities[
        list(model.classes_).index(0)
    ]

    print("\nURL:", url)

    if prediction == 0:
        print("Result: PHISHING")
    else:
        print("Result: LEGITIMATE")

    print(
        "Phishing probability:",
        round(phishing_probability * 100, 2),
        "%"
    )
