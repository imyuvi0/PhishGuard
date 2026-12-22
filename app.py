
import streamlit as st
import pandas as pd
import joblib
import sqlite3
import os
import re

from datetime import datetime
from urllib.parse import urlparse
from feature_extraction import extract_url_features


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PhishGuard 2.0",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.title {
    font-size: 36px;
    font-weight: bold;
    color: #172554;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: white;
    border: 1px solid #e2e8f0;
    margin-bottom: 15px;
}

.safe {
    color: #15803d;
    font-size: 28px;
    font-weight: bold;
}

.danger {
    color: #dc2626;
    font-size: 28px;
    font-weight: bold;
}

.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = "models/phishing_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found! Please run train_model.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)


# ==========================================
# DATABASE SETUP
# ==========================================

DB_PATH = "phishguard.db"


def initialize_database():

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT,
            prediction TEXT,
            phishing_probability REAL,
            risk_level TEXT,
            scan_time TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_scan(url, prediction, probability, risk):

    conn = sqlite3.connect(DB_PATH)

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO scan_history
        (url, prediction, phishing_probability, risk_level, scan_time)
        VALUES (?, ?, ?, ?, ?)
    """, (
        url,
        prediction,
        probability,
        risk,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query(
        "SELECT * FROM scan_history ORDER BY id DESC",
        conn
    )

    conn.close()

    return df


initialize_database()


# ==========================================
# URL VALIDATION
# ==========================================

def validate_url(url):

    url = url.strip()

    if not url:
        return False

    if " " in url:
        return False

    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url

    parsed = urlparse(url)

    if not parsed.hostname:
        return False

    return True


# ==========================================
# URL FEATURE NAMES
# ==========================================

FEATURE_NAMES = [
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


# ==========================================
# PHISHING DETECTION
# ==========================================

def scan_url(url):

    # Extract 18 features from URL.
    # extract_url_features returns a LIST.

    features = extract_url_features(url)

    if len(features) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features, "
            f"but received {len(features)}."
        )

    # IMPORTANT: Do not use features.values()
    # because features is already a list.

    feature_df = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    prediction = model.predict(feature_df)[0]

    probabilities = model.predict_proba(feature_df)[0]

    # Find probability corresponding to class 0 (Phishing).

    phishing_index = list(model.classes_).index(0)

    phishing_probability = probabilities[phishing_index] * 100

    if prediction == 0:
        result = "Phishing"
    else:
        result = "Legitimate"

    # Risk classification

    if phishing_probability >= 70:
        risk = "High"
    elif phishing_probability >= 30:
        risk = "Medium"
    else:
        risk = "Low"

    return result, phishing_probability, risk, features


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="title">🛡️ PhishGuard 2.0</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Real-Time Phishing URL Detector'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛡️ PhishGuard")

page = st.sidebar.radio(
    "Navigation",
    [
        "URL Scanner",
        "Dashboard",
        "Scan History",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "PhishGuard uses a trained Random Forest ML model "
    "to classify suspicious and legitimate URLs."
)


# ==========================================
# URL SCANNER
# ==========================================

if page == "URL Scanner":

    st.header("🔍 URL Security Scanner")

    st.write(
        "Enter a website URL below to check whether "
        "it is potentially phishing or legitimate."
    )

    url_input = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("🚀 Scan URL", use_container_width=True):

        if not url_input.strip():

            st.warning("Please enter a URL.")

        elif not validate_url(url_input):

            st.error("Invalid URL. Please enter a valid website URL.")

        else:

            try:

                with st.spinner("Analyzing URL using ML model..."):

                    result, probability, risk, features = scan_url(
                        url_input.strip()
                    )

                    save_scan(
                        url_input.strip(),
                        result,
                        probability,
                        risk
                    )

                st.divider()

                st.subheader("Scan Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Prediction", result)

                with col2:
                    st.metric(
                        "Phishing Probability",
                        f"{probability:.2f}%"
                    )

                with col3:
                    st.metric("Risk Level", risk)

                if result == "Phishing":

                    st.error(
                        "⚠️ WARNING: This URL has been classified "
                        "as potentially PHISHING."
                    )

                else:

                    st.success(
                        "✅ This URL has been classified as "
                        "LEGITIMATE by the ML model."
                    )

                st.progress(
                    min(max(int(probability), 0), 100),
                    text=f"Phishing probability: {probability:.2f}%"
                )

                st.caption(
                    "Model predictions are estimates, not guarantees. "
                    "A low phishing score does not prove that a website "
                    "is safe."
                )

                # Feature analysis

                st.divider()

                st.subheader("📊 URL Feature Analysis")

                feature_df = pd.DataFrame({
                    "Feature": FEATURE_NAMES,
                    "Extracted Value": features
                })

                st.dataframe(
                    feature_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Supporting risk indicators

                st.subheader("🔎 URL Risk Indicators")

                col1, col2 = st.columns(2)

                with col1:

                    st.write("**Domain Information**")

                    st.write(
                        "IP Address Used:",
                        "Yes" if features[2] == 1 else "No"
                    )

                    st.write(
                        "Number of Subdomains:",
                        features[4]
                    )

                    st.write(
                        "Domain Length:",
                        features[1]
                    )

                with col2:

                    st.write("**URL Characteristics**")

                    st.write(
                        "HTTPS Enabled:",
                        "Yes" if features[17] == 1 else "No"
                    )

                    st.write(
                        "Obfuscation Detected:",
                        "Yes" if features[5] == 1 else "No"
                    )

                    st.write(
                        "URL Length:",
                        features[0]
                    )

            except Exception as e:

                st.error(f"An error occurred during scanning: {e}")


# ==========================================
# DASHBOARD
# ==========================================

elif page == "Dashboard":

    st.header("📊 Security Dashboard")

    history = get_history()

    if history.empty:

        st.info(
            "No scan data available. Scan some URLs to see statistics."
        )

    else:

        total_scans = len(history)

        phishing_count = len(
            history[history["prediction"] == "Phishing"]
        )

        legitimate_count = len(
            history[history["prediction"] == "Legitimate"]
        )

        phishing_percentage = (
            phishing_count / total_scans
        ) * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Scans", total_scans)

        col2.metric("Phishing URLs", phishing_count)

        col3.metric("Legitimate URLs", legitimate_count)

        col4.metric(
            "Phishing Detection Rate",
            f"{phishing_percentage:.1f}%"
        )

        st.divider()

        st.subheader("📈 URL Classification Distribution")

        chart_data = pd.DataFrame({
            "Category": ["Phishing", "Legitimate"],
            "Count": [phishing_count, legitimate_count]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.subheader("🕒 Recent Scans")

        st.dataframe(
            history.head(10),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# SCAN HISTORY
# ==========================================

elif page == "Scan History":

    st.header("📜 URL Scan History")

    history = get_history()

    if history.empty:

        st.info("No scan history available yet.")

    else:

        st.write(f"Total records: {len(history)}")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        if st.button("🗑️ Clear Scan History"):

            conn = sqlite3.connect(DB_PATH)

            cursor = conn.cursor()

            cursor.execute("DELETE FROM scan_history")

            conn.commit()
            conn.close()

            st.success("Scan history cleared successfully.")

            st.rerun()


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.header("ℹ️ About PhishGuard 2.0")

    st.write("""
    **PhishGuard 2.0** is a machine-learning-based phishing URL
    detection system.

    Its purpose is to analyze URL characteristics and classify
    suspicious URLs as potentially phishing or legitimate.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - **Programming Language:** Python
    - **Machine Learning:** Random Forest Classifier
    - **Libraries:** Scikit-learn, Pandas, NumPy
    - **Frontend:** Streamlit
    - **Database:** SQLite
    - **Model Storage:** Joblib
    """)

    st.subheader("Machine Learning Features")

    st.write("""
    The model analyzes 18 URL-based features, including:

    - URL and domain length
    - IP address usage
    - Number of subdomains
    - URL obfuscation
    - Special character frequency
    - Digit and letter ratios
    - HTTPS usage
    """)

    st.subheader("Important Note")

    st.warning(
        "PhishGuard analyzes URL patterns only. It does not visit "
        "websites or verify their live content. Its predictions "
        "should not be treated as a guarantee of website safety."
    )
