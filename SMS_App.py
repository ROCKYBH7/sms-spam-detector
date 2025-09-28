# Load necessary libraries
#  
import streamlit as st
import pandas as pd
import re, string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# 📌 Load & preprocess dataset

@st.cache_data
def load_data():
    data = pd.read_csv(r"C:\DataSets\SMSSpamCollection", sep="\t", names=["label", "message"])
    data["label_num"] = data["label"].map({"ham": 0, "spam": 1})
    return data

# Clean text function
data = load_data()
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["clean_message"] = data["message"].apply(clean_text)

# 📌 Train model
# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    data["clean_message"], data["label_num"], test_size=0.2, random_state=42
)

# Vectorization and model training

tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Naive Bayes Classifier

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 📌 Streamlit UI

st.title("📱 Telecom Fraud Detection: SMS Spam Classifier")
st.write("Enter an SMS message below to check if it's **Spam 🚨** or **Ham ✅**.")

user_input = st.text_area("✉️ Enter SMS message:")

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message.")
    else:
        cleaned = clean_text(user_input)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        prob = model.predict_proba(vectorized)[0][prediction]

        if prediction == 1:
            st.error(f"🚨 Spam Detected! (Confidence: {prob:.2f})")
        else:
            st.success(f"✅ Legitimate Message (Confidence: {prob:.2f})")

# Footer
st.markdown("---")
st.caption("Built by Balaji R H | SMS Spam Collection Dataset")
