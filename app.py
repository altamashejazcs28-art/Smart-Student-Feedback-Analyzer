
import streamlit as st
import pandas as pd
import joblib
import re
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Smart Student Feedback Analyzer",
    page_icon="🎓",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# Initialize history
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("🎓 Smart Student Feedback Analyzer")
st.markdown(
    "### NLP-Based Student Feedback Sentiment Analysis System"
)
st.write(
    "Analyze student feedback using Natural Language Processing "
    "and Machine Learning."
)

st.divider()

# Feedback input
st.subheader("📝 Analyze Student Feedback")

feedback = st.text_area(
    "Enter student feedback:",
    placeholder="Example: The teachers are excellent and supportive..."
)

if st.button("Analyze Feedback", type="primary"):

    if feedback.strip():

        cleaned = preprocess_text(feedback)

        if not cleaned.strip():
            st.warning("Please enter meaningful English text.")
        else:
            transformed = vectorizer.transform([cleaned])

            prediction = model.predict(transformed)[0]

            probabilities = model.predict_proba(transformed)[0]
            confidence = max(probabilities) * 100

            st.subheader("Analysis Result")

            if prediction == "Positive":
                st.success("😊 Positive Feedback")

            elif prediction == "Negative":
                st.error("😞 Negative Feedback")

            else:
                st.info("😐 Neutral Feedback")

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            result = {
                "Feedback": feedback,
                "Sentiment": prediction,
                "Confidence": round(confidence, 2),
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

            st.session_state.history.append(result)

    else:
        st.warning("Please enter feedback first.")

# Dashboard
st.divider()
st.subheader("📊 Feedback Analytics Dashboard")

if st.session_state.history:

    df = pd.DataFrame(st.session_state.history)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Feedback", len(df))
    col2.metric(
        "Positive",
        int((df["Sentiment"] == "Positive").sum())
    )
    col3.metric(
        "Negative",
        int((df["Sentiment"] == "Negative").sum())
    )

    st.write("### Sentiment Distribution")

    counts = df["Sentiment"].value_counts()

    st.bar_chart(counts)

    st.write("### Feedback History")

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Feedback Report",
        csv,
        "student_feedback_report.csv",
        "text/csv"
    )

else:
    st.info("Analyze feedback to view dashboard analytics.")

st.divider()

st.caption(
    "Smart Student Feedback Analyzer | "
    "Developed using Python, NLP and Machine Learning"
)
