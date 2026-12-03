
import streamlit as st
import pandas as pd
import joblib
import sqlite3
from pathlib import Path
from datetime import datetime

st.set_page_config(
    page_title="Student Feedback Analyzer",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "sentiment_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

DB_PATH = BASE_DIR / "feedback_history.db"

def initialize_database():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback TEXT,
            sentiment TEXT,
            confidence REAL,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_feedback(text, sentiment, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO feedback
        (feedback, sentiment, confidence, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            text,
            sentiment,
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM feedback ORDER BY id DESC",
        conn
    )
    conn.close()
    return df

initialize_database()

st.title("🎓 Smart Student Feedback Analyzer")
st.write(
    "An NLP-based application that analyzes feedback "
    "and identifies its sentiment."
)

st.divider()

st.subheader("📝 Analyze Student Feedback")

feedback = st.text_area(
    "Enter feedback here:",
    placeholder="Example: The teaching quality is excellent...",
    height=130
)

if st.button("Analyze Feedback", type="primary"):
    if not feedback.strip():
        st.warning("Please enter some feedback first.")
    else:
        transformed = vectorizer.transform([feedback])
        prediction = model.predict(transformed)[0]
        probabilities = model.predict_proba(transformed)[0]

        labels = {
            0: "Negative",
            1: "Neutral",
            2: "Positive"
        }

        sentiment = labels[int(prediction)]
        confidence = float(max(probabilities)) * 100

        st.subheader("Analysis Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Sentiment", sentiment)

        with col2:
            st.metric("Model Confidence", f"{confidence:.2f}%")

        if sentiment == "Positive":
            st.success("This feedback expresses a positive sentiment.")
        elif sentiment == "Negative":
            st.error("This feedback expresses a negative sentiment.")
        else:
            st.info("This feedback expresses a neutral sentiment.")

        st.write("Sentiment Probability")

        probability_df = pd.DataFrame({
            "Sentiment": ["Negative", "Neutral", "Positive"],
            "Probability": probabilities
        })

        st.bar_chart(
            probability_df.set_index("Sentiment")
        )

        save_feedback(feedback, sentiment, confidence)

        st.success("Feedback analysis saved!")

st.divider()

st.subheader("📊 Feedback Analytics")

history = get_history()

if not history.empty:
    total = len(history)
    positive = (history["sentiment"] == "Positive").sum()
    neutral = (history["sentiment"] == "Neutral").sum()
    negative = (history["sentiment"] == "Negative").sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Feedback", total)
    c2.metric("Positive", int(positive))
    c3.metric("Neutral", int(neutral))
    c4.metric("Negative", int(negative))

    st.write("Sentiment Distribution")

    distribution = history["sentiment"].value_counts()
    st.bar_chart(distribution)

    st.subheader("📁 Feedback History")

    st.dataframe(
        history,
        use_container_width=True
    )

    csv_data = history.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Feedback History (CSV)",
        data=csv_data,
        file_name="feedback_history.csv",
        mime="text/csv"
    )

else:
    st.info("No feedback has been analyzed yet.")

st.divider()

st.caption(
    "Developed as a B.Tech NLP project using TF-IDF "
    "and Logistic Regression."
)
