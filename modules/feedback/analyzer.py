from pathlib import Path

import joblib
import streamlit as st
import torch
from transformers import pipeline


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models" / "feedback"


@st.cache_resource
def load_models():
    """Load trained models once and reuse them."""

    category_model = joblib.load(MODEL_DIR / "category_model.pkl")
    category_vectorizer = joblib.load(MODEL_DIR / "category_vectorizer.pkl")

    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment",
        device=-1,
        top_k=None
    )

    return category_model, category_vectorizer, sentiment_pipeline


def predict_sentiment(feedback):
    _, _, sentiment_model = load_models()

    scores = sentiment_model(
        feedback,
        truncation=True,
        max_length=256
    )[0]

    sentiment_scores = {
        "Negative": 0,
        "Neutral": 0,
        "Positive": 0
    }

    for item in scores:
        stars = int(item["label"].split()[0])

        if stars <= 2:
            sentiment_scores["Negative"] += item["score"]
        elif stars == 3:
            sentiment_scores["Neutral"] += item["score"]
        else:
            sentiment_scores["Positive"] += item["score"]

    prediction = max(sentiment_scores, key=sentiment_scores.get)
    confidence = sentiment_scores[prediction] * 100

    return prediction, confidence


def predict_category(feedback):
    category_model, category_vectorizer, _ = load_models()

    category_input = category_vectorizer.transform([feedback])

    prediction = category_model.predict(category_input)[0]
    probabilities = category_model.predict_proba(category_input)[0]
    confidence = max(probabilities) * 100

    return prediction, confidence


def analyze_feedback(feedback):
    sentiment, sentiment_confidence = predict_sentiment(feedback)
    category, category_confidence = predict_category(feedback)

    return {
        "sentiment": sentiment,
        "sentiment_confidence": round(sentiment_confidence, 2),
        "category": category,
        "category_confidence": round(category_confidence, 2)
    }