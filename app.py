import streamlit as st
import joblib
import re

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

st.title("Product Review Sentiment Analysis")
st.write("Enter a product review to predict its sentiment.")

review = st.text_area("Enter your review")

if st.button("Predict Sentiment"):

    if review.strip():

        cleaned = clean_text(review)

        vector = tfidf.transform([cleaned])

        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

    else:
        st.warning("Please enter a review.")