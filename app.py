import requests
import pandas as pd
import re
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

st.set_page_config(page_title="Trending Topic Analyzer", layout="wide")
st.title("📰 Trending Topic Analyzer (GNews)")

API_KEY = st.secrets["GNEWS_API_KEY"]

def fetch_news():
    url = "https://gnews.io/api/v4/top-headlines"
    params = {
        "token": API_KEY,
        "lang": "en",
        "country": "us",
        "max": 50
    }
    return requests.get(url, params=params).json()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

if st.button("Analyze Trending Topic"):
    data = fetch_news()

    if "articles" not in data:
        st.error("Invalid API key or quota exceeded")
    else:
        df = pd.DataFrame(data["articles"])
        df["full_text"] = (
            df["title"].fillna("") + " " +
            df["description"].fillna("") + " " +
            df["content"].fillna("")
        )

        df["clean_text"] = df["full_text"].apply(clean_text)

        tfidf = TfidfVectorizer(stop_words="english", max_features=30)
        tfidf_matrix = tfidf.fit_transform(df["clean_text"])

        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=tfidf.get_feature_names_out()
        )

        word_scores = tfidf_df.sum(axis=0).sort_values(ascending=False)

        word_table = pd.DataFrame({
            "Word": word_scores.index,
            "TF-IDF Score": word_scores.values
        })

        st.subheader("📊 TF-IDF Word Frequency")
        st.dataframe(word_table)

        wc = WordCloud(
            width=800,
            height=400,
            background_color="white"
        ).generate_from_frequencies(
            dict(zip(word_table["Word"], word_table["TF-IDF Score"]))
        )

        fig, ax = plt.subplots()
        ax.imshow(wc)
        ax.axis("off")
        st.pyplot(fig)
