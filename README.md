# movie-recommender
# 🎬 Movie Review & Recommendation System

A BCA project that recommends movies similar to the one you select.

**Live App:** https://movie-recommender-mcbaa7ekmz5qn8npwzejae.streamlit.app

## Features
- Top 5 similar movie recommendations
- Surprise me button and minimum rating filter
- Movie reviews with star ratings and sentiment badge
- Charts for top rated movies, popular movies and genres

## How it works
Genres, keywords, cast and director are combined into tags.
TF-IDF turns the tags into numbers, and cosine similarity finds
the closest movies. The review sentiment is based on star rating.

## Tech Stack
Python, Streamlit, Pandas, Scikit-learn, Matplotlib, Seaborn

## Run locally
    pip install -r requirements.txt
    python -m streamlit run app.py

## Dataset
TMDB 5000 movie dataset (loaded from a public GitHub CSV)

## Author
Komal Kaur (Reg. No. 12621280) LPU
