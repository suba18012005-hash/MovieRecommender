# app.py — Personal Movie Recommendation System (Streamlit + CSV)
# -------------------------------------------------------------------

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import numpy as np

# ----------------------------
# Data loading
# ----------------------------
@st.cache_data
def load_data():
    movies = pd.read_csv("movies.csv")       # movieId, title, genres, poster_path, overview
    ratings = pd.read_csv("ratings.csv")     # movieId, rating
    movies = movies.merge(ratings, on='movieId', how='left')
    movies['rating'] = movies['rating'].fillna('N/A')
    movies['genres_clean'] = movies['genres'].fillna('').str.replace('|', ' ', regex=False).str.lower()
    movies['overview'] = movies['overview'].fillna('No description available.')
    return movies

# ----------------------------
# Content-based model
# ----------------------------
@st.cache_resource
def build_model(movies):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres_clean'] + " " + movies['overview'])
    nn = NearestNeighbors(metric='cosine', algorithm='brute')
    nn.fit(tfidf_matrix)
    return tfidf, tfidf_matrix, nn

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Personal Movie Recommender")
st.caption("Content-based recommender using MovieLens CSV dataset")

movies = load_data()
tfidf, tfidf_matrix, nn = build_model(movies)

# ===============================
# Mode selection
# ===============================
mode = st.radio("Choose a mode:", ["By Movie Title", "By Genre"])

# ===============================
# By Movie Title
# ===============================
if mode == "By Movie Title":
    seed = st.text_input("Type a movie you like (e.g., 'Toy Story'):")
    if st.button("Recommend"):
        if seed.strip() == "":
            st.warning("Please enter a movie title.")
        elif seed not in movies['title'].values:
            st.warning("Movie not found. Try exact title from dataset.")
        else:
            idx = movies.index[movies['title'] == seed][0]
            distances, indices = nn.kneighbors(tfidf_matrix[idx], n_neighbors=6)
            st.subheader("Recommended Movies:")
            for i in indices.flatten()[1:]:
                movie = movies.iloc[i]
                cols = st.columns([1, 3])
                with cols[0]:
                    if pd.notna(movie['poster_path']):
                        poster_url = "https://image.tmdb.org/t/p/w500" + movie['poster_path']
                        st.image(poster_url, use_container_width=True)
                with cols[1]:
                    st.subheader(movie['title'])
                    st.write(f"**Genres:** {movie['genres']}")
                    st.write(f"⭐ Rating: {movie['rating']}")
                    st.caption(movie['overview'])
                st.write("---")

# ===============================
# By Genre
# ===============================
elif mode == "By Genre":
    genre = st.text_input("Enter a genre (e.g., Comedy, Action, Drama):")
    if st.button("Show Movies"):
        genre_movies = movies[movies['genres'].str.contains(genre, case=False, na=False)]
        if genre_movies.empty:
            st.warning("No movies found in this genre.")
        else:
            st.write(f"Top movies in {genre} genre:")
            for _, movie in genre_movies.head(10).iterrows():
                cols = st.columns([1, 3])
                with cols[0]:
                    if pd.notna(movie['poster_path']):
                        poster_url = "https://image.tmdb.org/t/p/w500" + movie['poster_path']
                        st.image(poster_url, use_container_width=True)
                with cols[1]:
                    st.subheader(movie['title'])
                    st.write(f"**Genres:** {movie['genres']}")
                    st.write(f"⭐ Rating: {movie['rating']}")
                    st.caption(movie['overview'])
                st.write("---")
