# app.py — Movie Recommendation with TMDB API
# --------------------------------------------
import pandas as pd
import streamlit as st
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import numpy as np
from pathlib import Path

# ----------------------------
# TMDB API config
# ----------------------------
API_KEY = "9a216e87"   # <-- put your TMDB key here
TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

# ----------------------------
# Data folder path
# ----------------------------
DATA_DIR = Path("data")

# ----------------------------
# Fetch movie details from TMDB
# ----------------------------
def fetch_movie_info(title):
    params = {"api_key": API_KEY, "query": title}
    try:
        response = requests.get(TMDB_SEARCH_URL, params=params)
        data = response.json()
        if response.status_code == 200 and data.get("results"):
            result = data["results"][0]
            poster = TMDB_IMAGE_URL + result["poster_path"] if result.get("poster_path") else None
            overview = result.get("overview", "No description available.")
            return poster, overview
    except:
        pass
    return None, "No description available."

# ----------------------------
# Load data
# ----------------------------
@st.cache_data
def load_data():
    movies = pd.read_csv(DATA_DIR / "movies.csv")       # movieId, title, genres
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")     # movieId, rating

    movies = movies.merge(ratings, on="movieId", how="left")
    movies["rating"] = movies["rating"].fillna("N/A")
    movies["genres_clean"] = movies["genres"].fillna("").str.replace("|", " ", regex=False)

    if "overview" not in movies.columns:
        movies["overview"] = "No description available."
    if "poster_path" not in movies.columns:
        movies["poster_path"] = np.nan

    return movies

# ----------------------------
# Build recommendation model
# ----------------------------
@st.cache_resource
def build_model(movies):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["genres_clean"])
    nn = NearestNeighbors(metric="cosine", algorithm="brute")
    nn.fit(tfidf_matrix)
    return tfidf, tfidf_matrix, nn

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Personal Movie Recommender")
st.caption("Content-based recommender using MovieLens")

# ----------------------------
# Custom CSS for styling
# ----------------------------
st.markdown("""
<style>
body {
    background: linear-gradient(to right, #f8f9fa, #e9ecef);
}
.movie-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 20px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    transition: transform 0.2s;
}
.movie-card:hover {
    transform: scale(1.03);
}
.movie-title {
    color: #343a40;
    font-weight: 700;
}
.movie-genre {
    color: #495057;
    font-style: italic;
}
.movie-rating {
    color: #ffc107;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Load movies and build model
# ----------------------------
movies = load_data()
tfidf, tfidf_matrix, nn = build_model(movies)

mode = st.radio("Choose a mode:", ["By Movie Title", "By Genre"])

# ===============================
# By Movie Title
# ===============================
if mode == "By Movie Title":
    seed = st.text_input("Type a movie you like (e.g., 'Toy Story'):")
    if st.button("Recommend"):
        if seed.strip() == "":
            st.warning("Please enter a movie title.")
        elif seed not in movies["title"].values:
            st.warning("Movie not found. Try exact title from dataset.")
        else:
            idx = movies.index[movies["title"] == seed][0]
            distances, indices = nn.kneighbors(tfidf_matrix[idx], n_neighbors=6)
            st.subheader("Recommended Movies:")
            for i in indices.flatten()[1:]:
                movie = movies.iloc[i]
                poster, overview = fetch_movie_info(movie["title"])
                cols = st.columns([1, 3])
                with cols[0]:
                    if poster:
                        st.image(poster, use_container_width=True)
                with cols[1]:
                    st.subheader(movie["title"])
                    st.write(f"**Genres:** {movie['genres']}")
                    st.write(f"⭐ Rating: {movie['rating']}")
                    st.caption(overview)
                st.write("---")

# ===============================
# By Genre
# ===============================
elif mode == "By Genre":
    genre = st.text_input("Enter a genre (e.g., Comedy, Action, Drama):")
    if st.button("Show Movies"):
        genre_movies = movies[movies["genres"].str.contains(genre, case=False, na=False)]
        
        # Remove duplicate titles
        genre_movies = genre_movies.drop_duplicates(subset="title")
        
        if genre_movies.empty:
            st.warning("No movies found in this genre.")
        else:
            st.write(f"Top movies in {genre} genre:")
            # Multi-column card layout
            cols = st.columns(3)
            for idx, (_, movie) in enumerate(genre_movies.head(12).iterrows()):
                col = cols[idx % 3]
                with col:
                    st.markdown(f'<div class="movie-card">', unsafe_allow_html=True)
                    poster, overview = fetch_movie_info(movie["title"])
                    if poster:
                        st.image(poster, use_container_width=True)
                    st.markdown(f'<div class="movie-title">{movie["title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="movie-genre">{movie["genres"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="movie-rating">⭐ {movie["rating"]}</div>', unsafe_allow_html=True)
                    st.caption(overview)
                    st.markdown("</div>", unsafe_allow_html=True)
