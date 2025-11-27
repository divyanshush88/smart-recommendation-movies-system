import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# -------------------- CONFIG & GLOBALS -------------------- #

DATA_DIR = Path("data")
KAGGLE_DATASET = "grouplens/movielens-latest-small"  # Kaggle slug

st.set_page_config(
    page_title="Smart Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
)

# Custom CSS for better UI
st.markdown(
    """
    <style>
    /* Global background */
    .stApp {
        background: radial-gradient(circle at top left, #1e293b, #020617);
        color: #e5e7eb;
    }

    /* Main title */
    .title-text {
        font-size: 2.4rem;
        font-weight: 800;
        color: #f97316;
    }

    .subtitle-text {
        font-size: 1rem;
        color: #e5e7ebcc;
    }

    /* Cards */
    .card {
        background: #020617cc;
        border-radius: 16px;
        padding: 1rem 1.25rem;
        border: 1px solid #334155;
        box-shadow: 0 18px 45px rgba(15,23,42,0.85);
    }

    .metric-card {
        background: #020617;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        border: 1px solid #1f2937;
    }

    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }

    .metric-value {
        font-size: 1.2rem;
        font-weight: 700;
        color: #e5e7eb;
    }

    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #e5e7eb;
        margin-bottom: 0.3rem;
    }

    .section-subtitle {
        font-size: 0.9rem;
        color: #9ca3af;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #f97316, #facc15);
        color: #0f172a;
        border-radius: 999px;
        border: none;
        padding: 0.6rem 1.8rem;
        font-weight: 700;
        font-size: 0.95rem;
        box-shadow: 0 10px 30px rgba(249,115,22,0.4);
    }
    .stButton>button:hover {
        filter: brightness(1.05);
        box-shadow: 0 16px 45px rgba(234,179,8,0.55);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #020617;
        border-right: 1px solid #1f2937;
    }

    /* Dataframe tweaks */
    .stDataFrame {
        border-radius: 12px;
        border: 1px solid #1f2937;
        overflow: hidden;
    }

    /* Expander */
    details>summary {
        font-weight: 600;
        color: #e5e7eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- HELPER: LINK BUILDERS -------------------- #

def imdb_url(imdb_id):
    try:
        if pd.isna(imdb_id):
            return ""
        return f"https://www.imdb.com/title/tt{int(imdb_id):07d}/"
    except Exception:
        return ""


def tmdb_url(tmdb_id):
    try:
        if pd.isna(tmdb_id):
            return ""
        return f"https://www.themoviedb.org/movie/{int(tmdb_id)}"
    except Exception:
        return ""


# -------------------- KAGGLE DATA DOWNLOAD + FILE DISCOVERY -------------------- #

def ensure_movielens_data():
    """
    Ensure MovieLens data is available locally.
    - Tries to locate CSVs anywhere under data/
    - If not found, tries downloading via Kaggle API and unzip.
    Returns: dict { "movies.csv": Path(...), "ratings.csv": Path(...), ... } or None
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    needed_files = ["movies.csv", "ratings.csv", "tags.csv", "links.csv"]

    # Helper: recursively search data/ for each required file
    def find_all_files():
        found = {}
        for name in needed_files:
            matches = list(DATA_DIR.rglob(name))
            if matches:
                found[name] = matches[0]
        return found

    # 1) Try existing files
    found = find_all_files()
    if len(found) == len(needed_files):
        return found

    # 2) Try download via Kaggle
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        st.error(
            "❌ MovieLens data not found and `kaggle` package is missing.\n\n"
            "Install it with:\n\n"
            "`pip install kaggle`\n\n"
            "Or manually place `movies.csv`, `ratings.csv`, `tags.csv`, `links.csv` "
            "somewhere inside the `data/` folder."
        )
        return None

    try:
        st.info(
            "📥 Downloading MovieLens data via Kaggle API "
            f"(`{KAGGLE_DATASET}`)..."
        )
        api = KaggleApi()
        api.authenticate()  # needs kaggle.json

        api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(DATA_DIR),
            unzip=True,
        )
    except Exception as e:
        st.error(
            "❌ Failed to download MovieLens data via Kaggle API.\n\n"
            f"Error: `{e}`\n\n"
            "Make sure:\n"
            "- You have a Kaggle account\n"
            "- `kaggle.json` is in `~/.kaggle/` or `C:\\Users\\<user>\\.kaggle\\`\n"
            "- Kaggle API is configured correctly"
        )
        return None

    # 3) Try again after download
    found = find_all_files()
    if len(found) == len(needed_files):
        st.success("✅ MovieLens data ready.")
        return found

    st.error(
        "❌ Download completed but expected CSV files not found.\n"
        "Make sure `movies.csv`, `ratings.csv`, `tags.csv`, `links.csv` exist "
        "somewhere under the `data/` folder."
    )
    return None


# -------------------- DATA LOADING & PREP -------------------- #

@st.cache_data
def load_raw_data():
    """
    Load raw MovieLens data: movies, ratings, tags, links.
    Uses Kaggle API if files are missing.
    Can handle nested folders under data/.
    """
    file_map = ensure_movielens_data()
    if file_map is None:
        return None, None, None, None

    movies_path = file_map["movies.csv"]
    ratings_path = file_map["ratings.csv"]
    tags_path = file_map["tags.csv"]
    links_path = file_map["links.csv"]

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    tags = pd.read_csv(tags_path)
    links = pd.read_csv(links_path)

    return movies, ratings, tags, links


@st.cache_data
def build_master_table():
    """
    Build a single DataFrame with:
    - movieId, title, genres
    - imdbId, tmdbId
    - aggregated tags
    - rating_count, rating_mean
    - combined text for content-based model
    """
    movies, ratings, tags, links = load_raw_data()
    if movies is None:
        return None

    # Join links (imdbId, tmdbId)
    df = movies.merge(links, on="movieId", how="left")

    # Aggregate tags per movie
    if tags is not None and not tags.empty:
        tags_agg = (
            tags.groupby("movieId")["tag"]
            .apply(lambda x: " ".join(map(str, x)))
            .reset_index(name="tags")
        )
        df = df.merge(tags_agg, on="movieId", how="left")
    else:
        df["tags"] = ""

    # Rating stats per movie
    if ratings is not None and not ratings.empty:
        rating_stats = (
            ratings.groupby("movieId")["rating"]
            .agg(["count", "mean"])
            .reset_index()
            .rename(columns={"count": "rating_count", "mean": "rating_mean"})
        )
        df = df.merge(rating_stats, on="movieId", how="left")
    else:
        df["rating_count"] = 0
        df["rating_mean"] = 0.0

    # Fill NA
    df["genres"] = df["genres"].fillna("")
    df["tags"] = df["tags"].fillna("")
    df["rating_count"] = df["rating_count"].fillna(0).astype(int)
    df["rating_mean"] = df["rating_mean"].fillna(0.0)

    # Clean genres
    df["genres_clean"] = df["genres"].str.replace("|", " ", regex=False)

    # Combined text: genres + tags
    df["content_text"] = (
        df["genres_clean"].astype(str) + " " + df["tags"].astype(str)
    ).str.strip()

    # Drop movies with empty content
    df = df[df["content_text"].str.len() > 0].reset_index(drop=True)

    return df


@st.cache_resource
def build_model(df: pd.DataFrame):
    """
    Build TF-IDF + cosine similarity model on combined content (genres + tags).
    """
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["content_text"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return tfidf, cosine_sim


def filter_and_sort_recommendations(df, scores, base_idx, top_n, min_rating, min_votes):
    """
    Convert similarity scores into filtered, sorted recommendations.
    """
    sim_scores = list(enumerate(scores))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    candidate_indices = [i for i, score in sim_scores if i != base_idx]
    candidate_indices = candidate_indices[: top_n * 5]

    recs = df.iloc[candidate_indices].copy()
    recs["similarity_score"] = [scores[i] for i in candidate_indices]

    recs = recs[
        (recs["rating_mean"] >= min_rating)
        & (recs["rating_count"] >= min_votes)
    ]

    recs = recs.sort_values(
        by=["similarity_score", "rating_mean"],
        ascending=[False, False],
    )

    return recs.head(top_n).reset_index(drop=True)


def recommend(title: str,
              df: pd.DataFrame,
              cosine_sim,
              top_n: int = 10,
              min_rating: float = 0.0,
              min_votes: int = 0):
    """
    Recommend movies similar to given title based on content similarity
    (genres + tags), filtered by rating thresholds.
    """
    matches = df[df["title"].str.lower() == title.lower()]
    if matches.empty:
        matches = df[df["title"].str.lower().str.contains(title.lower())]

    if matches.empty:
        return None, pd.DataFrame()

    base_idx = matches.index[0]
    scores = cosine_sim[base_idx]

    recs = filter_and_sort_recommendations(
        df, scores, base_idx, top_n, min_rating, min_votes
    )
    base_movie = df.iloc[base_idx]
    return base_movie, recs


# -------------------- MAIN APP -------------------- #

def main():
    # Header
    st.markdown(
        """
        <div class="card">
            <div class="title-text">🎬 Smart Movie Recommendation System</div>
            <div class="subtitle-text">
                Content-based recommendations powered by MovieLens (via Kaggle API), using movies, ratings, tags & external IMDb/TMDb metadata.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    df = build_master_table()
    if df is None or df.empty:
        st.stop()

    with st.spinner("⚙️ Building similarity model (TF-IDF + Cosine)..."):
        _, cosine_sim = build_model(df)

    # ---------- SIDEBAR ---------- #
    st.sidebar.markdown("## ⚙️ Settings")
    st.sidebar.markdown("Tune recommendation behavior:")

    top_n = st.sidebar.slider("Number of recommendations", 3, 30, 10)

    min_rating = st.sidebar.slider(
        "Minimum average rating",
        min_value=0.0,
        max_value=5.0,
        value=3.0,
        step=0.5,
    )
    min_votes = st.sidebar.slider(
        "Minimum rating count",
        min_value=0,
        max_value=500,
        value=20,
        step=10,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Lower the filters if you're not getting enough recommendations."
    )

    st.sidebar.markdown("### 📊 Dataset Snapshot")
    st.sidebar.write(f"Total movies: **{len(df)}**")
    if "rating_count" in df.columns:
        st.sidebar.write(
            f"Median rating count: **{int(df['rating_count'].median())}**"
        )

    # ---------- MAIN BODY ---------- #

    st.markdown(
        """
        <div class="section-title">🔍 Choose a base movie</div>
        <div class="section-subtitle">
        Start typing to search, then hit <b>Recommend 🎯</b> to see similar titles.
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_titles = df["title"].tolist()

    col_search, col_select = st.columns([1.3, 2.5])

    with col_search:
        search_text = st.text_input(
            "Search by movie name:",
            placeholder="e.g. Toy Story, Matrix, Batman...",
            label_visibility="collapsed",
        )

    if search_text:
        filtered_titles = [
            t for t in all_titles if search_text.lower() in t.lower()
        ]
        if not filtered_titles:
            st.warning("No movies matched your search. Showing all titles instead.")
            filtered_titles = all_titles
    else:
        filtered_titles = all_titles

    with col_select:
        selected_movie = st.selectbox("Select a movie:", filtered_titles)

    st.write("")
    recommend_clicked = st.button("Recommend 🎯")

    if recommend_clicked:
        with st.spinner("🔎 Finding similar movies for you..."):
            base_movie, recs = recommend(
                selected_movie,
                df,
                cosine_sim,
                top_n=top_n,
                min_rating=min_rating,
                min_votes=min_votes,
            )

        if base_movie is None or recs is None or recs.empty:
            st.error(
                "No recommendations found with current filters. "
                "Try lowering minimum rating / rating count."
            )
        else:
            # ---------- BASE MOVIE CARD ---------- #
            st.markdown("")
            st.markdown(
                """
                <div class="section-title">🎞️ Selected Movie</div>
                """,
                unsafe_allow_html=True,
            )

            base_col1, base_col2, base_col3, base_col4 = st.columns([3, 1.2, 1.2, 1.8])
            with base_col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Title</div>
                        <div class="metric-value">{base_movie['title']}</div>
                        <div style="font-size:0.8rem;color:#9ca3af;margin-top:0.2rem;">
                            Genres: {base_movie['genres']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with base_col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Avg Rating</div>
                        <div class="metric-value">{base_movie['rating_mean']:.2f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with base_col3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Rating Count</div>
                        <div class="metric-value">{int(base_movie['rating_count'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with base_col4:
                imdb_id = base_movie.get("imdbId", None)
                tmdb_id = base_movie.get("tmdbId", None)

                links_html = '<div class="metric-card"><div class="metric-label">External Links</div>'
                if imdb_url(imdb_id):
                    links_html += f'<div style="margin-top:0.25rem;"><a href="{imdb_url(imdb_id)}" target="_blank">IMDb Page ↗</a></div>'
                if tmdb_url(tmdb_id):
                    links_html += f'<div style="margin-top:0.1rem;"><a href="{tmdb_url(tmdb_id)}" target="_blank">TMDb Page ↗</a></div>'
                if not imdb_url(imdb_id) and not tmdb_url(tmdb_id):
                    links_html += '<div style="margin-top:0.25rem;color:#9ca3af;">N/A</div>'
                links_html += "</div>"

                st.markdown(links_html, unsafe_allow_html=True)

            st.markdown("---")

            # ---------- RECOMMENDATIONS TABLE ---------- #
            st.markdown(
                """
                <div class="section-title">⭐ Top Recommended Movies</div>
                <div class="section-subtitle">
                    Sorted by similarity and rating. Click IMDb / TMDb links to see more details.
                </div>
                """,
                unsafe_allow_html=True,
            )

            recs_table = recs.copy()
            recs_table["IMDb"] = recs_table["imdbId"].apply(
                lambda x: f"[Link]({imdb_url(x)})" if imdb_url(x) else "N/A"
            )
            recs_table["TMDb"] = recs_table["tmdbId"].apply(
                lambda x: f"[Link]({tmdb_url(x)})" if tmdb_url(x) else "N/A"
            )

            display_cols = [
                "title",
                "genres",
                "rating_mean",
                "rating_count",
                "similarity_score",
                "IMDb",
                "TMDb",
            ]
            pretty = recs_table[display_cols].copy()

            pretty = pretty.rename(
                columns={
                    "title": "Title",
                    "genres": "Genres",
                    "rating_mean": "Avg Rating",
                    "rating_count": "Votes",
                    "similarity_score": "Similarity",
                }
            )

            pretty["Avg Rating"] = pretty["Avg Rating"].map(lambda x: f"{x:.2f}")
            pretty["Similarity"] = pretty["Similarity"].map(lambda x: f"{x:.3f}")

            st.dataframe(pretty, use_container_width=True)

  


if __name__ == "__main__":
    main()
