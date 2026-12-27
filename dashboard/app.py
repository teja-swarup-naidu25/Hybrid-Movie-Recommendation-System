"""Interactive Streamlit app for the Hybrid Movie Recommendation System."""
from pathlib import Path
import json
import sys
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DIR, MODEL_DIR, REPORT_DIR
from src.recommender import load_model_artifacts, recommend_for_user
from scipy.sparse import load_npz
import numpy as np

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Hybrid Personalised Movie Recommendation System")
st.caption("MovieLens 32M | Chronological train / validation / test evaluation")
st.info(
    "This portfolio prototype uses a deterministic sample of users for collaborative and matrix-factorisation models. "
    "The complete 32M-rating archive is audited in chunks. Recommendations are educational and are not objective measures of film quality."
)

required = [
    PROCESSED_DIR / "movie_catalog.csv",
    PROCESSED_DIR / "training_popularity_2022.csv",
    PROCESSED_DIR / "sampled_ratings.pkl",
    MODEL_DIR / "movie_content_tfidf.npz",
    MODEL_DIR / "cf_item_ids.npy",
]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
if missing:
    st.error("Project assets are missing. Place ml-32m.zip in raw_data/ and run python run_project.py first.")
    st.write("Missing:", missing)
    st.stop()

@st.cache_data
def load_tables():
    catalog = pd.read_csv(PROCESSED_DIR / "movie_catalog.csv", low_memory=False)
    popularity = pd.read_csv(PROCESSED_DIR / "training_popularity_2022.csv")
    sampled = pd.read_pickle(PROCESSED_DIR / "sampled_ratings.pkl")
    sampled = sampled[sampled.year <= 2022].copy()
    return catalog, popularity, sampled

@st.cache_resource
def load_models():
    content = load_npz(MODEL_DIR / "movie_content_tfidf.npz")
    movie_ids = np.load(MODEL_DIR / "content_movie_ids.npy")
    vectorizer = __import__("joblib").load(MODEL_DIR / "content_vectorizer.joblib")
    artifacts = load_model_artifacts()
    return content, movie_ids, vectorizer, artifacts

catalog, popularity, history_data = load_tables()
content_matrix, content_movie_ids, vectorizer, artifacts = load_models()
report_path = REPORT_DIR / "evaluation_summary_2023.json"
report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

with st.sidebar:
    st.header("Choose your recommendation profile")
    profile_type = st.radio("Profile", ["Existing MovieLens user", "New user / favourite movies"])
    top_k = st.slider("Number of recommendations", 5, 20, 10)
    model_name = st.selectbox("Recommendation approach",
        ["Hybrid", "Matrix factorization", "Collaborative item-item", "Content-based", "Popularity"])

if profile_type == "Existing MovieLens user":
    example_user = int(artifacts["user_ids"][0])
    user_id = st.number_input("MovieLens user ID", min_value=1, max_value=200948, value=example_user, step=1)
    user_history = history_data[history_data.userId == int(user_id)]
    if user_history.empty:
        st.warning("This ID is not in the deterministic modelling sample. Select New user / favourite movies instead.")
        st.stop()
    with st.expander("Your known training history"):
        st.write(f"{len(user_history):,} ratings available through 2022.")
        st.dataframe(user_history.merge(catalog[["movieId","title","genres"]], on="movieId", how="left")
                     [["title","genres","rating"]].sort_values("rating", ascending=False).head(20),
                     use_container_width=True, hide_index=True)
    results = recommend_for_user(int(user_id), user_history, catalog, popularity,
                                 content_matrix, content_movie_ids, artifacts, top_k=top_k)
else:
    st.write("Choose a few movies you enjoyed. The content model builds a cold-start profile from their genres and historical tags.")
    search = st.text_input("Search for a favourite movie title")
    options = catalog[catalog.title.str.contains(search, case=False, na=False, regex=False)] if search else catalog.head(0)
    options = options.sort_values("title").head(500)
    title_to_id = dict(zip(options.title, options.movieId.astype(int)))
    fav_titles = st.multiselect("Favourite movies", list(title_to_id.keys()))
    if not fav_titles:
        st.warning("Choose at least one favourite movie to receive personalised suggestions.")
        st.stop()
    synthetic = pd.DataFrame({
        "userId": [-1] * len(fav_titles), "movieId": [title_to_id[t] for t in fav_titles],
        "rating": [5.0] * len(fav_titles), "timestamp": [0] * len(fav_titles), "year": [2022] * len(fav_titles),
    })
    results = recommend_for_user(-1, synthetic, catalog, popularity,
                                 content_matrix, content_movie_ids, artifacts, top_k=top_k)

selected = results[model_name]
st.subheader(f"{model_name} recommendations")
if profile_type == "New user / favourite movies" and model_name == "Matrix factorization":
    st.info("Matrix factorisation requires an existing user profile. For a new user, select Content-based or Hybrid.")
if selected.empty:
    st.warning("No recommendations were generated for this profile.")
else:
    st.dataframe(selected[["rank","title","genres"]], use_container_width=True, hide_index=True)
    st.caption("Already-rated movies are filtered from recommendations. MovieLens metadata does not include poster images.")

st.divider()
st.header("Offline model evaluation")
if report:
    models = pd.DataFrame(report.get("models", []))
    if not models.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("NDCG@10")
            st.plotly_chart(px.bar(models, x="model", y="ndcg_at_k", title="Ranking quality (higher is better)"), use_container_width=True)
        with c2:
            st.subheader("Catalog coverage")
            st.plotly_chart(px.bar(models, x="model", y="catalog_coverage", title="Share of catalogue recommended"), use_container_width=True)
        st.dataframe(models.sort_values("ndcg_at_k", ascending=False), use_container_width=True, hide_index=True)
        st.caption(f"Test year: {report.get('evaluation_year')}; users evaluated: {report.get('users_evaluated')}; relevant rating threshold: {report.get('relevant_rating_threshold')} stars.")
else:
    st.info("Run the pipeline to create the held-out 2023 evaluation report.")

audit_path = REPORT_DIR / "dataset_audit.json"
if audit_path.exists():
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    a, b, c = st.columns(3)
    a.metric("Full dataset ratings", f"{audit['ratings']:,}")
    b.metric("Users", f"{audit['users']:,}")
    c.metric("Rated movies", f"{audit['rated_movies']:,}")

st.divider()
st.caption("Dataset: GroupLens MovieLens 32M. See README.md and data/README.md for citation, licence and methodology.")
