"""Generate compact exploratory plots from the full audit and sampled interactions."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import REPORT_DIR, FIGURE_DIR, PROCESSED_DIR


def generate_eda():
    summary = json.loads((REPORT_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    catalog = pd.read_csv(PROCESSED_DIR / "movie_catalog.csv", low_memory=False)
    popularity = pd.read_csv(PROCESSED_DIR / "training_popularity_2021.csv")
    sampled = pd.read_pickle(PROCESSED_DIR / "sampled_ratings.pkl")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "font.size": 10})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / name, dpi=170, bbox_inches="tight")
        plt.close(fig)

    years = pd.Series(summary["rating_year_counts"], dtype="int64")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(years.index, years.values)
    ax.set(title="MovieLens ratings by year (full dataset)", xlabel="Year", ylabel="Ratings")
    save(fig, "01_ratings_by_year.png")

    rating_values = pd.Series({float(k): v for k, v in summary["rating_value_counts"].items()}).sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(rating_values.index.astype(str), rating_values.values)
    ax.set(title="Rating distribution (full dataset)", xlabel="Rating (0.5-star increments)", ylabel="Ratings")
    save(fig, "02_rating_distribution.png")

    top = popularity.nlargest(20, "count").sort_values("count")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top.movieId.astype(str), top["count"])
    ax.set(title="Most-rated movies in the training period (through 2021)", xlabel="Ratings", ylabel="Movie ID")
    save(fig, "03_top_movies_by_rating_count.png")

    genre_counts = {}
    for value in catalog.genres.fillna(""):
        for g in str(value).split("|"):
            if g and g != "(no genres listed)":
                genre_counts[g] = genre_counts.get(g, 0) + 1
    genres = pd.Series(genre_counts).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(genres.sort_values().index, genres.sort_values().values)
    ax.set(title="Movie catalogue by genre tags", xlabel="Movie records", ylabel="Genre")
    save(fig, "04_movies_by_genre.png")

    user_counts = sampled[sampled.year <= 2021].groupby("userId").size()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(user_counts.clip(upper=user_counts.quantile(.99)), bins=40)
    ax.set(title="Training ratings per sampled user (99th percentile clipped)", xlabel="Ratings per user", ylabel="Users")
    save(fig, "05_user_history_length.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(sampled[sampled.year <= 2021].rating, bins=[.25,.75,1.25,1.75,2.25,2.75,3.25,3.75,4.25,4.75,5.25])
    ax.set(title="Rating distribution in modelling sample", xlabel="Rating", ylabel="Sampled ratings")
    save(fig, "06_sample_rating_distribution.png")

    sample_for_genres = sampled[sampled.year <= 2021].sample(
        min(250_000, int((sampled.year <= 2021).sum())), random_state=42
    )
    genre_frame = sample_for_genres.merge(
        catalog[["movieId", "genres"]], on="movieId", how="left"
    )
    genre_frame["genres"] = genre_frame["genres"].fillna("")
    genre_frame = genre_frame.assign(genre=genre_frame["genres"].str.split("|")).explode("genre")
    genre_frame = genre_frame[genre_frame.genre.notna() & (genre_frame.genre != "(no genres listed)") & (genre_frame.genre != "")]
    genre_means = genre_frame.groupby("genre").rating.agg(["mean", "count"])
    genre_means = genre_means[genre_means["count"] >= 500].sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(genre_means.index, genre_means["mean"])
    ax.set(title="Average sampled rating by genre (500+ genre-tagged ratings)",
           xlabel="Mean rating (0.5–5.0)", ylabel="Genre")
    save(fig, "07_average_rating_by_genre.png")

    time_sample = sampled[["timestamp"]].copy()
    dt = pd.to_datetime(time_sample["timestamp"], unit="s", utc=True)
    activity = pd.DataFrame({"year": dt.dt.year, "month": dt.dt.month}).value_counts().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(activity.values, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(activity.index)), activity.index)
    ax.set_xticks(range(12), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set(title="Sampled rating activity by year and month", xlabel="Month", ylabel="Year")
    fig.colorbar(im, ax=ax, label="Ratings")
    save(fig, "08_rating_activity_heatmap.png")

    out = {
        "full_dataset": summary,
        "catalog_movie_rows": int(len(catalog)),
        "sampled_user_count": int(sampled.userId.nunique()),
        "sampled_rating_count": int(len(sampled)),
        "sampled_training_rating_count": int((sampled.year <= 2021).sum()),
        "sampled_validation_rating_count": int((sampled.year == 2022).sum()),
        "sampled_test_rating_count": int((sampled.year == 2023).sum()),
        "plots_created": 8,
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
