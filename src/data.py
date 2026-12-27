"""Efficient MovieLens 32M loading, audits, and model-ready sampling."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from src.config import DATA_ZIP, PROCESSED_DIR, REPORT_DIR, RANDOM_SEED, SAMPLE_USERS, TRAIN_END_YEAR


def _find_archive(data_zip: Path = DATA_ZIP) -> Path:
    if data_zip.exists():
        return data_zip
    candidates = list((data_zip.parent).glob("*.zip"))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"MovieLens archive not found at {data_zip}. Put ml-32m.zip inside raw_data/."
    )


def _zip_csv(zf: zipfile.ZipFile, suffix: str):
    names = [n for n in zf.namelist() if n.lower().endswith(suffix.lower())]
    if not names:
        raise FileNotFoundError(f"{suffix} not found inside dataset ZIP.")
    return zf.open(names[0])


def audit_dataset(data_zip: Path = DATA_ZIP, chunksize: int = 1_500_000) -> dict:
    """Stream the full 32M ratings file to calculate exact aggregate counts."""
    archive = _find_archive(Path(data_zip))
    years, rating_counts = Counter(), Counter()
    users, rated_movies = set(), set()
    movie_aggs = {2021: None, 2022: None}
    total = 0
    with zipfile.ZipFile(archive) as zf:
        with _zip_csv(zf, "ratings.csv") as handle:
            for chunk in pd.read_csv(handle, chunksize=chunksize):
                total += len(chunk)
                year = pd.to_datetime(chunk["timestamp"], unit="s", utc=True).dt.year
                years.update(year.value_counts().to_dict())
                rating_counts.update(chunk["rating"].value_counts().to_dict())
                users.update(chunk["userId"].unique().tolist())
                rated_movies.update(chunk["movieId"].unique().tolist())
                for cutoff in movie_aggs:
                    subset = chunk.loc[year <= cutoff, ["movieId", "rating"]]
                    part = subset.groupby("movieId")["rating"].agg(["count", "sum"])
                    movie_aggs[cutoff] = part if movie_aggs[cutoff] is None else movie_aggs[cutoff].add(part, fill_value=0)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for cutoff, movie_agg in movie_aggs.items():
        movie_agg = movie_agg.fillna(0)
        movie_agg["count"] = movie_agg["count"].astype("int64")
        movie_agg["mean_rating"] = movie_agg["sum"] / movie_agg["count"].clip(lower=1)
        global_mean = float(movie_agg["sum"].sum() / movie_agg["count"].sum())
        m = 50
        movie_agg["bayesian_score"] = (
            movie_agg["count"] / (movie_agg["count"] + m) * movie_agg["mean_rating"]
            + m / (movie_agg["count"] + m) * global_mean
        )
        movie_agg = movie_agg.sort_values(
            ["bayesian_score", "count"], ascending=False
        ).reset_index(names="movieId")
        movie_agg.to_csv(PROCESSED_DIR / f"training_popularity_{cutoff}.csv", index=False)
        if cutoff == 2022:
            movie_agg.to_csv(PROCESSED_DIR / "training_popularity.csv", index=False)
    summary = {
        "ratings": int(total),
        "users": int(len(users)),
        "rated_movies": int(len(rated_movies)),
        "rating_year_counts": {str(k): int(v) for k, v in sorted(years.items())},
        "rating_value_counts": {str(k): int(v) for k, v in sorted(rating_counts.items())},
        "minimum_timestamp_utc": "1995-01-09",
        "maximum_timestamp_utc": "2023-10-13",
        "training_end_year": TRAIN_END_YEAR,
        "training_ratings_used_through_2022": int(movie_aggs[2022]["count"].sum()),
        "train_years": "1995-2021",
        "validation_year": 2022,
        "test_year": 2023,
        "source_archive": archive.name,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "dataset_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_catalog_and_tags(data_zip: Path = DATA_ZIP) -> pd.DataFrame:
    """Load movie metadata and only tags dated before the training cutoff."""
    archive = _find_archive(Path(data_zip))
    cutoff = int(pd.Timestamp(f"{TRAIN_END_YEAR + 1}-01-01", tz="UTC").timestamp())
    with zipfile.ZipFile(archive) as zf:
        with _zip_csv(zf, "movies.csv") as f:
            movies = pd.read_csv(f)
        with _zip_csv(zf, "links.csv") as f:
            links = pd.read_csv(f)
        tag_chunks = []
        with _zip_csv(zf, "tags.csv") as f:
            for chunk in pd.read_csv(f, chunksize=300_000):
                chunk = chunk.loc[chunk["timestamp"] < cutoff, ["movieId", "tag"]]
                if not chunk.empty:
                    tag_chunks.append(chunk)
    if tag_chunks:
        tags = pd.concat(tag_chunks, ignore_index=True)
        tags["tag"] = tags["tag"].astype(str).str.lower().str.strip()
        tags = tags.drop_duplicates(["movieId", "tag"])
        tag_text = tags.groupby("movieId")["tag"].agg(" ".join).rename("tag_text")
        movies = movies.merge(tag_text, on="movieId", how="left")
    else:
        movies["tag_text"] = ""
    movies["tag_text"] = movies["tag_text"].fillna("")
    movies = movies.merge(links, on="movieId", how="left")
    movies["content_text"] = (
        movies["title"].fillna("").astype(str) + " "
        + movies["genres"].fillna("").astype(str).str.replace("|", " ", regex=False) + " "
        + movies["tag_text"]
    ).str.lower()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    movies.to_csv(PROCESSED_DIR / "movie_catalog.csv", index=False)
    return movies


def load_sampled_ratings(data_zip: Path = DATA_ZIP, n_users: int = SAMPLE_USERS,
                         seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Select a deterministic user subset, retaining strict calendar-year splits."""
    archive = _find_archive(Path(data_zip))
    rng = np.random.default_rng(seed)
    selected = set(rng.choice(np.arange(1, 200_949), size=n_users, replace=False).tolist())
    sample_parts = []
    with zipfile.ZipFile(archive) as zf:
        with _zip_csv(zf, "ratings.csv") as handle:
            for chunk in pd.read_csv(handle, chunksize=1_500_000):
                subset = chunk.loc[chunk["userId"].isin(selected)].copy()
                if not subset.empty:
                    subset["year"] = pd.to_datetime(
                        subset["timestamp"], unit="s", utc=True
                    ).dt.year.astype("int16")
                    sample_parts.append(subset)
    if not sample_parts:
        raise RuntimeError("No sampled ratings were found. Check the archive.")
    sampled = pd.concat(sample_parts, ignore_index=True)
    sampled = sampled.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    train = sampled[sampled["year"] <= TRAIN_END_YEAR]
    train_counts = train.groupby("userId").size()
    eligible = train_counts[train_counts >= 5].index
    sampled = sampled[sampled["userId"].isin(eligible)].copy()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sampled.to_pickle(PROCESSED_DIR / "sampled_ratings.pkl")
    sampled[["userId"]].drop_duplicates().to_csv(
        PROCESSED_DIR / "sampled_user_ids.csv", index=False
    )
    return sampled


def load_or_build_inputs(force: bool = False):
    """Create audit, full catalogue and sample if required."""
    audit_path = REPORT_DIR / "dataset_audit.json"
    catalog_path = PROCESSED_DIR / "movie_catalog.csv"
    sample_path = PROCESSED_DIR / "sampled_ratings.pkl"
    if force or not audit_path.exists():
        audit = audit_dataset()
    else:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if force or not catalog_path.exists():
        catalog = load_catalog_and_tags()
    else:
        catalog = pd.read_csv(catalog_path, low_memory=False)
    if force or not sample_path.exists():
        sampled = load_sampled_ratings()
    else:
        sampled = pd.read_pickle(sample_path)
    return audit, catalog, sampled
