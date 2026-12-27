"""Content, item-item collaborative, and low-rank recommendation models."""
from __future__ import annotations
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from src.config import MODEL_DIR, TOP_CF_MOVIES, SVD_COMPONENTS, RANDOM_SEED


def build_content_model(catalog: pd.DataFrame, force: bool = False):
    """Build a genre + pre-training-cutoff tag TF-IDF matrix for all movies."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    matrix_path = MODEL_DIR / "movie_content_tfidf.npz"
    vectorizer_path = MODEL_DIR / "content_vectorizer.joblib"
    ids_path = MODEL_DIR / "content_movie_ids.npy"
    if not force and matrix_path.exists() and vectorizer_path.exists() and ids_path.exists():
        return load_npz(matrix_path), np.load(ids_path), joblib.load(vectorizer_path)
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.95,
        max_features=40_000, sublinear_tf=True, dtype=np.float32,
        token_pattern=r"(?u)\b\w+\b"
    )
    text = catalog["content_text"].fillna("").astype(str).tolist()
    matrix = vectorizer.fit_transform(text).tocsr().astype(np.float32)
    movie_ids = catalog["movieId"].to_numpy(dtype=np.int64)
    save_npz(matrix_path, matrix, compressed=True)
    np.save(ids_path, movie_ids)
    joblib.dump(vectorizer, vectorizer_path, compress=3)
    return matrix, movie_ids, vectorizer


def fit_collaborative_models(train: pd.DataFrame, popularity: pd.DataFrame,
                             max_movies: int = TOP_CF_MOVIES,
                             n_components: int = SVD_COMPONENTS):
    """Fit item-item cosine co-rating similarity and sparse TruncatedSVD."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ranked = popularity.sort_values(["bayesian_score", "count"], ascending=False)
    item_ids = ranked.head(max_movies)["movieId"].astype(np.int64).to_numpy()
    item_map = {int(mid): i for i, mid in enumerate(item_ids)}
    eligible = train[train["movieId"].isin(item_map)].copy()
    users = np.sort(eligible["userId"].unique().astype(np.int64))
    user_map = {int(uid): i for i, uid in enumerate(users)}
    rows = eligible["userId"].map(user_map).to_numpy(dtype=np.int32)
    cols = eligible["movieId"].map(item_map).to_numpy(dtype=np.int32)
    vals = eligible["rating"].to_numpy(dtype=np.float32)
    shape = (len(users), len(item_ids))
    rating_matrix = csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float32)
    binary = rating_matrix.copy()
    binary.data = np.ones_like(binary.data, dtype=np.float32)
    item_user = binary.T.tocsr()
    cooccurrence = (item_user @ item_user.T).astype(np.float32).tocsr()
    cooccurrence.setdiag(0)
    cooccurrence.eliminate_zeros()
    item_counts = np.asarray(binary.sum(axis=0)).ravel().astype(np.float32)
    inv_norm = 1.0 / np.sqrt(np.maximum(item_counts, 1.0))
    similarity = cooccurrence.multiply(inv_norm[:, None]).multiply(inv_norm[None, :]).tocsr()
    k = min(100, max(1, similarity.shape[1] - 1))
    indptr = [0]
    indices, data = [], []
    for i in range(similarity.shape[0]):
        start, end = similarity.indptr[i], similarity.indptr[i + 1]
        row_idx, row_val = similarity.indices[start:end], similarity.data[start:end]
        if len(row_val) > k:
            top = np.argpartition(row_val, -k)[-k:]
            row_idx, row_val = row_idx[top], row_val[top]
        order = np.argsort(row_val)[::-1]
        indices.extend(row_idx[order].tolist())
        data.extend(row_val[order].astype(np.float32).tolist())
        indptr.append(len(indices))
    item_similarity = csr_matrix(
        (np.asarray(data, np.float32), np.asarray(indices, np.int32), np.asarray(indptr, np.int64)),
        shape=similarity.shape
    )
    n_components = min(n_components, max(2, min(rating_matrix.shape) - 1))
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=RANDOM_SEED)
    user_factors = svd.fit_transform(rating_matrix).astype(np.float32)
    item_factors = svd.components_.T.astype(np.float32)
    return {
        "user_ids": users, "item_ids": item_ids, "user_map": user_map, "item_map": item_map,
        "item_similarity": item_similarity, "user_factors": user_factors, "item_factors": item_factors,
        "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
        "n_training_ratings_in_cf_matrix": int(rating_matrix.nnz),
        "n_users": int(len(users)), "n_items": int(len(item_ids)), "svd_components": int(n_components),
    }


def save_model_artifacts(artifacts: dict):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_npz(MODEL_DIR / "item_item_similarity.npz", artifacts["item_similarity"], compressed=True)
    np.save(MODEL_DIR / "mf_user_factors.npy", artifacts["user_factors"])
    np.save(MODEL_DIR / "mf_item_factors.npy", artifacts["item_factors"])
    np.save(MODEL_DIR / "cf_user_ids.npy", artifacts["user_ids"])
    np.save(MODEL_DIR / "cf_item_ids.npy", artifacts["item_ids"])
    metadata = {k: v for k, v in artifacts.items() if k not in {
        "item_similarity", "user_factors", "item_factors", "user_ids", "item_ids", "user_map", "item_map"
    }}
    metadata["n_users"] = int(len(artifacts["user_ids"]))
    metadata["n_items"] = int(len(artifacts["item_ids"]))
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model_artifacts():
    return {
        "user_ids": np.load(MODEL_DIR / "cf_user_ids.npy"),
        "item_ids": np.load(MODEL_DIR / "cf_item_ids.npy"),
        "user_factors": np.load(MODEL_DIR / "mf_user_factors.npy"),
        "item_factors": np.load(MODEL_DIR / "mf_item_factors.npy"),
        "item_similarity": load_npz(MODEL_DIR / "item_item_similarity.npz"),
        "user_map": {int(v): i for i, v in enumerate(np.load(MODEL_DIR / "cf_user_ids.npy"))},
        "item_map": {int(v): i for i, v in enumerate(np.load(MODEL_DIR / "cf_item_ids.npy"))},
    }


def _rank_dict(movie_ids, scores, seen, n=200):
    scores = np.asarray(scores).ravel()
    if len(scores) != len(movie_ids):
        raise ValueError("Candidate IDs and score vector have different lengths.")
    valid = np.isfinite(scores)
    if seen:
        valid &= ~np.isin(movie_ids, np.fromiter(seen, dtype=np.int64))
    idx = np.flatnonzero(valid)
    if len(idx) == 0 or np.allclose(scores[idx].max(), scores[idx].min()):
        return {}
    top = idx[np.argpartition(scores[idx], -min(n, len(idx)))[-min(n, len(idx)):]]
    top = top[np.argsort(scores[top])[::-1]]
    return {int(movie_ids[i]): rank for rank, i in enumerate(top, start=1)}


def recommend_for_user(user_id: int, train_user_ratings: pd.DataFrame,
                       catalog: pd.DataFrame, popularity: pd.DataFrame,
                       content_matrix, content_movie_ids, artifacts: dict,
                       top_k: int = 10):
    """Produce popularity, content, item-CF, MF and rank-fused hybrid lists."""
    history = train_user_ratings[train_user_ratings.userId == int(user_id)]
    seen = set(history.movieId.astype(int).tolist())
    pop_ids = popularity.movieId.to_numpy(dtype=np.int64)
    pop_scores = popularity.bayesian_score.to_numpy(dtype=np.float32)
    pop_ranks = _rank_dict(pop_ids, pop_scores, seen, n=300)

    content_map = {int(mid): i for i, mid in enumerate(content_movie_ids)}
    liked = history[history.rating >= 3.5].copy()
    seed_pairs = [(content_map[int(r.movieId)], max(float(r.rating) - 2.5, 0.1))
                  for r in liked.itertuples() if int(r.movieId) in content_map]
    if seed_pairs:
        seed_idx = np.asarray([x[0] for x in seed_pairs], dtype=np.int32)
        weights = np.asarray([x[1] for x in seed_pairs], dtype=np.float32)
        profile = csr_matrix(weights.reshape(1, -1)) @ content_matrix[seed_idx]
        content_scores = (profile @ content_matrix.T).toarray().ravel()
    else:
        content_scores = np.zeros(len(content_movie_ids), dtype=np.float32)
    content_ranks = _rank_dict(content_movie_ids, content_scores, seen, n=300)

    item_ids, item_map = artifacts["item_ids"], artifacts["item_map"]
    similarity = artifacts["item_similarity"]
    cf_score = np.zeros(len(item_ids), dtype=np.float32)
    mean_rating = float(history.rating.mean()) if len(history) else 3.5
    for r in history.itertuples():
        idx = item_map.get(int(r.movieId))
        if idx is not None:
            weight = max(float(r.rating) - mean_rating, 0.0)
            if weight > 0:
                cf_score += weight * similarity.getrow(idx).toarray().ravel()
    cf_ranks = _rank_dict(item_ids, cf_score, seen, n=300)

    user_idx = artifacts["user_map"].get(int(user_id))
    if user_idx is not None:
        mf_score = artifacts["user_factors"][user_idx] @ artifacts["item_factors"].T
    else:
        mf_score = np.zeros(len(item_ids), dtype=np.float32)
    mf_ranks = _rank_dict(item_ids, mf_score, seen, n=300)

    weights = {"popularity": 0.10, "content": 0.30, "item_cf": 0.30, "matrix_factorization": 0.30}
    fused = {}
    for ranks, weight in [(pop_ranks, weights["popularity"]), (content_ranks, weights["content"]),
                          (cf_ranks, weights["item_cf"]), (mf_ranks, weights["matrix_factorization"])]:
        for mid, rank in ranks.items():
            fused[mid] = fused.get(mid, 0.0) + weight / (60 + rank)
    hybrid_ranks = {mid: rank for rank, (mid, _) in enumerate(
        sorted(fused.items(), key=lambda x: x[1], reverse=True)[:max(300, top_k)], start=1
    )}
    rankers = {
        "Popularity": pop_ranks, "Content-based": content_ranks,
        "Collaborative item-item": cf_ranks, "Matrix factorization": mf_ranks, "Hybrid": hybrid_ranks,
    }
    by_id = catalog.set_index("movieId")
    result = {}
    for name, ranks in rankers.items():
        ordered = sorted(ranks.items(), key=lambda x: x[1])[:top_k]
        rows = []
        for mid, rank in ordered:
            if mid in by_id.index:
                r = by_id.loc[mid]
                rows.append({"movieId": mid, "title": r.title, "genres": r.genres, "rank": rank, "model": name})
        result[name] = pd.DataFrame(rows)
    return result
