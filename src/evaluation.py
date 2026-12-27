"""Ranking metrics and chronological offline evaluation."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.config import REPORT_DIR, EVAL_USERS, TOP_K
from src.recommender import fit_collaborative_models, recommend_for_user, save_model_artifacts


def ranking_metrics(recommended, relevant, k=10):
    rec = list(recommended[:k])
    rel = set(relevant)
    hits = [1 if x in rel else 0 for x in rec]
    precision = sum(hits) / k
    recall = sum(hits) / max(1, len(rel))
    dcg = sum(hit / np.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    ndcg = dcg / ideal if ideal else 0.0
    return precision, recall, ndcg


def evaluate_models(sampled: pd.DataFrame, catalog: pd.DataFrame, popularity: pd.DataFrame,
                    content_matrix, content_movie_ids, train_end_year: int,
                    eval_year: int, save_final: bool = False, max_users: int = EVAL_USERS,
                    top_k: int = TOP_K):
    train = sampled[sampled.year <= train_end_year].copy()
    test = sampled[sampled.year == eval_year].copy()
    user_relevant = test[test.rating >= 4.0].groupby("userId").movieId.apply(
        lambda x: set(x.astype(int))
    ).to_dict()
    user_counts = train.groupby("userId").size()
    eligible = [int(uid) for uid in user_relevant if user_counts.get(uid, 0) >= 5]
    if not eligible:
        raise RuntimeError(f"No eligible users found for evaluation year {eval_year}.")
    rng = np.random.default_rng(42)
    users = sorted(rng.choice(eligible, size=max_users, replace=False).tolist()) if len(eligible) > max_users else sorted(eligible)
    train_by_user = {int(uid): frame for uid, frame in train[train.userId.isin(users)].groupby("userId")}
    artifacts = fit_collaborative_models(train, popularity)
    if save_final:
        save_model_artifacts(artifacts)
    metric_records = []
    coverage = {name: set() for name in [
        "Popularity", "Content-based", "Collaborative item-item", "Matrix factorization", "Hybrid"
    ]}
    evaluated = 0
    for uid in users:
        history = train_by_user.get(uid)
        if history is None or history.empty:
            continue
        recommendations = recommend_for_user(
            uid, train_by_user[uid], catalog, popularity, content_matrix,
            content_movie_ids, artifacts, top_k=top_k
        )
        relevant = user_relevant.get(uid, set())
        evaluated += 1
        for name, rec_df in recommendations.items():
            ids = rec_df.movieId.astype(int).tolist() if not rec_df.empty else []
            p, r, ndcg = ranking_metrics(ids, relevant, top_k)
            metric_records.append({"userId": uid, "model": name, "precision_at_k": p,
                                   "recall_at_k": r, "ndcg_at_k": ndcg,
                                   "relevant_test_items": len(relevant)})
            coverage[name].update(ids)
    metrics = pd.DataFrame(metric_records)
    summary = metrics.groupby("model").agg(
        precision_at_k=("precision_at_k", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        ndcg_at_k=("ndcg_at_k", "mean"),
        users_evaluated=("userId", "nunique")
    ).reset_index()
    summary["catalog_coverage"] = summary.model.map(
        {name: len(items) / max(1, len(catalog)) for name, items in coverage.items()}
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORT_DIR / f"user_metrics_{eval_year}.csv", index=False)
    summary.to_csv(REPORT_DIR / f"model_comparison_{eval_year}.csv", index=False)
    info = {
        "train_end_year": train_end_year, "evaluation_year": eval_year,
        "users_evaluated": evaluated, "top_k": top_k,
        "relevant_rating_threshold": 4.0,
        "evaluation_note": "Chronological holdout: train interactions only up to train_end_year; evaluate ratings from eval_year. Evaluated users are a deterministic sample with at least five training ratings and at least one rating >= 4 in evaluation year.",
        "models": summary.to_dict(orient="records"),
    }
    (REPORT_DIR / f"evaluation_summary_{eval_year}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return summary, artifacts, info
