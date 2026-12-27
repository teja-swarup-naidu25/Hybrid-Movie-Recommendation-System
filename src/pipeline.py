"""End-to-end MovieLens 32M recommendation training pipeline."""
from __future__ import annotations
import json
import pandas as pd
from src.config import PROCESSED_DIR, REPORT_DIR, SAMPLE_USERS, EVAL_USERS
from src.data import load_or_build_inputs
from src.recommender import build_content_model
from src.evaluation import evaluate_models
from src.eda import generate_eda
from src.plots import create_model_plots


def run_pipeline(force: bool = False):
    print("[1/5] Auditing full MovieLens 32M archive and preparing sample...", flush=True)
    audit, catalog, sampled = load_or_build_inputs(force=force)
    print(f"Full ratings: {audit['ratings']:,}; catalogue: {len(catalog):,}; sample: {len(sampled):,}", flush=True)

    print("[2/5] Generating EDA charts...", flush=True)
    eda = generate_eda()

    print("[3/5] Building genre + historical-tag TF-IDF content model...", flush=True)
    content, movie_ids, vectorizer = build_content_model(catalog, force=force)
    print(f"Content matrix: {content.shape}; nnz={content.nnz:,}", flush=True)

    pop_2021 = pd.read_csv(PROCESSED_DIR / "training_popularity_2021.csv")
    print("[4/5] Training candidate models and evaluating on 2022 validation...", flush=True)
    validation, _, validation_info = evaluate_models(
        sampled, catalog, pop_2021, content, movie_ids,
        train_end_year=2021, eval_year=2022, save_final=False, max_users=EVAL_USERS
    )
    print(validation.to_string(index=False), flush=True)

    pop_2022 = pd.read_csv(PROCESSED_DIR / "training_popularity_2022.csv")
    print("[5/5] Refitting through 2022; evaluating once on 2023 holdout...", flush=True)
    test, artifacts, test_info = evaluate_models(
        sampled, catalog, pop_2022, content, movie_ids,
        train_end_year=2022, eval_year=2023, save_final=True, max_users=EVAL_USERS
    )
    print(test.to_string(index=False), flush=True)
    create_model_plots()
    (REPORT_DIR / "pipeline_complete.txt").write_text(
        "Pipeline finished. Models were fit on a deterministic sample of users.\n", encoding="utf-8"
    )
    result = {
        "dataset": audit, "eda": eda, "content_matrix_shape": list(content.shape),
        "content_matrix_nnz": int(content.nnz), "sample_users": int(sampled.userId.nunique()),
        "validation_2022": validation.to_dict(orient="records"),
        "test_2023": test.to_dict(orient="records"),
        "validation_design": validation_info, "test_design": test_info,
        "training_approximation": (
            f"Full source dataset audited in chunks; recommendation models fit using a deterministic sample "
            f"of up to {SAMPLE_USERS:,} users and up to 3,000 popular items for collaborative/MF components."
        ),
    }
    (REPORT_DIR / "project_results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2, default=str))
