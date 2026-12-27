# Hybrid Personalised Movie Recommendation System

**MovieLens 32M | Python | Content-based filtering | Collaborative filtering | Matrix factorisation | Hybrid ranking | Streamlit**

An end-to-end recommendation-system portfolio project built with Python, Pandas, SciPy sparse matrices, scikit-learn and Streamlit. It compares five approaches: popularity, content-based TF-IDF, item-item collaborative filtering, TruncatedSVD matrix factorisation and weighted reciprocal-rank hybrid fusion.

## Project scope

The full MovieLens 32M archive contains **32,000,204 ratings**, **200,948 users**, **87,585 movie catalogue rows**, and **2,000,072 tag applications**. The full ratings file is audited in chunks. To keep model training manageable on a typical laptop, the collaborative and matrix-factorisation models use a deterministic sample of 12,000 user IDs (11,560 eligible users in the supplied run) and the 3,000 most popular training-period movies. The content and popularity components use the wider catalogue.

## Methods

| Component | Method |
|---|---|
| Popularity baseline | Bayesian weighted average rating |
| Content-based | TF-IDF over movie title, genres and pre-2022 tags |
| Collaborative filtering | Item-item cosine similarity from co-rating patterns |
| Matrix factorisation | 32-component TruncatedSVD on sparse user-item ratings |
| Hybrid | Weighted reciprocal-rank fusion of the base recommenders |

Chronological design: training through 2021, validation in 2022, final held-out test in 2023. Tags after the training cutoff are excluded from text features. A held-out rating of 4.0+ is considered relevant. Models are assessed using Precision@10, Recall@10, NDCG@10 and catalogue coverage.

## Held-out results (2023)

Evaluation sample: 252 eligible users.

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalogue coverage |
|---|---:|---:|---:|---:|
| Popularity | 0.0234 | 0.0199 | 0.0227 | 0.0480% |
| Content-based | 0.0508 | 0.0363 | 0.0664 | 0.3505% |
| Item-item collaborative | 0.0607 | 0.0397 | 0.0769 | 0.3014% |
| Matrix factorisation | **0.0778** | 0.0471 | **0.0975** | **0.5047%** |
| Hybrid | 0.0726 | **0.0540** | 0.0955 | 0.3414% |

Matrix factorisation has the strongest Precision@10 and NDCG@10 in this test; hybrid fusion has the strongest Recall@10. The hybrid does not win every metric. These are offline sample metrics, not evidence of real-world satisfaction or causal uplift.

## Repository structure

- `src/`: data audit, EDA, recommenders, evaluation and pipeline.
- `notebooks/`: five reproducible Jupyter notebooks.
- `dashboard/app.py`: Streamlit interface for existing-user and favourite-movie profiles.
- `sql/schema.sql`: optional relational schema.
- `docs/`: results, deployment notes and visualisations.
- `tests/`: unit tests.
- `data/README.md`: source, download and data-use instructions.

## Setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download MovieLens 32M from [GroupLens](https://grouplens.org/datasets/movielens/32m/) and place `ml-32m.zip` in `raw_data/`. Do not commit the archive. See [data/README.md](data/README.md).

Run the pipeline:

```powershell
python run_project.py
python -m streamlit run dashboard/app.py
```

The full local bundle includes generated model and processed-data assets so the dashboard can be used immediately. A clean GitHub checkout excludes raw data, processed data and model binaries by default; run the pipeline after downloading the dataset before launching the dashboard. Streamlit Cloud deployment requires a separate curated asset bundle or a reproducible build step; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limitations and future work

- Collaborative and factorisation models use a deterministic user sample and a 3,000-item head catalogue, not the full user-item matrix.
- TruncatedSVD is a practical low-rank baseline, not full biased explicit-feedback ALS or a neural recommender.
- Evaluation includes sampled existing users with sufficient history and at least one relevant held-out rating; it does not represent all users or cold-start users.
- Cold-start suggestions rely on selected favourite movies and content metadata.
- MovieLens catalogue metadata does not include poster images.
- No demographic features are supplied; demographic personalisation or fairness claims are not made.
- Future work: ALS/LightFM, learning-to-rank, popularity debiasing, diversity/novelty metrics and online A/B tests.

## Data terms and licence

The Python code is licensed under MIT. MovieLens data remain subject to the separate GroupLens terms and attribution requirements. The MovieLens dataset licence restricts commercial or revenue-bearing use without permission; see the dataset's included README. The MIT code licence does not override the dataset terms.

## Citation

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4). https://doi.org/10.1145/2827872
