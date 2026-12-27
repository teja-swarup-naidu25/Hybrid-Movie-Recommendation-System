# Verified results — MovieLens 32M

This page records the run produced from the uploaded archive.

## Dataset audit

| Measure | Result |
|---|---:|
| Explicit ratings | 32,000,204 |
| Unique users | 200,948 |
| Rated movies | 84,432 |
| Movie-catalogue rows | 87,585 |
| Tag applications in the official archive README | 2,000,072 |
| Sample user IDs requested | 12,000 |
| Eligible sampled users (at least 5 ratings through 2021) | 11,560 |
| Sample interactions | 1,868,477 |
| Training interactions through 2021 | 1,838,876 |
| Validation interactions in 2022 | 17,905 |
| Test interactions in 2023 | 11,696 |

## Model setup

- Popularity: Bayesian rating estimate with a prior equivalent to 50 observations.
- Content: TF-IDF from title, genres and tags posted before 2022-01-01 UTC.
- Item-item CF: cosine similarity of binary co-rating patterns, with up to 100 neighbours per item.
- Matrix factorisation: 32-component TruncatedSVD over the sparse user-item rating matrix for 3,000 popular items.
- Hybrid: reciprocal-rank fusion (popularity 0.10; content 0.30; item CF 0.30; MF 0.30).

The 2022 validation split used 334 eligible evaluation users. The final 2023 test split used 252 eligible evaluation users. A user was eligible if they had at least five training ratings and at least one 4-star-or-higher held-out rating.

## Final test results — 2023

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
|---|---:|---:|---:|---:|
| Popularity | 0.0234 | 0.0199 | 0.0227 | 0.0480% |
| Content-based | 0.0508 | 0.0363 | 0.0664 | 0.3505% |
| Collaborative item-item | 0.0607 | 0.0397 | 0.0769 | 0.3014% |
| Matrix factorisation | **0.0778** | 0.0471 | **0.0975** | **0.5047%** |
| Hybrid | 0.0726 | **0.0540** | 0.0955 | 0.3414% |

Matrix factorisation achieved the best test Precision@10 and NDCG@10. Hybrid fusion had the best Recall@10. The hybrid did not dominate all metrics.

## Interpretation limits

These are offline ranking metrics for a sample, not online A/B-test results. Model components use a deterministic user sample and 3,000-item head catalogue for memory-conscious training. The full archive is audited and used for popularity statistics. The dataset has no demographics or user attributes. No claim is made about real-world satisfaction, causality, or performance for every MovieLens user.
