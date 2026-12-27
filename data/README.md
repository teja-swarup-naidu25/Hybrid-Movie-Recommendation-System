# Dataset setup — MovieLens 32M

## Download

Download the official **MovieLens 32M** archive from GroupLens:

https://grouplens.org/datasets/movielens/32m/

Place the downloaded file here:

`raw_data/ml-32m.zip`

The project reads CSV files directly from the ZIP; extracting it first is not required. The archive should contain ratings.csv, movies.csv, tags.csv, links.csv, README.txt and checksums.txt.

## Dataset facts from the supplied archive

- 32,000,204 explicit ratings.
- 200,948 anonymised users.
- 87,585 movie catalogue records.
- 84,432 movies with at least one rating.
- 2,000,072 tag applications.
- Rating scale: 0.5 to 5.0 stars in half-star increments.
- Timestamp range: January 1995 to October 2023.

No user demographic attributes are included. User IDs are anonymised.

## Licence and citation

Read the complete `ml-32m/README.txt` inside the archive and check official GroupLens terms before reuse or redistribution. The dataset has restrictions on commercial or revenue-bearing use without prior permission, requires acknowledgement in resulting publications, and prohibits implying endorsement by the University of Minnesota or GroupLens.

Cite: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. https://doi.org/10.1145/2827872

## Processing design

- Full ratings are read in chunks for exact counts, time distributions and popularity aggregates.
- A deterministic sample of 12,000 user IDs is selected; 11,560 users met the minimum of five pre-2022 training ratings in the supplied run.
- Chronological split: training through 2021, validation in 2022, final test in 2023.
- Tags timestamped on or after 2022-01-01 UTC are excluded from content text.
- Collaborative filtering and matrix factorisation use the 3,000 most popular training-period movies to keep sparse matrix operations manageable on a typical laptop.

The model sample is a compute-conscious approximation, not a claim that collaborative models were fit on every one of the 32 million ratings.
