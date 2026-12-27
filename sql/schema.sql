-- Optional MySQL schema for storing catalogue and user interaction records.
-- The core recommendation pipeline does not require MySQL.

CREATE DATABASE IF NOT EXISTS movie_recommender
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE movie_recommender;

CREATE TABLE IF NOT EXISTS movies (
    movie_id BIGINT PRIMARY KEY,
    title VARCHAR(512) NOT NULL,
    genres VARCHAR(512),
    imdb_id BIGINT NULL,
    tmdb_id BIGINT NULL,
    INDEX idx_movies_title (title(191))
);

CREATE TABLE IF NOT EXISTS user_ratings (
    user_id BIGINT NOT NULL,
    movie_id BIGINT NOT NULL,
    rating DECIMAL(2,1) NOT NULL,
    rated_at_utc DATETIME NOT NULL,
    PRIMARY KEY (user_id, movie_id),
    CONSTRAINT fk_ratings_movie FOREIGN KEY (movie_id) REFERENCES movies(movie_id),
    INDEX idx_ratings_movie (movie_id),
    INDEX idx_ratings_user_timestamp (user_id, rated_at_utc)
);

CREATE TABLE IF NOT EXISTS recommendation_runs (
    run_id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id BIGINT NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    created_at_utc TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_recommendation_user_created (user_id, created_at_utc)
);

CREATE TABLE IF NOT EXISTS recommendation_items (
    run_id BIGINT NOT NULL,
    position SMALLINT NOT NULL,
    movie_id BIGINT NOT NULL,
    score DOUBLE NULL,
    PRIMARY KEY (run_id, position),
    CONSTRAINT fk_recommendation_run FOREIGN KEY (run_id) REFERENCES recommendation_runs(run_id),
    CONSTRAINT fk_recommendation_movie FOREIGN KEY (movie_id) REFERENCES movies(movie_id)
);
