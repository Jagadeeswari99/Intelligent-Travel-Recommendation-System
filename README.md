# Intelligent Travel Recommendation System - Canada
## MSc Data Science Project

## Project Overview

This project implements a hybrid travel recommendation system for Canadian destinations using synthetic tourism data inspired by public tourism and travel statistics.

The current system combines:

- Content-Based Filtering (CBF) using TF-IDF over destination tags plus scaled numeric features
- Collaborative Filtering (CF) using matrix factorisation with `scipy.sparse.linalg.svds`
- A hybrid ensemble that blends CBF, CF, and a simple popularity signal

The project includes a dataset generator, recommender pipeline, REST API, static presentation page, and analysis graphs.

## Project Structure

```text
travel_rec_system/
|-- data/
|   |-- generate_dataset.py
|   |-- destinations.csv
|   |-- users.csv
|   |-- ratings.csv
|   |-- weather.csv
|   |-- hotels.csv
|   |-- attractions.csv
|   `-- meals.csv
|-- src/
|   `-- recommender.py
|-- api/
|   `-- main.py
|-- graphs/
|   |-- generate_graphs.py
|   `-- *.png
|-- intelligent_travel_recommendation_system_canada.html
|-- requirements.txt
`-- README.md
```

## Datasets

All primary CSVs in this repository are generated locally by `data/generate_dataset.py`.

| File | Purpose |
|------|---------|
| `destinations.csv` | Destination catalogue with province, tags, cost, rating, seasons, and type |
| `users.csv` | Synthetic user profiles with budget, interests, season preference, and travel style |
| `ratings.csv` | Synthetic user-destination ratings used for collaborative filtering |
| `weather.csv` | Monthly destination weather and visitor index features |
| `hotels.csv` | Hotel options linked by `destination_id` |
| `attractions.csv` | Attractions linked by `destination_id` |
| `meals.csv` | Dining options linked by `destination_id` |

Current dataset sizes in the repo:

- 73 destinations
- 500 users
- 5,462 ratings
- 876 weather rows
- 250 hotel rows
- 250 attraction rows
- 250 meal rows

## Implemented ML Pipeline

1. Data loading from local CSV files
2. Feature engineering:
   - TF-IDF over destination tags
   - Min-max scaling for `avg_cost_day`, `avg_rating`, and weather-derived `visitor_index`
3. Content-based recommendation using cosine similarity
4. Collaborative filtering using truncated SVD over the user-destination rating matrix
5. Hybrid scoring:
   - `0.45 * CBF + 0.35 * CF + 0.20 * Popularity`
   - For cold-start users, the system falls back to a CBF-heavy blend
6. Constraint filtering by budget, province, and season
7. Offline evaluation with Precision@K, Recall@K, NDCG@K, and RMSE

## Important Scope Note

This repository currently demonstrates a working academic prototype. It does not implement several advanced ideas that may appear in earlier draft materials, such as:

- live ingestion from external APIs
- review-text sentiment modelling
- itinerary optimisation with Haversine distance checks
- diversity re-ranking
- automated grid-search tuning
- formal statistical significance testing

If you present this project, describe it as a synthetic-data hybrid recommender prototype rather than a production tourism intelligence platform.

## Evaluation

The code includes an offline evaluation routine in `src/recommender.py` and an API endpoint at `/metrics`.

The current evaluation is useful for demonstrating the pipeline, but it should be presented carefully:

- it is based on the synthetic dataset in this repo
- it is an offline evaluation, not a live user study
- it is best described as indicative prototype performance, not a final benchmark claim

For submission or viva use, prefer wording such as:

"The project includes an offline evaluation module reporting Precision@K, Recall@K, NDCG@K, and RMSE on the synthetic interaction dataset."

## Running the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate datasets

```bash
python data/generate_dataset.py
```

### 3. Run the recommender pipeline

```bash
python src/recommender.py
```

### 4. Generate analysis graphs

```bash
python graphs/generate_graphs.py
```

### 5. Start the API server

```bash
uvicorn api.main:app --reload
```

Open `http://localhost:8000/docs` for the API docs.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/recommend` | Return personalised recommendations |
| `GET` | `/destinations` | List destinations |
| `GET` | `/destinations/{dest_id}` | Return one destination |
| `GET` | `/users` | Return sample user profiles |
| `GET` | `/metrics` | Run offline evaluation |
| `GET` | `/provinces` | List represented provinces |
| `GET` | `/interests` | List supported interest tags |

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- FastAPI
- Pydantic

## Submission Advice

For a final-year project submission, the strongest framing is:

- hybrid recommender system
- synthetic Canadian tourism dataset
- explainable academic prototype
- offline evaluation and API demo

That framing matches the current codebase and is much easier to defend confidently.
