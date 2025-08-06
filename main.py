from fastapi import FastAPI, Query
import pandas as pd

app = FastAPI()
df = pd.read_csv("fandango_scrape.csv")[["FILM", "STARS", "RATING", "VOTES"]]


@app.get("/")
def home():
    return {"message": "Welcome to the Movies API (FILM, STARS, RATING, VOTES)"}


@app.get("/movies")
def get_movies(
    # min_film: float = Query(0.0),
    min_rating: float = Query(0.0),
    min_votes: int = Query(0),
):
    filtered = df[
        # (df["FILM"] >= min_film)
        (df["RATING"] >= min_rating)
        & (df["VOTES"] >= min_votes)
    ]
    return filtered.to_dict(orient="records")
