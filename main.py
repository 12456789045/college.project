
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LinearRegression
import io


app = FastAPI(
    title="🎬 Professional Movie API",
    description="Access IMDb & multi-site movie data, user reviews, graphs, and ML-based rating predictions",
    version="1.2"
)


imdb_df = pd.read_csv("fandango_scrape.csv")
ratings_df = pd.read_csv("all_sites_scores.csv")

# Data Cleaning
imdb_df[['STARS','RATING','VOTES']] = imdb_df[['STARS','RATING','VOTES']].fillna(0)
ratings_df[['RottenTomatoes','RottenTomatoes_User','Metacritic','Metacritic_User','IMDB',
            'Metacritic_user_vote_count','IMDB_user_vote_count']] = \
            ratings_df[['RottenTomatoes','RottenTomatoes_User','Metacritic','Metacritic_User','IMDB',
                        'Metacritic_user_vote_count','IMDB_user_vote_count']].fillna(0)

# Add IMDb links
imdb_df['IMDb_Link'] = imdb_df['FILM'].apply(lambda x: f"https://www.imdb.com/find?q={x.replace(' ', '+')}")
ratings_df['IMDb_Link'] = ratings_df['FILM'].apply(lambda x: f"https://www.imdb.com/find?q={x.replace(' ', '+')}")


# Normalization Helper
def normalize(df, col):
    if col not in df.columns:
        return pd.Series([0]*len(df))
    return (df[col] - df[col].min()) / (df[col].max() - df[col].min())

imdb_df["norm_stars"] = normalize(imdb_df, "STARS")
imdb_df["norm_rating"] = normalize(imdb_df, "RATING")
imdb_df["norm_votes"] = normalize(imdb_df, "VOTES")
ratings_df["norm_rotten"] = normalize(ratings_df, "RottenTomatoes")
ratings_df["norm_rt_user"] = normalize(ratings_df, "RottenTomatoes_User")
ratings_df["norm_metacritic"] = normalize(ratings_df, "Metacritic")
ratings_df["norm_mc_user"] = normalize(ratings_df, "Metacritic_User")
ratings_df["norm_imdb"] = normalize(ratings_df, "IMDB")
ratings_df["norm_mc_votes"] = normalize(ratings_df, "Metacritic_user_vote_count")
ratings_df["norm_imdb_votes"] = normalize(ratings_df, "IMDB_user_vote_count")

# User Reviews Memory

user_reviews = []

# ML Model: IMDb Prediction
train_df = ratings_df[['RottenTomatoes','Metacritic','IMDB']].copy()
X = train_df[['RottenTomatoes','Metacritic']]
y = train_df['IMDB']
linreg = LinearRegression()
linreg.fit(X, y)

# Utility Functions

def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)
    return filename

def safe_get_film_data(df, film_name):
    film_data = df[df['FILM'].str.lower() == film_name.lower()]
    if film_data.empty:
        raise HTTPException(status_code=404, detail=f"Film '{film_name}' not found.")
    return film_data.iloc[0]


# API Endpoints
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "🎬 Professional Movie API",
        "description": "Endpoints to fetch IMDb data, ratings, plots, reviews, and predict IMDb ratings.",
        "endpoints": [
            "/imdb", "/ratings", "/top", "/plot_imdb", "/plot_ratings", "/plot_comparison",
            "/plot_all_scores", "/plot_correlation", "/review", "/reviews", "/predict_rating"
        ]
    }

# IMDb Data 
@app.get("/imdb", tags=["IMDb"])
def get_imdb(min_rating: float = 0.0, min_votes: int = 0, sort_by: str = "RATING", descending: bool = True, limit: int = 50):
    df = imdb_df[(imdb_df["RATING"] >= min_rating) & (imdb_df["VOTES"] >= min_votes)]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=not descending)
    return JSONResponse(content=df.head(limit).to_dict(orient="records"))

#  Multi-site Ratings 
@app.get("/ratings", tags=["Ratings"])
def get_ratings(min_rating: float = 0.0, min_votes: int = 0, sort_by: str = "IMDB", descending: bool = True, limit: int = 50):
    df = ratings_df[(ratings_df["IMDB"] >= min_rating) & (ratings_df.get("IMDB_user_vote_count",0) >= min_votes)]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=not descending)
    return JSONResponse(content=df.head(limit).to_dict(orient="records"))

#  Top Movies 
@app.get("/top", tags=["IMDb"])
def top_movies(n: int = 10):
    df = imdb_df.sort_values("RATING", ascending=False).head(n)
    return JSONResponse(content=df.to_dict(orient="records"))

#IMDb Plot 
@app.get("/plot_imdb", tags=["Plots"])
def plot_imdb():
    top10 = imdb_df.sort_values("RATING", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(12,6))
    ax.bar(top10["FILM"], top10["RATING"], color="skyblue")
    ax.set_xticklabels(top10["FILM"], rotation=45, ha="right")
    ax.set_ylabel("IMDb Rating")
    ax.set_title("Top 10 IMDb Movies")
    file_path = save_plot(fig, "plot_imdb.png")
    return FileResponse(file_path, media_type="image/png")

# Ratings Scatter Plot 
@app.get("/plot_ratings", tags=["Plots"])
def plot_ratings():
    fig, ax = plt.subplots(figsize=(12,6))
    X_vals = ratings_df["RottenTomatoes"].values.reshape(-1,1)
    y_vals = ratings_df["IMDB"].values
    ax.scatter(X_vals, y_vals, color="red", alpha=0.7)
    model = LinearRegression()
    model.fit(X_vals, y_vals)
    ax.plot(X_vals, model.predict(X_vals), color="blue", linewidth=2)
    ax.set_xlabel("Rotten Tomatoes (%)")
    ax.set_ylabel("IMDb Rating")
    ax.set_title("Rotten Tomatoes vs IMDb with Regression Line")
    file_path = save_plot(fig, "plot_ratings.png")
    return FileResponse(file_path, media_type="image/png")

# Combined Scores Plot 
@app.get("/plot_all_scores", tags=["Plots"])
def plot_all_scores():
    top20 = ratings_df.head(20)
    fig, ax = plt.subplots(figsize=(16,7))
    x = np.arange(len(top20))
    width = 0.15
    ax.bar(x - 1.5*width, top20['RottenTomatoes'], width, label='RottenTomatoes')
    ax.bar(x - 0.5*width, top20['RottenTomatoes_User'], width, label='RottenTomatoes_User')
    ax.bar(x + 0.5*width, top20['Metacritic'], width, label='Metacritic')
    ax.bar(x + 1.5*width, top20['Metacritic_User'], width, label='Metacritic_User')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{film}\n({link})" for film, link in zip(top20['FILM'], top20['IMDb_Link'])], rotation=90, fontsize=8)
    ax.set_ylabel("Scores")
    ax.set_title("Top 20 Movies: All Scores Comparison")
    ax.legend()
    file_path = save_plot(fig, "plot_all_scores.png")
    return FileResponse(file_path, media_type="image/png")

#Correlation Heatmap 
@app.get("/plot_correlation", tags=["Plots"])
def plot_correlation():
    fig, ax = plt.subplots(figsize=(8,6))
    corr = ratings_df[['RottenTomatoes','RottenTomatoes_User','Metacritic','Metacritic_User','IMDB']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    ax.set_title("Correlation Heatmap")
    file_path = save_plot(fig, "plot_correlation.png")
    return FileResponse(file_path, media_type="image/png")

# Comparison Plot 
@app.get("/plot_comparison", tags=["Plots"])
def plot_comparison(film: str = Query(..., description="Film title to compare")):
    row = safe_get_film_data(ratings_df, film)
    ratings = {
        "IMDb": row["IMDB"]/2,
        "RottenTomatoes": row["RottenTomatoes"]/20,
        "Metacritic": row["Metacritic"]/20
    }
    user_ratings = [r["user_rating"] for r in user_reviews if r["film"].lower() == film.lower()]
    if user_ratings:
        ratings["User Avg"] = sum(user_ratings)/len(user_ratings)
    fig, ax = plt.subplots(figsize=(8,6))
    ax.bar(ratings.keys(), ratings.values(), color="skyblue")
    ax.set_ylabel("Rating (0–5)")
    ax.set_title(f"Ratings Comparison for {film}")
    ax.set_ylim(0,5)
    file_path = save_plot(fig, f"plot_comparison_{film}.png")
    return FileResponse(file_path, media_type="image/png")

#  User Reviews 
class Review(BaseModel):
    film: str
    user_rating: float
    comment: str

@app.post("/review", tags=["Reviews"])
def add_review(review: Review):
    user_reviews.append(review.dict())
    return {"message": "✅ Review added", "review": review.dict()}

@app.get("/reviews", tags=["Reviews"])
def get_reviews():
    return {"reviews": user_reviews}

# Predict IMDb Rating 
@app.get("/predict_rating", tags=["ML"])
def predict_rating(rotten: float = Query(..., ge=0, le=100), metacritic: float = Query(..., ge=0, le=100)):
    pred = linreg.predict(np.array([[rotten, metacritic]]))[0]
    return {"predicted_imdb_rating": round(float(pred),2)}










