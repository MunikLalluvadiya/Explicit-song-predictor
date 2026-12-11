import joblib
import pandas as pd

model = joblib.load("models/random_forest_explicit.pkl")
cols = joblib.load("models/feature_columns.pkl")

popularity = 60
duration_ms = 210000
danceability = 0.8
energy = 0.7
loudness = -6.5
speechiness = 0.35
acousticness = 0.1
instrumentalness = 0.0
liveness = 0.12
valence = 0.6
tempo = 120
genre = "hip-hop"

row = pd.DataFrame(0.0, index=[0], columns=cols) # create dataframe
row["popularity"] = popularity
row["duration_ms"] = duration_ms
row["danceability"] = danceability
row["energy"] = energy
row["loudness"] = loudness
row["speechiness"] = speechiness
row["acousticness"] = acousticness
row["instrumentalness"] = instrumentalness
row["liveness"] = liveness
row["valence"] = valence
row["tempo"] = tempo

if "track_genre_" + genre in cols:      # give track_genre a value  1 if it exists in the columns
    row["track_genre_" + genre] = 1

prob = model.predict_proba(row)[0, 1]
print("Explicit probability:", round(prob, 2))
print("EXPLICIT" if prob >= 0.46 else "NOT EXPLICIT")