import joblib
import pandas as pd
import streamlit as st

st.title("Explicit Song Predictor")
st.write("Change the values below (or keep the defaults) and click Predict.")


@st.cache_resource
def load():
    model = joblib.load("models/random_forest_explicit.pkl")
    cols = joblib.load("models/feature_columns.pkl")
    return model, cols


model, cols = load()
genres = sorted(c.replace("track_genre_", "") for c in cols if c.startswith("track_genre_"))

popularity = st.slider("popularity", 0, 100, 60)
duration_ms = st.number_input("duration_ms", value=210000)
danceability = st.slider("danceability", 0.0, 1.0, 0.8)
energy = st.slider("energy", 0.0, 1.0, 0.7)
loudness = st.slider("loudness (dB)", -60.0, 0.0, -6.5)
speechiness = st.slider("speechiness", 0.0, 1.0, 0.35)
acousticness = st.slider("acousticness", 0.0, 1.0, 0.1)
instrumentalness = st.slider("instrumentalness", 0.0, 1.0, 0.0)
liveness = st.slider("liveness", 0.0, 1.0, 0.12)
valence = st.slider("valence", 0.0, 1.0, 0.6)
tempo = st.slider("tempo (BPM)", 40, 220, 120)
genre = st.selectbox("genre", genres, index=genres.index("hip-hop") if "hip-hop" in genres else 0)

if st.button("Predict"):
    row = pd.DataFrame(0.0, index=[0], columns=cols)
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
    row["track_genre_" + genre] = 1

    prob = model.predict_proba(row)[0, 1]
    st.write("Explicit probability:", round(prob, 2))
    if prob >= 0.46:
        st.error("EXPLICIT")
        st.write("Explicit means the song likely has adult or abusive lyrics (bad words).")
    else:
        st.success("NOT EXPLICIT")
        st.write("Not explicit means the song is likely clean, with not abusive lyrics.")