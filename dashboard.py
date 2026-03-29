import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import matplotlib.pyplot as plt

model = joblib.load("rf_music_mood_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")


df = pd.read_csv("SpotifyAudioFeaturesApril2019.csv")


st.title("Spotify Music Mood Classification Dashboard")

st.write("Select an artist and song to predict the mood using Spotify audio features.")

st.subheader("Select Song")

artist_list = sorted(df["artist_name"].dropna().unique())

selected_artist = st.selectbox(
    "Filter by Artist",
    ["All Artists"] + artist_list
)

if selected_artist != "All Artists":
    filtered_df = df[df["artist_name"] == selected_artist]
else:
    filtered_df = df

song_list = sorted(filtered_df["track_name"].dropna().unique())

selected_song = st.selectbox(
    "Choose a Song",
    song_list
)

song_data = filtered_df[filtered_df["track_name"] == selected_song].iloc[0]

st.subheader("Selected Song")

st.write("Song:", selected_song)
st.write("Artist:", song_data["artist_name"])


danceability = song_data["danceability"]
energy = song_data["energy"]
valence = song_data["valence"]
tempo = song_data["tempo"]
loudness = song_data["loudness"]
acousticness = song_data["acousticness"]
speechiness = song_data["speechiness"]
instrumentalness = song_data["instrumentalness"]
liveness = song_data["liveness"]

input_data = [[
    danceability,
    energy,
    valence,
    tempo,
    loudness,
    acousticness,
    speechiness,
    instrumentalness,
    liveness
]]

scaled_input = scaler.transform(input_data)
prediction = model.predict(scaled_input)
mood = encoder.inverse_transform(prediction)

st.subheader("Predicted Mood")
st.success(mood[0])

st.subheader("Audio Features")

feature_df = pd.DataFrame({
    "Feature":[
        "Danceability","Energy","Valence","Tempo",
        "Loudness","Acousticness","Speechiness",
        "Instrumentalness","Liveness"
    ],
    "Value":[
        danceability,energy,valence,tempo,
        loudness,acousticness,speechiness,
        instrumentalness,liveness
    ]
})

st.dataframe(feature_df)

st.header("Dataset Insights")

fig, ax = plt.subplots(figsize=(7,5))

hb = ax.hexbin(
    df["valence"],
    df["energy"],
    gridsize=40,
    cmap="viridis"
)

ax.set_xlabel("Valence")
ax.set_ylabel("Energy")
ax.set_title("Energy vs Valence Density")

cb = fig.colorbar(hb)
cb.set_label("Number of Songs")

st.pyplot(fig)

def get_mood(valence, energy):

    if valence >= 0.5 and energy >= 0.5:
        return "Happy"
    elif valence >= 0.5 and energy < 0.5:
        return "Calm"
    elif valence < 0.5 and energy >= 0.5:
        return "Energetic"
    else:
        return "Sad"

df["mood"] = df.apply(lambda row: get_mood(row["valence"], row["energy"]), axis=1)

fig2 = px.histogram(
    df,
    x="mood",
    title="Mood Distribution"
)

st.plotly_chart(fig2)

st.header("Feature Correlation")

corr = df.corr(numeric_only=True)

fig3 = px.imshow(corr)

st.plotly_chart(fig3)