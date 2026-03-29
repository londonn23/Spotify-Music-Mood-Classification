import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ---------------------------
# 1 Load Dataset
# ---------------------------

df = pd.read_csv("SpotifyAudioFeaturesApril2019.csv")

# ---------------------------
# 2 Select Important Features
# ---------------------------

features = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "loudness",
    "acousticness",
    "speechiness",
    "instrumentalness",
    "liveness"
]

df = df[features]

# ---------------------------
# 3 Create Mood Labels
# ---------------------------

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

# ---------------------------
# 4 Encode Labels
# ---------------------------

encoder = LabelEncoder()

df["mood_label"] = encoder.fit_transform(df["mood"])

# ---------------------------
# 5 Train Test Split
# ---------------------------

X = df[features]
y = df["mood_label"]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------
# 6 Train Random Forest
# ---------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------
# 7 Evaluate Model
# ---------------------------

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))

# ---------------------------
# 8 Save Model
# ---------------------------

joblib.dump(model, "rf_music_mood_model.pkl")

joblib.dump(scaler, "scaler.pkl")

joblib.dump(encoder, "label_encoder.pkl")

print("Model Saved Successfully")