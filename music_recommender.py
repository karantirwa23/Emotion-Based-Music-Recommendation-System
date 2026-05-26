import pandas as pd
import math
import urllib.parse

# Load FINAL dataset
df = pd.read_csv(
    "bollywood_emotion_dataset_FER_ready_1990_2025_FINAL.csv"
)

# -------------------------------------------------
# FER → Dataset emotion normalization (CRITICAL)
# -------------------------------------------------
FER_TO_DATASET_EMOTION = {
    "Angry": "Anger",      # 🔑 only mismatch
    "Happy": "Happy",
    "Sad": "Sad",
    "Neutral": "Neutral",
    "Fear": "Fear",
    "Disgust": "Disgust",
    "Surprise": "Surprise"
}

# -------------------------------------------------
# Helpers
# -------------------------------------------------
def clean(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)

def youtube_search_link(song_name, artist_name):
    query = f"{song_name} {artist_name}"
    return (
        "https://www.youtube.com/results?search_query=" +
        urllib.parse.quote_plus(query)
    )

# -------------------------------------------------
# Recommendation logic
# -------------------------------------------------
def recommend_songs(fer_emotion, n=10):
    """
    Takes FER emotion (Angry, Happy, Sad, etc.)
    Returns emotion-matched songs from dataset
    """

    # Normalize FER emotion to dataset label
    dataset_emotion = FER_TO_DATASET_EMOTION.get(fer_emotion)

    if not dataset_emotion:
        return []

    # Filter dataset
    filtered = df[
        df["emotion_final"].str.lower() ==
        dataset_emotion.lower()
    ]

    if filtered.empty:
        return []

    sampled = filtered.sample(min(n, len(filtered)))

    songs = []
    for _, row in sampled.iterrows():
        song_name = clean(row.get("song_name"))
        artist_name = clean(row.get("artist_name"))

        songs.append({
            "song_name": song_name,
            "artist_name": artist_name,
            "movie_name": clean(row.get("movie_name")),
            "release_year": clean(row.get("release_year")),
            "mood": clean(row.get("mood_tag")),
            "youtube_link": youtube_search_link(song_name, artist_name)
        })

    return songs
