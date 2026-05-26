import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import time
import torch
import timm
import torch.nn.functional as F
from flask import Flask, render_template, Response, jsonify, request
from mtcnn import MTCNN
from collections import deque, Counter
import urllib.parse

from music_recommender import recommend_songs

# ---------------- Flask ----------------
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- Model ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=7)
model.load_state_dict(
    torch.load("fer_efficientnet_b0_paper.pth", map_location=device)
)
model.to(device)
model.eval()

EMOTIONS = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise", "Neutral"
]

detector = MTCNN()

# ---------------- State ----------------
emotion_buffer = deque(maxlen=15)

live_emotion = "Neutral"
current_voted_emotion = "Neutral"
final_emotion = "Neutral"

songs_list = []
detecting = True

DETECTION_TIME = 10
CONF_THRESHOLD = 0.40

last_frame = None

# ---------------- Webcam ---------------
def gen_frames():
    global final_emotion, songs_list, detecting
    global last_frame, live_emotion, current_voted_emotion

    cap = cv2.VideoCapture(0)
    start_time = time.time()
    face_box = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        elapsed = time.time() - start_time

        if elapsed >= DETECTION_TIME:
            detecting = False
            cap.release()

            if emotion_buffer:
                final_emotion = Counter(emotion_buffer).most_common(1)[0][0]
            else:
                final_emotion = current_voted_emotion

            songs_list = recommend_songs(final_emotion)
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(rgb)

        if faces:
            face_box = faces[0]["box"]

        if face_box:
            x, y, w, h = face_box
            face = frame[y:y+h, x:x+w]

            if face.size > 0:
                face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face_gray = cv2.equalizeHist(face_gray)
                face_gray = cv2.resize(face_gray, (224, 224))
                face_rgb = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2RGB)
                face_rgb = face_rgb.astype("float32") / 255.0

                face_tensor = torch.tensor(face_rgb)\
                    .permute(2, 0, 1)\
                    .unsqueeze(0)\
                    .to(device)

                with torch.no_grad():
                    out = model(face_tensor)
                    prob = F.softmax(out, dim=1)
                    conf, pred = torch.max(prob, dim=1)

                live_emotion = EMOTIONS[pred.item()]

                if conf.item() >= CONF_THRESHOLD:
                    emotion_buffer.append(live_emotion)

                if emotion_buffer:
                    current_voted_emotion = Counter(emotion_buffer).most_common(1)[0][0]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, live_emotion, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        last_frame = frame.copy()

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

# ---------------- VOICE (LIVE) ----------------
@app.route("/voice_input", methods=["POST"])
def voice_input():
    data = request.get_json()
    text = data.get("text", "").lower()

    emotion_keywords = {
        "happy": "Happy",
        "sad": "Sad",
        "angry": "Angry",
        "fear": "Fear",
        "surprise": "Surprise",
        "neutral": "Neutral"
    }

    for word, emo in emotion_keywords.items():
        if word in text:
            songs = recommend_songs(emo)
            return jsonify({
                "type": "emotion",
                "emotion": emo,
                "songs": songs
            })

    link = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(text)

    return jsonify({
        "type": "search",
        "query": text,
        "link": link
    })

# ---------------- VOICE (UPLOAD / WHISPER) ----------------
# ---------------- Routes ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    return jsonify({
        "detecting": detecting,
        "emotion": final_emotion if not detecting else current_voted_emotion,
        "songs": songs_list
    })

# ---------------- Run ------------------
if __name__ == "__main__":
    app.run(debug=False, threaded=True)

