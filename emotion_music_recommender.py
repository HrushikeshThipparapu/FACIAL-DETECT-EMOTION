import os
import threading
import tkinter
from tkinter import END, Y, Label, Button, Scrollbar, Text, messagebox, ttk
from tkinter.filedialog import askopenfilename

import cv2
import numpy as np
from playsound import playsound

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import img_to_array
except ImportError:
    from keras.models import load_model
    from keras.preprocessing.image import img_to_array


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTION_MODEL_PATH = os.path.join(BASE_DIR, "models", "haarcascade_frontalface_default.xml")
EMOTION_MODEL_PATH = os.path.join(BASE_DIR, "models", "_mini_XCEPTION.106-0.65.hdf5")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
SONGS_DIR = os.path.join(BASE_DIR, "songs")

EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]

if not os.path.isfile(DETECTION_MODEL_PATH):
    raise FileNotFoundError(f"Haar cascade model not found: {DETECTION_MODEL_PATH}")
if not os.path.isfile(EMOTION_MODEL_PATH):
    raise FileNotFoundError(f"Emotion CNN model not found: {EMOTION_MODEL_PATH}")

face_detection = cv2.CascadeClassifier(DETECTION_MODEL_PATH)
if face_detection.empty():
    raise RuntimeError(f"Failed to load Haar cascade classifier: {DETECTION_MODEL_PATH}")
emotion_classifier = load_model(EMOTION_MODEL_PATH, compile=False)

filename = ""
frame = None
faces = ()


def upload_image():
    global filename
    selected = askopenfilename(initialdir=IMAGES_DIR if os.path.isdir(IMAGES_DIR) else BASE_DIR)
    if selected:
        filename = selected
        pathlabel.config(text=filename)


def preprocess():
    global frame, faces
    text.delete("1.0", END)
    if not filename or not os.path.exists(filename):
        messagebox.showwarning("No Image", "Please upload a face image first.")
        return

    gray = cv2.imread(filename, 0)
    if gray is None:
        messagebox.showerror("Invalid Image", "Could not read the selected image file.")
        return

    frame = gray
    faces = face_detection.detectMultiScale(
        frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    text.insert(END, "Total number of faces detected : " + str(len(faces)))


def detect_emotion():
    global faces
    if frame is None or len(faces) == 0:
        messagebox.showinfo("Emotion Prediction Screen", "No face detected in uploaded image.")
        return

    primary_face = sorted(faces, reverse=True, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))[0]
    (fX, fY, fW, fH) = primary_face
    roi = frame[fY:fY + fH, fX:fX + fW]
    roi = cv2.resize(roi, (48, 48))
    roi = roi.astype("float") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)

    preds = emotion_classifier.predict(roi)[0]
    label = EMOTIONS[preds.argmax()]
    messagebox.showinfo("Emotion Prediction Screen", "Emotion Detected As : " + label)

    match_key = "surprise" if label == "surprised" else label
    matched_songs = []
    if os.path.isdir(SONGS_DIR):
        for _, _, files in os.walk(SONGS_DIR):
            for file in files:
                if match_key in file.lower() and file.lower().endswith((".mp3", ".wav")):
                    matched_songs.append(file)

    if not matched_songs:
        matched_songs = ["No matching track in songs/"]
    songslist.configure(values=matched_songs)
    songslist.current(0)


def _play_audio_worker(song_path):
    try:
        playsound(song_path)
    except Exception as exc:
        main.after(0, lambda err=exc: messagebox.showerror("Playback Error", f"Could not play audio: {err}"))


def play_song():
    name = songslist.get()
    song_path = os.path.join(SONGS_DIR, name)
    if not os.path.isfile(song_path):
        messagebox.showwarning(
            "Song Not Found",
            f"Add audio files (e.g., happy.mp3, sad.mp3) inside '{SONGS_DIR}' before playing.",
        )
        return
    threading.Thread(target=_play_audio_worker, args=(song_path,), daemon=True).start()


main = tkinter.Tk()
main.title("EMOTION BASED MUSIC RECOMMENDATION SYSTEM")
main.geometry("1200x600")
main.config(bg="brown")

title_font = ("times", 18, "bold")
btn_font = ("times", 14, "bold")
log_font = ("times", 12, "bold")

title = Label(
    main,
    text="EMOTION BASED MUSIC RECOMMENDATION SYSTEM",
    bg="brown",
    fg="white",
    font=title_font,
    height=2,
    width=80,
)
title.place(x=5, y=5)

Button(main, text="Upload Image With Face", command=upload_image, font=btn_font).place(x=50, y=100)

pathlabel = Label(main, bg="brown", fg="white", font=btn_font)
pathlabel.place(x=320, y=100)

Button(main, text="Preprocess & Detect Face in Image", command=preprocess, font=btn_font).place(x=50, y=150)
Button(main, text="Detect Emotion", command=detect_emotion, font=btn_font).place(x=50, y=200)

Label(main, text="Predicted Song", bg="brown", fg="white", font=btn_font).place(x=610, y=200)

songslist = ttk.Combobox(main, values=["Song List"], font=btn_font)
songslist.place(x=780, y=205)
songslist.current(0)

Button(main, text="Play Song", command=play_song, font=btn_font).place(x=50, y=250)

text = Text(main, height=10, width=128, font=log_font)
scroll = Scrollbar(main, command=text.yview)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=310)
scroll.place(x=1165, y=310, height=205)

main.mainloop()
