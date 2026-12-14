# Facial Emotion Detection & Music Recommendation System

Two complementary Python computer-vision applications for **facial emotion detection**:

1. **`realtime_emotion_detector.py`** — Lightweight real-time webcam face detection & emotion HUD built with **OpenCV Haar Cascades** and **NumPy**.
2. **`emotion_music_recommender.py`** — Desktop **Tkinter** application that classifies emotions from uploaded face images using a pre-trained **Mini-XCEPTION Keras CNN** (`_mini_XCEPTION.106-0.65.hdf5`) and recommends matching music tracks.

---

## Repository Structure

```text
facial-emotion-detection/
├── models/
│   ├── haarcascade_frontalface_default.xml   # OpenCV Haar Cascade face detector
│   └── _mini_XCEPTION.106-0.65.hdf5          # Pre-trained 7-class CNN emotion classifier
├── images/                                   # Sample facial expression images for testing
├── songs/                                    # Place local .mp3/.wav tracks here (gitignored)
├── realtime_emotion_detector.py              # Webcam real-time detection demo
├── emotion_music_recommender.py              # Tkinter GUI + CNN emotion music recommender
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Supported Emotion Classes

`angry`, `disgust`, `scared` / `fear`, `happy`, `sad`, `surprised` / `surprise`, `neutral`

---

## Prerequisites & Setup

- **Python** 3.8 – 3.11 (recommended for TensorFlow + `playsound==1.2.2`)
- Webcam (for `realtime_emotion_detector.py`)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## How to Run

### Option 1: Real-Time Webcam Emotion Detection
```bash
python realtime_emotion_detector.py
```
- Press **`q`** inside the video window to exit cleanly.
- *Note:* `realtime_emotion_detector.py` uses OpenCV Haar Cascade face detection with lightweight heuristic scoring (`simulate_cnn_inference`) for zero-dependency real-time demos.

### Option 2: Emotion-Based Music Recommender (GUI + CNN Model)
1. Add `.mp3` or `.wav` files named after emotions (e.g., `happy.mp3`, `sad.mp3`, `angry.mp3`, `neutral.mp3`) inside the `songs/` folder.
2. Launch the GUI:
```bash
python emotion_music_recommender.py
```
3. Click **Upload Image With Face** (sample photos are provided in `images/`), click **Preprocess & Detect Face in Image**, click **Detect Emotion**, and select a matched track to play.
