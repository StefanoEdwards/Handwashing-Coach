# Hand Washing Coach(HOSA Medical Innovation)

An AI coaching app that watches your hands via webcam and guides you through
the WHO 6-step hand washing technique using real-time pose estimation.

---

## Step 1 — Install Python

If you don't have Python installed:
1. Go to https://www.python.org/downloads/
2. Download Python 3.11 or 3.12 (NOT 3.13 — mediapipe doesn't support it yet)
3. Run the installer — **tick "Add Python to PATH"** before clicking Install

Verify it worked — open Command Prompt and type:
```
python --version
```
You should see something like `Python 3.11.x`

---

## Step 2 — Download the project

Either download the ZIP from wherever you got this, or if you have git:
```
git clone <repo-url>
cd handwash_coach
```

---

## Step 3 — Create a virtual environment (recommended)

In Command Prompt, inside the project folder:
```
python -m venv venv
venv\Scripts\activate
```
Your prompt should now start with `(venv)`.

---

## Dependencies

```
pip install opencv-python mediapipe numpy pyttsx3
```

This installs:
- **opencv-python** — webcam capture and drawing
- **mediapipe** — Google's hand landmark model (21 points per hand)
- **numpy** — maths
- **pyttsx3** — text-to-speech voice coaching (offline, works on Windows)

---

## Step 5 — Download the MediaPipe hand model

MediaPipe needs a model file to detect hands. Download it here:

**https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task**

---

## Controls

| Key   | Action              |
|-------|---------------------|
| Q     | Quit                |
| R     | Reset session       |
| SPACE | Skip current step   |

---

## Architecture

```
main.py    — Entry point, webcam loop, key handling
coach.py   — State machine + MediaPipe 21-landmark tracking + motion detectors
ui.py      — OpenCV rendering: skeleton overlay, sidebar, progress bar, diagrams
audio.py   — Non-blocking TTS queue (pyttsx3 → espeak → say → print fallback)
steps.py   — WHO 6-step definitions with motion types and instructions
```

## The 6 WHO Steps

| # | Step | Motion detected |
|---|------|-----------------|
| 1 | Palm to palm | Lateral rub, both palms overlapping |
| 2 | Back of hands | Palm on back of hand, lateral rub |
| 3 | Interlaced fingers | Fingers interlocked, in/out motion |
| 4 | Backs of fingers | Curled knuckles on palm, lateral rub |
| 5 | Thumb rotation | Thumb tip orbiting, arc sweep |
| 6 | Fingertip scrub | Fingertips on palm, circular motion |
