# Hand Washing Coach(HOSA Medical Innovation)

An AI coaching app that watches your hands via webcam and guides you through
the WHO 6-step hand washing technique using real-time pose estimation.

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
