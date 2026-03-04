"""
Hand Washing Coach — Entry Point
Run: python main.py
"""

import cv2
import sys
import os
from coach import HandWashCoach
from ui import CoachUI

MODEL_PATH = "hand_landmarker.task"

# Sidebar starts after the webcam area
CAM_W = 880   # must match CoachUI.TARGET_W - CoachUI.SIDEBAR_W

coach = None

def on_mouse(event, x, y, flags, param):
    """Handle mouse clicks — check if skip button was clicked."""
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    state = param.get("state")
    if state is None:
        return
    btn = state.get("_skip_btn_sb")
    if btn is None:
        return
    bx, by, bw, bh = btn
    # Button is drawn on the sidebar — offset by CAM_W in full canvas x
    canvas_bx = CAM_W + bx
    if canvas_bx <= x <= canvas_bx + bw and by <= y <= by + bh:
        param["coach"].skip_step()


def main():
    if not os.path.exists(MODEL_PATH):
        print("\n  hand_landmarker.task not found.")
        print("  Download from:")
        print("  https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/latest/hand_landmarker.task\n")
        sys.exit(1)

    print("\n  Hand Washing Coach Starting...")
    print("  Q=Quit  R=Reset  SPACE=Skip  or click SKIP STEP button\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  Could not open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    coach = HandWashCoach(model_path=MODEL_PATH)
    ui    = CoachUI()

    # Shared dict so mouse callback can read latest state + coach ref
    shared = {"state": {}, "coach": coach}

    cv2.namedWindow("Hand Washing Coach")
    cv2.setMouseCallback("Hand Washing Coach", on_mouse, shared)

    print("  Camera ready.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        coach.process_frame(frame)
        state = coach.get_state()
        shared["state"] = state

        display = ui.render(frame, state)
        cv2.imshow("Hand Washing Coach", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            coach.reset()
        elif key == ord(' '):
            coach.skip_step()

    cap.release()
    cv2.destroyAllWindows()
    print("\nSession ended.")

if __name__ == "__main__":
    main()