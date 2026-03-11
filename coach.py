"""
HandWashCoach — State machine + MediaPipe Tasks hand landmark detection.
Uses the MediaPipe HandLandmarker Tasks API (mediapipe >= 0.10).
Requires hand_landmarker.task model file in the same directory.
"""

import cv2
import time
import math
import threading
import numpy as np
from collections import deque

import mediapipe as mp
from mediapipe.tasks.python        import vision
from mediapipe.tasks.python.core   import base_options as mp_base
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from audio import AudioCoach
from steps import WASH_STEPS, MotionType

# Landmark indices
WRIST       = 0
THUMB_TIP   = 4
INDEX_MCP,  INDEX_TIP  = 5,  8
MIDDLE_MCP, MIDDLE_TIP = 9,  12
RING_MCP,   RING_TIP   = 13, 16
PINKY_MCP,  PINKY_TIP  = 17, 20
THUMB_MCP   = 2

FINGER_TIPS_NO_THUMB = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_MCPS          = [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

def dist2d(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


class HandWashCoach:

    def __init__(self, model_path="hand_landmarker.task"):
        options = HandLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.audio = AudioCoach()

        self.state         = "INTRO"
        self.step_index    = 0
        self.rep_count     = 0
        self.target_reps   = 10
        self.session_start = time.time()
        self.step_start    = None
        self.last_speak_time  = 0
        self.no_motion_since  = None
        self.step_times       = []

        self.current_hands      = []
        self.current_handedness = []

        # Store full landmark history AND per-hand wrist history separately
        self.hand_history   = deque(maxlen=30)   # list of hand lists each frame
        self.wrist_history  = deque(maxlen=30)   # list of [(x,y), (x,y)] per frame

        # Track last time we saw 2 hands — used to stay lenient when
        # hands overlap and MediaPipe temporarily drops to 1
        self.last_two_hands_time = 0
        self.TWO_HAND_GRACE = 1.5  # seconds to keep treating as 2-hand pose

        # Pending timers — tracked so we can cancel them on skip
        self._pending_timers = []

        self.rep_cooldown_until = 0
        self.motion_detected    = False
        self.feedback_text      = "Preparing..."
        self.feedback_color     = (200, 200, 200)
        self.completed          = False

        threading.Timer(1.2, self._start_session).start()

    # ── Public API ────────────────────────────────────────────────────────────

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(time.time() * 1000)
        result = self.landmarker.detect_for_video(mp_image, ts_ms)

        self.current_hands      = []
        self.current_handedness = []
        wrists_this_frame       = []

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            pts = [(lm.x * w, lm.y * h, lm.z * w) for lm in hand_landmarks]
            self.current_hands.append(pts)
            wrists_this_frame.append((pts[WRIST][0], pts[WRIST][1]))
            if result.handedness and i < len(result.handedness):
                self.current_handedness.append(result.handedness[i][0].display_name)
            else:
                self.current_handedness.append("Unknown")

        self.hand_history.append(self.current_hands)
        self.wrist_history.append(wrists_this_frame)

        # Track last time we confidently saw 2 hands
        if len(self.current_hands) >= 2:
            self.last_two_hands_time = time.time()

        if self.state == "DETECTING":
            self._check_motion()
            self._check_no_motion_timeout()

    def get_state(self):
        step = WASH_STEPS[self.step_index] if self.step_index < len(WASH_STEPS) else None
        return {
            "state":           self.state,
            "step_index":      self.step_index,
            "total_steps":     len(WASH_STEPS),
            "step":            step,
            "rep_count":       self.rep_count,
            "target_reps":     self.target_reps,
            "feedback_text":   self.feedback_text,
            "feedback_color":  self.feedback_color,
            "hands":           self.current_hands,
            "handedness":      self.current_handedness,
            "completed":       self.completed,
            "elapsed":         (getattr(self, "session_end", None) or time.time()) - self.session_start,
            "step_times":      self.step_times,
            "motion_detected": self.motion_detected,
        }

    def reset(self):
        self.state         = "INTRO"
        self.step_index    = 0
        self.rep_count     = 0
        self.session_start = time.time()
        self.step_times    = []
        self.completed     = False
        self.hand_history.clear()
        self.wrist_history.clear()
        threading.Timer(0.5, self._start_session).start()

    def skip_step(self):
        if self.state in ("DETECTING", "ANNOUNCING"):
            self.audio.clear()
            self._advance_step(manual=False)

    # ── Session flow ──────────────────────────────────────────────────────────

    def _start_session(self):
        self.audio.speak(
            "Welcome to the Hand Washing Coach. "
            "Follow each step and complete ten repetitions to advance."
        )
        time.sleep(4.5)
        self._announce_step()

    def _announce_step(self):
        if self.step_index >= len(WASH_STEPS):
            self._finish_session()
            return
        self.state       = "ANNOUNCING"
        self.rep_count   = 0
        self.step_start  = time.time()
        self.no_motion_since = time.time()
        step = WASH_STEPS[self.step_index]
        self.feedback_text  = step["name"]
        self.feedback_color = step["color"]
        self.audio.speak(f"Step {self.step_index + 1}. {step['instruction']}")
        delay = max(3.5, len(step["instruction"]) / 14)
        t = threading.Timer(delay, self._begin_detecting)
        self._pending_timers.append(t)
        t.start()

    def _begin_detecting(self):
        self.state          = "DETECTING"
        self.feedback_text  = "Start the motion!"
        self.feedback_color = (80, 255, 150)
        self.last_speak_time = time.time()

    def _advance_step(self, manual=True):
        # Cancel any pending announce/detect timers from previous steps
        for t in self._pending_timers:
            t.cancel()
        self._pending_timers.clear()

        dur = round(time.time() - (self.step_start or time.time()), 1)
        self.step_times.append(dur)
        self.state          = "CONFIRMED"
        self.feedback_text  = "Step Complete!"
        self.feedback_color = (50, 255, 100)
        self.step_index    += 1
        is_last = self.step_index >= len(WASH_STEPS)
        if manual and not is_last:
            self.audio.speak("Great job! Moving to the next step.")
        delay = 2.2 if manual else 0.3
        t = threading.Timer(delay, self._announce_step)
        self._pending_timers.append(t)
        t.start()

    def _finish_session(self):
        self.state        = "SUMMARY"
        self.completed    = True
        self.session_end  = time.time()   # snapshot so UI and audio use same value
        total = round(self.session_end - self.session_start)
        mins, secs = divmod(total, 60)
        self.audio.speak(
            f"Excellent! You completed all hand washing steps "
            f"in {mins} minutes and {secs} seconds. Your hands are now clean!"
        )
        self.feedback_text  = "All steps complete!"
        self.feedback_color = (50, 220, 80)

    # ── Motion detection dispatch ─────────────────────────────────────────────

    def _check_motion(self):
        now   = time.time()
        hands = self.current_hands

        if not hands:
            self.motion_detected = False
            self.feedback_text  = "Show your hands to the camera"
            self.feedback_color = (80, 80, 220)
            return

        if now < self.rep_cooldown_until:
            return

        step     = WASH_STEPS[self.step_index]
        detected = self._detect(step["motion_type"])
        self.motion_detected = detected

        if detected:
            self.rep_cooldown_until = now + 0.65
            self.rep_count += 1
            self.no_motion_since = now
            if self.rep_count >= self.target_reps:
                self._advance_step(manual=True)
            else:
                self.feedback_text  = f"Rep {self.rep_count} / {self.target_reps}"
                self.feedback_color = (80, 255, 150)
        else:
            if self.rep_count == 0:
                self.feedback_text  = "Perform the motion shown"
                self.feedback_color = (180, 180, 80)

    def _check_no_motion_timeout(self):
        if self.no_motion_since and time.time() - self.no_motion_since > 12:
            self.audio.speak(WASH_STEPS[self.step_index]["instruction"])
            self.no_motion_since = time.time()
            self.last_speak_time = time.time()

    def _detect(self, motion_type):
        hands = self.current_hands
        wh    = list(self.wrist_history)
        if motion_type == MotionType.PALM_TO_PALM:
            return self._det_palm_to_palm(hands, wh)
        elif motion_type == MotionType.BACK_OF_HANDS:
            return self._det_back_of_hands(hands, wh)
        elif motion_type == MotionType.INTERLACED:
            return self._det_interlaced(hands, wh)
        elif motion_type == MotionType.BACKS_OF_FINGERS:
            return self._det_backs_of_fingers(hands, wh)
        elif motion_type == MotionType.THUMB_ROTATION:
            return self._det_thumb_rotation(hands, wh)
        elif motion_type == MotionType.FINGERTIP_SCRUB:
            return self._det_fingertip_scrub(hands, wh)
        return False

    # =========================================================================
    # MOTION DETECTORS
    #
    # Strategy: each step has a UNIQUE combination of:
    #   (a) how many hands / which hand moves
    #   (b) what axis the motion is on (vertical / horizontal / circular)
    #   (c) a simple pose check that rules out other steps
    #
    # The motion axis check is the PRIMARY discriminator.
    # Pose checks add a secondary filter to reduce false positives.
    # =========================================================================

    def _det_palm_to_palm(self, hands, wh):
        """
        STEP 1: Both palms together, rubbing up and down (vertical).
        - Both hands upright, wrists close, moving vertically.
        - Uses grace period: if hands were recently seen together but MediaPipe
          temporarily drops to 1 due to overlap, still count the motion.
        """
        # Use grace period — hands overlap and MediaPipe may drop to 1
        if not self._recently_had_two_hands():
            return False

        # If we have 2 hands right now, validate their pose
        if len(hands) >= 2:
            h1, h2 = hands[0], hands[1]
            if not (h1[MIDDLE_TIP][1] < h1[WRIST][1]):
                return False
            if not (h2[MIDDLE_TIP][1] < h2[WRIST][1]):
                return False
            if abs(h1[WRIST][0] - h2[WRIST][0]) > 200:
                return False
        elif len(hands) == 1:
            # Only 1 hand visible — just check it is upright, trust grace period
            h1 = hands[0]
            if not (h1[MIDDLE_TIP][1] < h1[WRIST][1]):
                return False

        return self._both_wrists_vertical(wh, min_px=20)

    def _det_back_of_hands(self, hands, wh):
        """
        STEP 2: One palm on back of other, rubbing left and right (horizontal).
        - Need 2 hands
        - ONE hand is flipped / facing away: its fingertips are BELOW its wrist
          (hand is held horizontal with back facing up)
        - Horizontal dominant motion
        - REJECTS vertical motion
        """
        if len(hands) < 2:
            return False
        h1, h2 = hands[0], hands[1]

        # At least one hand must be horizontal/flipped — fingertips near or below wrist y
        h1_horizontal = abs(h1[MIDDLE_TIP][1] - h1[WRIST][1]) < 60
        h2_horizontal = abs(h2[MIDDLE_TIP][1] - h2[WRIST][1]) < 60
        if not (h1_horizontal or h2_horizontal):
            return False

        # Hands must be overlapping (close together)
        if dist2d(h1[WRIST], h2[WRIST]) > 220:
            return False

        return self._primary_wrist_horizontal(wh, min_px=20)

    def _det_interlaced(self, hands, wh):
        """
        STEP 3: Fingers interlocked, moving up and down vertically.
        Same pose as palm-to-palm. Uses grace period for overlap drop-out.
        """
        if not self._recently_had_two_hands():
            return False

        if len(hands) >= 2:
            h1, h2 = hands[0], hands[1]
            if not (h1[MIDDLE_TIP][1] < h1[WRIST][1]):
                return False
            if not (h2[MIDDLE_TIP][1] < h2[WRIST][1]):
                return False
            if abs(h1[WRIST][0] - h2[WRIST][0]) > 200:
                return False
        elif len(hands) == 1:
            h1 = hands[0]
            if not (h1[MIDDLE_TIP][1] < h1[WRIST][1]):
                return False

        return self._both_wrists_vertical(wh, min_px=18)

    def _det_backs_of_fingers(self, hands, wh):
        """
        STEP 4: One hand vertical/upright, one hand in a fist,
        fist rubs up and down against the vertical hand.
        - ONE hand upright (fingers pointing up)
        - ONE hand curled into a fist
        - Vertical motion (fist moves up and down)
        """
        if len(hands) < 2:
            return False
        h1, h2 = hands[0], hands[1]

        h1_upright = h1[MIDDLE_TIP][1] < h1[WRIST][1]
        h2_upright = h2[MIDDLE_TIP][1] < h2[WRIST][1]
        h1_curled  = self._is_curled(h1)
        h2_curled  = self._is_curled(h2)

        # Need exactly one upright and one curled
        one_upright_one_fist = (
            (h1_upright and not h1_curled and h2_curled) or
            (h2_upright and not h2_curled and h1_curled)
        )
        if not one_upright_one_fist:
            return False

        if dist2d(h1[WRIST], h2[WRIST]) > 250:
            return False

        # Fist moves vertically against the upright palm
        return self._primary_wrist_vertical(wh, min_px=18)

    def _det_thumb_rotation(self, hands, wh):
        """
        STEP 5: One hand grips the other's thumb and rotates around it.
        - One hand CURLED (gripping)
        - Other hand's THUMB TIP is near the curled hand's palm centre
        - Motion is CIRCULAR (both axes moving)
        - REJECTS pure vertical or pure horizontal
        """
        if len(hands) < 2:
            return False
        h1, h2 = hands[0], hands[1]

        h1_curled = self._is_curled(h1)
        h2_curled = self._is_curled(h2)

        # Need exactly one curled hand gripping the other's thumb
        thumb_gripped = False
        if h1_curled and not h2_curled:
            if dist2d(h2[THUMB_TIP], self._palm_centre(h1)) < 100:
                thumb_gripped = True
        if h2_curled and not h1_curled:
            if dist2d(h1[THUMB_TIP], self._palm_centre(h2)) < 100:
                thumb_gripped = True

        if not thumb_gripped:
            return False

        return self._circular_motion(wh, min_radius=8)

    def _det_fingertip_scrub(self, hands, wh):
        """
        STEP 6: Fingertips of one hand scrubbing up and down against the other palm.
        Both hands appear upright in practice so we drop the orientation check.
        Just need:
          - 2 hands, neither curled
          - Fingertips of one hand close to the palm centre of the other
          - Vertical motion
        """
        if len(hands) < 2:
            return False
        h1, h2 = hands[0], hands[1]

        if self._is_curled(h1) or self._is_curled(h2):
            return False

        # Check fingertips of h1 near palm of h2, or vice versa
        tips1 = [h1[i] for i in FINGER_TIPS_NO_THUMB]
        tips2 = [h2[i] for i in FINGER_TIPS_NO_THUMB]
        palm1 = self._palm_centre(h1)
        palm2 = self._palm_centre(h2)

        tips_near = (min(dist2d(t, palm2) for t in tips1) < 150 or
                     min(dist2d(t, palm1) for t in tips2) < 150)
        if not tips_near:
            return False

        return self._primary_wrist_vertical(wh, min_px=15)

    # =========================================================================
    # GEOMETRIC HELPERS
    # =========================================================================

    def _recently_had_two_hands(self):
        """
        True if we currently have 2 hands OR recently had 2 hands within
        the grace period. Used for steps where hands overlap so much that
        MediaPipe temporarily drops to tracking only one.
        """
        if len(self.current_hands) >= 2:
            return True
        return time.time() - self.last_two_hands_time < self.TWO_HAND_GRACE

    def _palm_centre(self, hand):
        pts = [hand[WRIST], hand[INDEX_MCP], hand[PINKY_MCP]]
        return (
            sum(p[0] for p in pts) / 3,
            sum(p[1] for p in pts) / 3,
        )

    def _is_curled(self, hand):
        """3+ fingers have tip BELOW (higher y) their MCP = fist/curled."""
        pairs = [
            (INDEX_TIP, INDEX_MCP), (MIDDLE_TIP, MIDDLE_MCP),
            (RING_TIP,  RING_MCP),  (PINKY_TIP,  PINKY_MCP),
        ]
        return sum(1 for tip, mcp in pairs if hand[tip][1] > hand[mcp][1]) >= 3


    # =========================================================================
    # MOTION PRIMITIVES
    # All use wrist_history — list of [(x,y)...] per frame (up to 2 wrists).
    # =========================================================================

    def _get_wrist_track(self, wh, hand_idx=0):
        """Extract (x,y) positions of one wrist across history."""
        return [frame[hand_idx] for frame in wh if len(frame) > hand_idx]

    def _oscillation(self, values, axis_min_px=18):
        """
        True if values oscillate back and forth (at least 2 ups + 2 downs)
        with enough total travel.
        """
        if len(values) < 8:
            return False
        d = [values[i+1] - values[i] for i in range(len(values)-1)]
        pos    = sum(1 for v in d if v >  2.5)
        neg    = sum(1 for v in d if v < -2.5)
        travel = sum(abs(v) for v in d)
        return pos >= 2 and neg >= 2 and travel > axis_min_px

    def _axis_ratio(self, pts):
        """
        Returns (v_travel, h_travel) for a list of (x,y) points.
        """
        if len(pts) < 2:
            return 0, 0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        dx = [xs[i+1]-xs[i] for i in range(len(xs)-1)]
        dy = [ys[i+1]-ys[i] for i in range(len(ys)-1)]
        return sum(abs(v) for v in dy), sum(abs(v) for v in dx)

    def _both_wrists_vertical(self, wh, min_px=18):
        """
        Both wrists must be moving vertically.
        Rejects if either wrist is moving mostly horizontally.
        Used for steps 1 (palm-palm) and 3 (interlaced).
        """
        recent = list(wh)[-14:]
        for hand_idx in range(2):
            pts = self._get_wrist_track(recent, hand_idx)
            if len(pts) < 6:
                return False
            v_travel, h_travel = self._axis_ratio(pts)
            # Must be more vertical than horizontal
            if h_travel > v_travel * 0.9:
                return False
            ys = [p[1] for p in pts]
            if not self._oscillation(ys, min_px):
                return False
        return True

    def _primary_wrist_horizontal(self, wh, min_px=18):
        """
        Primary wrist (hand 0) moves horizontally.
        Rejects if motion is more vertical than horizontal.
        Used for step 2 (back of hands).
        """
        recent = list(wh)[-14:]
        pts = self._get_wrist_track(recent, 0)
        if len(pts) < 6:
            return False
        v_travel, h_travel = self._axis_ratio(pts)
        if v_travel > h_travel * 0.9:
            return False
        xs = [p[0] for p in pts]
        return self._oscillation(xs, min_px)

    def _primary_wrist_vertical(self, wh, min_px=18):
        """
        Primary wrist (hand 0) moves vertically.
        Rejects if motion is more horizontal than vertical.
        Used for steps 4 (backs of fingers) and 6 (fingertip scrub).
        """
        recent = list(wh)[-14:]
        pts = self._get_wrist_track(recent, 0)
        if len(pts) < 6:
            return False
        v_travel, h_travel = self._axis_ratio(pts)
        if h_travel > v_travel * 0.9:
            return False
        ys = [p[1] for p in pts]
        return self._oscillation(ys, min_px)

    def _circular_motion(self, wh, min_radius=8):
        """
        Wrist traces a roughly circular path.
        Requires reversals on BOTH x and y axes.
        Used for steps 5 (thumb rotation) and 6 (fingertip scrub).
        """
        recent = list(wh)[-18:]
        pts = self._get_wrist_track(recent, 0)
        if len(pts) < 10:
            return False
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx, cy = np.mean(xs), np.mean(ys)
        dists  = [math.hypot(p[0]-cx, p[1]-cy) for p in pts]
        mean_r = np.mean(dists)
        std_r  = np.std(dists)
        x_revs = self._reversals(xs)
        y_revs = self._reversals(ys)
        return (mean_r > min_radius
                and std_r < mean_r * 0.8
                and x_revs >= 1
                and y_revs >= 1)

    def _reversals(self, values):
        d = [values[i+1] - values[i] for i in range(len(values)-1)]
        return sum(1 for i in range(1, len(d)) if d[i] * d[i-1] < -1)