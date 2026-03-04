"""
CoachUI — Rich OpenCV overlay using MediaPipe 21-point hand landmarks.
"""

import cv2
import math
import time
import numpy as np
from steps import WASH_STEPS

# ── Palette ───────────────────────────────────────────────────────────────────
NAVY       = (40,  30,  22)
DARK_CARD  = (58,  48,  38)
CARD_LINE  = (72,  60,  50)
WHITE      = (255, 255, 255)
LIGHT_GRAY = (190, 190, 190)
MID_GRAY   = (120, 120, 120)
DIM_GRAY   = (75,  70,  65)
SUCCESS    = (80,  220, 120)
GOLD       = (60,  185, 215)

# Hand skeleton connections (pairs of landmark indices)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),           # index
    (0,9),(9,10),(10,11),(11,12),      # middle
    (0,13),(13,14),(14,15),(15,16),    # ring
    (0,17),(17,18),(18,19),(19,20),    # pinky
    (5,9),(9,13),(13,17),              # palm arch
    (0,17),                            # wrist-pinky base
]
FINGERTIPS = {4, 8, 12, 16, 20}


def put_text(img, text, pos, font=cv2.FONT_HERSHEY_SIMPLEX,
             scale=0.6, color=WHITE, thickness=1, shadow=True):
    x, y = int(pos[0]), int(pos[1])
    if shadow:
        cv2.putText(img, text, (x+1, y+1), font, scale,
                    (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def rounded_rect(img, x1, y1, x2, y2, r, color, alpha=1.0, thickness=-1):
    tgt = img if alpha >= 1.0 else img.copy()
    _rr(tgt, x1, y1, x2, y2, r, color, thickness)
    if alpha < 1.0:
        cv2.addWeighted(tgt, alpha, img, 1-alpha, 0, img)


def _rr(img, x1, y1, x2, y2, r, color, th):
    cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, th)
    cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, th)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.ellipse(img, (cx, cy), (r, r), 0, 0, 360, color, th)


class CoachUI:

    SIDEBAR_W  = 400   # sidebar width in pixels
    TARGET_W   = 1280  # total window width to fit on screen
    # webcam area = TARGET_W - SIDEBAR_W = 880px

    def __init__(self):
        self._last_rep_flash  = 0
        self._rep_flash_count = 0
        self._skip_btn = None   # (x, y, w, h) in canvas coords — set during render

    def render(self, frame, state: dict) -> np.ndarray:
        sw = self.SIDEBAR_W
        cam_w = self.TARGET_W - sw          # e.g. 880
        cam_h = int(cam_w * 9 / 16)        # keep 16:9 aspect → 495

        # Scale webcam frame to fit cam area
        frame_resized = cv2.resize(frame, (cam_w, cam_h))

        canvas = np.zeros((cam_h, self.TARGET_W, 3), dtype=np.uint8)
        canvas[:, :cam_w] = frame_resized

        # Draw hand skeleton scaled to new frame size
        orig_h, orig_w = frame.shape[:2]
        scale_x = cam_w / orig_w
        scale_y = cam_h / orig_h
        self._draw_hand_skeleton(canvas, state, cam_w, cam_h, scale_x, scale_y)
        self._draw_rep_flash(canvas, state, cam_w, cam_h)

        sb = canvas[:, cam_w:]
        sb[:] = NAVY
        self._draw_sidebar(sb, state, sw, cam_h)
        self._draw_hud(canvas, state, self.TARGET_W, cam_h)

        return canvas

    # ── HUD ──────────────────────────────────────────────────────────────────

    def _draw_hud(self, canvas, state, cw, ch):
        ov = canvas.copy()
        cv2.rectangle(ov, (0, 0), (cw, 46), (18,14,10), -1)
        cv2.addWeighted(ov, 0.78, canvas, 0.22, 0, canvas)

        put_text(canvas, "HAND WASH COACH", (14, 29),
                 scale=0.62, color=GOLD, thickness=2)

        for i in range(state["total_steps"]):
            dx  = 252 + i * 30
            col = WASH_STEPS[i]["color"]
            if i < state["step_index"]:
                cv2.circle(canvas, (dx, 23), 8, col, -1)
                put_text(canvas, "v", (dx-4, 28), scale=0.3,
                         color=(10,10,10), thickness=1, shadow=False)
            elif i == state["step_index"]:
                cv2.circle(canvas, (dx, 23), 9, col, -1)
                cv2.circle(canvas, (dx, 23), 11, WHITE, 1)
            else:
                cv2.circle(canvas, (dx, 23), 8, DIM_GRAY, -1)

        e = int(state["elapsed"])
        t = f"{e//60:02d}:{e%60:02d}"
        tw = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        put_text(canvas, t, (cw - tw - 90, 29), scale=0.6, color=LIGHT_GRAY)
        put_text(canvas, "Q=Quit  R=Reset  SPC=Skip",
                 (cw - 88, 29), scale=0.35, color=DIM_GRAY, thickness=1)

    # ── Sidebar router ────────────────────────────────────────────────────────

    def _draw_sidebar(self, sb, state, sw, sh):
        s = state["state"]
        if s == "INTRO":
            self._draw_intro(sb, sw, sh)
        elif s == "SUMMARY":
            self._draw_summary(sb, state, sw, sh)
        else:
            self._draw_coaching(sb, state, sw, sh)

    # ── Coaching panel ────────────────────────────────────────────────────────

    def _draw_coaching(self, sb, state, sw, sh):
        step = state.get("step")
        if not step:
            return
        col = step["color"]
        y   = 62

        # Step title card
        rounded_rect(sb, 10, y, sw-10, y+50, 6, col, alpha=0.13)
        cv2.rectangle(sb, (10, y), (15, y+50), col, -1)
        parts = step["name"].split(" — ")
        put_text(sb, parts[0], (22, y+18), scale=0.45, color=col, thickness=1)
        if len(parts) > 1:
            put_text(sb, parts[1], (22, y+37), scale=0.58, color=WHITE, thickness=1)
        y += 60

        # Step diagram
        diag = self._make_diagram(step, sw-20, 120)
        if diag is not None:
            sb[y:y+120, 10:10+sw-20] = diag
        y += 128

        # Instruction word-wrapped
        for line in self._wrap(step["instruction"], sw-28, 0.42):
            put_text(sb, line, (14, y), scale=0.42, color=LIGHT_GRAY, thickness=1)
            y += 19
        y += 10

        # Big rep counter
        reps   = state["rep_count"]
        target = state["target_reps"]
        r_str  = str(reps)
        rw = cv2.getTextSize(r_str, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3)[0][0]
        cx = sw // 2
        put_text(sb, r_str, (cx - rw//2, y+50), scale=2.0, color=col, thickness=3)
        put_text(sb, f"/ {target}", (cx + rw//2 + 5, y+50),
                 scale=0.75, color=MID_GRAY, thickness=1)
        put_text(sb, "REPS", (cx-16, y+66), scale=0.38, color=DIM_GRAY, thickness=1)
        y += 82

        # Progress bar
        bx, by, bw, bh = 14, y, sw-28, 13
        rounded_rect(sb, bx, by, bx+bw, by+bh, 5, (65,52,42))
        fw = int(bw * reps / target)
        if fw > 0:
            rounded_rect(sb, bx, by, bx+fw, by+bh, 5, col)
        for i in range(1, target):
            px = bx + int(bw * i / target)
            cv2.line(sb, (px, by), (px, by+bh), (25,20,15), 1)
        y += 22

        # Feedback text
        y += 10
        fb  = state["feedback_text"]
        fw2 = cv2.getTextSize(fb, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        put_text(sb, fb, (max(8, (sw-fw2)//2), y),
                 scale=0.5, color=state["feedback_color"], thickness=1)

        # Motion indicator
        y += 22
        dot_col = SUCCESS if state.get("motion_detected") else DIM_GRAY
        lbl     = "MOTION DETECTED" if state.get("motion_detected") else "WAITING FOR MOTION"
        cv2.circle(sb, (sw//2 - 62, y), 5, dot_col, -1)
        put_text(sb, lbl, (sw//2 - 52, y+4),
                 scale=0.36, color=dot_col, thickness=1)

        # Skip button — drawn near bottom of sidebar
        btn_y = sh - 52
        btn_x, btn_w, btn_h = 14, sw - 28, 34
        rounded_rect(sb, btn_x, btn_y, btn_x + btn_w, btn_y + btn_h,
                     6, (80, 60, 40))
        cv2.rectangle(sb, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h),
                      (160, 120, 60), 1)
        lbl2 = "SKIP STEP  >>>"
        lw = cv2.getTextSize(lbl2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        put_text(sb, lbl2, ((sw - lw) // 2, btn_y + 22),
                 scale=0.5, color=(200, 160, 80), thickness=1)
        # Store button position in full canvas coords (sidebar starts at cam_w)
        state["_skip_btn_sb"] = (btn_x, btn_y, btn_w, btn_h)

    # ── Summary panel ─────────────────────────────────────────────────────────

    def _draw_summary(self, sb, state, sw, sh):
        y = 72
        put_text(sb, "SESSION COMPLETE", (14, y), scale=0.85, color=SUCCESS, thickness=2)
        y += 8
        cv2.line(sb, (14, y), (sw-14, y), SUCCESS, 1)
        y += 28

        total = int(state["elapsed"])
        put_text(sb, f"Total time: {total//60}m {total%60}s",
                 (18, y), scale=0.52, color=WHITE)
        y += 32

        put_text(sb, "STEP BREAKDOWN", (18, y), scale=0.4, color=GOLD)
        y += 20

        for step, dur in zip(WASH_STEPS, state["step_times"]):
            col  = step["color"]
            name = step["name"].split(" — ")[-1]
            rounded_rect(sb, 14, y-14, sw-14, y+8, 4, col, alpha=0.1)
            cv2.rectangle(sb, (14, y-14), (18, y+8), col, -1)
            put_text(sb, name, (24, y+1), scale=0.4, color=col)
            put_text(sb, f"{dur}s", (sw-46, y+1), scale=0.4, color=LIGHT_GRAY)
            y += 28

        y += 14
        put_text(sb, "Press R to wash again", (18, y), scale=0.46, color=MID_GRAY)

        cx, cy = sw//2, sh-70
        cv2.circle(sb, (cx, cy), 38, SUCCESS, 2)
        put_text(sb, "OK", (cx-18, cy+12), scale=1.4, color=SUCCESS, thickness=3)

    # ── Intro panel ───────────────────────────────────────────────────────────

    def _draw_intro(self, sb, sw, sh):
        y = 90
        put_text(sb, "PREPARING...", (sw//2-55, y), scale=0.7, color=GOLD, thickness=2)
        y += 42
        for i, step in enumerate(WASH_STEPS):
            put_text(sb, f"  {i+1}. {step['name'].split(' — ')[-1]}",
                     (14, y), scale=0.42, color=DIM_GRAY)
            y += 26
        y += 24
        put_text(sb, "Position both hands in front", (18, y), scale=0.44, color=LIGHT_GRAY)
        y += 20
        put_text(sb, "of the camera to begin.", (18, y), scale=0.44, color=LIGHT_GRAY)

    # ── 21-point hand skeleton overlay ───────────────────────────────────────

    def _draw_hand_skeleton(self, canvas, state, fw, fh, scale_x=1.0, scale_y=1.0):
        """Draw skeleton using actual 21 MediaPipe landmarks."""
        step   = state.get("step")
        col    = step["color"] if step else (160, 160, 160)
        hands  = state.get("hands", [])
        motion = state.get("motion_detected", False)

        # Convert to BGR for OpenCV
        bcol = (int(col[2]), int(col[1]), int(col[0]))

        for hi, hand in enumerate(hands):
            pts = [(int(p[0] * scale_x), int(p[1] * scale_y)) for p in hand]

            # Draw connections
            for a, b in HAND_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(canvas, pts[a], pts[b], bcol, 2, cv2.LINE_AA)

            # Draw joints
            for i, pt in enumerate(pts):
                if i in FINGERTIPS:
                    # Larger dot at fingertips, flashes when motion detected
                    dot_col = SUCCESS if motion else bcol
                    cv2.circle(canvas, pt, 7, dot_col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, pt, 8, WHITE, 1, cv2.LINE_AA)
                elif i == 0:
                    # Wrist — medium dot
                    cv2.circle(canvas, pt, 5, bcol, -1, cv2.LINE_AA)
                    cv2.circle(canvas, pt, 6, WHITE, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, pt, 4, bcol, -1, cv2.LINE_AA)

            # Handedness label near wrist
            if hi < len(state.get("handedness", [])):
                label = state["handedness"][hi]
                wrist = pts[0]
                put_text(canvas, label,
                         (wrist[0] - 20, wrist[1] + 22),
                         scale=0.38, color=bcol, thickness=1, shadow=True)

    # ── Rep flash ─────────────────────────────────────────────────────────────

    def _draw_rep_flash(self, canvas, state, fw, fh):
        reps = state["rep_count"]
        now  = time.time()
        if reps > self._rep_flash_count:
            self._rep_flash_count = reps
            self._last_rep_flash  = now
        dt = now - self._last_rep_flash
        if dt < 0.28:
            alpha = 0.22 * (1.0 - dt / 0.28)
            ov = canvas[:fh, :fw].copy()
            cv2.rectangle(ov, (0, 0), (fw, fh), (50, 220, 80), -1)
            cv2.addWeighted(ov, alpha, canvas[:fh, :fw], 1-alpha, 0, canvas[:fh, :fw])

    # ── Step diagram ──────────────────────────────────────────────────────────

    def _make_diagram(self, step, w, h):
        img = np.full((h, w, 3), DARK_CARD, dtype=np.uint8)
        rounded_rect(img, 0, 0, w, h, 6, CARD_LINE, thickness=1)
        col = step["color"]
        cx, cy = w//2, h//2
        self._draw_icon(img, step.get("icon",""), cx, cy, col, w, h)
        return img

    def _draw_icon(self, img, icon, cx, cy, col, w, h):
        if icon == "palms":
            self._hand_sprite(img, cx-38, cy, col, flip=False)
            self._hand_sprite(img, cx+38, cy, col, flip=True)
            for ox in [-18, 0, 18]:
                cv2.arrowedLine(img, (cx+ox, cy+46), (cx+ox+14, cy+46),
                                col, 1, tipLength=0.45)
        elif icon == "back":
            self._hand_sprite(img, cx-18, cy, (100,100,100), flip=False)
            self._hand_sprite(img, cx+14, cy-12, col, flip=False)
        elif icon == "interlaced":
            self._hand_sprite(img, cx-26, cy, col, flip=False)
            self._hand_sprite(img, cx+26, cy, (180,180,180), flip=True)
            cv2.arrowedLine(img, (cx, cy+30), (cx, cy+48), col, 2, tipLength=0.4)
            cv2.arrowedLine(img, (cx, cy+48), (cx, cy+30), col, 2, tipLength=0.4)
        elif icon == "knuckles":
            for i in range(4):
                cv2.ellipse(img, (cx-24+i*16, cy-8), (7,9), 0, 180, 360, col, -1)
            cv2.rectangle(img, (cx-30, cy), (cx+26, cy+22), (110,110,110), -1)
            cv2.rectangle(img, (cx-28, cy+2), (cx+24, cy+20), col, 2)
        elif icon == "thumb":
            cv2.ellipse(img, (cx, cy), (26,26), 0, 0, 360, (80,80,80), 2)
            cv2.ellipse(img, (cx, cy), (26,26), 0, -110, 210, col, 3)
            cv2.circle(img, (cx+26, cy-4), 7, col, -1)
            cv2.arrowedLine(img, (cx+20, cy-18), (cx+26, cy-4), col, 2, tipLength=0.5)
        elif icon == "tips":
            cv2.ellipse(img, (cx, cy+8), (30,28), 0, 0, 360, (90,90,90), -1)
            for dx, dy in [(-18,-18),(-4,-28),(12,-22),(24,-6)]:
                cv2.circle(img, (cx+dx, cy+dy), 6, col, -1)
            cv2.ellipse(img, (cx, cy+8), (18,18), 0, -50, 230, col, 2)

    def _hand_sprite(self, img, cx, cy, col, flip=False):
        s = -1 if flip else 1
        pts = np.array([[cx-16*s,cy],[cx+16*s,cy],
                         [cx+16*s,cy+26],[cx-16*s,cy+26]], dtype=np.int32)
        cv2.fillPoly(img, [pts], col)
        for ox, fh in [(-12,30),(-4,34),(4,32),(12,24)]:
            p = np.array([[cx+ox*s,cy],[cx+(ox+7)*s,cy],
                           [cx+(ox+7)*s,cy-fh],[cx+ox*s,cy-fh]], dtype=np.int32)
            cv2.fillPoly(img, [p], col)
        t = np.array([[cx-16*s,cy+6],[cx-16*s,cy+18],
                       [cx-30*s,cy+20],[cx-32*s,cy+8]], dtype=np.int32)
        cv2.fillPoly(img, [t], col)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _wrap(self, text, max_w, scale):
        words, lines, line = text.split(), [], ""
        for word in words:
            test = (line + " " + word).strip()
            w = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            if w > max_w:
                lines.append(line)
                line = word
            else:
                line = test
        if line:
            lines.append(line)
        return lines