"""
WHO 6-step hand washing definitions.
"""

from enum import Enum, auto


class MotionType(Enum):
    PALM_TO_PALM    = auto()
    BACK_OF_HANDS   = auto()
    INTERLACED      = auto()
    BACKS_OF_FINGERS = auto()
    THUMB_ROTATION  = auto()
    FINGERTIP_SCRUB = auto()


WASH_STEPS = [
    {
        "name": "Step 1 — Palm to Palm",
        "instruction": "Rub your palms together with a back and forth motion.",
        "reminder": "Press your palms flat together and rub side to side.",
        "motion_type": MotionType.PALM_TO_PALM,
        "icon": "palms",
        "color": (100, 210, 255),   # sky blue
    },
    {
        "name": "Step 2 — Back of Hands",
        "instruction": "Place one palm on the back of the other hand and rub. Then switch.",
        "reminder": "Rest one palm flat on the back of your other hand and slide it back and forth.",
        "motion_type": MotionType.BACK_OF_HANDS,
        "icon": "back",
        "color": (140, 120, 255),   # lavender
    },
    {
        "name": "Step 3 — Interlaced Fingers",
        "instruction": "Interlace your fingers and rub between them with an in and out motion.",
        "reminder": "Lock your fingers together and push them in and out.",
        "motion_type": MotionType.INTERLACED,
        "icon": "interlaced",
        "color": (80, 220, 180),    # teal
    },
    {
        "name": "Step 4 — Backs of Fingers",
        "instruction": "Curl your fingers and rub the backs of your knuckles against your palm.",
        "reminder": "Curl your fingers into a fist shape and rub your knuckles on your palm.",
        "motion_type": MotionType.BACKS_OF_FINGERS,
        "icon": "knuckles",
        "color": (255, 180, 80),    # amber
    },
    {
        "name": "Step 5 — Thumb Rotation",
        "instruction": "Clasp your thumb in your other hand and rotate it. Then switch thumbs.",
        "reminder": "Wrap your fingers around your thumb and rotate it in a circular motion.",
        "motion_type": MotionType.THUMB_ROTATION,
        "icon": "thumb",
        "color": (255, 120, 120),   # coral
    },
    {
        "name": "Step 6 — Fingertip Scrub",
        "instruction": "Press your fingertips into your opposite palm and scrub in circles.",
        "reminder": "Curl your fingers and press the tips into your palm. Scrub in a circular motion.",
        "motion_type": MotionType.FINGERTIP_SCRUB,
        "icon": "tips",
        "color": (120, 255, 140),   # lime green
    },
]
