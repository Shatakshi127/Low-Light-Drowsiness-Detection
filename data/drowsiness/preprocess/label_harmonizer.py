"""
Unified taxonomy:
0 → Alert
1 → Drowsy
2 → Very Drowsy
"""

LABEL_MAP = {
    "alert": 0,
    "normal": 0,
    "awake": 0,

    "drowsy": 1,
    "yawn": 1,
    "eyes_closed": 1,

    "very_drowsy": 2,
    "sleep": 2,
    "microsleep": 2,
}


def harmonize_label(raw_label: str):
    raw_label = raw_label.lower().strip()
    if raw_label not in LABEL_MAP:
        raise ValueError(f"Unknown label: {raw_label}")
    return LABEL_MAP[raw_label]
