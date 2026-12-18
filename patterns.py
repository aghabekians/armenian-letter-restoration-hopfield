"""Load the hand-designed 12 x 12 Armenian letter patterns."""

import json
from pathlib import Path

import numpy as np


IMAGE_SHAPE = (12, 12)
PATTERNS_FILE = Path(__file__).parent / "data" / "armenian_letters.json"


def load_patterns(path=PATTERNS_FILE):
    with open(path, encoding="utf-8") as file:
        images = json.load(file)

    patterns = {}
    height, width = IMAGE_SHAPE

    for letter, rows in images.items():
        if len(rows) != height or any(len(row) != width for row in rows):
            raise ValueError(f"Invalid image size for {letter}")

        pixels = "".join(rows)
        if not set(pixels) <= {"0", "1"}:
            raise ValueError(f"Invalid pixel value in {letter}")

        patterns[letter] = np.array(
            [1 if pixel == "1" else -1 for pixel in pixels],
            dtype=np.int64,
        )

    if not patterns:
        raise ValueError("No patterns found.")

    return patterns
