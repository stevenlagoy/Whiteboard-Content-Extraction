"""Split a board crop into line regions for the CRNN recognizer."""

from __future__ import annotations

import cv2
import numpy as np


def extract_lines(
    board: np.ndarray,
    min_height: int = 12,
    min_gap: int = 6,
    pad: int = 4,
    ink_fraction: float = 0.01,
) -> list[tuple[np.ndarray, str]]:
    """Return (grayscale line crop, kind) pairs, top to bottom."""
    if board is None or board.size == 0:
        return []
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY) if board.ndim == 3 else board
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() / 255 > 0.5:  # blackboard: chalk is the minority, so flip both images
        ink = cv2.bitwise_not(ink)
        gray = cv2.bitwise_not(gray)

    height, width = ink.shape
    active = (ink > 0).sum(axis=1) > max(2, ink_fraction * width)

    runs: list[list[int]] = []
    start = None
    for y in range(height + 1):
        on = y < height and active[y]
        if on and start is None:
            start = y
        elif not on and start is not None:
            if runs and start - runs[-1][1] < min_gap:
                runs[-1][1] = y
            else:
                runs.append([start, y])
            start = None
    runs = [r for r in runs if r[1] - r[0] >= min_height]
    if not runs:
        return []

    median = float(np.median([r[1] - r[0] for r in runs]))
    lines = []
    for top, bottom in runs:
        columns = np.flatnonzero((ink[top:bottom] > 0).any(axis=0))
        left, right = max(columns[0] - pad, 0), min(columns[-1] + pad + 1, width)
        crop = gray[max(top - pad, 0):min(bottom + pad, height), left:right]
        # Placeholder heuristic: fractions, limits and stacked scripts make lines taller.
        kind = "equation" if (bottom - top) > 1.5 * median else "prose"
        lines.append((crop, kind))
    return lines