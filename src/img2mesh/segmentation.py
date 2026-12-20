from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def segment(
    img: np.ndarray,
    method: str = "otsu",
    value: float | None = None,
    invert: bool = False,
    clean: bool = True,
    largest_only: bool = False,
) -> np.ndarray:
    gray = to_grayscale(img)
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 2
        )
    elif method == "manual":
        if value is None:
            raise ValueError("method='manual' requires value")
        _, binary = cv2.threshold(gray, value, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"unknown threshold method: {method}")
    if invert:
        binary = 255 - binary
    mask = binary > 0
    if clean:
        kernel = np.ones((3, 3), np.uint8)
        m = mask.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        mask = m > 0
    if largest_only:
        mask = _largest_component(mask)
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == np.argmax(counts)
