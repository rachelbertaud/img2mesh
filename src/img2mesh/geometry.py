from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Boundary:
    outer: list[np.ndarray]
    holes: list[np.ndarray]
    height: int
    width: int
    extra: dict = field(default_factory=dict)

    def outer_pixel_contours(self) -> list[np.ndarray]:
        return [flip_y(p, self.height) for p in self.outer]

    def hole_pixel_contours(self) -> list[np.ndarray]:
        return [flip_y(p, self.height) for p in self.holes]


def flip_y(points: np.ndarray, height: int) -> np.ndarray:
    out = points.astype(np.float32).copy()
    out[:, 1] = height - out[:, 1]
    return out


def mask_to_boundary(mask: np.ndarray, tolerance: float = 1.0) -> Boundary:
    contours, hierarchy = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    outer: list[np.ndarray] = []
    holes: list[np.ndarray] = []
    if hierarchy is not None:
        for i, c in enumerate(contours):
            parent = hierarchy[0][i][3]
            poly = cv2.approxPolyDP(c, epsilon=tolerance, closed=True).reshape(-1, 2).astype(float)
            poly = flip_y(poly, mask.shape[0])
            if parent == -1:
                outer.append(poly)
            else:
                holes.append(poly)
    return Boundary(outer=outer, holes=holes, height=mask.shape[0], width=mask.shape[1])


def sample_polygon(points: np.ndarray, ds: float) -> np.ndarray:
    if len(points) < 2 or ds <= 0:
        return points.copy()
    closed = np.vstack([points, points[:1]])
    seg = np.diff(closed, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    total = seg_len.sum()
    if total == 0:
        return points[:1].copy()
    n = max(int(round(total / ds)), 1)
    dists = np.linspace(0, total, n, endpoint=False)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    markers = []
    for d in dists:
        j = int(np.searchsorted(cum, d, side="right") - 1)
        j = min(j, len(seg) - 1)
        t = 0.0 if seg_len[j] == 0 else (d - cum[j]) / seg_len[j]
        markers.append(closed[j] + t * seg[j])
    return np.array(markers)


def point_in_boundary(boundary: Boundary, x: float, y: float) -> bool:
    px, py = x, boundary.height - y
    for c in boundary.outer_pixel_contours():
        if cv2.pointPolygonTest(c, (px, py), False) < 0:
            return False
    for h in boundary.hole_pixel_contours():
        if cv2.pointPolygonTest(h, (px, py), False) >= 0:
            return False
    return True
