"""Per-frame features from a LandmarkResult: EAR, MAR, head pose, iris gaze, blendshapes.

feature_columns(cfg) is the contract shared by live.py, record.py and the RLDD extraction.
FROZEN at T08: the RLDD features were extracted with exactly FROZEN_FEATURE_COLUMNS, so changing
BASE_COLUMNS or features.blendshapes in config.yaml means re-extracting RLDD and retraining.

Self-test:  python -m src.features   (checks the frozen columns, then prints the features live;
look down to check the pitch sign)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.landmarks import EYE_A, EYE_B, LandmarkResult

# Iris centers and eyelid points (MediaPipe face mesh indexes)
IRIS_CENTER_A, IRIS_CENTER_B = 468, 473
LID_A = (159, 145)   # upper, lower
LID_B = (386, 374)
# Eye corners ordered image-left -> image-right (non mirrored frame)
CORNERS_A = (33, 133)
CORNERS_B = (362, 263)
MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT = 13, 14, 78, 308

BASE_COLUMNS = ["face_present", "ear", "ear_a", "ear_b", "mar", "yaw", "pitch", "roll", "gaze_h", "gaze_v"]
# Columns of the RLDD extraction (T09, commit 0bf4ebd), frozen at T08. Not a parameter: a check.
FROZEN_FEATURE_COLUMNS = [
    "face_present",
    "ear",
    "ear_a",
    "ear_b",
    "mar",
    "yaw",
    "pitch",
    "roll",
    "gaze_h",
    "gaze_v",
    "bs_eyeBlinkLeft",
    "bs_eyeBlinkRight",
    "bs_jawOpen",
    "bs_eyeLookDownLeft",
    "bs_eyeLookDownRight",
    "bs_eyeLookUpLeft",
    "bs_eyeLookUpRight",
    "bs_eyeLookOutLeft",
    "bs_eyeLookOutRight",
    "bs_eyeLookInLeft",
    "bs_eyeLookInRight",
]


def feature_columns(cfg: dict[str, Any]) -> list[str]:
    """Ordered list of per-frame feature names (base signals + selected blendshapes)."""
    return BASE_COLUMNS + [f"bs_{name}" for name in cfg["features"]["blendshapes"]]


def _px(result: LandmarkResult) -> np.ndarray:
    """Landmarks in pixels, so that distances are not distorted by the aspect ratio."""
    return result.landmarks[:, :2] * np.array([result.width, result.height], dtype=np.float32)


def eye_aspect_ratio(pts: np.ndarray, idx: list[int]) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|), idx ordered p1..p6."""
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal))


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """MAR = |13-14| / |78-308|."""
    width = np.linalg.norm(pts[MOUTH_LEFT] - pts[MOUTH_RIGHT])
    if width < 1e-6:
        return float("nan")
    return float(np.linalg.norm(pts[MOUTH_TOP] - pts[MOUTH_BOTTOM]) / width)


def head_pose_deg(matrix: np.ndarray | None) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from the 4x4 facial transformation matrix."""
    if matrix is None:
        return (float("nan"),) * 3
    r = matrix[:3, :3]
    sy = math.hypot(r[2, 1], r[2, 2])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return yaw, pitch, roll


def _ratio(value: float, a: float, b: float) -> float:
    span = b - a
    return float((value - a) / span) if abs(span) > 1e-6 else float("nan")


def iris_gaze(pts: np.ndarray) -> tuple[float, float]:
    """Iris position inside the eye, averaged over both eyes: (horizontal, vertical), ~0.5 = centered."""
    h_a = _ratio(pts[IRIS_CENTER_A, 0], pts[CORNERS_A[0], 0], pts[CORNERS_A[1], 0])
    h_b = _ratio(pts[IRIS_CENTER_B, 0], pts[CORNERS_B[0], 0], pts[CORNERS_B[1], 0])
    v_a = _ratio(pts[IRIS_CENTER_A, 1], pts[LID_A[0], 1], pts[LID_A[1], 1])
    v_b = _ratio(pts[IRIS_CENTER_B, 1], pts[LID_B[0], 1], pts[LID_B[1], 1])
    return float(np.nanmean([h_a, h_b])), float(np.nanmean([v_a, v_b]))


def compute_features(result: LandmarkResult, cfg: dict[str, Any]) -> dict[str, float]:
    """One dict per frame with exactly feature_columns(cfg) as keys. NaN when no face."""
    cols = feature_columns(cfg)
    if not result.face_present:
        out = {c: float("nan") for c in cols}
        out["face_present"] = 0.0
        return out
    pts = _px(result)
    ear_a = eye_aspect_ratio(pts, EYE_A)
    ear_b = eye_aspect_ratio(pts, EYE_B)
    yaw, pitch, roll = head_pose_deg(result.matrix)
    gaze_h, gaze_v = iris_gaze(pts)
    out = {
        "face_present": 1.0,
        "ear": float(np.nanmean([ear_a, ear_b])),
        "ear_a": ear_a,
        "ear_b": ear_b,
        "mar": mouth_aspect_ratio(pts),
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll,
        "gaze_h": gaze_h,
        "gaze_v": gaze_v,
    }
    for name in cfg["features"]["blendshapes"]:
        out[f"bs_{name}"] = float(result.blendshapes.get(name, float("nan")))
    return out


if __name__ == "__main__":
    import cv2

    from src.capture import Camera, resize_for_processing
    from src.config import load_config
    from src.landmarks import FaceLandmarks

    config = load_config()
    if feature_columns(config) != FROZEN_FEATURE_COLUMNS:
        raise SystemExit(f"feature_columns changed after the T08 freeze: {feature_columns(config)}")
    print(f"[features] {len(FROZEN_FEATURE_COLUMNS)} frozen columns OK")
    cam = Camera(config)
    lm = FaceLandmarks(config)
    n = 0
    while True:
        ok, frame, ts = cam.read()
        if not ok:
            break
        feats = compute_features(lm.detect(resize_for_processing(frame, config["camera"]["process_width"]), ts), config)
        n += 1
        if n % 5 == 0:
            print(" ".join(f"{k}={v:.3f}" for k, v in feats.items() if not k.startswith("bs_")))
        cv2.imshow("features test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    lm.close()
    cam.release()
    cv2.destroyAllWindows()
