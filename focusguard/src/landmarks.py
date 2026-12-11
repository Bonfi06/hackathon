"""FaceLandmarker wrapper (MediaPipe Tasks API, VIDEO mode). Never uses mediapipe.solutions.

Self-test:  python -m src.landmarks   (draws eyes and iris live; downloads the model if missing)
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from src.config import load_config, resolve_path

# Landmark indexes used for drawing (same as the EAR points in features.py)
EYE_A = [33, 160, 158, 133, 153, 144]
EYE_B = [362, 385, 387, 263, 373, 380]
IRIS_A = [468, 469, 470, 471, 472]
IRIS_B = [473, 474, 475, 476, 477]
MOUTH = [13, 14, 78, 308]


@dataclass
class LandmarkResult:
    """Output of one frame. landmarks is (478, 3) normalized x, y, z or None if no face."""
    landmarks: np.ndarray | None
    blendshapes: dict[str, float] = field(default_factory=dict)
    matrix: np.ndarray | None = None  # 4x4 facial transformation matrix
    width: int = 0                    # size of the frame the landmarks refer to
    height: int = 0

    @property
    def face_present(self) -> bool:
        return self.landmarks is not None


def ensure_model(cfg: dict[str, Any]) -> str:
    """Download face_landmarker.task into models/ the first time."""
    path = resolve_path(cfg["landmarker"]["model_path"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[landmarks] downloading model to {path} ...")
        urllib.request.urlretrieve(cfg["landmarker"]["model_url"], path)
    return str(path)


class FaceLandmarks:
    """Synchronous FaceLandmarker in VIDEO mode: call detect() once per frame."""

    def __init__(self, cfg: dict[str, Any]):
        lm = cfg["landmarker"]
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(cfg)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=lm["num_faces"],
            min_face_detection_confidence=lm["min_face_detection_confidence"],
            min_face_presence_confidence=lm["min_face_presence_confidence"],
            min_tracking_confidence=lm["min_tracking_confidence"],
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> LandmarkResult:
        """Run FaceLandmarker on a BGR frame. Timestamps must strictly increase."""
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not res.face_landmarks:
            return LandmarkResult(None, width=w, height=h)
        pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
        blend = {c.category_name: float(c.score) for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
        matrix = (np.array(res.facial_transformation_matrixes[0], dtype=np.float32)
                  if res.facial_transformation_matrixes else None)
        return LandmarkResult(pts, blend, matrix, w, h)

    def close(self) -> None:
        self.landmarker.close()


def to_pixels(result: LandmarkResult, idx: list[int], out_w: int, out_h: int) -> np.ndarray:
    """Landmarks (normalized) -> integer pixel coordinates in a frame of size out_w x out_h."""
    pts = result.landmarks[idx, :2] * np.array([out_w, out_h], dtype=np.float32)
    return pts.astype(np.int32)


def draw_landmarks(frame: np.ndarray, result: LandmarkResult) -> None:
    """Draw eye contours, iris centers and mouth points with cv2 (no mediapipe drawing utils)."""
    if not result.face_present:
        return
    h, w = frame.shape[:2]
    for eye in (EYE_A, EYE_B):
        cv2.polylines(frame, [to_pixels(result, eye, w, h)], True, (0, 255, 255), 1, cv2.LINE_AA)
    for iris in (IRIS_A, IRIS_B):
        pts = to_pixels(result, iris, w, h)
        radius = max(1, int(np.linalg.norm(pts[1:] - pts[0], axis=1).mean()))
        cv2.circle(frame, tuple(pts[0]), radius, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pts[0]), 2, (255, 0, 255), -1, cv2.LINE_AA)
    for p in to_pixels(result, MOUTH, w, h):
        cv2.circle(frame, tuple(p), 2, (0, 200, 0), -1, cv2.LINE_AA)


if __name__ == "__main__":
    from src.capture import Camera, resize_for_processing

    config = load_config()
    cam = Camera(config)
    lm = FaceLandmarks(config)
    while True:
        ok, frame, ts = cam.read()
        if not ok:
            break
        small = resize_for_processing(frame, config["camera"]["process_width"])
        result = lm.detect(small, ts)
        draw_landmarks(frame, result)
        cv2.putText(frame, f"face={result.face_present}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("landmarks test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    lm.close()
    cam.release()
    cv2.destroyAllWindows()
