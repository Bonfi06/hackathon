"""Camera capture: open the phone/webcam, read frames with monotonic timestamps.

Frames are only kept in memory: nothing is ever written to disk here.

Self-test:  python -m src.capture   (shows the camera, "s" switches source, "q" quits)
"""
from __future__ import annotations

import sys
import time
from typing import Any

import cv2
import numpy as np

from src.config import load_config


def _parse_source(source: Any) -> int | str:
    """Config sources may be ints or strings like "1" or a stream URL."""
    if isinstance(source, int):
        return source
    text = str(source).strip()
    return int(text) if text.isdigit() else text


class Camera:
    """Thin wrapper around cv2.VideoCapture with source switching and timestamps."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg["camera"]
        self.source: int | str = _parse_source(self.cfg["source"])
        self.cap: cv2.VideoCapture | None = None
        self._last_ts_ms = -1
        self.open(self.source)

    def open(self, source: int | str) -> bool:
        """Open a camera index or stream URL. Returns True if frames can be read."""
        self.release()
        if isinstance(source, int) and sys.platform == "win32" and self.cfg.get("use_dshow", True):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["height"])
        self.cap = cap
        self.source = source
        ok = cap.isOpened() and cap.read()[0]
        print(f"[capture] source={source!r} opened={ok} size={self.frame_size()}")
        return ok

    def next_source(self) -> bool:
        """Cycle to the next camera index (key "s" in the live demo)."""
        n = int(self.cfg.get("max_index_scan", 5))
        start = self.source if isinstance(self.source, int) else -1
        for step in range(1, n + 1):
            candidate = (start + step) % n
            if self.open(candidate):
                return True
        return False

    def frame_size(self) -> tuple[int, int]:
        if self.cap is None:
            return (0, 0)
        return (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        """Return (ok, BGR frame, timestamp in ms). Timestamps are strictly increasing."""
        if self.cap is None:
            return False, None, self._last_ts_ms
        ok, frame = self.cap.read()
        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ok, (frame if ok else None), ts_ms

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def resize_for_processing(frame: np.ndarray, process_width: int) -> np.ndarray:
    """Downscale a frame to process_width keeping the aspect ratio (never upscales)."""
    h, w = frame.shape[:2]
    if w <= process_width:
        return frame
    scale = process_width / w
    return cv2.resize(frame, (process_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    config = load_config()
    cam = Camera(config)
    t0, frames = time.monotonic(), 0
    fps = 0.0
    while True:
        ok, frame, _ = cam.read()
        if not ok:
            print("[capture] no frame: press 's' to try the next source, 'q' to quit")
            frame = np.zeros((360, 640, 3), np.uint8)
        frames += 1
        if time.monotonic() - t0 >= 1.0:
            fps, frames, t0 = frames / (time.monotonic() - t0), 0, time.monotonic()
        cv2.putText(frame, f"source={cam.source} fps={fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("capture test", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cam.next_source()
    cam.release()
    cv2.destroyAllWindows()
