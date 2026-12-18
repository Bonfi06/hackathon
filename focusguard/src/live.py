"""Live demo: camera -> FaceLandmarker -> features -> temporal -> rules -> state on screen.

Keys:  c = recalibrate EAR/pose   s = next video source   q = quit (saves per-frame features, never video)
       b = rules only (baseline)   m = rules + 1D-CNN (if models/fatigue_cnn.pt exists, see src/live_model.py)
Run:   python -m src.live            (optional: --source 1  or  --source http://IP:4747/video)
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from src.capture import Camera, resize_for_processing
from src.config import load_config, resolve_path
from src.features import compute_features
from src.landmarks import FaceLandmarks, draw_landmarks
from src.live_model import LiveFatigueModel
from src.rules import FATIGUED, RuleClassifier
from src.temporal import TemporalState

STATE_COLORS = {0: (60, 200, 60), 1: (0, 200, 255), 2: (40, 40, 230)}  # BGR: green, yellow, red


def draw_ear_plot(frame: np.ndarray, history: deque, ear_thr: float, origin: tuple[int, int],
                  size: tuple[int, int] = (260, 80)) -> None:
    """Small scrolling EAR plot with the closed-eye threshold line."""
    x0, y0 = origin
    w, h = size
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (30, 30, 30), -1)
    vmax = 0.45
    def to_y(v: float) -> int:
        return int(y0 + h - min(max(v, 0.0), vmax) / vmax * h)
    cv2.line(frame, (x0, to_y(ear_thr)), (x0 + w, to_y(ear_thr)), (0, 0, 255), 1)
    if len(history) >= 2:
        t_end = history[-1][0]
        span = max(t_end - history[0][0], 1e-3)
        pts = [(int(x0 + w - (t_end - t) / span * w), to_y(v)) for t, v in history if not np.isnan(v)]
        if len(pts) >= 2:
            cv2.polylines(frame, [np.array(pts, np.int32)], False, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "EAR", (x0 + 4, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


def put(frame: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.6,
        color: tuple[int, int, int] = (255, 255, 255), thick: int = 1) -> None:
    """Text with a drop shadow. The shadow has the same thickness as the text and is only shifted: in OpenCV 5
    the glyph advance grows with the thickness, so a thicker black outline drifts away from the text along the line."""
    d = max(1, round(2 * scale))
    cv2.putText(frame, text, (org[0] + d, org[1] + d), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def shade(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float = 0.55) -> None:
    """Darken a rectangle in place so the text on it reads on any background."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 > x0 and y1 > y0:
        frame[y0:y1, x0:x1] = (frame[y0:y1, x0:x1] * (1.0 - alpha)).astype(np.uint8)


def draw_hud(frame: np.ndarray, feats: dict[str, float], sig: dict[str, float], state: int, state_since: float,
             now: float, cfg: dict[str, Any], fps: float, blinks: int, cal_progress: float) -> None:
    h, w = frame.shape[:2]
    labels = cfg["labels"]
    color = STATE_COLORS[state]
    # Big state banner
    cv2.rectangle(frame, (0, 0), (w, 56), color, -1)
    put(frame, labels[state].upper(), (16, 42), 1.3, (255, 255, 255), 3)
    put(frame, f"{fps:4.1f} fps", (w - 120, 36), 0.6)
    # Signals, on a dark panel
    shade(frame, 0, 60, 380, 60 + 5 * 24 + 8)
    y = 84
    def fmt(v: float) -> str:
        return "--" if np.isnan(v) else f"{v:.2f}"
    for text in (f"EAR {fmt(feats['ear'])}  MAR {fmt(feats['mar'])}",
                 f"yaw {fmt(feats['yaw'])}  pitch {fmt(feats['pitch'])}",
                 f"blinks {blinks}  ({sig['blinks_per_min']:.0f}/min)",
                 f"PERCLOS {sig['perclos'] * 100:.0f}%  fuori schermo {sig['offscreen_pct'] * 100:.0f}%",
                 f"sbadigli {int(sig['yawns'])}"):
        put(frame, text, (12, y))
        y += 24
    # Gaze indicator
    on_screen = sig["off_screen"] < 0.5
    cv2.circle(frame, (w - 40, 90), 16, (60, 200, 60) if on_screen else (40, 40, 230), -1)
    put(frame, "sguardo" if on_screen else "fuori", (w - 110, 130), 0.5)
    # Calibration bar
    if cal_progress < 1.0:
        cv2.rectangle(frame, (12, h - 40), (12 + int(250 * cal_progress), h - 28), (255, 200, 0), -1)
        put(frame, "calibrazione: guarda lo schermo", (12, h - 46), 0.5)
    # Break banner
    if state == FATIGUED and now - state_since >= cfg["live"]["pause_alert_after_s"]:
        cv2.rectangle(frame, (0, h // 2 - 35), (w, h // 2 + 35), (40, 40, 230), -1)
        put(frame, "FAI UNA PAUSA", (w // 2 - 150, h // 2 + 14), 1.4, (255, 255, 255), 3)


def draw_mode(frame: np.ndarray, use_model: bool, model: LiveFatigueModel) -> None:
    """Current mode (b/m) under the state banner, with P(affaticato) in model mode."""
    if use_model:
        p = model.p_fatigue
        text = "MODALITA': regole + 1D-CNN [m]" + ("  (attendo 3 s)" if np.isnan(p) else f"  P(affaticato) {p:.2f}")
        put(frame, text, (12, 214), 0.55, (255, 220, 120), 1)
    else:
        text = "MODALITA': solo regole [b]" + ("" if model.available else "   (modello non disponibile)")
        put(frame, text, (12, 214), 0.55, (220, 220, 220), 1)


def save_session(rows: list[dict[str, float]]) -> None:
    """Save per-frame features (never images) to data/session_<timestamp>.parquet."""
    if not rows:
        return
    import pandas as pd

    out_dir = resolve_path("data")
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"[live] saved {len(rows)} frames of features to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGuard live demo")
    parser.add_argument("--source", help="camera index or stream URL (overrides config.yaml)")
    parser.add_argument("--no-save", action="store_true", help="do not save features on exit (e.g. guest volunteers)")
    parser.add_argument("--model", help="1D-CNN checkpoint (default: model.checkpoint in config.yaml)")
    args = parser.parse_args()

    cfg = load_config()
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    cam = Camera(cfg)
    lm = FaceLandmarks(cfg)
    temporal = TemporalState(cfg)
    rules = RuleClassifier(cfg)
    model = LiveFatigueModel(cfg, args.model)
    use_model = False                      # rules are the main system (T15: rules 0.824 > rules + 1D-CNN 0.755); "m" to compare
    ear_hist: deque[tuple[float, float]] = deque()
    rows: list[dict[str, float]] = []
    t_fps, n_fps, fps = time.monotonic(), 0, 0.0
    save = cfg["live"]["save_session"] and not args.no_save

    while True:
        ok, frame, ts_ms = cam.read()
        if not ok:
            frame = np.zeros((480, 640, 3), np.uint8)
            put(frame, "nessun frame: premi 's' per cambiare sorgente", (20, 240), 0.6)
            cv2.imshow(cfg["live"]["window_name"], frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("s"):
                cam.next_source()
            elif key == ord("q"):
                break
            continue

        t = ts_ms / 1000.0
        result = lm.detect(resize_for_processing(frame, cfg["camera"]["process_width"]), ts_ms)
        feats = compute_features(result, cfg)
        sig = temporal.update(t, feats)
        raw, rule_state = rules.update(sig, t)
        model_state = model.update(t, feats, sig, raw)   # always updated, so switching b/m is instant
        if use_model:
            state, state_since = model_state, model.hysteresis.since
        else:
            state, state_since = rule_state, rules.hysteresis.since

        ear_hist.append((t, feats["ear"]))
        while ear_hist and t - ear_hist[0][0] > cfg["live"]["ear_plot_s"]:
            ear_hist.popleft()
        if save:
            rows.append({"timestamp": t, **feats, **sig, "rule_raw": raw, "rule_state": rule_state,
                         "model_p": model.p_fatigue, "model_state": model_state, "mode_model": float(use_model)})

        n_fps += 1
        if time.monotonic() - t_fps >= 1.0:
            fps, n_fps, t_fps = n_fps / (time.monotonic() - t_fps), 0, time.monotonic()

        draw_landmarks(frame, result)
        if cfg["live"]["mirror"]:
            frame = cv2.flip(frame, 1)
        draw_hud(frame, feats, sig, state, state_since, t, cfg, fps,
                 temporal.blink_total, temporal.calibration_progress(t))
        h = frame.shape[0]
        draw_mode(frame, use_model, model)
        draw_ear_plot(frame, ear_hist, sig["ear_closed_thr"], (frame.shape[1] - 272, h - 92))
        cv2.imshow(cfg["live"]["window_name"], frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            temporal.reset_calibration()
            model.reset()
        if key == ord("s"):
            cam.next_source()
        if key == ord("b"):
            use_model = False
        if key == ord("m"):
            use_model = model.available     # without a checkpoint "m" stays on the rules (shown on screen)

    if save:
        save_session(rows)
    lm.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
