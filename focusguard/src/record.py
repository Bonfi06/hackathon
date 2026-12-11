"""Record a labeled dataset live: per-frame features + key-press labels. Never saves video.

Keys:  1 = attento   2 = distratto   3 = affaticato   0 = unlabeled/discard   c = recalibrate   q = save and quit
Run:   python -m src.record --participant p01 --session s1   (optional: --source 1)
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd

from src.capture import Camera, resize_for_processing
from src.config import load_config, resolve_path
from src.features import compute_features
from src.landmarks import FaceLandmarks, draw_landmarks
from src.live import STATE_COLORS, put
from src.temporal import TemporalState


def save(rows: list[dict], path) -> None:
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
        print(f"[record] {len(rows)} frames -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGuard dataset recorder")
    parser.add_argument("--participant", required=True, help="e.g. p01 (team members only, with consent)")
    parser.add_argument("--session", default="s1")
    parser.add_argument("--source", help="camera index or stream URL (overrides config.yaml)")
    args = parser.parse_args()

    cfg = load_config()
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    rc = cfg["record"]
    key_map = {ord(str(k)): int(v) for k, v in rc["keys"].items()}
    names = {int(k): v for k, v in cfg["labels"].items()}
    out_path = resolve_path(rc["output_dir"]) / f"{args.participant}_{args.session}.parquet"

    cam = Camera(cfg)
    lm = FaceLandmarks(cfg)
    temporal = TemporalState(cfg)
    rows: list[dict] = []
    label = -1
    last_save = time.monotonic()

    while True:
        ok, frame, ts_ms = cam.read()
        if not ok:
            print("[record] camera lost, saving")
            break
        t = ts_ms / 1000.0
        result = lm.detect(resize_for_processing(frame, cfg["camera"]["process_width"]), ts_ms)
        feats = compute_features(result, cfg)
        sig = temporal.update(t, feats)
        rows.append({"timestamp": t, "participant_id": args.participant, "session_id": args.session,
                     "label": label, **feats, **sig})

        draw_landmarks(frame, result)
        if cfg["live"]["mirror"]:
            frame = cv2.flip(frame, 1)
        color = STATE_COLORS.get(label, (128, 128, 128))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), color, -1)
        text = names.get(label, "NON ETICHETTATO").upper() if label >= 0 else "NON ETICHETTATO / SCARTA"
        put(frame, f"REC {args.participant}  {text}", (12, 35), 0.9, (255, 255, 255), 2)
        put(frame, f"frame {len(rows)}  face={int(feats['face_present'])}  1/2/3 classe, 0 scarta, q salva",
            (12, frame.shape[0] - 14), 0.55)
        cv2.imshow("FocusGuard record", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in key_map:
            label = key_map[key]
            print(f"[record] t={t:.1f}s label -> {label}")
        elif key == ord("c"):
            temporal.reset_calibration()
        elif key == ord("q"):
            break
        if time.monotonic() - last_save > rc["autosave_every_s"]:
            save(rows, out_path)
            last_save = time.monotonic()

    save(rows, out_path)
    labels = pd.Series([r["label"] for r in rows]).value_counts().to_dict() if rows else {}
    print(f"[record] frames per label: {labels}")
    lm.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
