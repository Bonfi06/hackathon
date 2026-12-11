"""Extract per-frame features from UTA-RLDD videos (public dataset) with the same pipeline as live.

Expected layout (as in the RLDD folds):  <input_dir>/<participant>/<label>.<ext>  e.g.  data/rldd_videos/01/0.mov
Output: one parquet per video in <output_dir>, columns = timestamp, participant_id, session_id, label,
feature_columns(cfg), TEMPORAL_COLUMNS. Videos are only read, never modified; delete them yourself after extraction.

Run:        python -m src.extract_rldd                 (uses config.yaml -> rldd)
Quick test: python -m src.extract_rldd --limit 1 --max-seconds 30
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd

from src.capture import resize_for_processing
from src.config import load_config, resolve_path
from src.features import compute_features
from src.landmarks import FaceLandmarks
from src.temporal import TemporalState


def find_videos(cfg: dict) -> list[tuple[Path, str, int]]:
    """List (video path, participant id, FocusGuard label) for every video with a mapped label."""
    rc = cfg["rldd"]
    root = resolve_path(rc["input_dir"])
    exts = {e.lower() for e in rc["video_extensions"]}
    label_map = {str(k): int(v) for k, v in rc["label_map"].items()}
    jobs = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in exts and path.stem in label_map:
            jobs.append((path, f"rldd_{path.parent.name}", label_map[path.stem]))
    return jobs


def extract_video(path: Path, participant: str, label: int, cfg: dict, max_seconds: float | None) -> Path | None:
    """Run FaceLandmarker + features + temporal on one video, subsampled to target_fps."""
    rc = cfg["rldd"]
    out_path = resolve_path(rc["output_dir"]) / f"{participant}_{path.stem}.parquet"
    if out_path.exists():
        return out_path  # resume: already done
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / rc["target_fps"])))
    lm = FaceLandmarks(cfg)
    temporal = TemporalState(cfg)
    rows, idx = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            ts_ms = int(idx / src_fps * 1000)
            if max_seconds is not None and ts_ms / 1000 > max_seconds:
                break
            result = lm.detect(resize_for_processing(frame, cfg["camera"]["process_width"]), ts_ms)
            feats = compute_features(result, cfg)
            sig = temporal.update(ts_ms / 1000.0, feats)
            rows.append({"timestamp": ts_ms / 1000.0, "participant_id": participant,
                         "session_id": path.stem, "label": label, **feats, **sig})
        idx += 1
    cap.release()
    lm.close()
    if not rows:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    return out_path


def _worker(args: tuple) -> tuple[str, str | None, float]:
    path, participant, label, cfg, max_seconds = args
    t0 = time.time()
    out = extract_video(path, participant, label, cfg, max_seconds)
    return str(path), (str(out) if out else None), time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract FocusGuard features from UTA-RLDD videos")
    parser.add_argument("--limit", type=int, help="process only the first N videos (quick test)")
    parser.add_argument("--max-seconds", type=float, help="stop each video after N seconds (quick test)")
    parser.add_argument("--workers", type=int, help="override config rldd.workers")
    args = parser.parse_args()

    cfg = load_config()
    jobs = find_videos(cfg)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print(f"[rldd] no videos found in {resolve_path(cfg['rldd']['input_dir'])}")
        return
    workers = args.workers or cfg["rldd"]["workers"]
    print(f"[rldd] {len(jobs)} videos, {workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, (p, part, lab, cfg, args.max_seconds)) for p, part, lab in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            src, out, secs = fut.result()
            print(f"[rldd] {i}/{len(jobs)} {src} -> {out} ({secs:.0f}s)")
    print(f"[rldd] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
