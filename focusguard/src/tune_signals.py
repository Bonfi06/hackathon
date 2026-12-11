"""Signal tuning tool for task T05 (P2): blinks, pitch sign, off-screen thresholds.

Shows, for every off-screen condition, the current deviation from the calibrated value next to
its threshold (red = condition triggered), plus EAR / blink counting and the pitch direction.
Tracks min/max of each deviation since the last reset, so you can do a gesture and read the peak.
Nothing is saved to disk.

Keys:  c = recalibrate (look at the screen 10 s)   r = reset min/max   p = print summary to terminal
       l = reload config.yaml (tune thresholds without restarting)   s = next source   q = quit
Run:   python -m src.tune_signals   (optional: --source 1)
"""
from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np

from src.capture import Camera, resize_for_processing
from src.config import load_config
from src.features import compute_features
from src.landmarks import FaceLandmarks, draw_landmarks
from src.temporal import TemporalState

GREEN, RED, WHITE, GREY = (60, 200, 60), (40, 40, 230), (255, 255, 255), (170, 170, 170)


def put(frame: np.ndarray, text: str, org: tuple[int, int], color=WHITE, scale: float = 0.55) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


class Extremes:
    """Running min/max per named value, resettable."""

    def __init__(self):
        self.lo: dict[str, float] = {}
        self.hi: dict[str, float] = {}

    def add(self, name: str, v: float) -> None:
        if nan(v):
            return
        self.lo[name] = min(self.lo.get(name, v), v)
        self.hi[name] = max(self.hi.get(name, v), v)

    def fmt(self, name: str) -> str:
        if name not in self.lo:
            return "min -- max --"
        return f"min {self.lo[name]:+.2f} max {self.hi[name]:+.2f}"

    def reset(self) -> None:
        self.lo.clear()
        self.hi.clear()


def deviations(f: dict[str, float], ts: TemporalState) -> dict[str, float]:
    """Exactly the quantities compared against the thresholds in TemporalState.is_off_screen."""
    downs = [v for v in (f.get("bs_eyeLookDownLeft"), f.get("bs_eyeLookDownRight")) if not nan(v)]
    return {
        "d_yaw": f["yaw"] - ts.yaw0,
        "d_pitch": f["pitch"] - ts.pitch0,
        "d_gaze_h": f["gaze_h"] - ts.gaze_h0,
        "look_down": float(np.mean(downs)) if downs else float("nan"),
    }


def summarize(test: int, rows: list[dict]) -> str:
    """Percentiles per signal and % of frames eyes-closed / off-screen for one test."""
    def pct(key: str) -> str:
        v = np.array([r[key] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        if v.size == 0:
            return f"{key} --"
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        return f"{key} p10 {p10:+.2f} p50 {p50:+.2f} p90 {p90:+.2f}"
    n = len(rows)
    closed = 100 * np.mean([r["eyes_closed"] for r in rows])
    off = 100 * np.mean([r["off_screen"] for r in rows])
    blinks = rows[-1]["blink_total"] - rows[0]["blink_total"]
    return (f"[tune] test {test}: {n} frames, {n / max(rows[-1]['t'] - rows[0]['t'], 1e-3):.0f} fps | "
            f"eyes_closed {closed:.0f}% | off_screen {off:.0f}% | blinks {blinks} | " +
            " | ".join(pct(k) for k in ("ear_rel", "blink_bs", "look_down", "d_yaw", "d_pitch", "d_gaze_h")))


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGuard signal tuning (T05)")
    parser.add_argument("--source", help="camera index or stream URL (overrides config.yaml)")
    args = parser.parse_args()

    cfg = load_config()
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    cam = Camera(cfg)
    lm = FaceLandmarks(cfg)
    temporal = TemporalState(cfg)
    ext = Extremes()
    closed_run = 0      # consecutive closed frames in the current closure
    last_closure = ""   # description of the last closure (frames / seconds / counted as blink?)
    closed_t0 = None
    home_source = cam.source          # reconnect target if the phone stream drops
    lost_since = last_retry = None
    n_prints = 0
    seg_rows: list[dict] = []   # frames of the current test
    all_rows: list[dict] = []   # frames of all tests, saved on 'q' to data/tuning/ (gitignored)

    while True:
        ok, frame, ts_ms = cam.read()
        if not ok:
            frame = np.zeros((480, 640, 3), np.uint8)
            put(frame, "NESSUN VIDEO: sblocca l'iPhone e apri DroidCam", (20, 220))
            put(frame, "(si ricollega da solo; 's' = cambia sorgente, 'q' = esci)", (20, 250))
            if lost_since is None:
                lost_since = last_retry = time.monotonic()
                print("[tune] camera lost, retrying every 2 s", flush=True)
            elif time.monotonic() - last_retry > 2.0:
                last_retry = time.monotonic()
                if cam.open(home_source):
                    print("[tune] camera reconnected", flush=True)
            cv2.imshow("FocusGuard - tuning", frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("s"):
                cam.next_source()
            elif key == ord("q"):
                break
            continue
        lost_since = None

        t = ts_ms / 1000.0
        result = lm.detect(resize_for_processing(frame, cfg["camera"]["process_width"]), ts_ms)
        f = compute_features(result, cfg)
        blinks_before = temporal.blink_total
        sig = temporal.update(t, f)
        tc = temporal.tc

        # Closure diagnostics (why a blink was / was not counted)
        if sig["eyes_closed"] >= 0.5:
            if closed_run == 0:
                closed_t0 = t
            closed_run += 1
        elif closed_run > 0:
            dur = t - closed_t0
            counted = temporal.blink_total > blinks_before
            why = "OK blink" if counted else ("troppo corto" if closed_run < tc["blink_min_frames"] else "troppo lungo")
            last_closure = f"ultima chiusura: {closed_run} frame, {dur:.2f}s -> {why}"
            closed_run = 0

        dev = deviations(f, temporal)
        for k, v in dev.items():
            ext.add(k, v)
        ext.add("ear", f["ear"])

        draw_landmarks(frame, result)
        if cfg["live"]["mirror"]:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # --- header: calibration ---
        prog = temporal.calibration_progress(t)
        if prog < 1.0:
            cv2.rectangle(frame, (0, 0), (int(w * prog), 8), (255, 200, 0), -1)
            put(frame, "CALIBRAZIONE: guarda lo schermo, occhi aperti", (12, 30), (255, 200, 0), 0.7)
        else:
            put(frame, f"calibrato: EAR_base {temporal.ear_base:.3f}  yaw0 {temporal.yaw0:+.1f}  "
                       f"pitch0 {temporal.pitch0:+.1f}  gaze_h0 {temporal.gaze_h0:.2f}", (12, 30), GREY)

        y = 60
        # --- 1) EAR / blinks ---
        closed = sig["eyes_closed"] >= 0.5
        put(frame, f"1) EAR {f['ear']:.3f}  soglia {sig['ear_closed_thr']:.3f}  ({ext.fmt('ear')})",
            (12, y), RED if closed else GREEN)
        y += 24
        put(frame, f"   blink totali {temporal.blink_total}  ({sig['blinks_per_min']:.0f}/min)   "
                   f"min_frames {tc['blink_min_frames']}  max_s {tc['blink_max_s']}", (12, y))
        y += 24
        put(frame, f"   {last_closure}", (12, y), GREY)
        y += 24
        # Closed eyes vs looking down (phone): EAR drops in both cases, blendshapes may tell them apart
        blinks = [v for v in (f.get("bs_eyeBlinkLeft"), f.get("bs_eyeBlinkRight")) if not nan(v)]
        blink_bs = float(np.mean(blinks)) if blinks else float("nan")
        ear_rel = f["ear"] / temporal.ear_base if temporal.ear_base == temporal.ear_base else float("nan")
        ext.add("blink_bs", float(blink_bs))
        ext.add("ear_rel", float(ear_rel))
        put(frame, f"   ear_rel {ear_rel:.2f}  eyeBlink {blink_bs:.2f}  eyeLookDown {dev['look_down']:.2f}  "
                   f"(blink {ext.fmt('blink_bs')})", (12, y), (255, 200, 0))
        y += 34
        # Per-frame numbers of the current test (between 'r' and 'p'): numbers only, never images
        seg_rows.append({"t": t, "face": f["face_present"], "ear": f["ear"], "ear_rel": ear_rel,
                         "blink_bs": blink_bs, "eyes_closed": sig["eyes_closed"], "off_screen": sig["off_screen"],
                         "blink_total": temporal.blink_total, **dev})

        # --- 2) pitch sign ---
        dp = dev["d_pitch"]
        drop = (not nan(dp)) and tc["pitch_down_sign"] * dp > tc["head_drop_deg"]
        put(frame, f"2) pitch {f['pitch']:+.1f}  d_pitch {dp:+.1f}  pitch_down_sign {tc['pitch_down_sign']:+d}  "
                   f"head_drop_deg {tc['head_drop_deg']}", (12, y), RED if drop else WHITE)
        y += 24
        put(frame, "   abbassa la testa: se d_pitch diventa NEGATIVO serve pitch_down_sign: -1", (12, y), GREY)
        y += 34

        # --- 3) off-screen conditions ---
        put(frame, "3) fuori schermo (rosso = condizione attiva)", (12, y))
        y += 24
        rows = [
            ("|d_yaw|", "d_yaw", "offscreen_yaw_deg", True),
            ("|d_pitch|", "d_pitch", "offscreen_pitch_deg", True),
            ("|d_gaze_h|", "d_gaze_h", "offscreen_gaze_h", not closed),
            ("look_down", "look_down", "offscreen_look_down", not closed),
        ]
        for label, key, thr_key, active in rows:
            v = dev[key]
            val = v if key == "look_down" else abs(v) if not nan(v) else v
            hit = active and not nan(val) and val > tc[thr_key]
            put(frame, f"   {label:<10} {val:6.2f}  > {tc[thr_key]:<5}  ({ext.fmt(key)})", (12, y), RED if hit else GREEN)
            y += 22
        on = sig["off_screen"] < 0.5
        cv2.circle(frame, (w - 40, 40), 18, GREEN if on else RED, -1)
        put(frame, "DENTRO" if on else "FUORI", (w - 120, 80), GREEN if on else RED, 0.7)
        put(frame, f"% fuori (10s) {sig['offscreen_pct'] * 100:.0f}%", (w - 200, 110))

        put(frame, "c ricalibra  r reset min/max  p stampa  l ricarica config  s sorgente  q esci",
            (12, h - 14), GREY, 0.5)
        cv2.imshow("FocusGuard - tuning", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            temporal.reset_calibration()
            ext.reset()
        if key == ord("r"):
            ext.reset()
            seg_rows.clear()
        if key == ord("p"):
            if seg_rows:
                for row in seg_rows:
                    all_rows.append({"test": n_prints + 1, **row})
                print(summarize(n_prints + 1, seg_rows), flush=True)
                seg_rows.clear()
            print(f"[tune] #{n_prints + 1} EAR_base={temporal.ear_base:.3f} thr={sig['ear_closed_thr']:.3f} "
                  f"blinks={temporal.blink_total} | " +
                  " | ".join(f"{k}: {ext.fmt(k)}" for k in
                             ("ear", "ear_rel", "blink_bs", "d_yaw", "d_pitch", "d_gaze_h", "look_down")),
                  flush=True)
            n_prints += 1
        if key == ord("l"):
            new = load_config()
            temporal.tc.update(new["temporal"])
            temporal.cal_cfg.update(new["calibration"])
            print("[tune] config.yaml reloaded (calibration params apply at next 'c')")
        if key == ord("s"):
            cam.next_source()

    if all_rows:
        import pandas as pd
        from datetime import datetime

        from src.config import resolve_path

        out = resolve_path("data") / "tuning"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"tune_signals_{datetime.now():%Y%m%d_%H%M%S}.parquet"
        pd.DataFrame(all_rows).to_parquet(path, index=False)
        print(f"[tune] saved {len(all_rows)} frames (numbers only) to {path}", flush=True)
    lm.close()
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
