"""Sliding-window signals: calibration, blinks, PERCLOS, off-screen %, yawns, head drop.

All windows are time based (seconds), so the code works at any FPS.

Self-test:  python -m src.temporal   (runs on a synthetic sequence, no camera needed)
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np


def _isnan(x: float) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


class TimeWindow:
    """Deque of (t, value) pairs that keeps only the last `length_s` seconds."""

    def __init__(self, length_s: float):
        self.length_s = length_s
        self.items: deque[tuple[float, float]] = deque()

    def add(self, t: float, value: float) -> None:
        self.items.append((t, value))
        self.prune(t)

    def prune(self, now: float) -> None:
        while self.items and now - self.items[0][0] > self.length_s:
            self.items.popleft()

    def mean(self) -> float:
        return float(np.mean([v for _, v in self.items])) if self.items else 0.0

    def count(self) -> int:
        return len(self.items)

    def clear(self) -> None:
        self.items.clear()


class TemporalState:
    """Feed one feature dict per frame with update(); read the temporal signals back."""

    def __init__(self, cfg: dict[str, Any]):
        self.cal_cfg = cfg["calibration"]
        self.tc = cfg["temporal"]
        tc = self.tc
        self.perclos_win = TimeWindow(tc["perclos_window_s"])
        self.offscreen_win = TimeWindow(tc["offscreen_window_s"])
        self.blink_events = TimeWindow(tc["blink_window_s"])
        self.yawn_events = TimeWindow(tc["yawn_window_s"])
        self.head_drop_win = TimeWindow(tc["head_drop_window_s"])
        self.reset_calibration()
        self.blink_total = 0
        self._closed_frames = 0
        self._closed_since: float | None = None
        self._last_long_closure_t = -1e9
        self._last_head_drop_t = -1e9
        self._yawn_since: float | None = None
        self._fallen_since: float | None = None
        self._last_yawn_t = -1e9
        self._off_since: float | None = None      # T30: start of the current continuous off-screen stretch
        self._on_since: float | None = None       # T30: start of the current on-screen blip
        self._yawn_counted = False
        self._last_face_t: float | None = None
        self._start_t: float | None = None

    # ---------- calibration ----------
    def reset_calibration(self) -> None:
        """Start (or restart, key "c") the automatic calibration."""
        self.calibrated = False
        self._cal_start: float | None = None
        self._cal_samples: dict[str, list[float]] = {
            "ear": [], "yaw": [], "pitch": [], "gaze_h": [], "look_down": [], "blink": [],
        }
        self.ear_closed = self.cal_cfg["default_ear_closed"]
        self.ear_base = float("nan")
        self.yaw0 = 0.0
        self.pitch0 = 0.0
        self.gaze_h0 = 0.5
        self.look_down0 = 0.0
        self.blink0 = 0.0

    @staticmethod
    def _mean_pair(f: dict[str, float], a: str, b: str) -> float:
        vals = [v for v in (f.get(a), f.get(b)) if not _isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def calibration_progress(self, t: float) -> float:
        if self.calibrated or self._cal_start is None:
            return 1.0 if self.calibrated else 0.0
        return min(1.0, (t - self._cal_start) / self.cal_cfg["duration_s"])

    def _update_calibration(self, t: float, f: dict[str, float]) -> None:
        if self._cal_start is None:
            self._cal_start = t
        if f["face_present"] >= 0.5:
            for k in ("ear", "yaw", "pitch", "gaze_h"):
                if not _isnan(f[k]):
                    self._cal_samples[k].append(f[k])
            ld = self._mean_pair(f, "bs_eyeLookDownLeft", "bs_eyeLookDownRight")
            if not _isnan(ld):
                self._cal_samples["look_down"].append(ld)
            bl = self._mean_pair(f, "bs_eyeBlinkLeft", "bs_eyeBlinkRight")
            if not _isnan(bl):
                self._cal_samples["blink"].append(bl)
        if t - self._cal_start >= self.cal_cfg["duration_s"]:
            ears = self._cal_samples["ear"]
            if len(ears) >= self.cal_cfg["min_frames"]:
                self.ear_base = float(np.median(ears))
                self.ear_closed = self.cal_cfg["ear_closed_ratio"] * self.ear_base
                self.yaw0 = float(np.median(self._cal_samples["yaw"]))
                self.pitch0 = float(np.median(self._cal_samples["pitch"]))
                self.gaze_h0 = float(np.median(self._cal_samples["gaze_h"]))
                if self._cal_samples["look_down"]:
                    self.look_down0 = float(np.median(self._cal_samples["look_down"]))
                if self._cal_samples["blink"]:
                    self.blink0 = float(np.median(self._cal_samples["blink"]))
            self.calibrated = True

    # ---------- per frame ----------
    def is_off_screen(self, f: dict[str, float], eyes_closed: bool, ignore_pitch: bool = False,
                      head_turn_only: bool = False) -> bool:
        """Head turned/tilted, or iris (not usable with closed eyes) away from the screen.

        head_turn_only: only a turned head counts (yawning: the head tilts and the eyes squint).
        """
        if f["face_present"] < 0.5:
            return True
        tc = self.tc
        if abs(f["yaw"] - self.yaw0) > tc["offscreen_yaw_deg"]:
            return True
        if head_turn_only:
            return False
        if not ignore_pitch and abs(f["pitch"] - self.pitch0) > tc["offscreen_pitch_deg"]:
            return True
        if not eyes_closed:
            if not _isnan(f["gaze_h"]) and abs(f["gaze_h"] - self.gaze_h0) > tc["offscreen_gaze_h"]:
                return True
            ld = self._mean_pair(f, "bs_eyeLookDownLeft", "bs_eyeLookDownRight")
            if not _isnan(ld):
                if self.calibrated and "offscreen_look_down_rel" in tc:
                    if ld - self.look_down0 > tc["offscreen_look_down_rel"]:
                        return True
                elif ld > tc["offscreen_look_down"]:
                    return True
        return False

    def update(self, t: float, f: dict[str, float]) -> dict[str, float]:
        """t in seconds (monotonic). Returns the temporal signals for this frame."""
        tc = self.tc
        if self._start_t is None:
            self._start_t = t
        if not self.calibrated:
            self._update_calibration(t, f)

        face = f["face_present"] >= 0.5
        if face:
            self._last_face_t = t
        face_absent_s = t - (self._last_face_t if self._last_face_t is not None else self._start_t)

        low_ear = face and not _isnan(f["ear"]) and f["ear"] < self.ear_closed
        # Looking down at a phone/desk lowers the eyelid: EAR and the eyeBlink blendshape look like closed eyes
        # (T05 measurements). Head pitched down = looking down (off-screen), not closed eyes.
        d_pitch = (tc["pitch_down_sign"] * (f["pitch"] - self.pitch0)
                   if face and not _isnan(f["pitch"]) else math.nan)
        pitch_down = not _isnan(d_pitch) and d_pitch > tc["closed_pitch_down_deg"]
        # Head fallen far forward with low EAR for a while = falling asleep (C09), not a phone: holding a phone
        # the head stays higher and only crosses the threshold for short moments (T35 measurements).
        # Such frames are closed eyes, and the pitch does not make them off-screen.
        if low_ear and not _isnan(d_pitch) and d_pitch > tc["closed_head_fallen_deg"]:
            if self._fallen_since is None:
                self._fallen_since = t
        else:
            self._fallen_since = None
        head_fallen = self._fallen_since is not None and t - self._fallen_since >= tc["closed_head_fallen_min_s"]
        # Yawning tilts the head back and squints the eyes, then the head drops with the eyes half closed (C09, T37).
        # While the mouth is wide open and for yawn_grace_s after a counted yawn, only a turned head (or no face)
        # is off-screen, and low-EAR frames count as closed. The grace period starts only from counted yawns
        # (MAR high for yawn_min_s): single noisy MAR frames (e.g. leaving the frame) do not extend it.
        mar = f["mar"]
        mouth_open = face and not _isnan(mar) and mar > tc["yawn_mar"]
        after_yawn = mouth_open or t - self._last_yawn_t <= tc["yawn_grace_s"]
        # T29: looking down at a phone with the eyes only (head still) half-lowers the eyelids: the EAR drops
        # below the closed threshold but stays well above a real closure (dev set medians: phone 0.16, slow
        # blinks 0.08, closures 0.06). A half-closed eye looking down is off-screen, not closed. Real closures
        # go below squint_ear_ratio * calibrated EAR; head fallen and yawns keep the closed-eye reading (C09).
        squint_down = False
        if low_ear and self.calibrated and not _isnan(self.ear_base) and not (head_fallen or after_yawn):
            downs = [v for v in (f.get("bs_eyeLookDownLeft"), f.get("bs_eyeLookDownRight")) if not _isnan(v)]
            squint_down = (f["ear"] >= tc["squint_ear_ratio"] * self.ear_base
                           and bool(downs) and float(np.mean(downs)) > tc["squint_look_down"])
        eyes_closed = low_ear and not squint_down and (not pitch_down or head_fallen or after_yawn)
        looking_down = low_ear and not eyes_closed
        # Blinks and prolonged closures
        if eyes_closed:
            self._closed_frames += 1
            if self._closed_since is None:
                self._closed_since = t
            if t - self._closed_since > tc["long_closure_s"]:
                self._last_long_closure_t = t
        else:
            if self._closed_since is not None:
                dur = t - self._closed_since
                if self._closed_frames >= tc["blink_min_frames"] and dur <= tc["blink_max_s"]:
                    self.blink_events.add(t, 1.0)
                    self.blink_total += 1
            self._closed_frames = 0
            self._closed_since = None
        self.blink_events.prune(t)

        if face:
            self.perclos_win.add(t, 1.0 if eyes_closed else 0.0)
        self.perclos_win.prune(t)

        off = looking_down or self.is_off_screen(f, eyes_closed, ignore_pitch=head_fallen, head_turn_only=after_yawn)
        self.offscreen_win.add(t, 1.0 if off else 0.0)

        # T30: how long the face has been off-screen without a break; on-screen blips up to offscreen_run_gap_s
        # (gaze jitter, one frame back on the screen) do not end the stretch
        if off:
            if self._off_since is None:
                self._off_since = t
            self._on_since = None
        else:
            if self._on_since is None:
                self._on_since = t
            if self._off_since is not None and t - self._on_since > tc["offscreen_run_gap_s"]:
                self._off_since = None
        offscreen_run_s = t - self._off_since if self._off_since is not None else 0.0

        # Yawns: MAR above threshold for yawn_min_s, counted once per episode
        if mouth_open:
            if self._yawn_since is None:
                self._yawn_since, self._yawn_counted = t, False
            if not self._yawn_counted and t - self._yawn_since >= tc["yawn_min_s"]:
                self.yawn_events.add(t, 1.0)
                self._yawn_counted = True
            if self._yawn_counted:
                self._last_yawn_t = t   # the grace period runs from the end of the yawn
        else:
            self._yawn_since = None
        self.yawn_events.prune(t)

        # Head drop: pitch persistently below the calibrated pitch
        dropped = False
        if face and not _isnan(f["pitch"]):
            dropped = tc["pitch_down_sign"] * (f["pitch"] - self.pitch0) > tc["head_drop_deg"]
        self.head_drop_win.add(t, 1.0 if dropped else 0.0)
        head_drop = (self.head_drop_win.mean() >= tc["head_drop_fraction"]
                     and self.head_drop_win.count() > 1)
        if head_drop:
            self._last_head_drop_t = t
        # T39: seconds since the last sign of fatigue (prolonged closure, counted yawn, head drop). PERCLOS and the
        # yawn count look back 60 s; rules.fatigued_recovery_s uses this to go back to attento sooner.
        fatigue_quiet_s = t - max(self._last_long_closure_t, self._last_yawn_t, self._last_head_drop_t)

        blink_window_min = tc["blink_window_s"] / 60.0
        elapsed_min = max((t - self._start_t) / 60.0, 1e-6)
        return {
            "eyes_closed": float(eyes_closed),
            "off_screen": float(off),
            "face_absent_s": float(face_absent_s),
            "perclos": self.perclos_win.mean(),
            "blinks_per_min": self.blink_events.count() / min(blink_window_min, elapsed_min),
            "offscreen_pct": self.offscreen_win.mean(),
            "offscreen_run_s": float(offscreen_run_s),
            "yawns": float(self.yawn_events.count()),
            "long_closure_recent": float(t - self._last_long_closure_t <= tc["long_closure_memory_s"]),
            "head_drop": float(head_drop),
            "fatigue_quiet_s": float(fatigue_quiet_s),
            "calibrated": float(self.calibrated),
            "ear_closed_thr": float(self.ear_closed),
        }


TEMPORAL_COLUMNS = ["eyes_closed", "off_screen", "face_absent_s", "perclos", "blinks_per_min",
                    "offscreen_pct", "offscreen_run_s", "yawns", "long_closure_recent", "head_drop", "fatigue_quiet_s", "calibrated", "ear_closed_thr"]


if __name__ == "__main__":
    from src.config import load_config

    config = load_config()
    ts = TemporalState(config)
    fps = 15.0
    base = {"face_present": 1.0, "ear": 0.30, "mar": 0.1, "yaw": 0.0, "pitch": 0.0, "gaze_h": 0.5,
            "bs_eyeLookDownLeft": 0.1, "bs_eyeLookDownRight": 0.1}
    out = {}
    for i in range(int(40 * fps)):
        t = i / fps
        f = dict(base)
        if 12 <= t < 30 and i % 45 in (0, 1, 2):   # a 3-frame blink every 3 s
            f["ear"] = 0.15
        if 30 <= t < 36:                            # looking away
            f["yaw"] = 40.0
        if 36 <= t < 40:                            # yawning
            f["mar"] = 0.8
        out = ts.update(t, f)
        if i % int(5 * fps) == 0:
            print(f"t={t:5.1f}s " + " ".join(f"{k}={v:.2f}" for k, v in out.items()))
    print(f"blinks total={ts.blink_total}  ear_closed_thr={ts.ear_closed:.3f}")
