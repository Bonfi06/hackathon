"""Threshold baseline: temporal signals -> state (0 attento, 1 distratto, 2 affaticato), with hysteresis.

Self-test:  python -m src.rules   (synthetic sequence, no camera needed)
"""
from __future__ import annotations

from typing import Any

ATTENTIVE, DISTRACTED, FATIGUED = 0, 1, 2


def raw_state(sig: dict[str, float], cfg: dict[str, Any]) -> int:
    """Instantaneous rule-based state (before hysteresis). Distraction wins over fatigue."""
    r = cfg["rules"]
    run_s = r["distracted_offscreen_run_s"]          # T30: 0 = rule off
    if (sig["face_absent_s"] > r["distracted_face_absent_s"] or sig["offscreen_pct"] > r["distracted_offscreen_pct"]
            or (run_s > 0 and sig.get("offscreen_run_s", 0.0) > run_s)):
        return DISTRACTED
    if (sig["perclos"] > r["fatigued_perclos"] or sig["long_closure_recent"] >= 0.5
            or sig["yawns"] >= r["fatigued_yawns"] or sig["head_drop"] >= 0.5):
        return FATIGUED
    return ATTENTIVE


class Hysteresis:
    """A new state is shown only after it has persisted for `min_s` seconds. Shared with the model."""

    def __init__(self, min_s: float, initial: int = ATTENTIVE):
        self.min_s = min_s
        self.state = initial
        self.since = 0.0               # time the shown state started
        self._candidate: int | None = None
        self._candidate_since = 0.0

    def update(self, raw: int, t: float) -> int:
        if raw == self.state:
            self._candidate = None
        elif raw != self._candidate:
            self._candidate, self._candidate_since = raw, t
        elif t - self._candidate_since >= self.min_s:
            self.state, self.since, self._candidate = raw, t, None
        return self.state


class RuleClassifier:
    """raw_state + hysteresis, the baseline used in the live demo and in evaluate.py."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.hysteresis = Hysteresis(cfg["rules"]["hysteresis_s"])

    def update(self, sig: dict[str, float], t: float) -> tuple[int, int]:
        """Returns (raw_state, stable_state)."""
        raw = raw_state(sig, self.cfg)
        return raw, self.hysteresis.update(raw, t)


if __name__ == "__main__":
    from src.config import load_config
    from src.temporal import TemporalState

    config = load_config()
    names = config["labels"]
    ts, rc = TemporalState(config), RuleClassifier(config)
    fps = 15.0
    script = [(0, 15, "attento"), (15, 30, "distratto: yaw 40"), (30, 50, "occhi chiusi a tratti"), (50, 60, "attento")]
    for i in range(int(60 * fps)):
        t = i / fps
        f = {"face_present": 1.0, "ear": 0.30, "mar": 0.1, "yaw": 0.0, "pitch": 0.0, "gaze_h": 0.5}
        if 15 <= t < 30:
            f["yaw"] = 40.0
        if 30 <= t < 50 and (i % 30) < 12:   # eyes closed 40% of the time
            f["ear"] = 0.10
        sig = ts.update(t, f)
        raw, stable = rc.update(sig, t)
        if i % int(2.5 * fps) == 0:
            label = next(s for a, b, s in script if a <= t < b)
            print(f"t={t:5.1f}s scena={label:24s} raw={names[raw]:10s} stato={names[stable]:10s} "
                  f"perclos={sig['perclos']:.2f} offscreen={sig['offscreen_pct']:.2f}")
