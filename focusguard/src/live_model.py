"""1D-CNN in the live demo (T16): rules + model, exactly as "rules + 1D-CNN" in src/evaluate.py.

Every dataset.step_s seconds the model sees the last dataset.window_s seconds of the session (same channels, same
derived columns, same resampling as src/dataset.py) and gives P(affaticato). Combined raw state per frame:
distratto from the raw rules wins, otherwise affaticato if P > model.fatigue_threshold, otherwise attento; then the
same Hysteresis as the rules. Until the first model output (first window_s seconds) the raw rules are used.
The combination itself is src.rules.combined_raw with model.combine (T32), shared with src/evaluate.py.

If models/fatigue_cnn.pt is missing the model is simply unavailable and live stays on the rules.

Self-test:  python -m src.live_model   (synthetic frames, random checkpoint in a temp dir; no camera, no data)
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.dataset import add_derived_channels, resample
from src.rules import ATTENTIVE, DISTRACTED, FATIGUED, Hysteresis, combined_raw


class LiveFatigueModel:
    """Session buffer + periodic 1D-CNN prediction + combined state with its own hysteresis."""

    def __init__(self, cfg: dict[str, Any], checkpoint: str | None = None):
        self.cfg = cfg
        dc = cfg["dataset"]
        self.channels: list[str] = list(dc["channels"])
        self.window_s = float(dc["window_s"])
        self.step_s = float(dc["step_s"])
        self.win = int(round(self.window_s * dc["fps"]))
        self.threshold = float(cfg["model"]["fatigue_threshold"])
        self.combine_mode = str(cfg["model"].get("combine", "replace"))
        self.cal_s = float(cfg["calibration"]["duration_s"])
        self.predictor = None
        self.error = ""
        path = resolve_path(checkpoint or cfg["model"]["checkpoint"])
        if path.exists():
            try:
                from src.model import FatiguePredictor

                self.predictor = FatiguePredictor(path)
            except Exception as exc:  # a broken checkpoint must never stop the demo
                self.error = f"{type(exc).__name__}: {exc}"
        else:
            self.error = f"{path.name} non trovato"
        print(f"[live_model] {'model loaded: ' + str(path) if self.available else 'model unavailable (' + self.error + ')'}")
        self.reset()

    @property
    def available(self) -> bool:
        return self.predictor is not None

    def reset(self) -> None:
        """New session (start or key "c"): the dyaw/dpitch reference is the first calibration seconds again."""
        self.hysteresis = Hysteresis(self.cfg["rules"]["hysteresis_s"])
        self._head: list[dict[str, float]] = []   # first calibration.duration_s of the session (reference)
        self._recent: deque[dict[str, float]] = deque()
        self._t0: float | None = None
        self._next_pred_t = -np.inf
        self.p_fatigue = float("nan")             # latest P(affaticato), NaN until the first window
        self.n_predictions = 0

    def _predict(self) -> float:
        # Head (reference for dyaw/dpitch, as add_derived_channels uses the session start) + last window_s seconds
        df = pd.DataFrame(self._head + list(self._recent))
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        df = add_derived_channels(df, self.cfg)
        recent = df[df["timestamp"] >= self._recent[0]["timestamp"]].copy()
        recent["label"] = ATTENTIVE                 # resample() needs a label column; labels are not used here
        _, values, _, _ = resample(recent, self.channels, self.cfg)
        if len(values) < self.win:
            return float("nan")
        return float(self.predictor.predict_proba(values[None, -self.win:], self.channels)[0])

    def update(self, t: float, feats: dict[str, float], sig: dict[str, float], raw_rules: int) -> int:
        """Feed one frame (same dicts as live). Returns the stable combined state (rules + 1D-CNN)."""
        row = {"timestamp": t, **feats, **sig}
        if self._t0 is None:
            self._t0 = t
        if t - self._t0 <= self.cal_s:
            self._head.append(row)
        self._recent.append(row)
        while self._recent and t - self._recent[0]["timestamp"] > self.window_s + 0.5:
            self._recent.popleft()

        if self.available and t - self._t0 >= self.window_s and t >= self._next_pred_t:
            self._next_pred_t = t + self.step_s
            p = self._predict()
            if not np.isnan(p):
                self.p_fatigue = p
                self.n_predictions += 1

        # T32: same combination as src/evaluate.py (model.combine); NaN P = first window_s seconds or no model
        raw = combined_raw(raw_rules, self.p_fatigue, self.combine_mode, self.threshold)
        return self.hysteresis.update(raw, t)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    from src.config import load_config
    from src.dataset import Normalizer
    from src.features import feature_columns
    from src.model import FatigueCNN, model_kwargs, save_checkpoint
    from src.rules import RuleClassifier
    from src.temporal import TemporalState

    cfg = load_config()
    channels = list(cfg["dataset"]["channels"])
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "fake_cnn.pt"
        kwargs = model_kwargs(cfg, len(channels))
        norm = Normalizer.from_dict({"channels": channels, "mean": [0.0] * len(channels), "std": [1.0] * len(channels)})
        save_checkpoint(ckpt, FatigueCNN(**kwargs), kwargs, norm, {"note": "random weights, self-test only"})
        lm = LiveFatigueModel(cfg, str(ckpt))
        missing = LiveFatigueModel(cfg, str(Path(tmp) / "nope.pt"))

        ts, rules = TemporalState(cfg), RuleClassifier(cfg)
        fps, states = 15.0, []
        base = {c: 0.0 for c in feature_columns(cfg)}
        base.update(face_present=1.0, ear=0.30, ear_a=0.30, ear_b=0.30, mar=0.1, gaze_h=0.5, gaze_v=0.5)
        rng = np.random.default_rng(0)
        for i in range(int(30 * fps)):
            t = i / fps
            f = dict(base)
            f["ear"] = f["ear_a"] = f["ear_b"] = 0.30 + 0.02 * rng.standard_normal()
            if 20 <= t < 26:
                f["yaw"] = 40.0                      # looking away -> distratto must win over the model
            sig = ts.update(t, f)
            raw, _ = rules.update(sig, t)
            states.append(lm.update(t, f, sig, raw))
            assert missing.update(t, f, sig, raw) in (ATTENTIVE, DISTRACTED, FATIGUED)
        n_pred = lm.n_predictions
        assert lm.available and not missing.available
        assert n_pred >= 50, n_pred                  # ~ (30 - 3) / 0.5 outputs
        assert np.isfinite(lm.p_fatigue) and 0.0 <= lm.p_fatigue <= 1.0
        assert DISTRACTED in states[int(20 * fps):int(27 * fps)], "distratto from the rules must win"
        print(f"OK: {n_pred} model outputs in 30 s (about one every {cfg['dataset']['step_s']} s after the first "
              f"{cfg['dataset']['window_s']} s), last P(affaticato)={lm.p_fatigue:.2f}, distratto wins over the model, "
              f"missing checkpoint -> rules only")
