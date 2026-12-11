"""Model windows: per-session parquet -> uniform time grid -> 3 s windows with a 0.5 s hop.

Training data: data/rldd/ (RLDD, labels 0 attento / 2 affaticato). Eval set: data/recordings/ (team only, 3 classes).
- Every session is resampled at dataset.fps on its own timestamps, so a window always covers window_s seconds,
  whatever the camera FPS was.
- Window label = majority of the labeled frames. Windows with more than max_unlabeled_frac frames at -1 are dropped.
  Frames within change_margin_s of a label change, and grid steps with no real frame in the last max_gap_s, count as -1.
- Missing values (no face) become 0 after the z-score; the face_present channel tells the model.
- The z-score is fitted on training windows only and saved to dataset.norm_path.

Self-test:  python -m src.dataset              (real parquet files in data/rldd and data/recordings, if any)
            python -m src.dataset --synthetic  (fake sessions in memory, no camera and no files needed)
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.features import feature_columns
from src.temporal import TEMPORAL_COLUMNS, TemporalState

UNLABELED = -1
META_COLUMNS = ["timestamp", "participant_id", "session_id", "label"]
# Derived channel -> columns it needs
DERIVED_CHANNELS = {
    "ear_rel": ["ear", "ear_closed_thr"],
    "dyaw": ["yaw", "face_present"],
    "dpitch": ["pitch", "face_present"],
    "bs_eyeBlink": ["bs_eyeBlinkLeft", "bs_eyeBlinkRight"],
    "bs_eyeLookDown": ["bs_eyeLookDownLeft", "bs_eyeLookDownRight"],
    "dbs_eyeBlink": ["bs_eyeBlinkLeft", "bs_eyeBlinkRight", "face_present"],
    "dbs_eyeLookDown": ["bs_eyeLookDownLeft", "bs_eyeLookDownRight", "face_present"],
}


# ---------------------------------------------------------------- loading
def recompute_temporal(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Overwrite every TEMPORAL_COLUMNS column by replaying a fresh TemporalState on the raw per-frame features.

    Same loop as replay_rules in src/evaluate.py and as live: the signals always follow the current temporal.py and
    config, whatever version wrote the parquet (so a temporal fix needs no re-extraction of RLDD or re-recording).
    """
    out = df.sort_values("timestamp").reset_index(drop=True)
    ts = TemporalState(cfg)
    t = out["timestamp"].to_numpy(float)
    feats = out[feature_columns(cfg)].to_dict("records")
    sigs = [ts.update(t[i], f) for i, f in enumerate(feats)]
    recomputed = pd.DataFrame(sigs, columns=TEMPORAL_COLUMNS, index=out.index)
    out[TEMPORAL_COLUMNS] = recomputed
    return out


def load_sessions(directory: str | Path, cfg: dict[str, Any] | None = None) -> list[tuple[str, pd.DataFrame]]:
    """(file name, DataFrame sorted by timestamp) for every *.parquet in the directory (one file = one session).

    With cfg and dataset.recompute_temporal true, the temporal columns are recomputed (recompute_temporal).
    """
    root = resolve_path(str(directory))
    recompute = cfg is not None and bool(cfg["dataset"].get("recompute_temporal", False))
    sessions = []
    for path in sorted(root.glob("*.parquet")):
        df = pd.read_parquet(path).sort_values("timestamp").reset_index(drop=True)
        if recompute:
            df = recompute_temporal(df, cfg)
        sessions.append((path.name, df))
    return sessions


def required_columns(channels: list[str]) -> list[str]:
    cols = list(META_COLUMNS)
    for ch in channels:
        cols += DERIVED_CHANNELS.get(ch, [ch])
    return list(dict.fromkeys(cols))


def check_columns(name: str, df: pd.DataFrame, channels: list[str]) -> None:
    missing = [c for c in required_columns(channels) if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}. Was it extracted/recorded with the current "
                         f"feature_columns()? Re-extract it or change dataset.channels in config.yaml.")


def add_derived_channels(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """ear_rel, dyaw, dpitch, L/R mean blendshapes (T27) and their calibration-relative versions (T28).
    Uses only the first calibration.duration_s of the session, like the live calibration, so the same function
    works in live on the session buffer."""
    out = df.copy()
    ear_base = out["ear_closed_thr"] / cfg["calibration"]["ear_closed_ratio"]
    out["ear_rel"] = out["ear"] / ear_base
    t = out["timestamp"].to_numpy(float)
    first = (t - t[0] <= cfg["calibration"]["duration_s"]) & (out["face_present"].to_numpy(float) >= 0.5)
    for col, new in (("yaw", "dyaw"), ("pitch", "dpitch")):
        ref = out.loc[first, col].median() if first.any() else np.nan
        out[new] = out[col] - (0.0 if pd.isna(ref) else ref)
    for new, dnew, pair in (("bs_eyeBlink", "dbs_eyeBlink", ("bs_eyeBlinkLeft", "bs_eyeBlinkRight")),
                            ("bs_eyeLookDown", "dbs_eyeLookDown", ("bs_eyeLookDownLeft", "bs_eyeLookDownRight"))):
        if all(c in out.columns for c in pair):
            mean_lr = out[list(pair)].mean(axis=1)
            out[new] = mean_lr
            ref = mean_lr[first].median() if first.any() else np.nan
            out[dnew] = mean_lr - (0.0 if pd.isna(ref) else ref)
    return out


# ---------------------------------------------------------------- windows
@dataclass
class WindowSet:
    """Raw windows (not normalized). X has NaN where the face was missing."""
    X: np.ndarray            # (N, T, C) float32
    y: np.ndarray            # (N,) FocusGuard labels 0 attento, 1 distratto, 2 affaticato
    participant: np.ndarray  # (N,) participant_id
    session: np.ndarray      # (N,) session_id
    source: np.ndarray       # (N,) parquet file name
    t_end: np.ndarray        # (N,) timestamp of the last step, same clock as the parquet (for rules in evaluate.py)
    segment: np.ndarray      # (N,) index of the labeled run in its session (-1 = none): the eval_set.md case order
    channels: list[str]
    n_dropped: int = 0       # windows dropped for too many unlabeled frames
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "WindowSet":
        return WindowSet(self.X[idx], self.y[idx], self.participant[idx], self.session[idx], self.source[idx],
                         self.t_end[idx], self.segment[idx], self.channels, 0, dict(self.meta))


def _empty(channels: list[str], win: int) -> WindowSet:
    e = np.array([], dtype=object)
    return WindowSet(np.zeros((0, win, len(channels)), np.float32), np.zeros(0, int), e, e, e,
                     np.zeros(0), np.zeros(0, int), channels)


def _labeled_runs(raw: np.ndarray) -> np.ndarray:
    """Run index for each frame: consecutive frames with the same label != -1, numbered in order; -1 elsewhere."""
    starts = np.r_[True, raw[1:] != raw[:-1]]
    run_id = np.cumsum(starts) - 1
    valid_runs = np.unique(run_id[raw != UNLABELED])
    renum = np.full(run_id.max() + 1 if len(run_id) else 0, -1)
    renum[valid_runs] = np.arange(len(valid_runs))
    return renum[run_id]


def resample(df: pd.DataFrame, channels: list[str], cfg: dict[str, Any]):
    """Uniform grid at dataset.fps: (grid times, values (n, C), labels (n,), run index (n,))."""
    dc = cfg["dataset"]
    t = df["timestamp"].to_numpy(float)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / dc["fps"])
    idx = np.searchsorted(t, grid, side="right") - 1          # last real frame at or before each grid time
    values = df[channels].to_numpy(np.float32)[idx]
    raw = df["label"].to_numpy(int)
    labels = raw[idx].copy()
    labels[grid - t[idx] > dc["max_gap_s"]] = UNLABELED
    change_t = t[1:][raw[1:] != raw[:-1]]
    if len(change_t):
        pos = np.searchsorted(change_t, grid)
        d_right = np.where(pos < len(change_t), change_t[np.minimum(pos, len(change_t) - 1)] - grid, np.inf)
        d_left = np.where(pos > 0, grid - change_t[np.maximum(pos - 1, 0)], np.inf)
        labels[np.minimum(d_left, d_right) < dc["change_margin_s"]] = UNLABELED
    return grid, values, labels, _labeled_runs(raw)[idx]


def session_windows(name: str, df: pd.DataFrame, cfg: dict[str, Any]) -> WindowSet:
    dc = cfg["dataset"]
    channels = list(dc["channels"])
    check_columns(name, df, channels)
    win = int(round(dc["window_s"] * dc["fps"]))
    hop = max(1, int(round(dc["step_s"] * dc["fps"])))
    if len(df) < 2:
        return _empty(channels, win)
    grid, values, labels, runs = resample(add_derived_channels(df, cfg), channels, cfg)
    if len(grid) < win:
        return _empty(channels, win)
    starts = np.arange(0, len(grid) - win + 1, hop)
    idx = starts[:, None] + np.arange(win)[None, :]
    lab = labels[idx]
    classes = sorted(int(k) for k in cfg["labels"])
    counts = np.stack([(lab == c).sum(axis=1) for c in classes], axis=1)
    keep = ((lab == UNLABELED).mean(axis=1) <= dc["max_unlabeled_frac"]) & (counts.sum(axis=1) > 0)
    idx_k = idx[keep]
    n = int(keep.sum())
    return WindowSet(
        X=values[idx_k],
        y=np.asarray(classes)[counts[keep].argmax(axis=1)],
        participant=np.full(n, str(df["participant_id"].iloc[0]), dtype=object),
        session=np.full(n, str(df["session_id"].iloc[0]), dtype=object),
        source=np.full(n, name, dtype=object),
        t_end=grid[idx_k[:, -1]],
        segment=runs[idx_k[:, win // 2]],
        channels=channels,
        n_dropped=int((~keep).sum()),
    )


def concat(sets: list[WindowSet], channels: list[str], win: int) -> WindowSet:
    sets = [s for s in sets if len(s)]
    if not sets:
        return _empty(channels, win)
    return WindowSet(
        X=np.concatenate([s.X for s in sets]), y=np.concatenate([s.y for s in sets]),
        participant=np.concatenate([s.participant for s in sets]), session=np.concatenate([s.session for s in sets]),
        source=np.concatenate([s.source for s in sets]), t_end=np.concatenate([s.t_end for s in sets]),
        segment=np.concatenate([s.segment for s in sets]), channels=channels,
        n_dropped=sum(s.n_dropped for s in sets))


def build_windows(sessions: list[tuple[str, pd.DataFrame]], cfg: dict[str, Any]) -> WindowSet:
    dc = cfg["dataset"]
    win = int(round(dc["window_s"] * dc["fps"]))
    return concat([session_windows(name, df, cfg) for name, df in sessions], list(dc["channels"]), win)


def load_windows(kind: str, cfg: dict[str, Any]) -> WindowSet:
    """kind = "rldd" (training), "dev" (dev set, T24), or "recordings" (eval set)."""
    key = {"rldd": "rldd_dir", "dev": "dev_dir", "recordings": "recordings_dir"}[kind]
    return build_windows(load_sessions(cfg["dataset"][key], cfg), cfg)


def load_training_windows(cfg: dict[str, Any], with_dev: bool = False,
                          synthetic: bool = False) -> tuple[WindowSet, np.ndarray, list[str]]:
    """Binary (attento=0 / affaticato=1) training windows from RLDD, optionally plus dataset.dev_dir (T31).

    Never reads dataset.recordings_dir (the frozen eval set). Returns (WindowSet, binary_y, dev_participants).
    """
    fake = synthetic_sessions(cfg) if synthetic else None
    rldd = build_windows(fake["rldd"], cfg) if fake is not None else load_windows("rldd", cfg)
    parts = [rldd]
    dev_persons: list[str] = []
    if with_dev:
        dev = build_windows(fake["recordings"], cfg) if fake is not None else load_windows("dev", cfg)
        yb_dev = to_fatigue_binary(dev.y)
        dev = dev.subset(np.flatnonzero(yb_dev >= 0))
        if len(dev):
            overlap = set(rldd.participant) & set(dev.participant)
            if overlap:
                raise ValueError(f"RLDD and dev participant IDs overlap: {sorted(overlap)}")
            dev_persons = sorted(set(str(p) for p in dev.participant))
            parts.append(dev)
    win = int(round(cfg["dataset"]["window_s"] * cfg["dataset"]["fps"]))
    ws = concat(parts, list(cfg["dataset"]["channels"]), win)
    yb = to_fatigue_binary(ws.y)
    keep = np.flatnonzero(yb >= 0)
    return ws.subset(keep), yb[keep], dev_persons


def to_fatigue_binary(y: np.ndarray) -> np.ndarray:
    """Model target: attento (0) -> 0, affaticato (2) -> 1, distratto (1) -> -1 (not a model class, rules handle it)."""
    return np.select([y == 0, y == 2], [0, 1], default=-1)


# ---------------------------------------------------------------- normalization and split
@dataclass
class Normalizer:
    """Per-channel z-score fitted on training windows only. NaN -> 0 (the mean) after scaling."""
    channels: list[str]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, ws: WindowSet) -> "Normalizer":
        flat = ws.X.reshape(-1, ws.X.shape[-1]).astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN channels
            mean = np.nan_to_num(np.nanmean(flat, axis=0))
            std = np.nanstd(flat, axis=0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        return cls(list(ws.channels), mean.astype(np.float32), std.astype(np.float32))

    def transform(self, X: np.ndarray, channels: list[str] | None = None) -> np.ndarray:
        if channels is not None and list(channels) != self.channels:
            raise ValueError(f"channel mismatch: normalizer {self.channels} vs data {list(channels)}")
        z = (X - self.mean) / self.std
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"channels": self.channels, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(list(d["channels"]), np.asarray(d["mean"], np.float32), np.asarray(d["std"], np.float32))

    def save(self, path: str | Path) -> Path:
        p = resolve_path(str(path))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        return cls.from_dict(json.loads(resolve_path(str(path)).read_text(encoding="utf-8")))


def person_folds(groups: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold on participant_id: no person is ever in both train and validation."""
    from sklearn.model_selection import GroupKFold

    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        raise ValueError("need at least 2 participants for a split by person")
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


# ---------------------------------------------------------------- self-test
def synthetic_sessions(cfg: dict[str, Any], seed: int = 0) -> dict[str, list[tuple[str, pd.DataFrame]]]:
    """Fake sessions with the real column contract: RLDD-like (one label per video) and recording-like (3 classes)."""
    rng = np.random.default_rng(seed)
    cols = feature_columns(cfg)

    def session(pid: str, sid: str, plan: list[tuple[int, float]], fps: float) -> pd.DataFrame:
        rows, t = [], 1000.0 * rng.random()
        for label, dur in plan:
            for _ in range(int(dur * fps)):
                t += (1.0 / fps) * rng.uniform(0.8, 1.2)                  # jittery camera clock
                f = {c: float(rng.normal(0.1, 0.02)) for c in cols}
                face = not (label == 1 and rng.random() < 0.3)
                closed = rng.random() < (0.25 if label == 2 else 0.04)
                f.update(face_present=1.0, ear=0.12 if closed else rng.normal(0.30, 0.01), mar=rng.normal(0.1, 0.02),
                         yaw=rng.normal(40 if label == 1 else 2, 3), pitch=rng.normal(8, 2), roll=0.0,
                         gaze_h=0.5, gaze_v=0.5)
                if not face:
                    f = {c: np.nan for c in cols} | {"face_present": 0.0}
                sig = {c: 0.0 for c in TEMPORAL_COLUMNS}
                sig.update(eyes_closed=float(closed), perclos=0.25 if label == 2 else 0.04, ear_closed_thr=0.21,
                           calibrated=1.0, blinks_per_min=12.0)
                rows.append({"timestamp": t, "participant_id": pid, "session_id": sid, "label": label, **f, **sig})
        return pd.DataFrame(rows)

    rldd = []
    for i in range(6):
        fps = rng.choice([10.0, 15.0, 30.0])
        rldd.append((f"rldd_{i:02d}_0.parquet", session(f"rldd_{i:02d}", "0", [(0, 60)], fps)))
        rldd.append((f"rldd_{i:02d}_10.parquet", session(f"rldd_{i:02d}", "10", [(2, 60)], fps)))
    plan = [(-1, 10), (0, 30), (-1, 2), (1, 20), (-1, 2), (2, 30), (-1, 2)]
    rec = [(f"p0{i}_s1.parquet", session(f"p0{i}", "s1", plan, 25.0)) for i in range(1, 3)]
    return {"rldd": rldd, "recordings": rec}


def describe(title: str, ws: WindowSet, cfg: dict[str, Any]) -> None:
    names = {int(k): v for k, v in cfg["labels"].items()}
    print(f"\n== {title}: X {ws.X.shape}  (N windows, T steps, C channels)  dropped={ws.n_dropped}")
    if not len(ws):
        return
    classes, counts = np.unique(ws.y, return_counts=True)
    print("   per class: " + ", ".join(f"{names.get(int(c), c)}={n}" for c, n in zip(classes, counts)))
    per = pd.crosstab(pd.Series(ws.participant, name="participant"), pd.Series(ws.y, name="label"))
    print("   per participant:\n" + "\n".join("     " + line for line in per.to_string().splitlines()))
    nan_frac = np.isnan(ws.X).mean(axis=(0, 1))
    if nan_frac.max() > 0:
        print("   NaN fraction (no face): " + ", ".join(f"{c}={v:.2f}" for c, v in zip(ws.channels, nan_frac) if v > 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build model windows and print shapes and class counts")
    parser.add_argument("--synthetic", action="store_true", help="fake in-memory sessions (no files)")
    args = parser.parse_args()
    cfg = load_config()
    dc = cfg["dataset"]
    print(f"window {dc['window_s']} s = {int(round(dc['window_s'] * dc['fps']))} steps at {dc['fps']} fps, "
          f"hop {dc['step_s']} s, {len(dc['channels'])} channels: {', '.join(dc['channels'])}")

    if args.synthetic:
        fake = synthetic_sessions(cfg)
        train, evalset = build_windows(fake["rldd"], cfg), build_windows(fake["recordings"], cfg)
    else:
        train, evalset = load_windows("rldd", cfg), load_windows("recordings", cfg)
        for kind, key in (("rldd", "rldd_dir"), ("recordings", "recordings_dir")):
            if not any(resolve_path(dc[key]).glob("*.parquet")):
                print(f"(no parquet in {dc[key]}: {'run src.extract_rldd' if kind == 'rldd' else 'run src.record'}, "
                      f"or try --synthetic)")

    describe("training (RLDD)", train, cfg)
    describe("eval set (our recordings)", evalset, cfg)
    if len(train):
        yb = to_fatigue_binary(train.y)
        print(f"\n   model target (attento=0 / affaticato=1): {np.bincount(yb[yb >= 0], minlength=2).tolist()}")
        folds = person_folds(train.participant, dc["n_splits"])
        for k, (tr, va) in enumerate(folds):
            print(f"   fold {k}: train {len(tr)}  val {len(va)}  val persons {sorted(set(train.participant[va]))}")
        norm = Normalizer.fit(train)
        Z = norm.transform(train.X, train.channels)
        print(f"   z-score on training: mean |mu|={np.abs(Z.mean(axis=(0, 1))).max():.3f}  NaN left={int(np.isnan(Z).sum())}")
        if not args.synthetic:
            print(f"   normalization saved -> {norm.save(dc['norm_path'])}")


if __name__ == "__main__":
    main()
