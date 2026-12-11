"""Train the RandomForest baseline (attento vs affaticato) on per-window statistics of RLDD features.

Each (T, C) z-scored window from src/dataset.py is summarized into 4*C features:
mean, std, min, and max of every channel over time.
Validated by person (GroupKFold on participant_id) with the exact same split and leakage-free
normalization as src/train.py. The eval set (data/recordings) is never read here.

Run:        python -m src.train_rf                (needs parquet files in data/rldd, see src/extract_rldd.py)
Quick test: python -m src.train_rf --synthetic    (fake data; checkpoint written to a temp file and reloaded)
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from src.config import load_config, resolve_path
from src.dataset import Normalizer, WindowSet, load_training_windows, person_folds

MODEL_CLASSES = {0: "attento", 1: "affaticato"}
STAT_NAMES = ("mean", "std", "min", "max")


def window_stat_names(channels: list[str]) -> list[str]:
    """Column names matching window_stats() order: mean, std, min, max for every channel."""
    return [f"{ch}_{stat}" for stat in STAT_NAMES for ch in channels]


def window_stats(Z: np.ndarray) -> np.ndarray:
    """Summarize (N, T, C) normalized windows into (N, 4*C) [mean, std, min, max] features."""
    if len(Z) == 0:
        return np.zeros((0, Z.shape[-1] * len(STAT_NAMES)), dtype=np.float32)
    feats = np.concatenate([Z.mean(axis=1), Z.std(axis=1), Z.min(axis=1), Z.max(axis=1)], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def f1_macro(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


def fit_rf(Ztr: np.ndarray, ytr: np.ndarray, cfg: dict[str, Any]) -> RandomForestClassifier:
    """Fit a RandomForestClassifier on per-window summary statistics."""
    rc = cfg["rf"]
    clf = RandomForestClassifier(
        n_estimators=int(rc["n_estimators"]),
        max_depth=int(rc["max_depth"]) if rc.get("max_depth") is not None else None,
        min_samples_leaf=int(rc["min_samples_leaf"]),
        class_weight=rc.get("class_weight", "balanced"),
        n_jobs=int(rc.get("n_jobs", -1)),
        random_state=int(rc["seed"]),
    )
    clf.fit(window_stats(Ztr), ytr)
    return clf


def save_rf_checkpoint(path: str | Path, clf: RandomForestClassifier, normalizer: Normalizer,
                       extra: dict[str, Any]) -> Path:
    """Save fitted RandomForest + channels + z-score stats into one joblib bundle."""
    p = resolve_path(str(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": clf,
        "channels": normalizer.channels,
        "normalizer": normalizer.to_dict(),
        "feature_names": window_stat_names(normalizer.channels),
        "classes": MODEL_CLASSES,
        **extra,
    }
    joblib.dump(bundle, p)
    return p


class RandomForestFatiguePredictor:
    """Loads models/fatigue_rf.joblib and turns raw windows (with NaN) into P(affaticato).

    Same interface as FatiguePredictor in src/model.py so src/evaluate.py can score both identically.
    """

    def __init__(self, path: str | Path):
        bundle = joblib.load(resolve_path(str(path)))
        self.channels: list[str] = list(bundle["channels"])
        self.normalizer = Normalizer.from_dict(bundle["normalizer"])
        self.model: RandomForestClassifier = bundle["model"]
        self.feature_names: list[str] = list(bundle.get("feature_names", window_stat_names(self.channels)))
        self.info = {k: v for k, v in bundle.items() if k not in ("model", "normalizer")}

    def predict_proba(self, X_raw: np.ndarray, channels: list[str] | None = None) -> np.ndarray:
        """X_raw: (N, T, C) windows from src/dataset.py, same channel order. Returns P(affaticato), shape (N,)."""
        if len(X_raw) == 0:
            return np.zeros(0, dtype=np.float32)
        Z = self.normalizer.transform(X_raw, channels)
        proba = self.model.predict_proba(window_stats(Z))
        classes = list(self.model.classes_)
        if 1 in classes:
            return proba[:, classes.index(1)].astype(np.float32)
        return np.zeros(len(X_raw), dtype=np.float32)


def cross_validate(ws: WindowSet, y: np.ndarray, cfg: dict[str, Any], n_splits: int,
                   t_start: float) -> list[dict[str, Any]]:
    """Person-wise CV. Each fold: z-score on train persons only, evaluated on held-out persons."""
    results = []
    for k, (tr, va) in enumerate(person_folds(ws.participant, n_splits)):
        norm = Normalizer.fit(ws.subset(tr))
        Ztr, Zva = norm.transform(ws.X[tr], ws.channels), norm.transform(ws.X[va], ws.channels)
        clf = fit_rf(Ztr, y[tr], cfg)
        pred = clf.predict(window_stats(Zva))
        majority = int(np.bincount(y[tr], minlength=2).argmax())
        base_f1 = f1_macro(y[va], np.full(len(va), majority))
        per_person = {}
        for person in sorted(set(ws.participant[va])):
            m = ws.participant[va] == person
            per_person[str(person)] = {
                "f1": f1_macro(y[va][m], pred[m]),
                "acc": float((y[va][m] == pred[m]).mean()),
                "n": int(m.sum()),
            }
        fold_f1 = f1_macro(y[va], pred)
        results.append({
            "fold": k, "f1": fold_f1, "baseline_f1": base_f1,
            "n_train": int(len(tr)), "n_val": int(len(va)), "per_person": per_person,
        })
        print(f"   fold {k}: F1 macro {fold_f1:.3f} (most frequent class {base_f1:.3f})  "
              f"val {len(va)} windows  [{time.time() - t_start:5.1f} s]")
        for person, r in per_person.items():
            print(f"      {person}: F1 {r['f1']:.3f}  acc {r['acc']:.3f}  ({r['n']} windows)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the attento/affaticato RandomForest on RLDD (optionally + dev set)")
    parser.add_argument("--synthetic", action="store_true", help="fake data, temp checkpoint (smoke test)")
    parser.add_argument("--with-dev", action="store_true",
                        help="add attento/affaticato windows from dataset.dev_dir and save leave-one-person-out models (T31)")
    parser.add_argument("--folds", type=int, help="override dataset.n_splits (0 = skip cross-validation)")
    args = parser.parse_args()
    cfg = load_config()
    rc, dc = cfg["rf"], cfg["dataset"]
    t_start = time.time()

    ws, y, dev_persons = load_training_windows(cfg, with_dev=args.with_dev, synthetic=args.synthetic)
    if len(ws) == 0:
        print(f"no training windows in {dc['rldd_dir']}: run `python -m src.extract_rldd` first (or --synthetic)")
        return
    if args.with_dev and not dev_persons:
        print(f"no dev windows found in {dc['dev_dir']}: cannot run --with-dev without T24 dev set")
        return
    persons = sorted(set(ws.participant))
    source_desc = "synthetic" if args.synthetic else (f"{dc['rldd_dir']}+{dc['dev_dir']}" if args.with_dev else dc["rldd_dir"])
    print(f"model=RandomForest  source={source_desc}  windows={ws.X.shape} -> stats={len(ws)}x{ws.X.shape[-1] * len(STAT_NAMES)}  "
          f"attento={int((y == 0).sum())} affaticato={int((y == 1).sum())}  persons={len(persons)}")

    n_splits = dc["n_splits"] if args.folds is None else args.folds
    cv = []
    if n_splits >= 2 and len(persons) >= 2:
        print(f"\n== cross-validation by person ({min(n_splits, len(persons))} folds)")
        cv = cross_validate(ws, y, cfg, n_splits, t_start)
        f1s = [r["f1"] for r in cv]
        print(f"   mean F1 macro {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}  "
              f"(most frequent class {np.mean([r['baseline_f1'] for r in cv]):.3f})")

    if args.with_dev:
        pattern = rc["lopo_checkpoint_pattern"]
        print(f"\n== leave-one-person-out RandomForest ({len(dev_persons)} dev persons)")
        for p_excl in dev_persons:
            keep = np.flatnonzero(ws.participant != p_excl)
            ws_sub, y_sub = ws.subset(keep), y[keep]
            norm_sub = Normalizer.fit(ws_sub)
            clf_sub = fit_rf(norm_sub.transform(ws_sub.X, ws_sub.channels), y_sub, cfg)
            sub_persons = sorted(set(ws_sub.participant))
            extra_sub = {
                "n_windows": int(len(ws_sub)), "persons": sub_persons, "excluded_person": p_excl,
                "rf_cfg": rc, "dataset_cfg": dc, "trained_on": f"{source_desc} without {p_excl}",
            }
            out_p = (Path(tempfile.gettempdir()) / f"fatigue_rf_without_{p_excl}_synthetic.joblib" if args.synthetic
                     else pattern.format(participant=p_excl))
            saved = save_rf_checkpoint(out_p, clf_sub, norm_sub, extra_sub)
            reloaded = RandomForestFatiguePredictor(saved)
            pr = reloaded.predict_proba(ws_sub.X[:128], ws_sub.channels)
            print(f"   without {p_excl}: {len(ws_sub)} windows -> {saved}  (P in [{pr.min():.2f}, {pr.max():.2f}])")

    print(f"\n== final {'live-demo ' if args.with_dev else ''}RandomForest on all {len(persons)} persons")
    norm = Normalizer.fit(ws)
    clf = fit_rf(norm.transform(ws.X, ws.channels), y, cfg)
    feat_names = window_stat_names(ws.channels)
    top_idx = np.argsort(clf.feature_importances_)[::-1][:5]
    top_str = ", ".join(f"{feat_names[i]}={clf.feature_importances_[i]:.3f}" for i in top_idx)
    print(f"   top 5 features: {top_str}")

    extra = {
        "cv": cv, "n_windows": int(len(ws)), "persons": persons,
        "rf_cfg": rc, "dataset_cfg": dc, "trained_on": source_desc, "live_only": bool(args.with_dev),
    }
    if args.synthetic:
        path = save_rf_checkpoint(Path(tempfile.gettempdir()) / "fatigue_rf_synthetic.joblib", clf, norm, extra)
    else:
        path = save_rf_checkpoint(rc["checkpoint"], clf, norm, extra)
    reloaded = RandomForestFatiguePredictor(path)
    p = reloaded.predict_proba(ws.X[:256], ws.channels)
    print(f"   checkpoint -> {path}  (reloaded: P(affaticato) on {len(p)} windows in [{p.min():.2f}, {p.max():.2f}])")
    print(f"   total time {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
