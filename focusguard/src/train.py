"""Train the 1D-CNN attento vs affaticato on RLDD windows, validated by person.

1. Cross-validation by person (GroupKFold on participant_id): z-score fitted on the training fold only,
   early stopping on the F1 macro of the held-out persons. Prints F1 per fold and per held-out person,
   next to the "most frequent class" baseline on the same windows.
2. Final model on all RLDD windows for the median best epoch of the folds; z-score on all RLDD.
   Saved to model.checkpoint (weights + channels + normalization) and dataset.norm_path.
The eval set (data/recordings) is never read here.

Run:        python -m src.train                (needs parquet files in data/rldd, see src/extract_rldd.py)
Quick test: python -m src.train --synthetic    (fake data; checkpoint written to a temp file and reloaded)
"""
from __future__ import annotations

import argparse
import copy
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.dataset import (Normalizer, WindowSet, build_windows, load_windows, person_folds, synthetic_sessions,
                         to_fatigue_binary)
from src.model import FatigueCNN, FatiguePredictor, model_kwargs, save_checkpoint


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def f1_macro(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=2).astype(np.float64)
    return torch.tensor(len(y) / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32)


@torch.no_grad()
def predict(model: FatigueCNN, Z: np.ndarray, device: str, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(Z[i:i + batch]).to(device)).argmax(dim=1).cpu().numpy()
           for i in range(0, len(Z), batch)]
    return np.concatenate(out) if out else np.zeros(0, int)


def fit(Ztr: np.ndarray, ytr: np.ndarray, cfg: dict[str, Any], device: str,
        Zva: np.ndarray | None = None, yva: np.ndarray | None = None, epochs: int | None = None,
        deadline: float | None = None):
    """Train one model. With validation data: early stopping on val F1 macro and best weights restored.
    Stops after the epoch in progress when time.time() passes `deadline`. Returns (model, best_epoch, best_val_f1)."""
    mc = cfg["model"]
    set_seed(int(mc["seed"]))
    model = FatigueCNN(**model_kwargs(cfg, Ztr.shape[-1])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(mc["lr"]), weight_decay=float(mc["weight_decay"]))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr).to(device))
    gen = torch.Generator().manual_seed(int(mc["seed"]))
    loader = DataLoader(TensorDataset(torch.from_numpy(Ztr), torch.from_numpy(ytr.astype(np.int64))),
                        batch_size=int(mc["batch_size"]), shuffle=True, generator=gen)
    n_epochs = epochs or int(mc["max_epochs"])
    best_f1, best_epoch, best_state, wait = -1.0, n_epochs, None, 0
    for epoch in range(1, n_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        out_of_time = deadline is not None and time.time() > deadline
        if Zva is None:
            if out_of_time:
                break
            continue
        f1 = f1_macro(yva, predict(model, Zva, device))
        if f1 > best_f1 + 1e-4:
            best_f1, best_epoch, best_state, wait = f1, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= int(mc["patience"]):
                break
        if out_of_time:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_f1


def cross_validate(ws: WindowSet, y: np.ndarray, cfg: dict[str, Any], device: str, n_splits: int,
                   t_start: float) -> list[dict[str, Any]]:
    """Person-wise CV. Each fold: z-score on train persons only, early stopping on held-out persons."""
    results = []
    budget_s = float(cfg["model"]["max_minutes"]) * 60
    for k, (tr, va) in enumerate(person_folds(ws.participant, n_splits)):
        if time.time() - t_start > budget_s:
            print(f"   time budget of {cfg['model']['max_minutes']} min reached: skipping folds {k}..")
            break
        norm = Normalizer.fit(ws.subset(tr))
        Ztr, Zva = norm.transform(ws.X[tr], ws.channels), norm.transform(ws.X[va], ws.channels)
        model, best_epoch, best_f1 = fit(Ztr, y[tr], cfg, device, Zva, y[va], deadline=t_start + budget_s)
        pred = predict(model, Zva, device)
        majority = int(np.bincount(y[tr], minlength=2).argmax())
        base_f1 = f1_macro(y[va], np.full(len(va), majority))
        per_person = {}
        for person in sorted(set(ws.participant[va])):
            m = ws.participant[va] == person
            per_person[str(person)] = {"f1": f1_macro(y[va][m], pred[m]),
                                       "acc": float((y[va][m] == pred[m]).mean()), "n": int(m.sum())}
        results.append({"fold": k, "f1": f1_macro(y[va], pred), "baseline_f1": base_f1, "best_epoch": int(best_epoch),
                        "n_train": int(len(tr)), "n_val": int(len(va)), "per_person": per_person})
        print(f"   fold {k}: F1 macro {results[-1]['f1']:.3f} (most frequent class {base_f1:.3f})  "
              f"best epoch {best_epoch}  val {len(va)} windows  [{time.time() - t_start:5.0f} s]")
        for person, r in per_person.items():
            print(f"      {person}: F1 {r['f1']:.3f}  acc {r['acc']:.3f}  ({r['n']} windows)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the attento/affaticato 1D-CNN on RLDD")
    parser.add_argument("--synthetic", action="store_true", help="fake data, temp checkpoint (smoke test)")
    parser.add_argument("--folds", type=int, help="override dataset.n_splits (0 = skip cross-validation)")
    args = parser.parse_args()
    cfg = load_config()
    mc, dc = cfg["model"], cfg["dataset"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    ws = build_windows(synthetic_sessions(cfg)["rldd"], cfg) if args.synthetic else load_windows("rldd", cfg)
    yb = to_fatigue_binary(ws.y)
    keep = np.flatnonzero(yb >= 0)
    ws, y = ws.subset(keep), yb[keep]
    if len(ws) == 0:
        print(f"no training windows in {dc['rldd_dir']}: run `python -m src.extract_rldd` first (or --synthetic)")
        return
    persons = sorted(set(ws.participant))
    print(f"device={device}  windows={ws.X.shape}  attento={int((y == 0).sum())} affaticato={int((y == 1).sum())}  "
          f"persons={len(persons)}")

    n_splits = dc["n_splits"] if args.folds is None else args.folds
    cv = []
    if n_splits >= 2 and len(persons) >= 2:
        print(f"\n== cross-validation by person ({min(n_splits, len(persons))} folds)")
        cv = cross_validate(ws, y, cfg, device, n_splits, t_start)
        f1s = [r["f1"] for r in cv]
        print(f"   mean F1 macro {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}  "
              f"(most frequent class {np.mean([r['baseline_f1'] for r in cv]):.3f})")
    final_epochs = int(np.median([r["best_epoch"] for r in cv])) if cv else max(1, int(mc["max_epochs"]) // 2)

    print(f"\n== final model on all {len(persons)} persons, {final_epochs} epochs")
    norm = Normalizer.fit(ws)
    model, _, _ = fit(norm.transform(ws.X, ws.channels), y, cfg, device, epochs=final_epochs)
    extra = {"final_epochs": final_epochs, "cv": cv, "n_windows": int(len(ws)), "persons": persons,
             "dataset_cfg": dc, "trained_on": "synthetic" if args.synthetic else dc["rldd_dir"]}
    kwargs = model_kwargs(cfg, ws.X.shape[-1])
    if args.synthetic:
        path = save_checkpoint(Path(tempfile.gettempdir()) / "fatigue_cnn_synthetic.pt", model, kwargs, norm, extra)
    else:
        path = save_checkpoint(mc["checkpoint"], model, kwargs, norm, extra)
        print(f"   normalization -> {norm.save(dc['norm_path'])}")
    reloaded = FatiguePredictor(path, device="cpu")
    p = reloaded.predict_proba(ws.X[:256], ws.channels)
    print(f"   checkpoint -> {path}  (reloaded: P(affaticato) on 256 windows in [{p.min():.2f}, {p.max():.2f}])")
    print(f"   total time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
