"""Measure on the eval set (data/recordings, team only): most frequent class vs rules vs rules + RF vs rules + 1D-CNN.

Protocol and metric are frozen in eval_set.md:
- windows of 3 s, hop 0.5 s, from src/dataset.py (same labels and exclusions);
- main number = F1 macro over the 3 classes on session s1, per person, then the mean over persons;
- accuracy and confusion matrix next to it; per-case accuracy (C01-C13) from the order of the labeled runs;
- limit cases (s2 low light, s3 glasses) reported apart, never in the main number.
- latency (T26): seconds from the start of each case to the right stable state, when the class changes;
- uncertainty (T25): block bootstrap over persons, then cases within each person and class; interval of the
  main number and paired difference of each system against the rules (evaluate section of config.yaml).
Systems, all evaluated at the end of each window, exactly as the live demo would compute them:
1. most frequent class among the eval windows;
2. rules: TemporalState + RuleClassifier replayed on the whole file from its start with the current config.yaml,
   stable state (after hysteresis) at the last frame of the window;
3. rules + RandomForest: intermediate ML baseline on per-window summary stats (mean/std/min/max); same rule priority
   for distratto and same hysteresis. Skipped if models/fatigue_rf.joblib is missing.
4. rules + 1D-CNN: every hop the model sees the last window_s seconds; distratto from the raw rules wins, otherwise
   rules.combined_raw with model.combine (T32, default "and") and model.fatigue_threshold; the same hysteresis.
   Skipped if models/fatigue_cnn.pt is missing.
Results go between the evaluate.py markers in risultati.md; text written by hand outside the markers is kept.

Run:        python -m src.evaluate
Quick test: python -m src.evaluate --synthetic [--checkpoint <temp .pt>] [--rf-checkpoint <temp .joblib>]
"""
from __future__ import annotations

import argparse
import sys
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.config import ROOT, load_config, resolve_path
from src.dataset import (UNLABELED, WindowSet, _labeled_runs, add_derived_channels, build_windows, load_sessions,
                         resample, synthetic_sessions)
from src.features import feature_columns
from src.rules import ATTENTIVE, DISTRACTED, FATIGUED, Hysteresis, RuleClassifier, combined_raw
from src.temporal import TemporalState

MAIN_SESSION = "s1"
# Order of the labeled runs in each session, from the protocol in eval_set.md
CASE_ORDER = {
    "s1": ["C01", "C02", "C03", "C04", "C05", "C06", "C09", "C07", "C08",     # round A
           "C04", "C06", "C03", "C05", "C02", "C01", "C09", "C08", "C07"],    # round B
    "s2": ["C10", "C11"],
    "s3": ["C12", "C13"],
}
# Expected label of each case (eval_set.md): 0 attento, 1 distratto, 2 affaticato
CASE_LABEL = {"C01": 0, "C02": 0, "C03": 1, "C04": 1, "C05": 1, "C06": 1, "C07": 2, "C08": 2, "C09": 2,
              "C10": 0, "C11": 2, "C12": 0, "C13": 2}
MARK_START, MARK_END = "<!-- evaluate.py:start -->", "<!-- evaluate.py:end -->"


# ---------------------------------------------------------------- per-session predictions
def replay_rules(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(timestamps, raw rule state, stable rule state) for every frame, as in live."""
    cols = feature_columns(cfg)
    ts, rc = TemporalState(cfg), RuleClassifier(cfg)
    t = df["timestamp"].to_numpy(float)
    feats = df[cols].to_dict("records")
    raw, stable = np.zeros(len(df), int), np.zeros(len(df), int)
    for i, f in enumerate(feats):
        sig = ts.update(t[i], f)
        raw[i], stable[i] = rc.update(sig, t[i])
    return t, raw, stable


def model_track(df: pd.DataFrame, cfg: dict[str, Any], predictor) -> tuple[np.ndarray, np.ndarray]:
    """P(affaticato) every hop on the last window_s seconds (no label filtering): (window end times, probabilities)."""
    dc = cfg["dataset"]
    channels = list(dc["channels"])
    grid, values, _, _ = resample(add_derived_channels(df, cfg), channels, cfg)
    win = int(round(dc["window_s"] * dc["fps"]))
    hop = max(1, int(round(dc["step_s"] * dc["fps"])))
    if len(grid) < win:
        return np.zeros(0), np.zeros(0)
    idx = np.arange(0, len(grid) - win + 1, hop)[:, None] + np.arange(win)[None, :]
    return grid[idx[:, -1]], predictor.predict_proba(values[idx], channels)


def combine(t: np.ndarray, raw_rules: np.ndarray, t_model: np.ndarray, p_model: np.ndarray,
            cfg: dict[str, Any], threshold: float | None = None, mode: str | None = None) -> np.ndarray:
    """Stable combined state per frame: rules.combined_raw (model.combine mode, T32) on the latest model output,
    then hysteresis. Same function as src/live_model.py."""
    thr = float(cfg["model"]["fatigue_threshold"] if threshold is None else threshold)
    mode = mode or cfg["model"].get("combine", "replace")
    hyst = Hysteresis(cfg["rules"]["hysteresis_s"])
    j = np.searchsorted(t_model, t, side="right") - 1          # latest model output at or before each frame
    out = np.zeros(len(t), int)
    for i in range(len(t)):
        p = float(p_model[j[i]]) if j[i] >= 0 else float("nan")   # first window_s seconds: no model output yet
        out[i] = hyst.update(combined_raw(int(raw_rules[i]), p, mode, thr), t[i])
    return out


def at_window_end(t: np.ndarray, state: np.ndarray, t_end: np.ndarray) -> np.ndarray:
    """State at the last frame at or before each window end."""
    return state[np.clip(np.searchsorted(t, t_end + 1e-9, side="right") - 1, 0, len(t) - 1)]


def run_latencies(name: str, df: pd.DataFrame, t: np.ndarray, states: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """T26: for each labeled run (case), seconds from its first frame (the on-screen cue) to the first frame whose
    stable state equals the run's label; NaN if never reached. `changed` = the label differs from the previous run's."""
    lab = df["label"].to_numpy(int)
    runs = _labeled_runs(lab)
    session = str(df["session_id"].iloc[0]) if "session_id" in df and len(df) else ""
    order = CASE_ORDER.get(session, [])
    rows, prev = [], None
    for k in range(int(runs.max()) + 1 if len(runs) else 0):
        idx = np.flatnonzero(runs == k)
        if not len(idx):
            continue
        y = int(lab[idx[0]])
        for sys_name, st in states.items():
            hit = idx[st[idx] == y]
            rows.append({"system": sys_name, "file": name, "session": session, "label": y,
                         "case": order[k] if k < len(order) else f"tratto{k}",
                         "changed": prev is not None and prev != y,
                         "latency": float(t[hit[0]] - t[idx[0]]) if len(hit) else float("nan")})
        prev = y
    return rows


def _pick_predictor(pred_or_map, participant: str):
    """Return the predictor for this participant (supports both a single predictor and a LOPO dict)."""
    return pred_or_map[participant] if isinstance(pred_or_map, dict) else pred_or_map


def predict_all(sessions: list[tuple[str, pd.DataFrame]], ws: WindowSet, cfg: dict[str, Any],
                predictor=None, rf_predictor=None, latency: list | None = None,
                cnn_name: str = "rules + 1D-CNN", rf_name: str = "rules + RandomForest") -> dict[str, np.ndarray]:
    """Window-end predictions per system; if `latency` is a list, the per-case latencies (T26) are appended to it."""
    preds = {"rules": np.zeros(len(ws), int)}
    if rf_predictor is not None:
        preds[rf_name] = np.zeros(len(ws), int)
    if predictor is not None:
        preds[cnn_name] = np.zeros(len(ws), int)
    rf_thr = float(cfg.get("rf", {}).get("fatigue_threshold", cfg["model"]["fatigue_threshold"]))
    for name, df in sessions:
        m = ws.source == name
        if not m.any():
            continue
        pid = str(df["participant_id"].iloc[0])
        t, raw, stable = replay_rules(df, cfg)
        states = {"rules": stable}
        if rf_predictor is not None:
            t_rf, p_rf = model_track(df, cfg, _pick_predictor(rf_predictor, pid))
            states[rf_name] = combine(t, raw, t_rf, p_rf, cfg, threshold=rf_thr)
        if predictor is not None:
            t_model, p_model = model_track(df, cfg, _pick_predictor(predictor, pid))
            states[cnn_name] = combine(t, raw, t_model, p_model, cfg)
        for sys_name, st in states.items():
            preds[sys_name][m] = at_window_end(t, st, ws.t_end[m])
        if latency is not None:
            latency += run_latencies(name, df, t, states)
    return preds


# ---------------------------------------------------------------- metrics and report
def f1m(y: np.ndarray, p: np.ndarray, classes: list[int]) -> float:
    return float(f1_score(y, p, average="macro", labels=classes, zero_division=0)) if len(y) else float("nan")


def case_names(ws: WindowSet) -> np.ndarray:
    out = np.empty(len(ws), dtype=object)
    for i, (sess, seg) in enumerate(zip(ws.session, ws.segment)):
        order = CASE_ORDER.get(str(sess), [])
        out[i] = order[seg] if 0 <= seg < len(order) else f"{sess}-tratto{seg}"
    return out


def protocol_warnings(sessions: list[tuple[str, pd.DataFrame]], ws: WindowSet, cfg: dict[str, Any]) -> list[str]:
    """Files whose labeled runs do not match eval_set.md: the case names would be shifted."""
    names = {int(k): v for k, v in cfg["labels"].items()}
    warnings_ = []
    for name, df in sessions:
        sess = str(df["session_id"].iloc[0])
        raw = df["label"].to_numpy(int)
        starts = np.r_[True, raw[1:] != raw[:-1]]
        runs = [int(v) for v in raw[starts] if v != UNLABELED]
        order = CASE_ORDER.get(sess)
        if order is None:
            warnings_.append(f"`{name}`: sessione `{sess}` non prevista dal protocollo")
            continue
        if len(runs) != len(order):
            warnings_.append(f"`{name}`: {len(runs)} tratti etichettati, il protocollo ne prevede {len(order)}: "
                             f"i nomi dei casi di questo file non sono affidabili")
        bad = [f"{c} ({names[r]} invece di {names[CASE_LABEL[c]]})" for c, r in zip(order, runs) if r != CASE_LABEL[c]]
        if bad:
            warnings_.append(f"`{name}`: etichette diverse dal protocollo: " + ", ".join(bad[:5]))
    return warnings_


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def build_report(ws: WindowSet, preds: dict[str, np.ndarray], cfg: dict[str, Any], note: str,
                 latency: list[dict[str, Any]] | None = None) -> str:
    names = {int(k): v for k, v in cfg["labels"].items()}
    classes = sorted(names)
    cases = case_names(ws)
    main = ws.session == MAIN_SESSION
    y = ws.y
    if not main.any():
        return f"{note}\n\nNessuna finestra della sessione `{MAIN_SESSION}`: niente da misurare."
    majority = int(np.bincount(y[main], minlength=len(classes)).argmax())
    systems = {f"classe più frequente ({names[majority]})": np.full(len(ws), majority), **preds}
    persons = sorted(set(ws.participant[main]))
    out = [note, ""]

    # Main table, with the uncertainty (T25)
    ec = cfg.get("evaluate", {})
    n_boot, ci = int(ec.get("bootstrap_n", 1000)), float(ec.get("ci", 0.95))
    boot = bootstrap_f1(ws, systems, main, persons, classes, n_boot, int(ec.get("seed", 0)))
    lo_q, hi_q = (1 - ci) / 2, 1 - (1 - ci) / 2
    rows, point = [], {}
    for sys_name, p in systems.items():
        per_person = [f1m(y[main & (ws.participant == q)], p[main & (ws.participant == q)], classes) for q in persons]
        point[sys_name] = float(np.mean(per_person))
        lo, hi = np.quantile(boot[sys_name], [lo_q, hi_q])
        rows.append([sys_name, point[sys_name], f"{lo:.3f}–{hi:.3f}", f"{min(per_person):.3f}–{max(per_person):.3f}",
                     float((p[main] == y[main]).mean()), f1m(y[main], p[main], classes)])
    out += [f"## Numero principale (sessione `{MAIN_SESSION}`, {int(main.sum())} finestre, {len(persons)} persone)", "",
            md_table(["Sistema", "F1 macro (media per persona)", f"IC {ci:.0%} (bootstrap)", "min–max per persona",
                      "Accuracy", "F1 macro (tutte le finestre)"], rows), ""]

    # Paired differences against the rules: same bootstrap draws, so the person/case effects cancel out
    if "rules" in systems:
        rows = []
        for sys_name in systems:
            if sys_name == "rules":
                continue
            d = boot[sys_name] - boot["rules"]
            lo, hi = np.quantile(d, [lo_q, hi_q])
            rows.append([sys_name, f"{point[sys_name] - point['rules']:+.3f}", f"{lo:+.3f} / {hi:+.3f}",
                         f"{float((d > 0).mean()):.0%}"])
        out += ["## Differenza rispetto alle regole (bootstrap appaiato)", "",
                f"{n_boot} ricampionamenti a blocchi: le persone con reinserimento, poi i casi di ogni persona, classe per classe "
                "(le finestre di un caso restano insieme perché si sovrappongono). Con solo "
                f"{len(persons)} persone l'intervallo è indicativo. Se l'intervallo della differenza contiene lo 0, "
                "la differenza non è dimostrata.", "",
                md_table(["Sistema", "Differenza F1 (sistema − regole)", f"IC {ci:.0%}",
                          "Ricampionamenti in cui batte le regole"], rows), ""]

    # Per person
    rows = [[q, int((main & (ws.participant == q)).sum())] +
            [f1m(y[main & (ws.participant == q)], p[main & (ws.participant == q)], classes) for p in systems.values()]
            for q in persons]
    out += ["## F1 macro per persona", "", md_table(["Persona", "Finestre"] + list(systems), rows), ""]

    # Confusion matrices
    out += ["## Matrici di confusione (righe = vero, colonne = predetto)", ""]
    for sys_name, p in systems.items():
        cm = confusion_matrix(y[main], p[main], labels=classes)
        out += [f"**{sys_name}**", "",
                md_table(["vero \\ predetto"] + [names[c] for c in classes],
                         [[names[c]] + cm[i].tolist() for i, c in enumerate(classes)]), ""]

    # Per case (main session) and limit cases
    def case_rows(mask: np.ndarray) -> list[list[Any]]:
        rows = []
        for case in sorted(set(cases[mask])):
            m = mask & (cases == case)
            true = names[int(np.bincount(y[m]).argmax())]
            rows.append([case, true, int(m.sum())] + [float((p[m] == y[m]).mean()) for p in systems.values()])
        return rows
    out += ["## Per caso (sessione `s1`, % di finestre corrette)", "",
            md_table(["Caso", "Atteso", "Finestre"] + list(systems), case_rows(main)), ""]
    if latency:
        out += latency_section(latency, names, cfg)
    limits = ~main
    out += ["## Casi limite (`s2` luce scarsa, `s3` occhiali): a parte, non entrano nel numero principale", ""]
    out += [md_table(["Caso", "Atteso", "Finestre"] + list(systems), case_rows(limits)) if limits.any()
            else "Nessuna registrazione dei casi limite.", ""]

    # Worst case of the best system: the starting point for the error to explain
    best = max(preds, key=lambda s: rows_f1(systems[s], y, main, ws, persons, classes)) if preds else None
    if best:
        p = systems[best]
        worst = min(sorted(set(cases[main])), key=lambda c: float((p[main & (cases == c)] == y[main & (cases == c)]).mean()))
        m = main & (cases == worst)
        wrong = p[m][p[m] != y[m]]
        pred_txt = names[int(np.bincount(wrong).argmax())] if len(wrong) else "-"
        out += ["## Caso di errore da spiegare", "",
                f"Sistema `{best}`, caso peggiore **{worst}** (atteso {names[int(np.bincount(y[m]).argmax())]}): "
                f"{float((p[m] == y[m]).mean()):.0%} di finestre corrette, l'errore più frequente è `{pred_txt}`. "
                f"La spiegazione va scritta a mano sotto, fuori dai marcatori.", ""]
    return "\n".join(out)


def f1_from_cm(cm: np.ndarray) -> np.ndarray:
    """F1 macro from confusion matrices (..., C, C), rows = true; a class never true nor predicted counts 0 (as f1m)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    den = 2 * tp + (cm.sum(-2) - tp) + (cm.sum(-1) - tp)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean(-1)


def bootstrap_f1(ws: WindowSet, systems: dict[str, np.ndarray], main: np.ndarray, persons: list[str],
                 classes: list[int], n: int, seed: int) -> dict[str, np.ndarray]:
    """Block bootstrap of the main number (mean over persons of the F1 macro), the same draws for every system.

    Each draw takes len(persons) persons with replacement, then for each drawn person their labeled runs (cases) with
    replacement, separately for each true class, so every draw keeps the protocol's number of cases per class (a draw
    without a whole class would make the F1 macro collapse). Windows of one run stay together: they overlap (hop
    0.5 s, 3 s long), so resampling single windows would give a falsely narrow interval. Returns {system: (n,) array}.
    """
    names, c = list(systems), len(classes)
    y_idx = np.searchsorted(classes, ws.y)
    per_person, strata = [], []                         # (systems, runs, C, C) confusion matrices per run
    for q in persons:
        m = main & (ws.participant == q)
        runs = pd.factorize(pd.Series(ws.session[m]).astype(str) + "#" + pd.Series(ws.segment[m]).astype(str))[0]
        cm = np.zeros((len(names), runs.max() + 1, c, c))
        for s, name in enumerate(names):
            p_idx = np.searchsorted(classes, systems[name][m])
            np.add.at(cm[s], (runs, y_idx[m], p_idx), 1)
        per_person.append(cm)
        run_class = cm[0].sum(-1).argmax(-1)            # true class of each run (one label per run)
        strata.append([np.flatnonzero(run_class == k) for k in range(c) if (run_class == k).any()])
    rng = np.random.default_rng(seed)
    out = np.zeros((len(names), n))
    for b in range(n):
        f1s = []
        for k in rng.integers(0, len(persons), len(persons)):
            cm = per_person[k]
            drawn = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in strata[k]])
            counts = np.bincount(drawn, minlength=cm.shape[1])
            f1s.append(f1_from_cm(np.tensordot(counts, cm, axes=(0, 1))))
        out[:, b] = np.mean(f1s, axis=0)
    return {name: out[s] for s, name in enumerate(names)}


def latency_section(latency: list[dict[str, Any]], names: dict[int, str], cfg: dict[str, Any]) -> list[str]:
    """T26: median seconds from the start of a case to the right stable state, only for cases whose class differs
    from the previous case (otherwise the state is already right and the latency is 0 by construction)."""
    df = pd.DataFrame(latency)
    df = df[(df["session"] == MAIN_SESSION) & df["changed"]]
    if df.empty:
        return []
    systems = list(dict.fromkeys(df["system"]))

    def cell(d: pd.DataFrame) -> str:
        if d.empty:
            return "-"
        never = int(d["latency"].isna().sum())
        med = d["latency"].median()
        if np.isnan(med):
            return f"mai ({never}/{len(d)})"
        return f"{med:.1f} s" + (f" (mai {never}/{len(d)})" if never else f" ({len(d)})")

    by_class = [[sys_name] + [cell(df[(df["system"] == sys_name) & (df["label"] == c)]) for c in sorted(names)]
                for sys_name in systems]
    by_case = []
    for case in sorted(set(df["case"])):
        d = df[df["case"] == case]
        by_case.append([case, names[int(d["label"].iloc[0])]] +
                       [cell(d[d["system"] == sys_name]) for sys_name in systems])
    hyst = cfg["rules"]["hysteresis_s"]
    return ["## Latenza (T26): secondi dall'inizio del caso allo stato giusto", "",
            "Mediana dei secondi tra il bip che apre il caso e il primo frame in cui lo stato stabile è quello atteso, "
            "solo per i casi la cui classe è diversa da quella del caso prima (tra parentesi quanti; \"mai\" = stato "
            f"mai raggiunto nel caso). Comprende il tempo di reazione di chi recita e l'isteresi di {hyst} s.", "",
            md_table(["Sistema"] + [names[c] for c in sorted(names)], by_class), "",
            md_table(["Caso", "Atteso"] + systems, by_case), ""]


def rows_f1(p, y, main, ws, persons, classes) -> float:
    return float(np.mean([f1m(y[main & (ws.participant == q)], p[main & (ws.participant == q)], classes)
                          for q in persons]))


def write_report(path: Path, body: str) -> None:
    block = f"{MARK_START}\n{body}\n{MARK_END}"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if MARK_START in text and MARK_END in text:
            pre, rest = text.split(MARK_START, 1)
            post = rest.split(MARK_END, 1)[1]
            text = pre + block + post
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
    else:
        text = ("# FocusGuard · Risultati sull'eval set\n\n"
                "Protocollo, metrica e baseline in `eval_set.md`. La parte tra i marcatori è generata da "
                "`python -m src.evaluate`; il resto si scrive a mano.\n\n" + block +
                "\n\n## Caso di errore spiegato\n\nDa scrivere.\n\n## Limiti emersi\n\nDa scrivere.\n")
    path.write_text(text, encoding="utf-8")


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "?"
    except Exception:
        return "?"


def load_eval_predictor(participants: list[str], cfg: dict[str, Any], cli_ckpt: str | None,
                        section: str, label: str, base_name: str, loader, use_lopo: bool = True):
    """Load per-person LOPO checkpoints (T31) when all exist, else the single checkpoint.

    Guards against accidentally evaluating a live-only checkpoint trained on all dev persons.
    Returns (predictor_or_dict, system_name, note_fragment).
    """
    sec = cfg.get(section, {})
    pattern = sec.get("lopo_checkpoint_pattern")
    if use_lopo and cli_ckpt is None and pattern and participants:
        paths = {p: resolve_path(pattern.format(participant=p)) for p in participants}
        if all(path.exists() for path in paths.values()):
            preds = {p: loader(path) for p, path in paths.items()}
            return preds, f"{base_name} (RLDD + dev)", f"{label} LOPO `{Path(pattern).name}`"

    ckpt = resolve_path(cli_ckpt or sec.get("checkpoint", ""))
    if not ckpt.exists():
        print(f"(no {label} model at {ckpt}: skipping {base_name})")
        return None, base_name, None
    pred = loader(ckpt)
    if pred.info.get("live_only") and cli_ckpt is None:
        print(f"(skipping {label} at {ckpt}: marked live_only=True; need LOPO checkpoints {pattern} for honest eval)")
        return None, base_name, None
    return pred, base_name, f"{label} `{ckpt.name}`"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline, rules, rules + RF and rules + 1D-CNN on the eval set")
    parser.add_argument("--synthetic", action="store_true", help="fake recordings; prints the report, writes nothing")
    parser.add_argument("--checkpoint", help="override model.checkpoint (1D-CNN)")
    parser.add_argument("--rf-checkpoint", help="override rf.checkpoint (RandomForest)")
    parser.add_argument("--no-lopo", action="store_true", help="ignore lopo_checkpoint_pattern and use single checkpoints")
    parser.add_argument("--dev", action="store_true",
                        help="dev set (dataset.dev_dir): prints the report, never touches risultati.md")
    parser.add_argument("--out", default="risultati.md")
    args = parser.parse_args()
    # Windows consoles and pipes (cp1252) cannot encode some report characters (e.g. U+2212): replace them
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    cfg = load_config()

    data_dir = cfg["dataset"]["dev_dir" if args.dev else "recordings_dir"]
    sessions = (synthetic_sessions(cfg)["recordings"] if args.synthetic
                else load_sessions(data_dir, cfg))
    if not sessions:
        print(f"no recordings in {data_dir}: run src.record_guided following eval_set.md")
        return
    ws = build_windows(sessions, cfg)
    ws = ws.subset(np.flatnonzero(ws.y != UNLABELED))
    participants = sorted(set(str(p) for p in ws.participant))

    def _load_cnn(p):
        from src.model import FatiguePredictor
        return FatiguePredictor(p)

    def _load_rf(p):
        from src.train_rf import RandomForestFatiguePredictor
        return RandomForestFatiguePredictor(p)

    use_lopo = not args.no_lopo and not args.synthetic
    predictor, cnn_name, cnn_note = load_eval_predictor(
        participants, cfg, args.checkpoint, "model", "1D-CNN", "rules + 1D-CNN", _load_cnn, use_lopo=use_lopo)
    rf_predictor, rf_name, rf_note = load_eval_predictor(
        participants, cfg, args.rf_checkpoint, "rf", "RF", "rules + RandomForest",
        _load_rf, use_lopo=use_lopo)

    t0 = time.time()
    latency: list[dict[str, Any]] = []
    preds = predict_all(sessions, ws, cfg, predictor=predictor, rf_predictor=rf_predictor,
                        latency=latency, cnn_name=cnn_name, rf_name=rf_name)
    models_used = [m for m in (rf_note, cnn_note) if m]
    models_txt = ", ".join(models_used) if models_used else "nessuno"
    note = (("**DEV SET** (`" + str(data_dir) + "`), non è il numero dell'eval set. " if args.dev else "") +
            f"Generato da `python -m src.evaluate` il {time.strftime('%Y-%m-%d %H:%M')}, commit `{git_head()}`, "
            f"{len(sessions)} file, {len(ws)} finestre valutate, modelli: {models_txt}.")
    warns = protocol_warnings(sessions, ws, cfg)
    if warns:
        note += "\n\n**Attenzione, registrazioni diverse dal protocollo:**\n" + "\n".join(f"- {w}" for w in warns)
    report = build_report(ws, preds, cfg, note, latency)
    if args.synthetic or args.dev:
        print(report)
    else:
        out = resolve_path(args.out)
        write_report(out, report)
        print(report.split("## F1 macro per persona")[0])
        print(f"-> {out}")
    print(f"({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
