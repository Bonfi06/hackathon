"""Guided eval-set recording: the screen tells the participant what to do, labels follow the eval_set.md protocol.

No operator needed: every case of the session is shown with a countdown and a beep at each change; the label of
each frame comes from the schedule (case label during the case, -1 during calibration and the pauses).
Same file format as src/record.py (per-frame features only, never video) in data/recordings/<id>_<session>.parquet,
or with --dev in data/dev/ (dev set, T24: same protocol in another place, for tuning; never the final number).

Run:  python -m src.record_guided --participant p01 --session s1 --source http://IP:4747/video
      sessions: s1 (~8.5 min, cases C01-C09 twice), s2 (low light), s3 (glasses). q = stop and save.
      add --dev to record the dev set instead of the eval set.
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2

from src.capture import Camera, resize_for_processing
from src.config import load_config, resolve_path
from src.evaluate import CASE_LABEL, CASE_ORDER
from src.features import compute_features
from src.landmarks import FaceLandmarks, draw_landmarks
from src.live import STATE_COLORS, put
from src.record import save
from src.temporal import TemporalState

UNLABELED = -1
GET_READY_S = 10      # countdown before anything is recorded
CALIBRATION_S = 10    # first recorded seconds: eyes open, looking at the screen (label -1)
PAUSE_S = 3           # between cases (label -1): time to switch action and read the next instruction
OPEN_RETRIES = 5      # attempts to open the camera before giving up
LIGHT_OFF_PAUSE_S = 15   # s2 only: first pause, long enough to reach the switch and turn the light off
# Case -> (seconds, instruction). ASCII only: cv2.putText cannot draw accents. Durations from eval_set.md.
CASES = {
    "C01": (30, "LEGGI il testo sullo schermo"),
    "C02": (30, "SCORRI una pagina col mouse, guardando lo schermo"),
    "C03": (20, "PRENDI il telefono e usalo, testa bassa"),
    "C04": (20, "GIRA la testa di lato, come per parlare con qualcuno"),
    "C05": (20, "ALZATI ed esci dall'inquadratura (torna al beep)"),
    "C06": (20, "Guarda il telefono sul tavolo SOLO con gli occhi, testa ferma"),
    "C07": (30, "AMMICCA lentamente, occhi socchiusi"),
    "C08": (20, "CHIUDI gli occhi 1-2 s, riaprili, ogni 4-5 s"),
    "C09": (30, "SBADIGLIA 2 volte (senza mano), lascia calare la testa"),
    "C10": (30, "LUCE SPENTA: leggi il testo"),
    "C11": (30, "LUCE SPENTA: ammiccamenti lenti e chiusure di 1-2 s"),
    "C12": (30, "OCCHIALI: leggi il testo"),
    "C13": (30, "OCCHIALI: ammiccamenti lenti e chiusure di 1-2 s"),
}
SESSION_NOTES = {
    "s1": "Luce normale. Telefono personale sul tavolo, a destra.",
    "s2": "Calibrazione con la luce accesa: spegni la luce nella prima pausa (15 s).",
    "s3": "Indossa gli occhiali da vista PRIMA di iniziare.",
}


def build_schedule(session: str) -> list[tuple[float, float, int, str, str]]:
    """(start s, end s, label, case id, text) from the start of the recording."""
    sched, t = [(0.0, float(CALIBRATION_S), UNLABELED, "CAL", "CALIBRAZIONE: guarda lo schermo, occhi aperti")], \
        float(CALIBRATION_S)
    cases = CASE_ORDER[session]
    for i, case in enumerate(cases):
        dur, text = CASES[case]
        pause, prefix = PAUSE_S, "PROSSIMO: "
        if session == "s2" and i == 0:
            pause, prefix = LIGHT_OFF_PAUSE_S, "SPEGNI LA LUCE e torna a sederti. PROSSIMO: "
        sched.append((t, t + pause, UNLABELED, "PAUSA", prefix + text))
        t += pause
        sched.append((t, t + dur, CASE_LABEL[case], case, text))
        t += dur
    sched.append((t, t + PAUSE_S, UNLABELED, "FINE", "FINE: resta seduto, sto salvando"))
    return sched


def beep(freq: int = 880, ms: int = 150) -> None:
    """Non-blocking beep on Windows; silent elsewhere."""
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="FocusGuard guided eval-set recording (no operator)")
    parser.add_argument("--participant", required=True, help="p01..p04 (team members only, with consent)")
    parser.add_argument("--session", default="s1", choices=sorted(CASE_ORDER))
    parser.add_argument("--source", help="camera index or stream URL (overrides config.yaml)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing recording")
    parser.add_argument("--dev", action="store_true", help="save to dataset.dev_dir (dev set) instead of the eval set")
    args = parser.parse_args()

    cfg = load_config()
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    out_dir = cfg["dataset"]["dev_dir"] if args.dev else cfg["record"]["output_dir"]
    out_path = resolve_path(out_dir) / f"{args.participant}_{args.session}.parquet"
    print(f"-> {out_path} ({'DEV SET' if args.dev else 'EVAL SET'})")
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists: move it away or pass --overwrite")
    sched = build_schedule(args.session)
    total = sched[-1][1]
    n_cases = len(CASE_ORDER[args.session])
    names = {int(k): v for k, v in cfg["labels"].items()}

    cam = Camera(cfg)
    lm = FaceLandmarks(cfg)
    temporal = TemporalState(cfg)
    win = "FocusGuard - registrazione guidata"
    ok, frame, _ = cam.read()
    for attempt in range(OPEN_RETRIES):          # DroidCam sometimes refuses the first connection
        if ok:
            break
        print(f"[record_guided] camera not ready, retry {attempt + 1}/{OPEN_RETRIES}")
        cam.release()
        time.sleep(2)
        cam = Camera(cfg)
        ok, frame, _ = cam.read()
    if not ok:
        raise SystemExit("camera not available: keep the DroidCam app in the foreground, check --source")

    # 1) countdown, nothing recorded
    ready_until = time.monotonic() + GET_READY_S
    while time.monotonic() < ready_until:
        ok, frame, _ = cam.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1) if cfg["live"]["mirror"] else frame
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 140, 255), -1)
        put(frame, f"{'DEV ' if args.dev else ''}{args.participant} {args.session}: si parte tra {ready_until - time.monotonic():.0f} s", (12, 38),
            0.9, (255, 255, 255), 2)
        put(frame, SESSION_NOTES[args.session], (12, 75), 0.6)
        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise SystemExit("stopped before recording")

    # 2) recording driven by the schedule
    rows: list[dict] = []
    start, last_save, last_case, stopped = None, time.monotonic(), None, False
    while True:
        ok, frame, ts_ms = cam.read()
        if not ok:
            print("[record_guided] camera lost, saving")
            stopped = True
            break
        t = ts_ms / 1000.0
        start = t if start is None else start
        el = t - start
        if el >= total:
            break
        s0, s1, label, case, text = next(x for x in sched if x[0] <= el < x[1])
        if case != last_case:
            beep(1200 if case in CASES else 700)
            last_case = case
        result = lm.detect(resize_for_processing(frame, cfg["camera"]["process_width"]), ts_ms)
        feats = compute_features(result, cfg)
        sig = temporal.update(t, feats)
        rows.append({"timestamp": t, "participant_id": args.participant, "session_id": args.session,
                     "label": label, **feats, **sig})

        draw_landmarks(frame, result)
        frame = cv2.flip(frame, 1) if cfg["live"]["mirror"] else frame
        color = STATE_COLORS.get(label, (110, 110, 110))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), color, -1)
        put(frame, text, (12, 40), 0.85, (255, 255, 255), 2)
        done = sum(1 for x in sched if x[3] in CASES and x[1] <= el)
        tag = f"{case} = {names[label].upper()}" if label >= 0 else case
        put(frame, f"{s1 - el:4.1f} s   {tag}   azione {min(done + 1, n_cases)}/{n_cases}   REC {args.participant}",
            (12, 75), 0.6, (255, 255, 255), 1)
        put(frame, f"volto={int(feats['face_present'])}  q = interrompi", (12, frame.shape[0] - 14), 0.55)
        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            stopped = True
            break
        if time.monotonic() - last_save > cfg["record"]["autosave_every_s"]:
            save(rows, out_path)
            last_save = time.monotonic()

    save(rows, out_path)
    lm.close()
    cam.release()
    cv2.destroyAllWindows()
    beep(600, 400)
    if stopped:
        print(f"[record_guided] INCOMPLETE recording ({len(rows)} frames): redo it with --overwrite")
    else:
        print(f"[record_guided] complete: {len(rows)} frames, {n_cases} cases")


if __name__ == "__main__":
    main()
