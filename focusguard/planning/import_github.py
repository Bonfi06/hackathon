"""Create the day's tasks as GitHub issues and add them to a GitHub Project (v2), using the gh CLI.

Prerequisites (once):
    gh auth login
    gh auth refresh -s project          # gives gh access to Projects

Usage (from the repo root):
    python planning/import_github.py --repo OWNER/REPO --project-owner OWNER --project-number 1 --dry-run
    python planning/import_github.py --repo OWNER/REPO --project-owner OWNER --project-number 1 \
        --assign P1=lorenzo-login P2=login2 P3=login3 P4=login4

Each task becomes one issue: title "[T01][P1] ...", labels (person, phase, optional), body with
done criteria, dependencies and the ready-to-paste prompt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASES = {0: "Fase 0 · Setup e canvas", 1: "Fase 1 · Demo verticale", 2: "Fase 2 · Dati e codice del modello",
          3: "Fase 3 · Numeri", 4: "Fase 4 · Red team", 5: "Fase 5 · Correzioni e fotografia"}
LABELS = {
    "P1": ("1f6feb", "Lorenzo, PC principale"), "P2": ("8250df", "Segnali e modello"),
    "P3": ("1a7f37", "Regole ed eval set"), "P4": ("bf8700", "Documenti e red team"),
    **{f"fase-{k}": ("d0d7de", v) for k, v in PHASES.items()},
    "opzionale": ("eeeeee", "Solo se avanza tempo"),
}


def run(cmd: list[str], dry: bool) -> str:
    print("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if dry:
        return "https://github.com/DRY/RUN/issues/0"
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0 and "already exists in this project" in res.stderr:
        print("  (already in the project: the project's auto-add workflow added it)")
        return res.stdout.strip()
    if res.returncode != 0:
        print(res.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd[:3])}")
    return res.stdout.strip()


def issue_body(task: dict) -> str:
    deps = ", ".join(task["depends_on"]) or "nessuna"
    opt = "\n> Opzionale: solo se avanza tempo.\n" if task["optional"] else ""
    return (f"**Responsabile:** {task['owner']} · **{PHASES[task['phase']]}** · **Quando:** {task['hours']}\n"
            f"**Dipende da:** {deps}\n{opt}\n"
            f"### Fatto quando\n{task['done']}\n\n"
            f"### Prompt da incollare nell'assistente AI\n```text\n{task['prompt']}\n```\n\n"
            f"_Ricordati: ogni decisione che cambia il sistema va in `registro.md`, compreso come hai usato l'AI._\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Import FocusGuard tasks into GitHub issues + Project")
    p.add_argument("--repo", required=True, help="OWNER/REPO")
    p.add_argument("--project-owner", help="user or org that owns the Project (e.g. your login)")
    p.add_argument("--project-number", help="Project number, from its URL .../projects/<number>")
    p.add_argument("--assign", nargs="*", default=[], help="P1=login P2=login ...")
    p.add_argument("--only", nargs="*", help="import only these task ids, e.g. T01 T02")
    p.add_argument("--from-id", help="resume from this task id, e.g. T09 (skips earlier ones)")
    p.add_argument("--dry-run", action="store_true", help="print the gh commands without running them")
    a = p.parse_args()

    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    if a.only:
        tasks = [t for t in tasks if t["id"] in a.only]
    if a.from_id:
        tasks = [t for t in tasks if t["id"] >= a.from_id]
    assignees = dict(item.split("=", 1) for item in a.assign)

    for name, (color, desc) in LABELS.items():
        run(["gh", "label", "create", name, "--repo", a.repo, "--color", color, "--description", desc, "--force"], a.dry_run)

    for task in tasks:
        labels = [task["owner"], f"fase-{task['phase']}"] + (["opzionale"] if task["optional"] else [])
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as fh:
            fh.write(issue_body(task))
            body_path = fh.name
        cmd = ["gh", "issue", "create", "--repo", a.repo, "--title", f"[{task['id']}][{task['owner']}] {task['title']}",
               "--body-file", body_path, "--label", ",".join(labels)]
        if task["owner"] in assignees:
            cmd += ["--assignee", assignees[task["owner"]]]
        url = run(cmd, a.dry_run).splitlines()[-1]
        Path(body_path).unlink(missing_ok=True)
        if a.project_owner and a.project_number:
            run(["gh", "project", "item-add", str(a.project_number), "--owner", a.project_owner, "--url", url], a.dry_run)
        print(f"  -> {task['id']} {url}")
    print(f"done: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
