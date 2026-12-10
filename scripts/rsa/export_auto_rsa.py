"""Export the RSA campaigns' data, theories, results, run records and docs into a checkout of
https://github.com/mcfrank/auto-rsa (PI 2026-12-02: a public repository for both campaigns, without the auto-psych
codebase or agent transcripts).

    uv run python scripts/rsa/export_auto_rsa.py --dest ../auto-rsa [--allow-dirty]

The export **owns** these paths of the destination and rewrites them on every run: `data/`, `theories/`, `runs/`,
`results/`, `docs/`, `reference_code/`, `figures/templates/` and `EXPORT.json`. Everything else there (the README,
licences, figure scripts) belongs to auto-rsa itself and is never touched.

What it does, and refuses:
- copies a curated list of sources (`RULES`), leaving out per-person trial-order files, participant lists, agent
  token logs and agent-activity reports (`EXCLUDED_NAMES`), and every simulated rehearsal or smoke run (not listed);
- writes the 36 grid theories from `src.rsa_open.grid` and the results pages' data as `bundle.json` (`PAGES`: the
  literature grid, the November all-studies fit, and the December clean refit that also scores the challenge entry);
- redacts e-mail addresses and Prolific ids (24 hexadecimal characters) from every text file outside `data/live/`
  (the shared trial data have their own checked de-identification, `scripts/rsa/share_trials.py`);
- then scans the result and raises on any e-mail address, any Prolific-like id outside `data/live/`, any file over
  50 MB, or any source from the ingest cache (`data/rsa/external/`: raw downloads, and the trials of any source
  without a licence; none today, Mayn & Demberg 2022 and 2023 being CC-BY and committed since 2026-12-10);
- refuses to run when an exported source has uncommitted changes, unless `--allow-dirty` (recorded);
- records the auto-psych commit, every source -> destination rule, and every file's sha256 in `EXPORT.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

LIT = "src/pipelines/outer_loop/projects/rsa_reference/data"
# (source, destination). A directory is copied whole, less EXCLUDED_NAMES.
RULES = [
    # trial data
    (f"{LIT}/pragmods_trials.csv", "data/literature/pragmods_trials.csv"),
    (f"{LIT}/sikos_2021_trials.csv", "data/literature/sikos_2021_trials.csv"),
    (f"{LIT}/mayn_demberg_2026_trials.csv", "data/literature/mayn_demberg_2026_trials.csv"),
    # CC-BY since 2026-12-10 (docs/auto_rsa/DATASETS.md); before that only their pin files were exported
    (f"{LIT}/mayn_demberg_2023_trials.csv", "data/literature/mayn_demberg_2023_trials.csv"),
    (f"{LIT}/mayn_demberg_2022_trials.csv", "data/literature/mayn_demberg_2022_trials.csv"),
    (f"{LIT}/pragmods_trials.provenance.json", "data/literature/pragmods_trials.provenance.json"),
    (f"{LIT}/sikos_2021_trials.provenance.json", "data/literature/sikos_2021_trials.provenance.json"),
    (f"{LIT}/mayn_demberg_2026_trials.provenance.json", "data/literature/mayn_demberg_2026_trials.provenance.json"),
    (f"{LIT}/mayn_demberg_2022_trials.provenance.json", "data/literature/mayn_demberg_2022_trials.provenance.json"),
    (f"{LIT}/mayn_demberg_2023_trials.provenance.json", "data/literature/mayn_demberg_2023_trials.provenance.json"),
    (f"{LIT}/README.md", "data/literature/README.md"),
    (f"{LIT}/reference", "data/literature/reference"),
    ("docs/auto_rsa/DATASETS.md", "data/literature/DATASETS.md"),
    ("data/rsa_shared", "data/live"),
    # the corpus every fit of the December clean refit read: all of the above as the fits saw them, in the order of
    # the per-trial scores (committed 2026-12-10, once every literature source had a licence)
    ("data/rsa_open/grid/corpus", "data/corpus"),
    # theories beyond the grid (the grid is written from src.rsa_open.grid)
    ("data/rsa_open/grid/discovered", "theories/seeds_and_discovered"),
    # the closed campaign's records
    ("data/rsa/sherlock_run2", "runs/closed/existing_data"),
    ("data/rsa/live_seeds", "runs/closed/seeds"),
    ("data/rsa/live/live_rsa_c0", "runs/closed/chains/c0"),
    ("data/rsa/live/live_rsa_c1", "runs/closed/chains/c1"),
    ("data/rsa/live/live_rsa_c2", "runs/closed/chains/c2"),
    ("data/rsa/live/finals", "runs/closed/finals"),
    ("data/rsa/live/bar_pool_preds.json", "runs/closed/pool_predictions/bar_pool_preds.json"),
    ("data/rsa/live/finals_pool_preds.json", "runs/closed/pool_predictions/finals_pool_preds.json"),
    ("data/rsa/live/finals_pool_preds_final.json", "runs/closed/pool_predictions/finals_pool_preds_final.json"),
    ("data/rsa/live/finals_pool_fit.py", "runs/closed/pool_predictions/finals_pool_fit.py"),
    ("data/rsa/prereg", "runs/closed/prereg"),
    ("data/rsa/consolidate", "results/closed/consolidation"),
    ("data/rsa/viz", "results/closed/model_vs_data_panels"),
    # the open campaign's records
    ("data/rsa_open/seeds", "runs/open/seeds"),
    ("data/rsa_open/live/open_chain_0", "runs/open/pilot1"),
    ("data/rsa_open/live_v2/open_chain_0", "runs/open/stage1/open_chain"),
    ("data/rsa_open/live_v2/fixed_chain_0", "runs/open/stage1/fixed_chain"),
    ("data/rsa_open/live_v2/gate_stage1.json", "runs/open/stage1/gate_stage1.json"),
    ("data/rsa_open/live_v2/cross_refit", "results/open/stage1_cross_refit"),
    ("data/rsa_open/live_v2/literature_refit", "results/open/stage1_literature_refit"),
    ("data/rsa_open/grid/literature", "results/grid/literature"),
    ("data/rsa_open/grid/all_studies", "results/grid/all_studies"),
    # the December refit of every theory with pilot 1 experiment 2's second measure dropped (fix B), which also scores
    # the challenge entry and its control; the paper's figures read this one
    ("data/rsa_open/grid/all_studies_clean", "results/grid/all_studies_clean"),
    # the challenge: a theory written by Claude (the cloud session) with every study and theory in view (PI 2026-12-04).
    # The whole record (every variant tried, its local score, the local checks), and the two scored files as theories.
    ("data/rsa_open/challenge", "runs/challenge"),
    ("data/rsa_open/challenge/submission", "theories/challenge/submission"),
    ("data/rsa_open/challenge/control", "theories/challenge/control"),
    # the decision logs, registrations and reports
    ("docs/auto_rsa", "docs/closed"),
    ("docs/auto_open", "docs/open"),
    # a snapshot of the code that defines theories, links, the grid and the measures (read-only: it runs in auto-psych)
    ("src/rsa/memo_kit.py", "reference_code/src/rsa/memo_kit.py"),
    ("src/rsa/context.py", "reference_code/src/rsa/context.py"),
    ("src/rsa/model_file.py", "reference_code/src/rsa/model_file.py"),
    ("src/rsa_open/fit.py", "reference_code/src/rsa_open/fit.py"),
    ("src/rsa_open/corpus.py", "reference_code/src/rsa_open/corpus.py"),
    ("src/rsa_open/links.py", "reference_code/src/rsa_open/links.py"),
    ("src/rsa_open/link_kit.py", "reference_code/src/rsa_open/link_kit.py"),
    ("src/rsa_open/grid.py", "reference_code/src/rsa_open/grid.py"),
    ("src/rsa_open/complexity.py", "reference_code/src/rsa_open/complexity.py"),
    ("src/rsa_open/port.py", "reference_code/src/rsa_open/port.py"),
    ("src/rsa_open/loop/prompts", "reference_code/src/rsa_open/loop/prompts"),
    ("src/rsa/viz/figures.py", "reference_code/src/rsa/viz/figures.py"),
    ("scripts/rsa/open_compute_checks/rsa_grid.py", "reference_code/scripts/rsa/open_compute_checks/rsa_grid.py"),
    ("scripts/rsa/open_compute_checks/grid_viz.py", "reference_code/scripts/rsa/open_compute_checks/grid_viz.py"),
    ("scripts/rsa/open_compute_checks/discovered_set.py",
     "reference_code/scripts/rsa/open_compute_checks/discovered_set.py"),
    ("scripts/rsa/share_trials.py", "reference_code/scripts/rsa/share_trials.py"),
    ("scripts/rsa/challenge", "reference_code/scripts/rsa/challenge"),
    # the results page's template (figure scripts in auto-rsa render it)
    ("scripts/rsa/open_compute_checks/grid_viz_page.html", "figures/templates/grid_viz_page.html"),
]
PAGES = {"results/grid/literature/grid_viz.html": "results/grid/literature/bundle.json",
         "results/grid/all_studies/grid_viz.html": "results/grid/all_studies/bundle.json",
         "results/grid/all_studies_clean/grid_viz.html": "results/grid/all_studies_clean/bundle.json"}
OWNED = ["data", "theories", "runs", "results", "docs", "reference_code", "figures/templates", "EXPORT.json"]
EXCLUDED_NAMES = {
    "trial_lists.json",      # per-person trial orders (the shared trial data record each trial's display)
    "participants.json",     # the run trees' exclusion lists (the shared trial data mark exclusions)
    "token_usage.jsonl",     # agent call logs (the per-run token_usage_summary.json is kept)
    "agent_activity.md",     # agent-activity audits
    "LAST_EXIT_OK", "agent_tree_id", "__pycache__", ".DS_Store",
}
TEXT_SUFFIXES = {".md", ".json", ".jsonl", ".yaml", ".yml", ".py", ".txt", ".csv", ".html", ".tsv", ".sbatch", ".sh"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|edu|org|net|io|ai|uk|de)\b")
PROLIFIC_ID = re.compile(r"\b[0-9a-f]{24}\b")
NO_ID_REDACTION = ("data/live/",)
MAX_BYTES = 50_000_000


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def redact(text: str, rel: str) -> tuple:
    text, n_email = EMAIL.subn("[e-mail removed]", text)
    n_id = 0
    if not rel.startswith(NO_ID_REDACTION):
        text, n_id = PROLIFIC_ID.subn("[Prolific id removed]", text)
    return text, n_email, n_id


def copy_file(src: Path, dest_root: Path, rel: str, redactions: dict) -> None:
    out = dest_root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT_SUFFIXES or src.name.endswith(".bundle.json"):
        try:
            text = src.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            shutil.copyfile(src, out)
            return
        text, n_email, n_id = redact(text, rel)
        if n_email or n_id:
            redactions[rel] = {"emails": n_email, "prolific_ids": n_id}
        out.write_text(text, encoding="utf-8")
    else:
        shutil.copyfile(src, out)


def export(dest: Path, allow_dirty: bool = False) -> dict:
    sources = [s for s, _ in RULES]
    if any("data/rsa/external" in s for s in sources):
        raise ValueError("the ingest cache (data/rsa/external: raw downloads, unlicensed sources) is never exported")
    missing = [s for s in sources if not (REPO / s).exists()]
    if missing:
        raise FileNotFoundError(f"export sources missing: {missing}")
    dirty = git("status", "--porcelain", "--", *sources)
    if dirty and not allow_dirty:
        raise RuntimeError(f"exported sources have uncommitted changes (commit them, or --allow-dirty):\n{dirty}")
    if not (dest / ".git").exists():
        raise FileNotFoundError(f"{dest} is not a git checkout of auto-rsa")
    for owned in OWNED:
        p = dest / owned
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    redactions, origin = {}, {}
    for src, rel in RULES:
        s = REPO / src
        files = [s] if s.is_file() else sorted(p for p in s.rglob("*") if p.is_file())
        for f in files:
            if f.name in EXCLUDED_NAMES or any(part in EXCLUDED_NAMES for part in f.relative_to(REPO).parts):
                continue
            out_rel = rel if s.is_file() else f"{rel}/{f.relative_to(s).as_posix()}"
            copy_file(f, dest, out_rel, redactions)
            origin[out_rel] = f.relative_to(REPO).as_posix()
    from src.rsa_open.grid import write_grid

    grid_dir = dest / "theories/grid"
    write_grid(grid_dir)
    for f in grid_dir.iterdir():
        origin[f"theories/grid/{f.name}"] = "src/rsa_open/grid.py (written by write_grid)"
    sys.path.insert(0, str(REPO / "scripts/rsa/open_compute_checks"))
    from grid_viz import bundle_of

    for page, bundle in PAGES.items():
        (dest / bundle).write_text(json.dumps(bundle_of(dest / page), separators=(",", ":")))
        origin[bundle] = f"{origin[page]} (the page's embedded data)"
    problems = []
    for f in sorted(p for p in dest.rglob("*") if p.is_file() and ".git" not in p.parts):
        rel = f.relative_to(dest).as_posix()
        if not any(rel == o or rel.startswith(o + "/") for o in OWNED):
            continue
        if f.stat().st_size > MAX_BYTES:
            problems.append(f"{rel}: {f.stat().st_size / 1e6:.0f} MB (over {MAX_BYTES / 1e6:.0f} MB)")
        if f.suffix in TEXT_SUFFIXES:
            text = f.read_text(encoding="utf-8", errors="ignore")
            if EMAIL.search(text):
                problems.append(f"{rel}: an e-mail address")
            if not rel.startswith(NO_ID_REDACTION) and PROLIFIC_ID.search(text):
                problems.append(f"{rel}: a Prolific-like id")
    if problems:
        raise RuntimeError("the export is not safe to publish:\n" + "\n".join(problems))
    files = {}
    for rel in sorted(origin):
        p = dest / rel
        files[rel] = {"source": origin[rel], "bytes": p.stat().st_size, "sha256": sha256(p)}
    record = {
        "exported": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {"repository": "https://github.com/mcfrank/auto-psych", "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "commit": git("rev-parse", "HEAD"), "dirty_sources": bool(dirty), "script": "scripts/rsa/export_auto_rsa.py"},
        "rules": [{"source": s, "destination": d} for s, d in RULES],
        "excluded_names": sorted(EXCLUDED_NAMES),
        "redactions": redactions,
        "files": files,
    }
    (dest / "EXPORT.json").write_text(json.dumps(record, indent=1) + "\n")
    total = sum(v["bytes"] for v in files.values())
    print(f"[export] {len(files)} files, {total / 1e6:.0f} MB -> {dest}; {len(redactions)} files redacted; "
          f"auto-psych {record['source']['commit'][:8]}")
    return record


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, required=True, help="a git checkout of mcfrank/auto-rsa")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    export(a.dest.resolve(), a.allow_dirty)


if __name__ == "__main__":
    main()
