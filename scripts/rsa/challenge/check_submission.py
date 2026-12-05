"""The gates a theory of the open arm must pass, run on one file, and its complexity on active code.

    uv run python scripts/rsa/challenge/check_submission.py <theory.py>

Code gate (import allowlist), theory shape, no hand-set numbers, and the listener and speaker contracts (valid
distributions, finite gradients) on displays from the design pool and the committed literature (pragmods' valence,
familiarization and colour displays included): the same checks and displays as `discovered_set.py check`, plus the
no-hand-set-numbers gate the open arm's candidates face. Raises on the first failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def main(path: Path) -> None:
    from src.rsa.context import group_by_shape
    from src.rsa.dataset import load_forced_choice
    from src.rsa.loop.code_gate import code_problems
    from src.rsa.loop.novelty import plain_pool
    from src.rsa.model_file import check_contract
    from src.rsa_open.complexity import measure
    from src.rsa_open.fit import TheoryModel
    from src.rsa_open.loop.gates import check_speaker_contract, magic_number_problems, theory_shape_problems

    source = path.read_text()
    problems = code_problems(source) + theory_shape_problems(source) + magic_number_problems(source)
    if problems:
        raise ValueError(f"{path.name}: {problems}")
    pool = plain_pool()
    contexts = [pool[i] for i in np.linspace(0, len(pool) - 1, 60).round().astype(int)]
    for csv in sorted((REPO / "src/pipelines/outer_loop/projects/rsa_reference/data").glob("*_trials.csv")):
        t = load_forced_choice(csv)
        special = [c for c in t.contexts if c.familiarization is not None or c.grayscale is not None or c.valence]
        plain = [c for c in t.contexts if c not in special]
        rng = np.random.default_rng(0)
        for group in (special, plain):
            if group:
                contexts += [group[i] for i in rng.choice(len(group), min(len(group), 40), replace=False)]
    theory = TheoryModel(path, name=path.stem)
    groups = group_by_shape(contexts)
    check_contract(theory, groups)
    check_speaker_contract(theory, groups)
    print(f"[check] {path.stem}: code, shape, no hand-set numbers, listener and speaker contracts pass on "
          f"{len(contexts)} displays ({len(theory.params)} parameters)")
    print("[check] complexity on active code: "
          + ", ".join(f"{k} {round(v) if isinstance(v, float) else v}" for k, v in measure(source).items()))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
