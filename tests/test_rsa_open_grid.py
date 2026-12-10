"""The factorial grid of standard RSA theories (src/rsa_open/grid.py, docs/auto_open/RSA_GRID.md): distinct points,
files that pass the admission gates, and corners that reproduce the existing standard theories exactly."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

BAR = Path("data/rsa_open/seeds/bar")


def _pool(n=40):
    from src.rsa.loop.novelty import plain_pool

    pool = plain_pool()
    return [pool[i] for i in np.linspace(0, len(pool) - 1, n).round().astype(int)]


def test_the_grid_has_36_distinct_points():
    from src.rsa_open.grid import all_points

    points = all_points()
    names = [p.name for p in points]
    assert len(points) == 36 and len(set(names)) == 36 and len(set(points)) == 36
    assert all(n.replace("_", "").isalnum() and n == n.lower() and len(n) <= 40 for n in names)
    assert sum(p.depth == 0 for p in points) == 6 and all(sum(p.depth == d for p in points) == 10 for d in (1, 2, 3))
    assert all(n.endswith("_nocost") for n in names)  # the suffix keeps fits made with the cost axis matched


def test_there_is_no_cost_axis():
    """Removed (PI 2026-11-17): with one-word utterances there is no production cost, and a free extension cost
    traded off with recursion depth."""
    from src.rsa_open.grid import GridPoint, all_points, source

    with pytest.raises(TypeError):
        GridPoint(1, cost="extension")
    assert not any("w_cost" in source(p) or "extension_share" in source(p) for p in all_points())


@pytest.mark.parametrize("bad", [dict(depth=4), dict(depth=1, salience="listener"), dict(depth=1, kind="fc"),
                                 dict(depth=0, salience="shared", kind="fc")])
def test_impossible_points_are_refused(bad):
    from src.rsa_open.grid import GridPoint

    with pytest.raises(ValueError):
        GridPoint(**bad)


def test_every_file_passes_the_admission_gates_that_read_the_source():
    from src.rsa.loop.code_gate import code_problems
    from src.rsa_open.grid import all_points, source
    from src.rsa_open.loop.gates import magic_number_problems, theory_shape_problems

    for p in all_points():
        text = source(p)
        assert not code_problems(text), (p.name, code_problems(text))
        assert not theory_shape_problems(text), (p.name, theory_shape_problems(text))
        assert not magic_number_problems(text), (p.name, magic_number_problems(text))


def _probs(path, params, contexts):
    from src.rsa.context import group_by_shape
    from src.rsa_open.fit import TheoryModel

    theory = TheoryModel(path)
    out = []
    for group in group_by_shape(contexts).values():
        out.append(np.asarray(theory.group_probs({k: jnp.asarray(v) for k, v in params.items()}, group)).ravel())
    return np.concatenate(out)


@pytest.mark.parametrize("point,reference,params,extra", [
    (dict(depth=0), "literal_listener", {}, {}),
    (dict(depth=1), "rsa_l1", {"alpha": 1.7}, {}),
    (dict(depth=2), "rsa_l2", {"alpha": 1.3}, {}),
    (dict(depth=1, salience="listener", kind="fc"), "rsa_l1_salience", {"alpha": 1.4, "w_salience": 0.6},
     {"w_features": 0.6, "w_familiar": 0.0}),
    (dict(depth=1, salience="shared", kind="fc"), "rsa_l1_shared_prior", {"alpha": 1.4, "w_salience": -0.5},
     {"w_features": -0.5, "w_familiar": 0.0}),
])
def test_the_corners_are_the_standard_theories(tmp_path, point, reference, params, extra):
    from src.rsa_open.grid import GridPoint, source

    p = GridPoint(**point)
    path = tmp_path / f"{p.name}.py"
    path.write_text(source(p))
    contexts = _pool()
    ref_params = {k: v for k, v in params.items() if k != "w_salience"} | extra
    np.testing.assert_allclose(_probs(path, params, contexts), _probs(BAR / f"{reference}.py", ref_params, contexts),
                               rtol=1e-5, atol=1e-6)


def test_each_axis_changes_the_predictions(tmp_path):
    from src.rsa_open.grid import GridPoint, source

    contexts = _pool()
    base = dict(depth=2, salience="shared", kind="fc", semantics="bool")
    params = {"alpha": 1.5, "w_salience": 0.7}

    def probs(**change):
        p = GridPoint(**(base | change))
        path = tmp_path / f"{p.name}.py"
        path.write_text(source(p))
        return _probs(path, {k: v for k, v in params.items() if k in p.params}, contexts)

    ref = probs()
    for change in (dict(depth=3), dict(salience="listener"), dict(kind="singleton"), dict(semantics="graded")):
        assert np.abs(probs(**change) - ref).max() > 1e-3, change


@pytest.mark.slow  # memo compiles every shape of every sampled point
def test_grid_theories_meet_the_listener_and_speaker_contracts(tmp_path):
    from src.rsa.context import group_by_shape
    from src.rsa.model_file import check_contract
    from src.rsa_open.fit import TheoryModel
    from src.rsa_open.grid import all_points, write_grid
    from src.rsa_open.loop.gates import check_speaker_contract

    points = all_points()
    sample = [p for p in points if p.depth == 0][:2] + [p for p in points if p.depth == 3]
    write_grid(tmp_path, sample)
    groups = group_by_shape(_pool(60))
    for p in sample:
        theory = TheoryModel(tmp_path / f"{p.name}.py")
        check_contract(theory, groups)
        check_speaker_contract(theory, groups)


@pytest.mark.parametrize("source", ["pragmods_trials", "pragmods"])
def test_report_splits_pragmods_prior_experiments_under_either_source_name(source):
    """The committed CSV names pragmods' source `pragmods_trials`, Sherlock's copy `pragmods`; the report labels the
    manipulated-prior experiments `pragmods_prior` and the rest `pragmods_trials` under both (the partial Sherlock run
    of 11-16 left `pragmods` whole)."""
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    from rsa_grid import study_labels

    block = SimpleNamespace(name="E", n=3, sources=(source, source, "sikos_2021"),
                            units=(f"{source}:x|E5_baserate|1", f"{source}:x|E1_dv|2", "sikos_2021:y|z"))
    assert list(study_labels(block)) == ["pragmods_prior", "pragmods_trials", "sikos_2021"]


def _pair_block(name="pilot1_exp2"):
    from src.rsa_open.corpus import Block
    from src.rsa_open.links import likelihood

    contexts = tuple(_pool(4))
    link = likelihood("pair", first={"name": "choice"}, second={"name": "rating", "scale_points": 7})
    responses = tuple({"choice": 0, "second": {"probe": 0, "rating": 3}} for _ in contexts)
    return Block(name, link, contexts, responses, tuple(f"u{i}" for i in range(len(contexts))),
                 tuple(name for _ in contexts), ())


def test_drop_second_keeps_the_first_measure_and_the_units():
    import sys

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    from rsa_grid import drop_second_measures

    block = _pair_block()
    (out,) = drop_second_measures([block], ["pilot1_exp2"])
    assert out.link.name == "choice" and all("second" not in r for r in out.responses)
    assert out.units == block.units and out.contexts == block.contexts
    assert drop_second_measures([block], []) == [block]


def test_drop_second_refuses_unknown_blocks_and_single_measures():
    import sys

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    from rsa_grid import drop_second_measures

    block = _pair_block()
    with pytest.raises(ValueError, match="does not have"):
        drop_second_measures([block], ["nope"])
    (single,) = drop_second_measures([block], ["pilot1_exp2"])
    with pytest.raises(ValueError, match="no second"):
        drop_second_measures([single], ["pilot1_exp2"])


def _export_six_trials(tmp_path, sources):
    """Export one theory's scores on a six-trial block whose trials come from ``sources``."""
    import gzip
    import json
    import sys

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    from rsa_grid import export_scores
    from src.rsa_open.corpus import Block
    from src.rsa_open.links import likelihood
    from src.rsa_open.loop.fitting import write_corpus

    contexts = tuple(_pool(6))
    units = ("a", "b", "m1", "m1", "m2", "c")
    block = Block("E", likelihood("choice"), contexts, tuple({"choice": 0} for _ in contexts), units, sources, ())
    write_corpus(tmp_path / "corpus.json", [block])
    (tmp_path / "fits").mkdir()
    lpd = np.array([-1.0, -2.0, -0.5, -0.25, -3.0, -4.0])
    np.savez(tmp_path / "fits" / "t.npz", E=lpd)
    export_scores(tmp_path / "corpus.json", tmp_path / "fits", tmp_path / "out")
    scores = dict(np.load(tmp_path / "out" / "t.npz"))
    whole = json.load(gzip.open(tmp_path / "out" / "index.json.gz", "rt"))
    return lpd, scores, whole


def test_exported_scores_keep_restricted_studies_only_as_unit_sums(tmp_path, monkeypatch):
    """A source without a licence leaves only per-unit sums, which still give every elpd sum and clustered SE;
    every other study keeps its per-trial scores. No real study is restricted today, so two stand-ins are."""
    import sys

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    import rsa_grid

    monkeypatch.setattr(rsa_grid, "RESTRICTED_STUDIES", ("no_licence_a", "no_licence_b"))
    sources = ("sikos_2021", "sikos_2021", "no_licence_a", "no_licence_a", "no_licence_b", "sikos_2021")
    lpd, scores, whole = _export_six_trials(tmp_path, sources)
    index = whole["blocks"]["E"]
    assert whole["restricted_studies"] == ["no_licence_a", "no_licence_b"]
    assert index["trial_study"] == ["sikos_2021", "sikos_2021", "sikos_2021"]
    np.testing.assert_allclose(scores["E"], [-1.0, -2.0, -4.0])
    assert index["unit_sum_names"] == ["m1", "m2"]
    np.testing.assert_allclose(scores["E__unit_sums"], [-0.75, -3.0])
    assert np.isclose(scores["E"].sum() + scores["E__unit_sums"].sum(), lpd.sum())


def test_mayn_demberg_2022_and_2023_scores_are_exported_per_trial(tmp_path):
    """Both studies are CC-BY since 2026-12-10 (docs/auto_rsa/DATASETS.md), so an export made from now on keeps
    their scores per trial like every other study's. Exports made before that date hold them as unit sums, and
    say so in their own `restricted_studies`."""
    sources = ("sikos_2021", "sikos_2021", "mayn_demberg_2022", "mayn_demberg_2022", "mayn_demberg_2023", "sikos_2021")
    lpd, scores, whole = _export_six_trials(tmp_path, sources)
    index = whole["blocks"]["E"]
    assert whole["restricted_studies"] == []
    assert index["trial_study"] == list(sources)
    assert index["trial_unit"] == ["a", "b", "m1", "m1", "m2", "c"]
    assert index["unit_sum_names"] == [] and "E__unit_sums" not in scores
    np.testing.assert_allclose(scores["E"], lpd)


def test_fit_seed_changes_only_the_sampler_seed(tmp_path, monkeypatch):
    """`fit --seed` reruns a theory with another sampler seed on the same folds (fold assignment stays at seed 0),
    and the fit's json records the seed, so a second-seed fit is comparable fold for fold with the first."""
    import json
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, "scripts/rsa/open_compute_checks")
    import rsa_grid
    import src.rsa_open.corpus as corpus_mod
    import src.rsa_open.fit as fit_mod
    import src.rsa_open.loop.fitting as fitting_mod

    seen = {"fold_seeds": []}
    block = SimpleNamespace(name="E")
    monkeypatch.setattr(rsa_grid, "grid_names", lambda d: ["t"])
    monkeypatch.setattr(fitting_mod, "read_corpus", lambda p: [block])
    monkeypatch.setattr(fit_mod, "TheoryModel", lambda path, name: name)

    def fake_assign(b, folds, seed):
        seen["fold_seeds"].append(seed)
        return np.zeros(3, dtype=int)

    def fake_cv(theory, blocks, fold_ids, folds, fit_fn, settings):
        seen["settings"] = settings
        return SimpleNamespace(converged=True, pointwise={"E": np.zeros(3)})

    monkeypatch.setattr(corpus_mod, "assign_folds", fake_assign)
    monkeypatch.setattr(corpus_mod, "cv_corpus", fake_cv)
    rsa_grid.main(["fit", "--corpus", str(tmp_path / "c.json"), "--grid", str(tmp_path), "--out", str(tmp_path / "o"),
                   "--seed", "1"])
    assert seen["settings"].seed == 1
    assert seen["fold_seeds"] == [0]
    assert json.loads((tmp_path / "o" / "t.json").read_text())["settings"]["seed"] == 1
