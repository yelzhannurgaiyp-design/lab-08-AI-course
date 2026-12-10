"""The program as a stranger runs it: ``python -m shoplearn ...`` in a subprocess."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn import checkpoint

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def ok(*args):
    result = run(*args)
    assert result.returncode == 0, result.stderr
    return result


def evaluate(path):
    return json.loads(ok("evaluate", path).stdout)


def test_train_then_evaluate(tmp_path):
    ck = tmp_path / "ck.json"
    ok("train", "--fee", 200, "--days", 500, "--seed", 1, "--out", ck)
    report = evaluate(ck)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in report
    assert report["days_trained"] == 500 and report["fee"] == 200 and report["seed"] == 1
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    q = checkpoint.load(ck).q
    assert report["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_resume_gives_the_same_table_as_one_run(tmp_path):
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    ok("train", "--fee", 100, "--days", 700, "--seed", 9, "--out", one)
    ok("train", "--fee", 100, "--days", 250, "--seed", 9, "--out", two)
    ok("train", "--fee", 100, "--days", 450, "--seed", 9, "--resume", two, "--out", two)
    a, b = evaluate(one), evaluate(two)
    assert a["q_sha256"] == b["q_sha256"]
    assert b["days_trained"] == 700


def test_resume_keeps_saved_settings_and_accepts_matching_ones(tmp_path):
    ck = tmp_path / "ck.json"
    ok("train", "--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 0.1, "--half-life", "inf",
       "--out", ck)
    ok("train", "--fee", 0, "--days", 10, "--seed", 0, "--resume", ck, "--out", ck)
    ok("train", "--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 0.1, "--resume", ck, "--out", ck)
    assert evaluate(ck)["epsilon"] == 0.1


def test_same_command_same_output(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    ok("train", "--fee", 50, "--days", 300, "--seed", 2, "--out", a)
    ok("train", "--fee", 50, "--days", 300, "--seed", 2, "--out", b)
    assert evaluate(a) == evaluate(b)


def test_compare(tmp_path):
    out = json.loads(ok("compare", "--fee", 200, "--days", 300, "--n-seeds", 2).stdout)
    assert out["fee"] == 200 and out["days"] == 300 and out["n_seeds"] == 2
    names = [r["route"] for r in out["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in out["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()


def assert_clean_failure(result, out=None):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stderr.strip() and len(result.stderr.strip().splitlines()) <= 2
    assert result.stdout == ""
    if out is not None:
        assert not Path(out).exists()


@pytest.mark.parametrize("args", [
    ["train", "--days", 5, "--seed", 0],                       # --fee missing
    ["train", "--fee", -1, "--days", 5, "--seed", 0],
    ["train", "--fee", 0, "--days", 0, "--seed", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", -3],
    ["train", "--fee", 1.5, "--days", 5, "--seed", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--alpha", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--alpha", 1.01],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--half-life", 0],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--half-life", "nan"],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--epsilon", 1.5],
    ["train", "--fee", 0, "--days", 5, "--seed", 0, "--epsilon", "x"],
])
def test_bad_arguments(tmp_path, args):
    out = tmp_path / "out.json"
    assert_clean_failure(run(*args, "--out", out), out)


@pytest.mark.parametrize("args", [
    ["compare", "--fee", 0, "--days", 10, "--n-seeds", 1],
    ["compare", "--fee", 0, "--days", 0, "--n-seeds", 2],
    ["evaluate"],
    [],
    ["fly"],
])
def test_bad_commands(args):
    assert_clean_failure(run(*args))


@pytest.fixture
def saved(tmp_path):
    ck = tmp_path / "ck.json"
    ok("train", "--fee", 100, "--days", 20, "--seed", 3, "--out", ck)
    return ck


@pytest.mark.parametrize("extra", [
    ["--fee", 101, "--seed", 3],
    ["--fee", 100, "--seed", 4],
    ["--fee", 100, "--seed", 3, "--alpha", 0.4],
    ["--fee", 100, "--seed", 3, "--half-life", 10],
    ["--fee", 100, "--seed", 3, "--epsilon", 0.3],
    ["--seed", 3],                                              # --fee is still required
])
def test_resume_with_other_settings_is_refused(tmp_path, saved, extra):
    out = tmp_path / "new.json"
    assert_clean_failure(run("train", "--days", 5, *extra, "--resume", saved, "--out", out), out)


def test_failed_resume_leaves_the_checkpoint_untouched(saved):
    before = saved.read_bytes()
    assert_clean_failure(run("train", "--fee", 999, "--seed", 3, "--days", 5,
                             "--resume", saved, "--out", saved))
    assert saved.read_bytes() == before


def test_bad_checkpoints(tmp_path, saved):
    truncated = tmp_path / "cut.json"
    truncated.write_bytes(saved.read_bytes()[:100])
    for bad in (tmp_path / "missing.json", truncated):
        assert_clean_failure(run("evaluate", bad))
        out = tmp_path / "out.json"
        assert_clean_failure(run("train", "--fee", 100, "--seed", 3, "--days", 5,
                                 "--resume", bad, "--out", out), out)


def test_out_in_missing_folder(tmp_path):
    out = tmp_path / "no" / "such" / "ck.json"
    assert_clean_failure(run("train", "--fee", 0, "--days", 5, "--seed", 0, "--out", out), out)
