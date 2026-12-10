"""Saving and loading: exact round trip, and a clear error for every kind of bad file."""

import json
import math

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, new_state, train


@pytest.fixture
def state():
    return train(new_state(Settings(fee=100, seed=4, half_life=math.inf)), 333)


def test_round_trip_is_exact(tmp_path, state):
    path = tmp_path / "ck.json"
    checkpoint.save(state, path)
    back = checkpoint.load(path)
    assert np.array_equal(back.q, state.q)  # -inf included, every bit of every float
    assert np.array_equal(back.visits, state.visits)
    assert back.settings == state.settings
    assert back.days_trained == 333
    # and the loaded state continues exactly like the one in memory
    assert np.array_equal(train(back, 77).q, train(state, 77).q)


def test_save_leaves_no_temporary_file(tmp_path, state):
    checkpoint.save(state, tmp_path / "ck.json")
    assert [p.name for p in tmp_path.iterdir()] == ["ck.json"]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError):
        checkpoint.load(tmp_path)


@pytest.mark.parametrize("keep", [0, 1, 50, 0.5, 0.99])
def test_truncated_file(tmp_path, state, keep):
    path = tmp_path / "ck.json"
    checkpoint.save(state, path)
    raw = path.read_bytes()
    cut = int(len(raw) * keep) if isinstance(keep, float) else keep
    path.write_bytes(raw[:cut])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_edited_value_fails_the_checksum(tmp_path, state):
    path = tmp_path / "ck.json"
    checkpoint.save(state, path)
    doc = json.loads(path.read_text())
    doc["data"]["days_trained"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(tmp_path, state):
    path = tmp_path / "ck.json"
    checkpoint.save(state, path)
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": "world"}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "junk.bin"
    path.write_bytes(bytes(range(256)))
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)
