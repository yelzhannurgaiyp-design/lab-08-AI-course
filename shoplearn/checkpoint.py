"""Reading and writing a checkpoint.

Format: one JSON object (UTF-8)::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "data": {...}}

``sha256`` is the hash of ``data`` written as canonical JSON (sorted keys, no spaces). A file
that was cut short, edited by hand or corrupted fails to parse or fails the hash, and is
rejected with a ``CheckpointError`` instead of being trained on.

JSON keeps Python floats exactly (``repr`` round-trips every float64), so the table read back is
bit for bit the table that was saved. ``-inf`` (orders that do not fit) is written as ``null``
and ``inf`` (constant step size) as the string ``"inf"``, because plain JSON has no infinity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv

from .training import Settings, TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1
SHAPE = (11, 11)


class CheckpointError(Exception):
    """The checkpoint is missing, damaged or of a version this program does not read."""


def _canonical(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _encode(state: TrainingState) -> dict[str, Any]:
    s = state.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
                     "epsilon": s.epsilon},
        "days_trained": state.days_trained,
        "q": [[None if math.isinf(x) else float(x) for x in row] for row in state.q.tolist()],
        "visits": state.visits.tolist(),
        "env_state": state.env_state,
        "agent_rng_state": state.agent_rng_state,
    }


def _decode(data: dict[str, Any]) -> TrainingState:
    s = data["settings"]
    half_life = math.inf if s["half_life"] == "inf" else float(s["half_life"])
    settings = Settings(fee=int(s["fee"]), seed=int(s["seed"]), alpha=float(s["alpha"]),
                        half_life=half_life, epsilon=float(s["epsilon"]))
    q = np.array([[-np.inf if x is None else float(x) for x in row] for row in data["q"]],
                 dtype=float)
    visits = np.array(data["visits"], dtype=np.int64)
    if q.shape != SHAPE or visits.shape != SHAPE:
        raise ValueError(f"table shape {q.shape}, expected {SHAPE}")
    days = int(data["days_trained"])
    if days < 0:
        raise ValueError("days_trained is negative")
    env_state = data["env_state"]
    agent_rng_state = data["agent_rng_state"]
    # Make sure both generator states can be restored before anything trusts them.
    rng = np.random.default_rng(0)
    rng.bit_generator.state = agent_rng_state
    InventoryEnv(settings.params()).set_state(env_state)
    return TrainingState(settings, days, q, visits, env_state, agent_rng_state)


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically: a crash mid-write never leaves a half-written file."""
    data = _encode(state)
    doc = {"format": FORMAT_NAME, "version": FORMAT_VERSION,
           "sha256": hashlib.sha256(_canonical(data)).hexdigest(), "data": data}
    target = Path(path)
    directory = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=".shoplearn-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, allow_nan=False)
        os.chmod(tmp, 0o644)  # mkstemp makes it private; a checkpoint is an ordinary file
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read a checkpoint written by ``save``.

    Raises:
        CheckpointError: Missing file, not a checkpoint, unknown version, wrong hash, or
            contents that do not make a valid training state.
    """
    target = Path(path)
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {target}") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint is a directory, not a file: {target}") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {target}: {exc.strerror}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointError(f"checkpoint is damaged (not valid JSON, maybe truncated): {target}") from None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise CheckpointError(f"not a shoplearn checkpoint: {target}")
    version = doc.get("version")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint format version {version!r} is not supported (this program reads version "
            f"{FORMAT_VERSION}): {target}")
    data = doc.get("data")
    if not isinstance(data, dict) or doc.get("sha256") != hashlib.sha256(_canonical(data)).hexdigest():
        raise CheckpointError(f"checkpoint is damaged (checksum does not match): {target}")
    try:
        return _decode(data)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"checkpoint is damaged ({exc}): {target}") from None
