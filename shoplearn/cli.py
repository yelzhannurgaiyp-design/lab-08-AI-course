"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Every expected failure (bad argument, bad checkpoint, settings that do not match) ends with a
one-line message on standard error and a non-zero exit code, never a Python traceback, and
``--out`` is written only after training has finished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy

from . import checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA, Settings,
                       new_state, train)

EXIT_ERROR = 1
EXIT_USAGE = 2


class UsageError(Exception):
    """The arguments do not make a valid request."""


# ----------------------------------------------------------------------------- argument types

def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def _integer(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None


def non_negative_int(text: str) -> int:
    value = _integer(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be an integer >= 0, got {value}")
    return value


def positive_int(text: str) -> int:
    value = _integer(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {value}")
    return value


def at_least_two(text: str) -> int:
    value = _integer(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be an integer >= 2, got {value}")
    return value


def alpha_value(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_value(text: str) -> float:
    value = _number(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def epsilon_value(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


# ----------------------------------------------------------------------------- parser

class _Parser(argparse.ArgumentParser):
    """argparse, but a usage error is a one-line message (no full usage dump)."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m shoplearn",
                     description="Q-learning for the Lab 07 shop, with checkpoints.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="train (or resume) and save a checkpoint")
    t.add_argument("--fee", type=non_negative_int, required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=positive_int, required=True, help="days to train in this run")
    t.add_argument("--seed", type=non_negative_int, required=True, help="seed of the run")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint to continue from")
    t.add_argument("--alpha", type=alpha_value, help=f"first step size (default {DEFAULT_ALPHA})")
    t.add_argument("--half-life", type=half_life_value, dest="half_life",
                   help=f"step-size half-life in visits, inf allowed (default {DEFAULT_HALF_LIFE:g})")
    t.add_argument("--epsilon", type=epsilon_value,
                   help=f"exploration rate (default {DEFAULT_EPSILON})")

    e = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07")
    c.add_argument("--fee", type=non_negative_int, required=True)
    c.add_argument("--days", type=positive_int, required=True, help="days for Q-learning")
    c.add_argument("--n-seeds", type=at_least_two, required=True, dest="n_seeds",
                   help="seeds 0..K-1, K >= 2")
    return parser


# ----------------------------------------------------------------------------- commands

def _settings_for(args: argparse.Namespace, saved: Settings | None) -> Settings:
    """New settings from the arguments, or the saved ones after checking the arguments agree."""
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if saved is None:
        return Settings(fee=args.fee, seed=args.seed,
                        alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
                        half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
                        epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    wrong = []
    if args.fee != saved.fee:
        wrong.append(f"--fee {args.fee} (checkpoint has {saved.fee})")
    if args.seed != saved.seed:
        wrong.append(f"--seed {args.seed} (checkpoint has {saved.seed})")
    for name, value in given.items():
        if value is not None and value != getattr(saved, name):
            flag = "--" + name.replace("_", "-")
            wrong.append(f"{flag} {value:g} (checkpoint has {getattr(saved, name):g})")
    if wrong:
        raise UsageError("resume settings do not match the checkpoint: " + "; ".join(wrong))
    return saved


def _check_out(path: str) -> None:
    """Fail before training if ``--out`` cannot be written."""
    out = Path(path)
    if out.is_dir():
        raise UsageError(f"--out is a directory: {out}")
    parent = out.parent if str(out.parent) else Path(".")
    if not parent.is_dir():
        raise UsageError(f"folder for --out does not exist: {parent}")


def cmd_train(args: argparse.Namespace) -> None:
    _check_out(args.out)
    if args.resume is None:
        state = new_state(_settings_for(args, None))
    else:
        state = checkpoint.load(args.resume)
        _settings_for(args, state.settings)
    state = train(state, args.days)
    checkpoint.save(state, args.out)
    print(f"trained {args.days} days (total {state.days_trained}), saved {args.out}",
          file=sys.stderr)


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of the table that the assignment defines."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(state: checkpoint.TrainingState) -> dict[str, Any]:
    """The evaluation report of a training state, as a JSON-ready dict."""
    params = state.settings.params()
    mask = legal_mask(params)
    policy = greedy_policy(state.q, mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    s = state.settings
    return {
        "days_trained": state.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> None:
    print(json.dumps(evaluate(checkpoint.load(args.file))))


def cmd_compare(args: argparse.Namespace) -> None:
    params = Settings(fee=args.fee, seed=0).params()
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    keep = ("route", "runs", "score_mean", "score_sd", "score_min", "score_max", "regret_mean",
            "env_steps", "backups")  # seconds are left out so the output is reproducible
    routes = [{k: row[k] for k in keep} for row in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except checkpoint.CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print(f"error: {exc.strerror or exc}: {exc.filename or ''}".rstrip(": "), file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted; nothing was written", file=sys.stderr)
        return 130
    except Exception as exc:  # last line of defence: a message, never a traceback
        print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return 0
