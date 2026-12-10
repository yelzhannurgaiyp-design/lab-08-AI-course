# shoplearn: a Q-learner that remembers

Lab 08, Reinforcement Learning, Narxoz University. Author: Elzhan.

In Lab 07 my Q-learner lived in a notebook and forgot everything at the end of the session.
`shoplearn` is the same learner as a program. It trains, **saves a checkpoint**, and later
**continues from it**. Training in several sessions gives exactly the same table, bit for bit,
as training once, and it does not replay the old days.

![tests](https://github.com/yelzhannurgaiyp-design/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)

## Install

You need **Python 3.12** and git.

```bash
git clone https://github.com/yelzhannurgaiyp-design/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from the repository root, with the virtual environment active.

## Run the tests

```bash
python -m pytest
```

60 tests, about 6 seconds. The same tests run on GitHub Actions on every push.

## Train, resume, evaluate

Train 1000 days with a delivery fee of 200 tenge and seed 0:

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out ck.json
```

Continue the same run for 2000 more days (3000 in total). `--out` may be the same file:

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume ck.json --out ck.json
```

Check how good the learned policy is:

```bash
python -m shoplearn evaluate ck.json
```

It prints one JSON object. On my machine:

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

Training 3000 days in one go (`--days 3000` without `--resume`) prints the same `q_sha256`.

### All options of `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write | a file path | required |
| `--resume` | checkpoint to continue from | a file path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, or `inf` | 50 |
| `--epsilon` | exploration rate | [0, 1] | 0.2 |

With `--resume`, `--fee` and `--seed` must match the checkpoint. `--alpha`, `--half-life` and
`--epsilon` can be left out (the saved values are used); if you give them, they must match too.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning (3000 days, seeds 0, 1, 2) and prints
one JSON object. My run: optimum 6065.5; regret of the sweep 983.3, of value iteration 0.0, of
Q-learning 566.2 (sd of the score 222.8).

## When something is wrong

A missing or damaged checkpoint, a wrong argument, or a resume with other settings gives a
one-line message on standard error and a non-zero exit code. No traceback, and `--out` is not
written. Examples:

```
$ python -m shoplearn evaluate missing.json
error: checkpoint not found: missing.json
$ python -m shoplearn train --fee 99 --days 5 --seed 0 --resume ck.json --out ck.json
error: resume settings do not match the checkpoint: --fee 99 (checkpoint has 200)
```

Exit code 2 means a usage problem (bad argument, settings do not match), 1 means a problem
with a file.

## Repository layout

```
lab08_core.py           the supplied shop and harness (unchanged)
shoplearn/learners.py   my three functions from Lab 07
shoplearn/training.py   the resumable Q-learning loop
shoplearn/checkpoint.py checkpoint format: save, load, checks
shoplearn/cli.py        the command line
tests/                  pytest tests
.github/workflows/      CI: tests on every push
DESIGN.md               design notes and AI-use declaration
```

Checkpoints (`*.json` you create) are not committed.
