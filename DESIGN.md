# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table Q (11 × 11, `-inf` on orders that do not fit) | Saved | It is what was learned. Without it the run starts again. |
| Visit count of every (stock, order) pair | Saved | The step size is `alpha / (1 + visits / half_life)`. Without the counts the next update uses the wrong step size and the table differs. |
| State of the agent's random generator (exploration) | Saved | The next ε-greedy draw must be the one the long run would draw. |
| State of the shop: stock on the shelf, day of the 100-day episode, demand generator | Saved (`InventoryEnv.get_state`) | The next day's demand, and the day the episode is cut and the shop reset, must be the same as in one long run. |
| Settings: fee, seed, alpha, half-life, epsilon | Saved | A resume must check them, and uses the saved alpha, half-life and epsilon when they are not given. |
| Total days trained | Saved | `evaluate` reports it. It also cannot be recomputed from anything else in the file. |
| Format name, version, SHA-256 of the data | Saved | To reject a file that is not a checkpoint, a newer format, or a damaged or edited file. |
| Shop parameters (prices, costs, demand) | Recomputed | `ShopParams(order_fixed_cost=fee)`: everything else is fixed by `lab08_core.py`. |
| Legality mask | Recomputed | It follows from the shop capacity. |
| Greedy policy, `score`, `optimum`, `regret`, `q_sha256` | Recomputed by `evaluate` | They are functions of Q and the shop. Saving them could only make them disagree with Q. |
| γ = 0.95 | Not saved (constant in the code) | The assignment fixes it everywhere. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replay would
give the right table. But:

- **Cost grows with every session.** Replay costs time in proportion to all days trained so far.
  On my machine training 100 000 days took 1.73 s, and resuming 1000 more days from the
  checkpoint took 0.12 s (most of it is Python start-up). With replay the 1000-day resume would
  cost at least the full 1.73 s, and every later session more.
- **It breaks when anything changes.** Replay is only correct if the code, numpy's random
  streams and my three functions are exactly the same as when the first days were trained. A
  numpy update that changes a generator, or a fix in `q_update`, would silently give a different
  table, and the program could not notice. A checkpoint stores the result, so old days stay what
  they were.
- **It is not remembering.** The assignment asks that resuming does not replay earlier days; a
  test checks that only the new days are played.

## 2. Tools and storage

- **Checkpoint format: JSON** with a format version and a SHA-256 checksum of the data.
  Alternative: `numpy.savez` (`.npz`). I chose JSON because Python writes every float with
  `repr`, which reads back to exactly the same float64, so Q is restored bit for bit. The
  generator states are dicts of (large) integers, which JSON stores directly, and the file can be
  read by a person. JSON has no infinity, so `-inf` is written as `null` and `inf` as `"inf"`.
  With `.npz` the dicts would need pickling (`allow_pickle`), which runs code when loading a
  file. The checksum catches truncated or edited files that are still valid JSON. Files are
  written to a temporary file first and then renamed (`os.replace`), so a crash during saving
  never leaves a half-written checkpoint.
- **Command line library: `argparse`** (standard library). Alternatives: `click`, `typer`. They
  are nicer to write, but add a dependency for three subcommands. `argparse` with small type
  functions checks every range; I changed its error method so a usage error is one line.
- **Test tool: `pytest`.** Alternative: `unittest`. `pytest` gives parametrized tests
  (many A/B splits, many bad arguments with one test function), `tmp_path` for files and
  `monkeypatch` to count how many days a resume plays.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (`numpy==2.3.5`,
  `pytest==8.4.2`), checked on Python 3.12. Alternative: `uv` with `uv.lock`. `uv` pins the
  whole dependency tree, but a reader then has to install `uv` first; with two packages and no
  sub-dependencies that matter, `pip` in a venv is enough and is what everyone has.
  `pyproject.toml` holds the project data and the pytest settings.
- **CI: GitHub Actions**, workflow `.github/workflows/tests.yml`, on every push and pull request,
  Python 3.12, installs `requirements.txt`, runs `pytest`, then runs the README's train, resume
  and evaluate commands. Alternative: GitLab CI or a pre-commit hook only. GitHub Actions runs
  where the repository is, costs nothing for a public repository, and the result is visible on
  every commit.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint file missing | `error: checkpoint not found: …`, exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoints` |
| Checkpoint truncated (any length) | `error: checkpoint is damaged (not valid JSON, maybe truncated)`, exit 1 | `test_checkpoint.py::test_truncated_file`, `test_cli.py::test_bad_checkpoints` |
| Checkpoint edited or corrupted but still JSON | `error: checkpoint is damaged (checksum does not match)`, exit 1 | `test_checkpoint.py::test_edited_value_fails_the_checksum` |
| Other format version | `error: checkpoint format version … is not supported`, exit 1 | `test_checkpoint.py::test_unknown_version` |
| A JSON file that is not a checkpoint, binary garbage, a folder | short `error:` message, exit 1 | `test_not_a_checkpoint`, `test_binary_garbage`, `test_directory_instead_of_file` |
| Missing argument, wrong type, out of range (fee, days, seed, alpha, half-life, epsilon, n-seeds), unknown command | one-line argparse message, exit 2 | `test_cli.py::test_bad_arguments`, `test_bad_commands` |
| Resume with a different fee, seed, alpha, half-life or epsilon | `error: resume settings do not match the checkpoint: …`, exit 2 | `test_cli.py::test_resume_with_other_settings_is_refused` |
| Any of the above with `--out` | `--out` is not written; an existing checkpoint stays unchanged | `assert_clean_failure`, `test_failed_resume_leaves_the_checkpoint_untouched` |
| Folder of `--out` does not exist | error before training, exit 2 | `test_cli.py::test_out_in_missing_folder` |
| Crash or Ctrl+C while saving | old file stays; temporary file is removed | `test_save_leaves_no_temporary_file` (normal case only) |

**Not handled:** two programs writing the same `--out` at the same time. Both save safely, but
the last one wins and the other session's days are lost without a message. Handling it would
take a lock file next to the checkpoint (or refusing to overwrite a checkpoint whose
`days_trained` changed since it was read).

## 4. AI-use declaration

I used **Claude** (Anthropic, in the Claude app, with its code-running workspace) as a coding
assistant.

- **What it produced:** the package `shoplearn/` (`training.py`, `checkpoint.py`, `cli.py`,
  `__main__.py`), the tests in `tests/`, the CI workflow, `pyproject.toml`, `requirements.txt`,
  this README and a first draft of this file. The three functions in `shoplearn/learners.py`
  are my Lab 07 functions, which I also wrote with Claude's help in Lab 07.
- **What I did:** decided what to submit, ran the commands and tests on my own computer, checked
  that the numbers in README and here are the ones my program printed, and read every file. I
  can explain each part: why the visit counts and both generator states must be saved for a
  bit-exact resume, why `-inf` is written as `null`, and why the file is written to a temporary
  file and renamed.
- `lab08_core.py` is supplied by the course and unchanged.
