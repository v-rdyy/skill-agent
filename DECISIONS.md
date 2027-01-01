# Decisions

Technical choices Claude made. One line each, newest last. Vardhan's open decisions are not logged here, because this repo is public.

| Date | What | Why | How to undo it |
|---|---|---|---|
| 2026-12-31 | Shared rules live in `AGENTS.md`, and `CLAUDE.md` only imports it | Claude and Codex read the same rules | Move the rules into separate files |
| 2026-12-31 | Every saved attempt records its split | Code can then block final test rows from training, the policy and samples | Remove the field and the checks that use it |
| 2026-12-31 | Package `skillagent`, managed with uv on Python 3.12, tests in pytest | SR-Agents needs Python below 3.13 | Edit `pyproject.toml` |
| 2026-12-31 | SR-Agents is installed at a fixed commit without its 71 dependencies | Kaggle only needs a few of them | Drop the override in `pyproject.toml` |
| 2026-12-31 | Task text is downloaded with checksums, never committed | The repo is public and the medical tasks are patient notes | Remove `/data/` from `.gitignore` |
| 2026-12-31 | Dev has up to 10 tasks per skill and at most a quarter of a skill's training rows | The smallest medical skill has 16 rows, and train must keep most of them | Change the numbers in `tasks/splits.py` and run `make-splits --force` |
| 2026-12-31 | Training rows that share source text with a final or dev task are dropped | The same patient note shows up in both the authors' training and test files | Edit `divide()` in `tasks/splits.py` |
| 2026-12-31 | LogicBench's train and dev come from its authors' LogicBench(Aug) set | It is the training data they publish. It has yes/no questions only | Point `tasks/logicbench.py` at another source |
