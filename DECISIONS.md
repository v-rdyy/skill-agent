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
| 2026-12-31 | The SR-Agents engine, prompts and scorer run unchanged, with a wrapper around the client | Adds the seed, token counts and a check on thinking mode without a fork | Replace `client.py` |
| 2026-12-31 | Failed tries go to `failures.jsonl`, and an empty reply counts as failed | They must never be scored as wrong answers, and nothing gets lost | Edit `RunStore.save` and `RecordingClient` |
| 2026-12-31 | Cut-off answers are scored and counted in the table | The model did answer, and hiding the cut would mislead | Raise an error in `runner.py` instead |
| 2026-12-31 | Saved attempts stay out of git | The repo is public, and they hold patient notes and final test answers | Remove `/results/` from `.gitignore` |
| 2026-12-31 | The six broken calculators are left broken and covered by a test | Fixing them would make our scores differ from the published setup | Patch the tools in `skills.present` |
| 2026-12-31 | Configs have no default values | A default could settle something without anyone noticing | Add defaults in `config.py` |
| 2026-12-31 | Error bars group tasks by skill and take the wider of two methods | Tasks in a skill are related, and grouping is unreliable with few skills | Edit `stats.py` |
| 2026-12-31 | The trainer is a plain PyTorch and PEFT loop | Few dependencies, and float16 handling for T4 GPUs is visible | Add another file in `trainer/recipes/` |
| 2027-01-01 | Kaggle jobs are private scripts that install a pushed commit, sent by `kaggle/launch.py` | Nothing is uploaded except settings, and every result names the code that made it | Write another launcher, `kaggle/job.py` runs alone |
| 2027-01-01 | vLLM 0.19.1 in its own environment, ignoring packages newer than 2026-05-01 | Kaggle's own packages change, and results should not | Edit `packages` and `packages_before` in the job file |
| 2027-01-01 | Each T4 holds a full float16 copy of the model | Faster than splitting one copy, and T4 has no bfloat16 | Edit `server_args` in the job file |
| 2027-01-01 | A request may take an hour before it fails | The 10 minute default cut off long answers on a busy T4 | Edit `REQUEST_TIMEOUT` in `runner.py` |
| 2027-01-01 | Training computes scores only for the answer tokens | Same loss, and a long prompt ran out of memory on a 16 GB T4 | Use the loss the model returns, in `lora_sft.py` |
