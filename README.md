# skill-agent

Tools to run, score and compare different ways of giving a language model a skill.

## Setup

```bash
uv sync                  # Python 3.12, installs SR-Agents without its 71 dependencies
uv run skillagent fetch  # downloads the task files at fixed versions and checks them
uv run pytest
```

## Splits

Every task set has three separate splits, saved as id lists in `splits/`.

| Split | From | Use |
|---|---|---|
| `train` | the task set authors' training data | training examples |
| `dev` | the same training data, kept out of `train` | all exploring, and reading wrong answers |
| `final` | the SR-Agents test tasks | overall scores only |

| Task set | train | dev | final |
|---|---|---|---|
| MedCalc-Bench | 9,401 | 533 | 1,100 |
| LogicBench | 12,138 | 190 | 760 |

LogicBench's training data has only yes/no questions, while 218 of its 760 final test tasks are
multiple choice. Its dev scores do not estimate its final test score.

## Commands

```bash
uv run skillagent run configs/example-run.yaml        # run skills, forms and seeds, or resume
uv run skillagent table results/example-dev --baseline none
uv run skillagent wrong-answers results/example-dev   # 20 per setting, dev only
uv run skillagent stream configs/example-stream.yaml  # a policy picks the form as tasks arrive
uv run skillagent train configs/example-train.yaml    # needs a GPU and the "train" extra
```

`run` and `stream` need a server that speaks the OpenAI format, such as vLLM. Every setting in a
config is required, so nothing is decided silently. Anything marked `PLACEHOLDER` is for testing
the code, and its scores are not findings.

A run lives in `results/<run_id>/`. Failed tries go to `failures.jsonl`, never count as answers,
and are retried when you start the run again. `table` refuses a run with missing attempts.

## Running on Kaggle

```bash
uv run python kaggle/launch.py push kaggle/example-job.yaml
uv run python kaggle/launch.py status example
uv run python kaggle/launch.py fetch example --to <private folder>
```

A job runs a pushed commit on two T4 GPUs and stops itself before its time limit. To finish it,
push a new job with `resume_from` set to the old one. Jobs are private. Kaggle only gives a GPU
and internet to accounts with a verified phone number, and runs the job without them otherwise.

## Changing one part

| To add | Write |
|---|---|
| A policy | one file in `src/skillagent/policies/` |
| A training recipe | one file in `src/skillagent/trainer/recipes/` |
| Notes | a folder with one `<skill_id>.md` per skill, named in `notes_from` |
| A task set | one file in `src/skillagent/tasks/`, then `skillagent make-splits <name>` |

## Error bars

They are 95% intervals. Tasks from the same skill are treated as related, and extra seeds do not
count as extra tasks.

## Known problems in SR-Agents

Left as they are, so that scores stay comparable with other people's.

- Six of the 55 medical calculators never work. Five use `import`, which the tool sandbox blocks:
  QTc Bazett, Framingham, due date, gestational age and conception date. Morphine equivalents is
  never recognized, because the tool call pattern does not allow nested brackets. Together they
  cover 120 of the 1,100 final test tasks.
- Four worked examples in the medical notes show a result their own calculator does not give, in
  three skills: body surface area, ideal body weight and adjusted body weight.

## Data and licenses

No task text is stored here. `skillagent fetch` downloads it from the original sources:
MedCalc-Bench v1.2 (CC-BY-SA 4.0), LogicBench (MIT) and SR-Agents (MIT).
