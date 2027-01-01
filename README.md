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

## Adding a task set

Add one file to `src/skillagent/tasks/` with `final()` and `pool()`, then run
`uv run skillagent make-splits <name>`.

## Data and licenses

No task text is stored here. `skillagent fetch` downloads it from the original sources:
MedCalc-Bench v1.2 (CC-BY-SA 4.0), LogicBench (MIT) and SR-Agents (MIT).
