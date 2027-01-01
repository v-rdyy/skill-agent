# Working rules

Shared rules for every agent in this repo. Claude builds, Codex reviews, Vardhan owns the project.

This repo is public. The project handoff is private and lives in the project files, not here. Do not put it, or any summary of the open decisions, research ideas or personal goals, in code, comments, docs, branch names, commit messages or pull requests.

## Fixed rules

Only Vardhan can change these.

1. Never train, tune or explore on the final test tasks. Use them only for overall scores, such as the setup check. Never show Vardhan or the policy their individual answers. All exploring uses a separate development split made from training data.
2. Never invent, estimate or fill in a result. A failed run is reported as failed.
3. Compare options on the same tasks with the same settings. Anything that differs is written next to the number.
4. Save every attempt, not only the averages.
5. Every reported number carries its task count and an error bar.
6. Do not spend money, or publish anything outside this repo, without asking Vardhan.

## Who decides

- **Claude decides** libraries, file names, folder layout, code style, bug fixes, test tooling, and how jobs are launched and resumed. Log each one in `DECISIONS.md`: what, why, how to undo it.
- **Vardhan decides** anything that shapes the outcome. Do not settle an open decision, and do not pick a default that quietly settles it.
- If the code needs a value for an open decision, make it a setting marked `PLACEHOLDER`. Use it for plumbing tests only, and never report its results as findings.
- Do not build toward one answer. Keep every option about equally easy to try.
- Report surprising results early, before explaining them away or "fixing" them.

## Pull requests

- Open one pull request per piece, ready for review and not as a draft.
- Codex reviews every pull request. Treat its comments as claims to check, not orders. Tests settle disagreements.
- Claude merges base work once tests pass and serious comments are fixed or answered.
- Anything touching an open decision or a fixed rule waits for Vardhan.
- Reusable skills go in `.claude/skills`, and are made available in `.agents/skills` for Codex.

## Secrets

Never print a token, write it to a file, commit it, or ask for it in a chat.

## Code Review Rules

Flag these as serious:
- Final test tasks reaching training, tuning, exploring or the policy
- Individual final test answers shown in a report, sample or log meant for reading
- Two settings compared with different temperature, thinking mode, token limit or tools
- Errors or missing rows counted as wrong answers
- An open decision settled by a hidden default
- A result without a task count, or a number that no saved attempt supports
- Secrets in code, logs or notebooks
