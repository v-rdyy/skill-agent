# Decisions

Technical choices Claude made. One line each, newest last. Vardhan's open decisions are not logged here, because this repo is public.

| Date | What | Why | How to undo it |
|---|---|---|---|
| 2026-12-31 | Shared rules live in `AGENTS.md`, and `CLAUDE.md` only imports it | Claude and Codex read the same rules | Move the rules into separate files |
| 2026-12-31 | Every saved attempt records its split | Code can then block final test rows from training, the policy and samples | Remove the field and the checks that use it |
