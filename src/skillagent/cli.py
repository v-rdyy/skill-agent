"""The `skillagent` command."""

import argparse


def _fetch(args) -> None:
    from skillagent.fetch import fetch

    fetch()


def _make_splits(args) -> None:
    from skillagent.tasks.base import split_path, task_sets
    from skillagent.tasks.splits import write

    for name in args.task_sets or task_sets():
        if split_path(name, "final").exists() and not args.force:
            print(f"{name}: splits already saved. Changing them makes old results "
                  "incomparable. Pass --force to rewrite.")
            continue
        print(name, write(name))


def _run(args) -> None:
    from skillagent.config import load_run
    from skillagent.runner import run

    run(load_run(args.config))


def _stream(args) -> None:
    from skillagent.stream import load_stream_config, run_stream

    print(run_stream(load_stream_config(args.config)).dir)


def _table(args) -> None:
    from skillagent.report import table

    print(table(args.runs, baseline=args.baseline, by_skill=args.by_skill))


def _wrong_answers(args) -> None:
    from pathlib import Path

    from skillagent.report import wrong_answers

    path = Path(args.run) / "wrong_answers.md"
    path.write_text(wrong_answers(args.run, count=args.count, seed=args.seed))
    print(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skillagent")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("fetch", help="download and verify the task files")
    p.set_defaults(func=_fetch)

    p = sub.add_parser("make-splits", help="write the train, dev and final id lists")
    p.add_argument("task_sets", nargs="*")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=_make_splits)

    p = sub.add_parser("run", help="run skills, forms and seeds from a config, or resume")
    p.add_argument("config")
    p.set_defaults(func=_run)

    p = sub.add_parser("stream", help="feed tasks in order, with a policy picking each form")
    p.add_argument("config")
    p.set_defaults(func=_stream)

    p = sub.add_parser("table", help="scores with error bars from finished runs")
    p.add_argument("runs", nargs="+", help="run folders, such as results/example-dev")
    p.add_argument("--baseline", help="also show the paired difference from this setting")
    p.add_argument("--by-skill", action="store_true", help="one row per skill, not for final")
    p.set_defaults(func=_table)

    p = sub.add_parser("wrong-answers", help="write random wrong answers to read, not for final")
    p.add_argument("run")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_wrong_answers)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
