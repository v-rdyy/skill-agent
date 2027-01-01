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
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
