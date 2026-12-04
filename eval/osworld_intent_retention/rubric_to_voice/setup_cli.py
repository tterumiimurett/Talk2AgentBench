from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import ValidationError
from .setup import prepare_osworld_benchmark


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rubric-to-voice-setup")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-benchmark", help="adapt an OSWorld selection into precheck-ready Compile inputs")
    prepare.add_argument("--osworld-root", type=Path, required=True)
    prepare.add_argument("--bias-list", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--benchmark-release", required=True)
    prepare.add_argument("--bias-source-revision", required=True)
    prepare.add_argument("--suite", type=Path)
    prepare.add_argument("--task-id", action="append")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = prepare_osworld_benchmark(
            args.osworld_root,
            args.bias_list,
            args.output,
            benchmark_release=args.benchmark_release,
            bias_source_revision=args.bias_source_revision,
            suite_path=args.suite,
            task_ids=args.task_id,
        )
    except (ValidationError, ValueError, RuntimeError, OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"setup failed: {exc}", file=sys.stderr)
        return 2
    print(result["manifest"] or result["report"])
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
