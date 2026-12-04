from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compiler import finalize_bundle, freeze_bundle, prepare_compile
from .errors import ValidationError
from .canonical import load_json
from .staging import assemble_stage_artifact, load_and_compose, stamp_stage_task, write_json
from .validation import precheck_compile_sources


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rubric-to-voice-compile")
    sub = parser.add_subparsers(dest="command", required=True)
    precheck = sub.add_parser("precheck", help="report missing or invalid benchmark inputs before role dispatch")
    precheck.add_argument("--manifest", type=Path, required=True)
    precheck.add_argument("--output", type=Path)
    prepare = sub.add_parser("prepare", help="validate public inputs and prepare outcome-free compiler inputs")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--workspace", type=Path, required=True)
    finalize = sub.add_parser("finalize", help="validate Skill-stage artifacts and freeze an Original-Intent Bundle")
    finalize.add_argument("--manifest", type=Path, required=True)
    finalize.add_argument("--compiler-output", type=Path, required=True)
    finalize.add_argument("--review-issues", type=Path, required=True)
    finalize.add_argument("--adjudication-receipt", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    compose = sub.add_parser("compose-stage-input", help="compose the exact hash-bound input for a compiler, reviewer, or adjudicator")
    compose.add_argument("--role", choices=["compiler", "reviewer", "adjudicator"], required=True)
    compose.add_argument("--compiler-input", type=Path)
    compose.add_argument("--compiler-task", type=Path)
    compose.add_argument("--review-task", type=Path)
    compose.add_argument("--output", type=Path, required=True)
    stamp = sub.add_parser("stamp-stage", help="attach verifiable role/model/content provenance to one semantic task output")
    stamp.add_argument("--role", choices=["compiler", "reviewer", "adjudicator"], required=True)
    stamp.add_argument("--task-id", required=True)
    stamp.add_argument("--input", type=Path, required=True)
    stamp.add_argument("--semantic-output", type=Path, required=True)
    stamp.add_argument("--provider", required=True)
    stamp.add_argument("--model-id", required=True)
    stamp.add_argument("--reasoning-effort", required=True)
    stamp.add_argument("--output", type=Path, required=True)
    assemble = sub.add_parser("assemble-stage", help="assemble stamped task files into a validated stage artifact")
    assemble.add_argument("--role", choices=["compiler", "reviewer", "adjudicator"], required=True)
    assemble.add_argument("--task", type=Path, action="append", required=True)
    assemble.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "precheck":
            report = precheck_compile_sources(args.manifest)
            if args.output:
                write_json(args.output, report)
                print(args.output)
            else:
                print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if report["ready"] else 2
        if args.command == "prepare":
            destination = prepare_compile(args.manifest, args.workspace)
        elif args.command == "finalize":
            payload = finalize_bundle(args.manifest, args.compiler_output, args.review_issues, args.adjudication_receipt)
            destination = freeze_bundle(payload, args.output)
        elif args.command == "compose-stage-input":
            value = load_and_compose(args.role, args.compiler_input, args.compiler_task, args.review_task)
            write_json(args.output, value)
            destination = args.output
        elif args.command == "stamp-stage":
            value = stamp_stage_task(args.role, args.task_id, load_json(args.input), load_json(args.semantic_output), provider=args.provider, model_id=args.model_id, reasoning_effort=args.reasoning_effort)
            write_json(args.output, value)
            destination = args.output
        else:
            value = assemble_stage_artifact(args.role, [load_json(path) for path in args.task])
            write_json(args.output, value)
            destination = args.output
    except (ValidationError, OSError, json.JSONDecodeError) as exc:
        print(f"compile failed: {exc}", file=sys.stderr)
        return 2
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
