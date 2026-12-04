from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .canonical import load_json
from .errors import ValidationError
from .evaluator import (
    assemble_evaluation, prepare_evaluation, publish_attempt, render_report,
    safe_write_new_json, safe_write_new_text, score_evaluation, stamp_judgment,
    verify_evaluation_attempt,
)
from .batch import (
    aggregate_batch, batch_status, prepare_batch, record_batch_attempt,
    verify_batch_output, verify_batch_plan,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rubric-to-voice-evaluate")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="prepare one isolated Task x Candidate Transcript judge input")
    prepare.add_argument("--bundle", type=Path, required=True); prepare.add_argument("--candidate", type=Path, required=True); prepare.add_argument("--workspace", type=Path, required=True)
    stamp = commands.add_parser("stamp", help="validate and hash-bind one retention-judge semantic output")
    stamp.add_argument("--input", type=Path, required=True); stamp.add_argument("--semantic-output", type=Path, required=True)
    stamp.add_argument("--provider", required=True); stamp.add_argument("--model-id", required=True); stamp.add_argument("--reasoning-effort", required=True); stamp.add_argument("--output", type=Path, required=True)
    assemble = commands.add_parser("assemble", help="assemble a schema-validated judgment record")
    assemble.add_argument("--input", type=Path, required=True); assemble.add_argument("--stamped-judgment", type=Path, required=True); assemble.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score", help="deterministically score one assembled judgment")
    score.add_argument("--bundle", type=Path, required=True); score.add_argument("--judgment", type=Path, required=True); score.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report", help="render a concise judgment and score report")
    report.add_argument("--judgment", type=Path, required=True); report.add_argument("--scores", type=Path, required=True); report.add_argument("--output", type=Path, required=True)
    publish = commands.add_parser("publish", help="publish an append-only content-addressed evaluation attempt")
    publish.add_argument("--bundle", type=Path, required=True); publish.add_argument("--judgment", type=Path, required=True); publish.add_argument("--scores", type=Path, required=True); publish.add_argument("--report", type=Path, required=True); publish.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="verify a published evaluation attempt")
    verify.add_argument("--attempt", type=Path, required=True); verify.add_argument("--bundle", type=Path, required=True)
    batch_prepare = commands.add_parser("batch-prepare", help="prepare isolated inputs and a deterministic batch plan")
    batch_prepare.add_argument("--bundle", type=Path, required=True); batch_prepare.add_argument("--manifest", type=Path, required=True); batch_prepare.add_argument("--workspace", type=Path, required=True)
    batch_verify = commands.add_parser("batch-verify-plan", help="verify isolated units against the exact Bundle")
    batch_verify.add_argument("--bundle", type=Path, required=True); batch_verify.add_argument("--plan", type=Path, required=True)
    batch_success = commands.add_parser("batch-record-success", help="append a successful unit receipt")
    batch_success.add_argument("--plan", type=Path, required=True); batch_success.add_argument("--receipts", type=Path, required=True); batch_success.add_argument("--unit-id", required=True); batch_success.add_argument("--evaluation-attempt-id", required=True); batch_success.add_argument("--bundle", type=Path, required=True); batch_success.add_argument("--attempts", type=Path, required=True)
    batch_failure = commands.add_parser("batch-record-failure", help="append a failed unit receipt")
    batch_failure.add_argument("--plan", type=Path, required=True); batch_failure.add_argument("--receipts", type=Path, required=True); batch_failure.add_argument("--unit-id", required=True); batch_failure.add_argument("--code", required=True); batch_failure.add_argument("--message", required=True)
    status = commands.add_parser("batch-status", help="show complete and retryable batch units")
    status.add_argument("--plan", type=Path, required=True); status.add_argument("--receipts", type=Path, required=True)
    aggregate = commands.add_parser("batch-aggregate", help="verify attempts and publish configuration diagnoses")
    aggregate.add_argument("--bundle", type=Path, required=True); aggregate.add_argument("--plan", type=Path, required=True); aggregate.add_argument("--receipts", type=Path, required=True); aggregate.add_argument("--attempts", type=Path, required=True); aggregate.add_argument("--output", type=Path, required=True)
    verify_output = commands.add_parser("batch-verify-output", help="recompute one published configuration diagnosis")
    verify_output.add_argument("--bundle", type=Path, required=True); verify_output.add_argument("--plan", type=Path, required=True); verify_output.add_argument("--receipts", type=Path, required=True); verify_output.add_argument("--attempts", type=Path, required=True); verify_output.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare": destination = prepare_evaluation(args.bundle, args.candidate, args.workspace)
        elif args.command == "stamp":
            value = stamp_judgment(load_json(args.input), load_json(args.semantic_output), provider=args.provider, model_id=args.model_id, reasoning_effort=args.reasoning_effort)
            safe_write_new_json(args.output, value); destination = args.output
        elif args.command == "assemble":
            value = assemble_evaluation(load_json(args.input), load_json(args.stamped_judgment))
            safe_write_new_json(args.output, value); destination = args.output
        elif args.command == "score":
            value = score_evaluation(args.bundle, load_json(args.judgment))
            safe_write_new_json(args.output, value); destination = args.output
        elif args.command == "report":
            value = render_report(load_json(args.judgment), load_json(args.scores))
            safe_write_new_text(args.output, value); destination = args.output
        elif args.command == "publish": destination = publish_attempt(args.bundle, load_json(args.judgment), load_json(args.scores), args.report.read_text(encoding="utf-8"), args.output)
        elif args.command == "verify": destination = verify_evaluation_attempt(args.attempt, args.bundle)
        elif args.command == "batch-prepare": destination = prepare_batch(args.bundle, args.manifest, args.workspace)
        elif args.command == "batch-verify-plan": destination = verify_batch_plan(args.plan, args.bundle)["batch_id"]
        elif args.command == "batch-record-success": destination = record_batch_attempt(args.plan, args.receipts, args.unit_id, status="succeeded", evaluation_attempt_id=args.evaluation_attempt_id, bundle_directory=args.bundle, attempts_root=args.attempts)
        elif args.command == "batch-record-failure": destination = record_batch_attempt(args.plan, args.receipts, args.unit_id, status="failed", failure_code=args.code, failure_message=args.message)
        elif args.command == "batch-status": destination = json.dumps(batch_status(args.plan, args.receipts), sort_keys=True)
        elif args.command == "batch-aggregate": destination = "\n".join(str(path) for path in aggregate_batch(args.bundle, args.plan, args.receipts, args.attempts, args.output))
        else: destination = verify_batch_output(args.output, args.bundle, args.plan, args.receipts, args.attempts)
    except (ValidationError, OSError, json.JSONDecodeError, StopIteration) as exc:
        print(f"evaluate failed: {exc}", file=sys.stderr); return 2
    print(destination); return 0


if __name__ == "__main__": raise SystemExit(main())
