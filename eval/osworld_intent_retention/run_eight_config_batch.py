from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any



from rubric_to_voice.batch import batch_status, record_batch_attempt, verify_batch_plan
from rubric_to_voice.canonical import load_json, write_canonical
from rubric_to_voice.evaluator import assemble_evaluation, publish_attempt, render_report, score_evaluation, stamp_judgment


NORMALIZER = "input_identity_ordered_ids_constraints_exact_offset_punctuation_v2"



def normalize_mechanical_fields(semantic: dict[str, Any], judge_input: dict[str, Any]) -> dict[str, int]:
    repairs = {"identity": 0, "intent_id": 0, "constraint": 0, "quote_case": 0, "quote_punctuation": 0, "offset": 0}
    expected_identity = {
        "task_id": judge_input["task"]["task_id"],
        "candidate_id": judge_input["candidate"]["candidate_id"],
        "bundle_version": judge_input["bundle_binding"]["bundle_version"],
    }
    for key, value in expected_identity.items():
        if semantic.get(key) != value:
            semantic[key] = value
            repairs["identity"] += 1
    transcript = judge_input["candidate"]["transcript"]
    judgments = semantic.get("judgments", [])
    expected_intents = judge_input["task"]["intents"]
    if isinstance(judgments, list) and len(judgments) == len(expected_intents):
        for judgment, expected_intent in zip(judgments, expected_intents):
            if judgment.get("intent_id") != expected_intent["intent_id"]:
                judgment["intent_id"] = expected_intent["intent_id"]
                repairs["intent_id"] += 1
            diagnostics = judgment.get("constraint_diagnostics", [])
            expected_constraints = expected_intent.get("diagnostic_constraints")
            if expected_constraints and isinstance(diagnostics, list) and len(diagnostics) == len(expected_constraints):
                for diagnostic, expected_constraint in zip(diagnostics, expected_constraints):
                    if diagnostic.get("constraint") != expected_constraint:
                        diagnostic["constraint"] = expected_constraint
                        repairs["constraint"] += 1
    for judgment in judgments:
        collections = [judgment.get("evidence", [])]
        collections.extend(item.get("evidence", []) for item in judgment.get("constraint_diagnostics", []))
        for evidence in collections:
            for span in evidence:
                quote = span.get("quote")
                if not isinstance(quote, str) or not quote:
                    continue
                if quote not in transcript:
                    matches = list(re.finditer(re.escape(quote), transcript, flags=re.IGNORECASE))
                    if len(matches) == 1:
                        match = matches[0]
                        span["quote"] = transcript[match.start():match.end()]
                        quote = span["quote"]
                        repairs["quote_case"] += 1
                if quote not in transcript and isinstance(span.get("start_char"), int) and isinstance(span.get("end_char"), int):
                    def letters(value: str) -> str:
                        return "".join(character.casefold() for character in value if unicodedata.category(character)[0] in {"L", "N"})
                    target = letters(quote)
                    claimed_start, claimed_end = span["start_char"], span["end_char"]
                    candidates: list[tuple[int, int, int]] = []
                    for start in range(max(0, claimed_start - 4), min(len(transcript), claimed_start + 4) + 1):
                        for end in range(max(start + 1, claimed_end - 4), min(len(transcript), claimed_end + 4) + 1):
                            if target and letters(transcript[start:end]) == target:
                                candidates.append((abs(start - claimed_start) + abs(end - claimed_end), start, end))
                    candidates.sort()
                    if candidates and (len(candidates) == 1 or candidates[0][0] < candidates[1][0]):
                        _, start, end = candidates[0]
                        span["quote"] = transcript[start:end]
                        quote = span["quote"]
                        repairs["quote_punctuation"] += 1
                starts: list[int] = []
                offset = 0
                while True:
                    found = transcript.find(quote, offset)
                    if found < 0:
                        break
                    starts.append(found)
                    offset = found + 1
                if not starts:
                    continue
                claimed = span.get("start_char") if isinstance(span.get("start_char"), int) else starts[0]
                start = min(starts, key=lambda value: abs(value - claimed))
                end = start + len(quote)
                if span.get("start_char") != start or span.get("end_char") != end:
                    span["start_char"], span["end_char"] = start, end
                    repairs["offset"] += 1
    return repairs


async def run(args: argparse.Namespace) -> None:
    from openai import AsyncAzureOpenAI

    run_root = Path(args.run_root).resolve()
    bundle = Path(args.bundle).resolve()
    plan_path = run_root / "batch-workspace/batch-plan.json"
    attempts = run_root / "attempts"
    receipts = run_root / "receipts"
    raw = run_root / "raw-responses"
    plan = verify_batch_plan(plan_path, bundle)
    unit_by_id = {unit["unit_id"]: unit for unit in plan["units"]}
    resources = Path(__file__).resolve().parent / "rubric_to_voice/resources"
    protocol = (resources / "evaluate-protocol.md").read_text(encoding="utf-8")
    prompt = (resources / "retention-judge-prompt.md").read_text(encoding="utf-8")
    system_prompt = protocol + "\n\n" + prompt
    attempts.mkdir(parents=True, exist_ok=True)
    receipts.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    used_attempt_ids = set()
    for path in receipts.glob("unit-*/attempt-*/receipt.json"):
        receipt = load_json(path)
        if receipt.get("evaluation_attempt_id"): used_attempt_ids.add(receipt["evaluation_attempt_id"])
    client = AsyncAzureOpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY_EVAL"],
        api_version=args.api_version,
        azure_endpoint=args.endpoint,
        timeout=180.0, max_retries=0,
        default_headers={"X-TT-LOGID": "rubric-to-voice-osworld-eight-config"},
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    counters: Counter[str] = Counter()
    token_totals: Counter[str] = Counter()
    repair_totals: Counter[str] = Counter()
    run_started = time.monotonic()

    async def invoke(unit_id: str, ordinal: int, wave_started: float) -> bool:
        unit = unit_by_id[unit_id]
        await asyncio.sleep(max(0.0, wave_started + ordinal * 60.0 / args.qpm - time.monotonic()))
        async with semaphore:
            request_started = time.monotonic()
            counters["started"] += 1
            judge_input = load_json(plan_path.parent / unit["judge_input_path"])
            unit_raw = raw / unit_id
            unit_raw.mkdir(parents=True, exist_ok=True)
            sequence = len(list(unit_raw.glob("attempt-*-result.json"))) + 1
            prefix = unit_raw / f"attempt-{sequence:03d}"
            result: dict[str, Any] = {
                "unit_id": unit_id, "configuration_id": unit["configuration_id"],
                "task_id": unit["task_id"], "candidate_id": unit["candidate_id"],
                "request_started_seconds": request_started - run_started,
            }
            try:
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(judge_input, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
                    ],
                    response_format={"type": "json_object"}, reasoning_effort="low",
                    max_completion_tokens=args.max_completion_tokens,
                )
                choice = response.choices[0]
                content = choice.message.content or ""
                (prefix.with_name(prefix.name + "-raw.txt")).write_text(content, encoding="utf-8")
                usage = response.usage
                for key, value in (
                    ("prompt_tokens", getattr(usage, "prompt_tokens", 0) or 0),
                    ("completion_tokens", getattr(usage, "completion_tokens", 0) or 0),
                    ("total_tokens", getattr(usage, "total_tokens", 0) or 0),
                ):
                    token_totals[key] += value
                    result[key] = value
                result["finish_reason"] = choice.finish_reason
                if choice.finish_reason != "stop":
                    raise ValueError(f"non-stop finish_reason: {choice.finish_reason}")
                semantic = json.loads(content)
                write_canonical(prefix.with_name(prefix.name + "-raw-semantic.json"), semantic)
                repairs = normalize_mechanical_fields(semantic, judge_input)
                for key, value in repairs.items(): repair_totals[key] += value
                stamped = stamp_judgment(
                    judge_input, semantic, provider=args.provider, model_id=args.model,
                    reasoning_effort="low", model_settings={
                        "max_completion_tokens": args.max_completion_tokens,
                        "response_format": "json_object", "mechanical_normalization": NORMALIZER,
                    },
                )
                record = assemble_evaluation(judge_input, stamped)
                scores = score_evaluation(bundle, record)
                attempt = publish_attempt(bundle, record, scores, render_report(record, scores), attempts)
                record_batch_attempt(
                    plan_path, receipts, unit_id, status="succeeded",
                    evaluation_attempt_id=attempt.name, bundle_directory=bundle, attempts_root=attempts,
                    verified_plan=plan, known_attempt_ids=used_attempt_ids,
                )
                counters["succeeded"] += 1
                result.update({"status": "succeeded", "evaluation_attempt_id": attempt.name, "repairs": repairs})
                ok = True
            except Exception as error:
                counters["failed_attempts"] += 1
                code = re.sub(r"[^A-Za-z0-9_-]", "_", type(error).__name__)[:128] or "judge_error"
                message = str(error)[:2048] or type(error).__name__
                record_batch_attempt(plan_path, receipts, unit_id, status="failed", failure_code=code, failure_message=message)
                result.update({"status": "failed", "error_type": type(error).__name__, "error": message})
                ok = False
            result["elapsed_seconds"] = time.monotonic() - request_started
            write_canonical(prefix.with_name(prefix.name + "-result.json"), result)
            completed = counters["succeeded"] + counters["failed_attempts"]
            if completed % 50 == 0 or not ok:
                print(json.dumps({
                    "completed_attempts": completed, "succeeded": counters["succeeded"],
                    "failed_attempts": counters["failed_attempts"],
                    "elapsed_minutes": round((time.monotonic() - run_started) / 60, 2),
                    "last_error": None if ok else result.get("error_type"),
                }, sort_keys=True), flush=True)
            return ok

    for wave in range(1, args.max_attempts + 1):
        pending = batch_status(plan_path, receipts)["pending_unit_ids"]
        if not pending:
            break
        print(json.dumps({"wave": wave, "pending": len(pending)}, sort_keys=True), flush=True)
        wave_started = time.monotonic()
        await asyncio.gather(*(invoke(unit_id, ordinal, wave_started) for ordinal, unit_id in enumerate(pending)))

    await client.close()
    status = batch_status(plan_path, receipts)
    summary = {
        "batch_id": plan["batch_id"], "units": len(plan["units"]),
        "complete": len(status["complete_unit_ids"]), "pending": len(status["pending_unit_ids"]),
        "attempt_count": status["attempt_count"], "wall_seconds": time.monotonic() - run_started,
        "qpm": args.qpm, "concurrency": args.concurrency, "max_attempts": args.max_attempts,
        "token_totals": dict(token_totals), "repairs": dict(repair_totals),
    }
    write_canonical(run_root / "runner-summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if status["pending_unit_ids"]:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qpm", type=float, default=90.0)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-completion-tokens", type=int, default=6144)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--provider", default="azure-openai")
    parser.add_argument("--api-version", default="2024-02-01")
    args = parser.parse_args()
    if not os.environ.get("AZURE_OPENAI_API_KEY_EVAL"):
        parser.error("set AZURE_OPENAI_API_KEY_EVAL in the environment")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
