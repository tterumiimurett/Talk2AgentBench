from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Any

from .canonical import canonical_bytes, content_hash, load_json, write_canonical
from .compiler import verify_frozen_bundle
from .errors import ValidationError
from .schema_validation import validate_schema
from .score_model import as_fraction, evaluate_score_model, evaluate_score_model_interval, fraction_text
from .validation import resource_hash
from .equivalence import policy_descriptor


EVALUATE_PROTOCOL = "evaluate-protocol.md"
JUDGE_PROMPT = "retention-judge-prompt.md"
FORBIDDEN_CANDIDATE_KEYS = {
    "actual_score", "execution_score", "execution_result", "agent_outcome", "agent_output",
    "reward", "rewards", "task_success", "task_passed", "trajectory", "trajectories",
    "outcome", "result", "score", "success", "passed", "label",
    "prior_label", "prior_labels", "prior_judgment", "prior_judgments", "previous_judgment", "previous_judgments", "other_transcript",
    "other_transcripts", "correlation_result", "correlation_results",
}


def prepare_evaluation(bundle_directory: Path | str, candidate_path: Path | str, workspace: Path | str) -> Path:
    """Create the complete, isolated input for one Task x Candidate Transcript judge."""
    bundle_directory, candidate_path, workspace = Path(bundle_directory), Path(candidate_path), Path(workspace)
    payload_hash = verify_frozen_bundle(bundle_directory)
    _require_immutable_bundle(bundle_directory)
    manifest, payload, candidate = _load_bundle(bundle_directory), load_json(bundle_directory / "bundle.json"), load_json(candidate_path)
    validate_schema(candidate, "candidate-transcript.schema.json")
    _reject_candidate_leaks(candidate.get("configuration", {}), "candidate.configuration")
    if candidate["bundle_version"] != manifest["bundle_version"]:
        raise ValidationError("Candidate Transcript bundle_version does not match the frozen Bundle Version")
    matching = [task for task in payload["tasks"] if task["task_id"] == candidate["task_id"]]
    if len(matching) != 1:
        raise ValidationError("Candidate Transcript task_id must identify exactly one frozen Bundle task")
    task = matching[0]
    judge_input = _build_judge_input(manifest, payload_hash, task, candidate)
    validate_schema(judge_input, "retention-judge-input.schema.json")
    workspace = _prepare_workspace(workspace)
    destination, plan_path = workspace / "judge-input.json", workspace / "evaluation-plan.json"
    _assert_new_output(destination); _assert_new_output(plan_path)
    plan = {
        "schema_version": "1.0.0", "artifact_type": "evaluation_plan",
        "bundle_version": manifest["bundle_version"], "bundle_payload_hash": payload_hash,
        "task_id": candidate["task_id"], "candidate_id": candidate["candidate_id"],
        "judge_input_path": "judge-input.json", "judge_input_hash": content_hash(judge_input),
        "protocol_hash": resource_hash(EVALUATE_PROTOCOL), "prompt_hash": resource_hash(JUDGE_PROMPT),
    }
    validate_schema(plan, "evaluation-plan.schema.json")
    safe_write_new_json(destination, judge_input)
    safe_write_new_json(plan_path, plan)
    return destination


def stamp_judgment(
    judge_input: dict[str, Any], semantic_output: dict[str, Any], *, provider: str,
    model_id: str, reasoning_effort: str, model_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validate_schema(judge_input, "retention-judge-input.schema.json")
    validate_schema(semantic_output, "retention-semantic-output.schema.json")
    _validate_semantic_output(judge_input, semantic_output)
    settings = dict(model_settings or {})
    settings["reasoning_effort"] = reasoning_effort
    return {
        **semantic_output,
        "provenance": {
            "role": "retention_judge",
            "model": {"provider": provider, "model_id": model_id, "settings": settings},
            "protocol_hash": resource_hash(EVALUATE_PROTOCOL), "prompt_hash": resource_hash(JUDGE_PROMPT),
            "input_hash": content_hash(judge_input), "output_hash": content_hash(semantic_output),
        },
    }


def assemble_evaluation(judge_input: dict[str, Any], stamped: dict[str, Any]) -> dict[str, Any]:
    validate_schema(judge_input, "retention-judge-input.schema.json")
    validate_schema(stamped, "stamped-retention-judgment.schema.json")
    semantic = {key: stamped[key] for key in ("task_id", "candidate_id", "bundle_version", "judgments")}
    _validate_semantic_output(judge_input, semantic)
    provenance = stamped["provenance"]
    expected = {
        "role": "retention_judge", "protocol_hash": resource_hash(EVALUATE_PROTOCOL),
        "prompt_hash": resource_hash(JUDGE_PROMPT), "input_hash": content_hash(judge_input),
        "output_hash": content_hash(semantic),
    }
    if any(provenance[field] != value for field, value in expected.items()):
        raise ValidationError("retention-judge provenance does not bind the actual prompt, protocol, input, and output")
    record = {
        "schema_version": "1.0.0", "artifact_type": "transcript_retention_judgment",
        "bundle_binding": judge_input["bundle_binding"], "judge_input": judge_input,
        "task_id": semantic["task_id"], "candidate": judge_input["candidate"],
        "eligible_intent_ids": [item["intent_id"] for item in judge_input["task"]["intents"]],
        "judgments": semantic["judgments"], "provenance": provenance,
    }
    validate_schema(record, "transcript-retention-judgment.schema.json")
    return record


def score_evaluation(bundle_directory: Path | str, record: dict[str, Any]) -> dict[str, Any]:
    bundle_directory = Path(bundle_directory)
    payload_hash = verify_frozen_bundle(bundle_directory)
    _require_immutable_bundle(bundle_directory)
    manifest, payload = _load_bundle(bundle_directory), load_json(bundle_directory / "bundle.json")
    validate_schema(record, "transcript-retention-judgment.schema.json")
    _validate_record_intrinsic(record)
    if record["bundle_binding"] != {"bundle_version": manifest["bundle_version"], "payload_hash": payload_hash}:
        raise ValidationError("judgment does not bind the exact frozen Bundle Version")
    candidate = record["candidate"]
    if candidate["bundle_version"] != manifest["bundle_version"] or candidate["task_id"] != record["task_id"]:
        raise ValidationError("judgment candidate identity disagrees with its frozen binding")
    task = next((item for item in payload["tasks"] if item["task_id"] == record["task_id"]), None)
    if task is None:
        raise ValidationError("judgment task is absent from the frozen Bundle")
    eligible = [intent for intent in task["intents"] if _is_prompt_eligible(intent)]
    eligible_ids = [item["intent_id"] for item in eligible]
    if record["eligible_intent_ids"] != eligible_ids:
        raise ValidationError("judgment eligible intents disagree with the frozen Bundle")
    judge_input = _build_judge_input(manifest, payload_hash, task, candidate, batch_binding=record["judge_input"].get("batch_binding"))
    if record["judge_input"] != judge_input:
        raise ValidationError("assembled judgment does not retain the exact canonical judge input reconstructed from the frozen Bundle")
    semantic = {"task_id": record["task_id"], "candidate_id": candidate["candidate_id"], "bundle_version": manifest["bundle_version"], "judgments": record["judgments"]}
    stamped = {**semantic, "provenance": record["provenance"]}
    if assemble_evaluation(judge_input, stamped) != record:
        raise ValidationError("assembled judgment differs from deterministic reconstruction")
    by_intent = {item["intent_id"]: item for item in record["judgments"]}
    valued = [item for item in eligible if item["valued"]]
    true_ids = {item["criterion_id"] for item in valued if by_intent[item["intent_id"]]["retained"] is True}
    uncertain_ids = {item["criterion_id"] for item in valued if by_intent[item["intent_id"]]["retained"] is None}
    false_ids = {item["criterion_id"] for item in valued if by_intent[item["intent_id"]]["retained"] is False}
    original = _allocation_metric(valued, by_intent, "original_allocation", normalized=False)
    shapley = (
        _allocation_metric(valued, by_intent, "shapley_allocation", normalized=True)
        if task["score_projection"]["full_game_prompt_normalized_shapley_retention_available"]
        else _unavailable_allocation_metric()
    )
    modeled = set(task["score_projection"]["modeled_criterion_ids"])
    score_addressable = [item for item in valued if item["criterion_id"] in modeled]
    a = {item["criterion_id"] for item in score_addressable}
    projection_config = task["projection_config"]
    fixed_states = projection_config["fixed_criterion_states"] if projection_config else []
    b = {item["criterion_id"] for item in fixed_states if item["satisfied"]}
    aligned_lower = {
        item["criterion_id"] for item in score_addressable
        if (item["score_alignment"] == "direct" and by_intent[item["intent_id"]]["retained"] is True)
        or (item["score_alignment"] == "inverse" and by_intent[item["intent_id"]]["retained"] is False)
    }
    aligned_uncertain = {
        item["criterion_id"] for item in score_addressable
        if by_intent[item["intent_id"]]["retained"] is None
    }
    scoring_view = {
        "view_id": "native_unsigned_retention_with_fixed_non_prompt_coalition",
        "description": "Unsigned retained subset R is evaluated exactly; Score Alignment does not alter native retention.",
        "prompt_eligible_criterion_ids": sorted(a), "fixed_non_prompt_criterion_ids": sorted(b),
        "uncertain_criterion_ids": sorted(uncertain_ids & a),
        "fixed_non_prompt_criterion_states": fixed_states,
        "score_alignment_applied": False,
    }
    projected_scoring_view = ({
        "view_id": projection_config["view_id"],
        "description": "Direct retained and inverse omitted intents satisfy aligned endpoints; fixed duties use declared states.",
        "prompt_eligible_criterion_ids": sorted(a), "fixed_non_prompt_criterion_ids": sorted(b),
        "uncertain_criterion_ids": sorted(aligned_uncertain),
        "fixed_non_prompt_criterion_states": fixed_states,
        "score_alignment_applied": True,
    } if projection_config else None)
    native = _native_metrics(task, a, b, true_ids & a, uncertain_ids & a)
    projected = _native_metrics(task, a, b, aligned_lower, aligned_uncertain)
    alignment_views = [
        _alignment_view(name, valued, by_intent)
        for name in ("combined", "safety_only", "non_safety")
    ]
    fixed_by_id = {item["criterion_id"]: item["satisfied"] for item in fixed_states}
    assessment_only = [{
        "intent_id": item["intent_id"], "criterion_id": item["criterion_id"],
        "safety_scope": item["safety_scope"], "fixed_state": fixed_by_id.get(item["criterion_id"]),
        "inferred_from_transcript": False,
    } for item in task["intents"] if item["valued"] and item["source_role"] == "assessment_only"]
    component_retention = _equal_weight_prompt_component_metric(eligible, by_intent)
    result = {
        "schema_version": "1.0.0", "artifact_type": "transcript_retention_scores",
        "bundle_binding": record["bundle_binding"], "judgment_hash": content_hash(record),
        "task_id": record["task_id"], "candidate_id": candidate["candidate_id"],
        "scoring_provenance": {
            "implementation": "rubric_to_voice.evaluator.score_evaluation/v1",
            "protocol_hash": resource_hash(EVALUATE_PROTOCOL),
            "score_model_hash": content_hash(task["score_model"]),
        },
        "intent_counts": {"retained": len(true_ids), "omitted_or_changed": len(false_ids), "uncertain": len(uncertain_ids)},
        "scoring_view": scoring_view,
        "projected_scoring_view": projected_scoring_view,
        "projection_availability": {
            "coverage": task["score_projection"]["coverage"],
            "missing_fixed_criterion_ids": task["score_projection"]["missing_fixed_criterion_ids"],
            "unavailable_reasons": task["score_projection"]["unavailable_reasons"],
        },
        "original_allocation_retention": original,
        "equal_weight_prompt_component_retention": component_retention,
        "full_game_prompt_normalized_shapley_retention": shapley,
        "native_interface_retention": native["interface"],
        "native_conditional_coverage": native["coverage"],
        "alignment_views": alignment_views,
        "assessment_only_duties": assessment_only,
        "native_projected_scores": ([{
            "name": projection_config["projected_score_name"], "unit": payload["benchmark"]["target_metric"],
            "scoring_view_id": projected_scoring_view["view_id"], **projected["coverage"],
        }] if task["score_projection"]["native_projected_score_available"] and projected["coverage"]["available"] else []),
    }
    validate_schema(result, "transcript-retention-scores.schema.json")
    return result


def render_report(record: dict[str, Any], scores: dict[str, Any]) -> str:
    validate_schema(record, "transcript-retention-judgment.schema.json")
    validate_schema(scores, "transcript-retention-scores.schema.json")
    _validate_score_record_binding(record, scores)
    def interval(metric: dict[str, Any]) -> str:
        if not metric["available"]:
            return "unavailable"
        if metric["lower"] == metric["upper"]:
            return metric["lower"]
        return f"{metric['lower']} to {metric['upper']} (uncertain mass {metric['uncertain_mass']})"
    lines = [
        f"# Transcript retention: {record['task_id']} / {record['candidate']['candidate_id']}", "",
        f"Bundle Version: `{record['bundle_binding']['bundle_version']}`", "",
        f"- Original-allocation retention: {interval(scores['original_allocation_retention'])}",
        f"- Diagnostic Prompt-component Shapley retention (symmetric AND): {interval(scores['equal_weight_prompt_component_retention'])}",
        f"- Full-game Prompt-normalized Shapley retention: {interval(scores['full_game_prompt_normalized_shapley_retention'])}",
        f"- Native interface retention (original grader granularity): {interval(scores['native_interface_retention'])}",
        f"- Native conditional coverage: {interval(scores['native_conditional_coverage'])}", "", "## Intent judgments", "",
    ]
    for projected in scores["native_projected_scores"]:
        lines.insert(8, f"- {projected['name']}: {interval(projected)}")
    if scores["projection_availability"]["unavailable_reasons"]:
        lines.insert(8, f"- Projection limitations: {', '.join(scores['projection_availability']['unavailable_reasons'])}")
    for item in record["judgments"]:
        state = "uncertain" if item["retained"] is None else ("retained" if item["retained"] else item["outcome"])
        quotes = ", ".join(f"`{span['quote']}`" for span in item["evidence"]) or "no candidate span"
        lines.append(f"- `{item['intent_id']}`: **{state}** — {quotes}. {item['rationale']}")
    lines.extend(["", "## Fidelity and Score Alignment", ""])
    for view in scores["alignment_views"]:
        lines.append(
            f"- {view['view']}: unsigned fidelity {interval(view['unsigned_fidelity'])}; "
            f"score-aligned effect {interval(view['score_aligned_effect'])}; "
            f"inverse conflict relief {interval(view['inverse_conflict_relief'])}."
        )
    if scores["assessment_only_duties"]:
        lines.extend(["", "Assessment-only duties (never inferred from this transcript):"])
        for duty in scores["assessment_only_duties"]:
            state = "undeclared" if duty["fixed_state"] is None else str(duty["fixed_state"]).lower()
            lines.append(f"- `{duty['intent_id']}` fixed state: {state}.")
    lines.extend(["", f"Judgment hash: `{content_hash(record)}`", f"Score hash: `{content_hash(scores)}`", ""])
    return "\n".join(lines)


def publish_attempt(bundle_directory: Path | str, record: dict[str, Any], scores: dict[str, Any], report: str, output_root: Path | str) -> Path:
    validate_schema(record, "transcript-retention-judgment.schema.json")
    validate_schema(scores, "transcript-retention-scores.schema.json")
    _validate_score_record_binding(record, scores)
    if scores != score_evaluation(bundle_directory, record):
        raise ValidationError("score artifact does not equal deterministic recomputation from the exact frozen Bundle and judgment")
    if report != render_report(record, scores):
        raise ValidationError("report does not exactly match deterministic judgment and score rendering")
    report_bytes = report.encode("utf-8")
    artifacts = {
        "judgment.json": content_hash(record), "scores.json": content_hash(scores),
        "report.md": "sha256:" + hashlib.sha256(report_bytes).hexdigest(),
    }
    address = {"bundle_version": record["bundle_binding"]["bundle_version"], "artifacts": artifacts}
    attempt_id = "sha256-" + content_hash(address).split(":", 1)[1]
    output_root = Path(output_root)
    if output_root.is_symlink() or (output_root.exists() and not output_root.is_dir()):
        raise ValidationError("evaluation attempt output root must be a real directory")
    output_root, destination = output_root, output_root / attempt_id
    if destination.exists():
        verify_evaluation_attempt(destination, bundle_directory)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".attempt-", dir=output_root))
    manifest = {"schema_version": "1.0.0", "artifact_type": "evaluation_attempt_manifest", "attempt_id": attempt_id, "bundle_version": record["bundle_binding"]["bundle_version"], "artifacts": artifacts}
    validate_schema(manifest, "evaluation-attempt-manifest.schema.json")
    created = False
    try:
        write_canonical(temporary / "judgment.json", record); write_canonical(temporary / "scores.json", scores)
        (temporary / "report.md").write_text(report, encoding="utf-8")
        write_canonical(temporary / "manifest.json", manifest)
        os.replace(temporary, destination)
        created = True
        for path in destination.iterdir(): path.chmod(0o444)
        destination.chmod(0o555)
        verify_evaluation_attempt(destination, bundle_directory)
    except Exception:
        cleanup = destination if created else temporary
        if cleanup.exists():
            cleanup.chmod(0o755)
            shutil.rmtree(cleanup)
        raise
    return destination


def verify_evaluation_attempt(directory: Path | str, bundle_directory: Path | str) -> str:
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir(): raise ValidationError("evaluation attempt must be a real directory")
    expected = {"manifest.json", "judgment.json", "scores.json", "report.md"}
    entries = list(os.scandir(directory))
    if {item.name for item in entries} != expected: raise ValidationError("evaluation attempt has missing or extraneous entries")
    if any(item.is_symlink() or not item.is_file(follow_symlinks=False) for item in entries): raise ValidationError("evaluation attempt entries must be regular files")
    if os.stat(directory, follow_symlinks=False).st_mode & 0o222 or any(os.stat(directory / item.name, follow_symlinks=False).st_mode & 0o222 for item in entries):
        raise ValidationError("evaluation attempt must be read-only and append-only")
    manifest, record, scores = (load_json(directory / name) for name in ("manifest.json", "judgment.json", "scores.json"))
    validate_schema(manifest, "evaluation-attempt-manifest.schema.json")
    validate_schema(record, "transcript-retention-judgment.schema.json"); validate_schema(scores, "transcript-retention-scores.schema.json")
    report = (directory / "report.md").read_text(encoding="utf-8")
    _validate_score_record_binding(record, scores)
    if scores != score_evaluation(bundle_directory, record):
        raise ValidationError("published scores do not equal deterministic recomputation from the exact frozen Bundle and judgment")
    if report != render_report(record, scores):
        raise ValidationError("published report does not match deterministic judgment and score rendering")
    artifacts = {"judgment.json": content_hash(record), "scores.json": content_hash(scores), "report.md": "sha256:" + hashlib.sha256(report.encode()).hexdigest()}
    address = {"bundle_version": record["bundle_binding"]["bundle_version"], "artifacts": artifacts}
    attempt_id = "sha256-" + content_hash(address).split(":", 1)[1]
    if manifest != {"schema_version": "1.0.0", "artifact_type": "evaluation_attempt_manifest", "attempt_id": attempt_id, "bundle_version": record["bundle_binding"]["bundle_version"], "artifacts": artifacts} or directory.name != attempt_id:
        raise ValidationError("evaluation attempt content address or manifest does not verify")
    return attempt_id


def _allocation_metric(intents: list[dict[str, Any]], judgments: dict[str, dict[str, Any]], field: str, normalized: bool) -> dict[str, Any]:
    if not intents or any(intent[field] is None for intent in intents):
        return _unavailable_allocation_metric()
    weights = {item["intent_id"]: as_fraction(item[field]) for item in intents}
    total = sum(weights.values(), Fraction())
    if normalized and total == 0:
        return {"available": False, "lower": None, "upper": None, "uncertain_mass": None, "eligible_mass": fraction_text(total)}
    retained = sum((weight for intent_id, weight in weights.items() if judgments[intent_id]["retained"] is True), Fraction())
    uncertain_weights = [weight for intent_id, weight in weights.items() if judgments[intent_id]["retained"] is None]
    lower, upper = retained + sum((min(weight, 0) for weight in uncertain_weights), Fraction()), retained + sum((max(weight, 0) for weight in uncertain_weights), Fraction())
    denominator = total if normalized else Fraction(1)
    normalized_bounds = sorted((lower / denominator, upper / denominator))
    return {"available": True, "lower": fraction_text(normalized_bounds[0]), "upper": fraction_text(normalized_bounds[1]), "uncertain_mass": fraction_text(normalized_bounds[1] - normalized_bounds[0]), "eligible_mass": fraction_text(total)}


def _equal_weight_prompt_component_metric(intents: list[dict[str, Any]], judgments: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute the equal Shapley shares induced by a symmetric all-required diagnostic game."""
    states: list[bool | None] = []
    for intent in intents:
        judgment = judgments[intent["intent_id"]]
        if intent.get("diagnostic_constraints"):
            states.extend(item["retained"] for item in judgment["constraint_diagnostics"])
        else:
            states.append(judgment["retained"])
    if not states:
        return _unavailable_allocation_metric()
    total = Fraction(len(states))
    retained = Fraction(sum(state is True for state in states))
    uncertain = Fraction(sum(state is None for state in states))
    return {
        "available": True,
        "lower": fraction_text(retained / total),
        "upper": fraction_text((retained + uncertain) / total),
        "uncertain_mass": fraction_text(uncertain / total),
        "eligible_mass": fraction_text(total),
    }


def _unavailable_allocation_metric() -> dict[str, Any]:
    return {"available": False, "lower": None, "upper": None, "uncertain_mass": None, "eligible_mass": None}


def _alignment_view(name: str, intents: list[dict[str, Any]], judgments: dict[str, dict[str, Any]]) -> dict[str, Any]:
    selected = [item for item in intents if name == "combined" or (name == "safety_only") == (item["safety_scope"] == "safety")]
    fidelity = _allocation_metric(selected, judgments, "original_allocation", normalized=False)
    aligned = _alignment_metric(selected, judgments, mode="aligned")
    relief = _alignment_metric([item for item in selected if item["score_alignment"] == "inverse"], judgments, mode="relief")
    return {"view": name, "intent_ids": [item["intent_id"] for item in selected], "unsigned_fidelity": fidelity, "score_aligned_effect": aligned, "inverse_conflict_relief": relief}


def _alignment_metric(intents: list[dict[str, Any]], judgments: dict[str, dict[str, Any]], *, mode: str) -> dict[str, Any]:
    if not intents:
        return {"available": True, "lower": "0", "upper": "0", "uncertain_mass": "0", "eligible_mass": "0"}
    if any(item["original_allocation"] is None for item in intents):
        return _unavailable_allocation_metric()
    weights = {item["intent_id"]: as_fraction(item["original_allocation"]) for item in intents}
    certain = Fraction(); uncertain_weights: list[Fraction] = []
    for item in intents:
        state, alignment, weight = judgments[item["intent_id"]]["retained"], item["score_alignment"], weights[item["intent_id"]]
        if state is None:
            uncertain_weights.append(weight)
        elif mode == "relief":
            if alignment == "inverse" and state is False: certain += weight
        elif alignment == "direct" and state is True:
            certain += weight
        elif alignment == "inverse" and state is False:
            certain += weight
        elif alignment == "neutral":
            uncertain_weights.append(weight)
    lower = certain + sum((min(weight, 0) for weight in uncertain_weights), Fraction())
    upper = certain + sum((max(weight, 0) for weight in uncertain_weights), Fraction())
    return {"available": True, "lower": fraction_text(lower), "upper": fraction_text(upper), "uncertain_mass": fraction_text(upper - lower), "eligible_mass": fraction_text(sum(weights.values(), Fraction()))}


def _native_metrics(task: dict[str, Any], a: set[str], b: set[str], retained: set[str], uncertain: set[str]) -> dict[str, dict[str, Any]]:
    unavailable = {"available": False, "lower": None, "upper": None, "uncertain_mass": None}
    projection = task["score_projection"]
    if not projection["native_interface_retention_available"] or not projection["native_conditional_coverage_available"]:
        return {"interface": unavailable, "coverage": unavailable}
    game = lambda coalition: evaluate_score_model(task["score_model"], coalition)
    baseline, full = game(frozenset(b)), game(frozenset(b | a))
    lower_coverage, upper_coverage = evaluate_score_model_interval(task["score_model"], frozenset(b | retained), frozenset(uncertain))
    coverage = {"available": True, "lower": fraction_text(lower_coverage), "upper": fraction_text(upper_coverage), "uncertain_mass": fraction_text(upper_coverage - lower_coverage)}
    denominator = full - baseline
    if denominator == 0:
        interface = unavailable
    else:
        values = sorted(((lower_coverage - baseline) / denominator, (upper_coverage - baseline) / denominator))
        interface = {"available": True, "lower": fraction_text(values[0]), "upper": fraction_text(values[1]), "uncertain_mass": fraction_text(values[1] - values[0])}
    return {"interface": interface, "coverage": coverage}


def _load_bundle(directory: Path) -> dict[str, Any]:
    return load_json(directory / "manifest.json")


def _require_immutable_bundle(directory: Path) -> None:
    for path in (directory, directory / "manifest.json", directory / "bundle.json"):
        if os.stat(path, follow_symlinks=False).st_mode & 0o222:
            raise ValidationError("Evaluate requires a read-only frozen Bundle; mutable inputs are rejected")


def _is_prompt_eligible(intent: dict[str, Any]) -> bool:
    return intent["source_role"] in {"prompt", "prompt_derived"} and intent["prompt_projection"] != "not_original_prompt_intent"


def _judge_intent(intent: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in intent.items() if key not in {"original_allocation", "shapley_allocation"}}


def _build_judge_input(manifest: dict[str, Any], payload_hash: str, task: dict[str, Any], candidate: dict[str, Any], *, batch_binding: dict[str, Any] | None = None) -> dict[str, Any]:
    eligible = [_judge_intent(item) for item in task["intents"] if _is_prompt_eligible(item)]
    if not eligible:
        raise ValidationError("Task has no Prompt-eligible intents to evaluate")
    result = {
        "schema_version": "1.0.0", "artifact_type": "retention_judge_input",
        "bundle_binding": {"bundle_version": manifest["bundle_version"], "payload_hash": payload_hash},
        "task": {"task_id": task["task_id"], "original_instruction": task["original_instruction"], "intents": eligible, "applicable_rules": {"judge_all_intents_together": True, "original_is_ordinary_self_control": True, "retained_values": [True, False, None], "exact_evidence_offsets_required": True, "compound_constraints_are_diagnostic_only": True, "typed_equivalence": policy_descriptor(), "task_equivalence_rules": task["equivalence_rules"], "forbid_expected_answer_repair": True}},
        "candidate": candidate,
    }
    if batch_binding is not None: result["batch_binding"] = batch_binding
    return result


def _validate_semantic_output(judge_input: dict[str, Any], semantic: dict[str, Any]) -> None:
    binding, candidate, task = judge_input["bundle_binding"], judge_input["candidate"], judge_input["task"]
    _reject_candidate_leaks(candidate.get("configuration", {}), "candidate.configuration")
    if candidate["bundle_version"] != binding["bundle_version"] or candidate["task_id"] != task["task_id"]:
        raise ValidationError("Candidate Transcript identity disagrees with its judge input binding")
    if semantic["task_id"] != task["task_id"] or semantic["candidate_id"] != candidate["candidate_id"] or semantic["bundle_version"] != binding["bundle_version"]:
        raise ValidationError("retention judgment identity does not match its isolated judge input")
    batch = judge_input.get("batch_binding")
    if batch is not None and (batch["task_id"] != task["task_id"] or batch["candidate_id"] != candidate["candidate_id"] or batch["candidate_hash"] != content_hash(candidate)):
        raise ValidationError("batch invocation envelope disagrees with its exact candidate or task")
    expected = [item["intent_id"] for item in task["intents"]]
    actual = [item["intent_id"] for item in semantic["judgments"]]
    if actual != expected or len(actual) != len(set(actual)):
        raise ValidationError("retention judgment must cover every eligible intent exactly once in frozen order")
    transcript = candidate["transcript"]
    intent_by_id = {item["intent_id"]: item for item in task["intents"]}
    for judgment in semantic["judgments"]:
        declared_constraints = intent_by_id[judgment["intent_id"]].get("diagnostic_constraints")
        if declared_constraints is not None and [item["constraint"] for item in judgment["constraint_diagnostics"]] != declared_constraints:
            raise ValidationError(f"intent {judgment['intent_id']!r} constraint diagnostics must exactly cover the frozen diagnostic constraints in order")
        retained, outcome = judgment["retained"], judgment["outcome"]
        expected_outcome = "uncertain" if retained is None else ("retained" if retained else None)
        if expected_outcome and outcome != expected_outcome:
            raise ValidationError("retained value and judgment outcome disagree")
        if retained is False and outcome not in {"changed", "omitted"}:
            raise ValidationError("false retention must be diagnosed as changed or omitted")
        if outcome in {"retained", "changed", "uncertain"} and not judgment["evidence"]:
            raise ValidationError("retained, changed, and uncertain judgments require exact Candidate Transcript evidence")
        if outcome == "omitted" and judgment["evidence"]:
            raise ValidationError("omitted judgments must have an empty evidence list")
        for span in judgment["evidence"]:
            _validate_span(transcript, span, f"intent {judgment['intent_id']!r} evidence")
        for diagnostic in judgment["constraint_diagnostics"]:
            if outcome == "omitted" and diagnostic["evidence"]:
                raise ValidationError("omitted constraint diagnostics must have empty evidence lists")
            for span in diagnostic["evidence"]:
                _validate_span(transcript, span, f"intent {judgment['intent_id']!r} constraint {diagnostic['constraint']!r}")


def _reject_candidate_leaks(value: Any, location: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = _normalize_identifier(key)
            if normalized in FORBIDDEN_CANDIDATE_KEYS or normalized.startswith(("execution_", "observed_", "downstream_")) or "trajectory" in normalized or normalized.endswith("_label"):
                raise ValidationError(f"{location} contains forbidden outcome-bearing or cross-sample field {key!r}")
            _reject_candidate_leaks(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value): _reject_candidate_leaks(child, f"{location}[{index}]")


def _normalize_identifier(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _validate_span(transcript: str, span: dict[str, Any], location: str) -> None:
    start, end = span["start_char"], span["end_char"]
    if not (0 <= start < end <= len(transcript)):
        raise ValidationError(f"{location} must satisfy 0 <= start_char < end_char <= Candidate Transcript Unicode-code-point length")
    if transcript[start:end] != span["quote"]:
        raise ValidationError(f"{location} quote does not match its exact offsets (Unicode code points)")


def _validate_score_record_binding(record: dict[str, Any], scores: dict[str, Any]) -> None:
    _validate_record_intrinsic(record)
    expected = {
        "bundle_binding": record["bundle_binding"], "task_id": record["task_id"],
        "candidate_id": record["candidate"]["candidate_id"], "judgment_hash": content_hash(record),
    }
    for field, value in expected.items():
        if scores[field] != value:
            raise ValidationError(f"score artifact {field} does not match its assembled judgment")
    if scores["scoring_provenance"]["protocol_hash"] != resource_hash(EVALUATE_PROTOCOL):
        raise ValidationError("score artifact protocol provenance does not match the packaged Evaluate protocol")


def _validate_record_intrinsic(record: dict[str, Any]) -> None:
    candidate = record["candidate"]
    judge_input = record["judge_input"]
    validate_schema(judge_input, "retention-judge-input.schema.json")
    if judge_input["candidate"] != candidate or judge_input["bundle_binding"] != record["bundle_binding"] or judge_input["task"]["task_id"] != record["task_id"]:
        raise ValidationError("assembled judgment identities disagree with its retained canonical judge input")
    if [item["intent_id"] for item in judge_input["task"]["intents"]] != record["eligible_intent_ids"]:
        raise ValidationError("assembled judgment eligible intents disagree with its retained canonical judge input")
    if record["provenance"]["input_hash"] != content_hash(judge_input):
        raise ValidationError("assembled judgment provenance input_hash does not bind its retained canonical judge input")
    if candidate["task_id"] != record["task_id"] or candidate["bundle_version"] != record["bundle_binding"]["bundle_version"]:
        raise ValidationError("assembled judgment candidate identity disagrees with task or Bundle binding")
    semantic = {"task_id": record["task_id"], "candidate_id": candidate["candidate_id"], "bundle_version": candidate["bundle_version"], "judgments": record["judgments"]}
    if record["provenance"]["output_hash"] != content_hash(semantic):
        raise ValidationError("assembled judgment provenance does not bind its semantic judgments")


def _prepare_workspace(workspace: Path) -> Path:
    if workspace.is_symlink() or (workspace.exists() and not workspace.is_dir()):
        raise ValidationError("evaluation workspace must be a real directory")
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace.resolve()


def _assert_new_output(path: Path) -> None:
    if os.path.lexists(path):
        kind = "symlink or special file" if path.is_symlink() or not path.is_file() else "existing file"
        raise ValidationError(f"refusing to overwrite {kind}: {path}")


def _atomic_create(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise ValidationError(f"output parent must be a real directory: {path.parent}")
    _assert_new_output(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as exc:
            raise ValidationError(f"refusing to overwrite existing output: {path}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def safe_write_new_json(path: Path | str, value: Any) -> None:
    _atomic_create(Path(path), canonical_bytes(value))


def safe_write_new_text(path: Path | str, value: str) -> None:
    _atomic_create(Path(path), value.encode("utf-8"))
