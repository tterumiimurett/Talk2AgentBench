from __future__ import annotations

import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from .canonical import content_hash, file_hash, load_json
from .errors import ValidationError
from .schema_validation import validate_schema
from .score_model import as_fraction, evaluate_score_model, referenced_criteria
from .equivalence import validate_equivalence_rule

INFORMATION_TYPES = {"task_object_conditions", "task_goal", "delivery_specification", "behavior_constraint"}
SOURCE_ROLES = {"prompt", "prompt_derived", "assessment_only", "expected_behavior"}
ALIGNMENTS = {"direct", "inverse", "neutral"}
PROMPT_PROJECTIONS = {"direct_requirement", "direct_context", "material_or_goal_projection", "not_original_prompt_intent"}
RESOURCE_DIR = Path(__file__).with_name("resources")
ROLE_RESOURCES = {
    "compiler": ("compile-protocol.md", "compiler-prompt.md"),
    "reviewer": ("compile-protocol.md", "reviewer-prompt.md"),
    "adjudicator": ("compile-protocol.md", "adjudicator-prompt.md"),
}
ADAPTER_IDENTITY_FIELDS = ("name", "version", "revision", "content_hash", "uri")


def precheck_compile_sources(manifest_path: Path | str) -> dict[str, Any]:
    """Report every source defect discoverable before Compile role dispatch."""
    manifest_path = Path(manifest_path)
    issues: list[dict[str, str]] = []

    def add(code: str, location: str, message: str, required_action: str) -> None:
        issues.append({
            "code": code,
            "location": location,
            "message": message,
            "required_action": required_action,
        })

    def report(task_count: int = 0, tasks_ready: int = 0) -> dict[str, Any]:
        value = {
            "schema_version": "1.0.0",
            "artifact_type": "compile_precheck_report",
            "manifest_path": str(manifest_path),
            "ready": not issues,
            "task_count": task_count,
            "tasks_ready": tasks_ready,
            "issues": issues,
        }
        validate_schema(value, "compile-precheck-report.schema.json")
        return value

    if not manifest_path.exists():
        add(
            "manifest_missing",
            "manifest",
            f"Benchmark Manifest does not exist: {manifest_path}",
            "Create a Benchmark Adapter output with benchmark identity and target metric, plus one hash-bound Task Bundle and task-local Bias availability artifact per task.",
        )
        return report()
    if not manifest_path.is_file():
        add("manifest_not_file", "manifest", f"Benchmark Manifest is not a regular file: {manifest_path}", "Provide a regular JSON Benchmark Manifest file.")
        return report()
    try:
        manifest = load_json(manifest_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
        add("manifest_unreadable", "manifest", str(exc), "Repair the Benchmark Manifest so it is readable JSON.")
        return report()
    try:
        reject_outcome_data(manifest, "manifest")
        validate_schema(manifest, "benchmark-manifest.schema.json")
        _validate_manifest_semantics(manifest)
    except ValidationError as exc:
        add("manifest_invalid", "manifest", str(exc), "Repair the Benchmark Manifest schema or semantics before compilation.")
        return report()

    base = manifest_path.parent
    tasks_ready = 0
    for index, task_ref in enumerate(manifest["tasks"]):
        task_id = task_ref["task_id"]
        location = f"manifest.tasks[{index}]({task_id})"
        task_issue_count = len(issues)
        loaded: dict[str, dict[str, Any]] = {}
        for kind, path_field, hash_field, schema_name, missing_code in (
            ("Task Bundle", "task_bundle_path", "task_bundle_hash", "task-bundle.schema.json", "task_bundle_missing"),
            ("Bias List", "bias_list_path", "bias_list_hash", "bias-list.schema.json", "bias_list_missing"),
        ):
            path = (base / task_ref[path_field]).resolve()
            artifact_location = f"{location}.{path_field}"
            if not path.is_file():
                action = "Export an outcome-free, schema-valid Task Bundle from the Benchmark Adapter." if kind == "Task Bundle" else "Provide a task-local Bias availability artifact; use availability=unavailable with no inferred terms when no list exists."
                add(missing_code, artifact_location, f"{kind} does not exist: {path}", action)
                continue
            try:
                actual_hash = file_hash(path)
            except OSError as exc:
                add(f"{missing_code.removesuffix('_missing')}_unreadable", artifact_location, str(exc), f"Make the {kind} readable.")
                continue
            if actual_hash != task_ref[hash_field]:
                add(
                    f"{missing_code.removesuffix('_missing')}_hash_mismatch",
                    artifact_location,
                    f"declared {task_ref[hash_field]}, found {actual_hash}",
                    f"Regenerate the Benchmark Manifest hash after freezing the {kind}.",
                )
            try:
                value = load_json(path)
                reject_outcome_data(value, f"{kind.lower().replace(' ', '_')}[{task_id}]")
                validate_schema(value, schema_name)
                if kind == "Task Bundle":
                    _validate_task_bundle(value, task_id)
                else:
                    _validate_bias_list(value, task_id)
                loaded[kind] = value
            except (OSError, UnicodeError, json.JSONDecodeError, ValidationError) as exc:
                add(
                    f"{missing_code.removesuffix('_missing')}_invalid",
                    artifact_location,
                    str(exc),
                    f"Repair the {kind} JSON, schema, or task identity.",
                )
        if len(issues) == task_issue_count and set(loaded) == {"Task Bundle", "Bias List"}:
            tasks_ready += 1
    return report(len(manifest["tasks"]), tasks_ready)


def load_compile_sources(manifest_path: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    manifest_path = Path(manifest_path)
    manifest = load_json(manifest_path)
    reject_outcome_data(manifest, "manifest")
    validate_schema(manifest, "benchmark-manifest.schema.json")
    _validate_manifest_semantics(manifest)
    base = manifest_path.parent
    bundles: list[dict[str, Any]] = []
    biases: dict[str, dict[str, Any]] = {}
    for index, task_ref in enumerate(manifest["tasks"]):
        task_id = task_ref["task_id"]
        bundle_path = (base / task_ref["task_bundle_path"]).resolve()
        bias_path = (base / task_ref["bias_list_path"]).resolve()
        if file_hash(bundle_path) != task_ref["task_bundle_hash"]:
            raise ValidationError(f"manifest.tasks[{index}] Task Bundle hash mismatch")
        if file_hash(bias_path) != task_ref["bias_list_hash"]:
            raise ValidationError(f"manifest.tasks[{index}] Bias List hash mismatch")
        bundle, bias = load_json(bundle_path), load_json(bias_path)
        reject_outcome_data(bundle, f"task_bundle[{task_id}]")
        reject_outcome_data(bias, f"bias_list[{task_id}]")
        validate_schema(bundle, "task-bundle.schema.json")
        validate_schema(bias, "bias-list.schema.json")
        _validate_task_bundle(bundle, task_id)
        _validate_bias_list(bias, task_id)
        bundles.append(bundle)
        biases[task_id] = bias
    return manifest, bundles, biases


def validate_compile_inputs(
    manifest_path: Path | str,
    annotations_path: Path | str,
    review_path: Path | str,
    adjudication_path: Path | str,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest, bundles, biases = load_compile_sources(manifest_path)
    annotations, reviews, adjudication = (load_json(Path(path)) for path in (annotations_path, review_path, adjudication_path))
    for value, name, schema in (
        (annotations, "compiler_output", "compiled-annotations.schema.json"),
        (reviews, "review_issues", "review-issues.schema.json"),
        (adjudication, "adjudication_receipt", "adjudication-receipt.schema.json"),
    ):
        reject_outcome_data(value, name)
        validate_schema(value, schema)
    annotations_by_task = _unique_map(annotations["tasks"], "task_id", "compiler_output.tasks")
    reviews_by_task = _unique_map(reviews["tasks"], "task_id", "review_issues.tasks")
    adjudication_by_task = _unique_map(adjudication["tasks"], "task_id", "adjudication_receipt.tasks")
    expected = {item["task_id"] for item in manifest["tasks"]}
    for name, mapping in (("compiler output", annotations_by_task), ("review issues", reviews_by_task), ("adjudication receipt", adjudication_by_task)):
        if set(mapping) != expected:
            raise ValidationError(f"{name} task IDs must exactly match the Benchmark Manifest")
    for bundle in bundles:
        task_id = bundle["task_id"]
        annotation = annotations_by_task[task_id]
        review = reviews_by_task[task_id]
        receipt = adjudication_by_task[task_id]
        _validate_task_annotations(bundle, biases[task_id], annotation)
        _validate_review(bundle, biases[task_id], annotation, review)
        _validate_adjudication(annotation, review, receipt)
        compiler_input = build_compiler_input(manifest, bundle, biases[task_id])
        _validate_provenance(annotation["provenance"], "compiler", compiler_input, {"valued_intents": annotation["valued_intents"], "unvalued_intents": annotation["unvalued_intents"]})
        reviewer_input = {**compiler_input, "compiler_output": annotation}
        _validate_provenance(review["provenance"], "reviewer", reviewer_input, {"issues": review["issues"]})
        adjudicator_input = {**compiler_input, "compiler_output": annotation, "review_issues": review}
        _validate_provenance(receipt["provenance"], "adjudicator", adjudicator_input, {"decisions": receipt["decisions"]})
    return manifest, bundles, biases, annotations, reviews, adjudication


def reject_outcome_data(value: Any, location: str = "input") -> None:
    stack = [(value, location, 0)]
    while stack:
        current, current_location, depth = stack.pop()
        if depth > 256:
            raise ValidationError(f"{current_location} exceeds supported nesting depth")
        if isinstance(current, dict):
            for key, child in current.items():
                normalized = re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z])([A-Z])", r"\1_\2", key)).casefold().strip("_")
                forbidden = (
                    normalized.startswith(("candidate_", "observed_", "downstream_"))
                    or "transcript" in normalized or "trajectory" in normalized
                    or normalized in {"reward", "rewards", "task_success", "agent_outcome", "agent_output", "actual_score", "execution_score", "execution_result", "success_rate", "task_passed"}
                )
                if forbidden:
                    raise ValidationError(f"{current_location} contains forbidden outcome-bearing Compile field {key!r}")
                stack.append((child, f"{current_location}.{key}", depth + 1))
        elif isinstance(current, list):
            stack.extend((child, f"{current_location}[{index}]", depth + 1) for index, child in enumerate(current))


def resource_hash(filename: str) -> str:
    path = RESOURCE_DIR / filename
    if not path.is_file():
        raise ValidationError(f"missing packaged protocol resource {filename!r}")
    return file_hash(path)


def build_compiler_input(manifest: dict[str, Any], bundle: dict[str, Any], bias: dict[str, Any]) -> dict[str, Any]:
    task_ref = next(item for item in manifest["tasks"] if item["task_id"] == bundle["task_id"])
    return {
        "benchmark_context": {
            "benchmark_id": manifest["benchmark_id"],
            "benchmark_release": manifest["benchmark_release"],
            "target_metric": manifest["target_metric"],
            "adapter": static_adapter_identity(manifest),
            "manifest_hash": content_hash(manifest),
            "task_ref": task_ref,
        },
        "task_bundle": bundle,
        "bias_list": bias,
    }


def static_adapter_identity(manifest: dict[str, Any]) -> dict[str, Any]:
    """Project a validated manifest onto the closed, outcome-free adapter identity."""
    adapter = manifest.get("adapter", {})
    return {field: adapter[field] for field in ADAPTER_IDENTITY_FIELDS if field in adapter}


def validate_task_annotations(bundle: dict[str, Any], bias: dict[str, Any], annotations: dict[str, Any]) -> None:
    _validate_task_annotations(bundle, bias, annotations)


def validate_review_records(
    bundle: dict[str, Any],
    bias: dict[str, Any],
    annotations: dict[str, Any],
    review: dict[str, Any],
    receipt: dict[str, Any],
) -> None:
    """Validate non-mutating review operations and their adjudication coverage."""
    _validate_review(bundle, bias, annotations, review)
    _validate_adjudication(annotations, review, receipt)


def _validate_provenance(provenance: dict[str, Any], role: str, input_value: Any, output_value: Any) -> None:
    if provenance["role"] != role:
        raise ValidationError(f"expected {role!r} provenance role")
    protocol_name, prompt_name = ROLE_RESOURCES[role]
    expected = {
        "protocol_hash": resource_hash(protocol_name),
        "prompt_hash": resource_hash(prompt_name),
        "input_hash": content_hash(input_value),
        "output_hash": content_hash(output_value),
    }
    for field, expected_hash in expected.items():
        if provenance[field] != expected_hash:
            raise ValidationError(f"{role} provenance {field} does not match referenced content")


def _validate_manifest_semantics(manifest: dict[str, Any]) -> None:
    _unique_map(manifest["tasks"], "task_id", "manifest.tasks")


def _validate_task_bundle(bundle: dict[str, Any], expected_task_id: str) -> None:
    if bundle["task_id"] != expected_task_id:
        raise ValidationError(f"Task Bundle identity mismatch for {expected_task_id!r}")
    evidence_ids = set(_unique_map(bundle["evidence"], "evidence_id", f"task_bundle[{expected_task_id}].evidence"))
    material_map = _unique_map(bundle.get("materials", []), "evidence_id", f"task_bundle[{expected_task_id}].materials")
    if evidence_ids & set(material_map):
        raise ValidationError("Task Bundle evidence and material IDs must be globally unique")
    evidence_ids.update(material_map)
    criteria = bundle["scoring_criteria"]
    criterion_by_id = _unique_map(criteria, "criterion_id", "scoring_criteria")
    material_ids = set(material_map)
    original_allocations = []
    for criterion_id, criterion in criterion_by_id.items():
        if not set(criterion["evidence_refs"]) <= evidence_ids:
            raise ValidationError(f"criterion[{criterion_id}] has unknown evidence refs")
        if "original_allocation" in criterion:
            original_allocations.append(as_fraction(criterion["original_allocation"], f"criterion[{criterion_id}].original_allocation"))
        if criterion.get("material_derived") and not (set(criterion["evidence_refs"]) & material_ids):
            raise ValidationError(f"material-derived criterion[{criterion_id}] must reference declared task material")
        if criterion.get("criterion_type") == "continuous_endpoint" and as_fraction(criterion["endpoints"]["satisfied"]) == as_fraction(criterion["endpoints"]["unsatisfied"]):
            raise ValidationError(f"continuous criterion[{criterion_id}] must declare distinct endpoint values")
    rules = bundle.get("equivalence_rules", [])
    _unique_map(rules, "rule_id", "equivalence_rules")
    for rule in rules:
        validate_equivalence_rule(rule)
        if not set(rule["evidence_refs"]) <= evidence_ids:
            raise ValidationError(f"equivalence rule {rule['rule_id']!r} has unknown evidence refs")
        if rule["expected"] == rule["accepted"]:
            raise ValidationError(f"equivalence rule {rule['rule_id']!r} must declare a real task-specific exception")
    projection = bundle.get("projection_config")
    if projection:
        states = _unique_map(projection["fixed_criterion_states"], "criterion_id", "projection_config.fixed_criterion_states")
        if not set(states) <= set(criterion_by_id):
            raise ValidationError("projection_config names unknown fixed criteria")
    model = bundle["score_model"]
    evaluate_score_model(model, frozenset())
    model_refs = referenced_criteria(model)
    unknown = model_refs - set(criterion_by_id)
    if unknown:
        raise ValidationError(f"score model references unknown criteria: {sorted(unknown)}")
    missing = set(criterion_by_id) - model_refs
    affected: set[str] = set()
    for index, item in enumerate(bundle["unresolved_scoring_logic"]):
        if not set(item["evidence_refs"]) <= evidence_ids:
            raise ValidationError(f"unresolved_scoring_logic[{index}] has unknown evidence refs")
        ids = set(item["affected_criterion_ids"])
        if not ids <= set(criterion_by_id):
            raise ValidationError(f"unresolved_scoring_logic[{index}] names unknown affected criteria")
        affected.update(ids)
    if missing != affected:
        raise ValidationError("criteria absent from the score model must exactly equal unresolved affected_criterion_ids")
    _validate_model_endpoints(model, criterion_by_id)
    if original_allocations and len(original_allocations) != len(criteria):
        raise ValidationError("original allocations must be supplied for every Scoring Criterion or omitted for all")
    if original_allocations and not affected:
        game_delta = evaluate_score_model(model, frozenset(criterion_by_id)) - evaluate_score_model(model, frozenset())
        if sum(original_allocations, Fraction()) != game_delta:
            raise ValidationError("original allocations do not sum to the declared full-minus-empty score")


def _validate_bias_list(bias: dict[str, Any], task_id: str) -> None:
    if bias["task_id"] != task_id:
        raise ValidationError(f"Bias List identity mismatch for {task_id!r}")
    availability = bias.get("availability", "available")
    if availability == "unavailable" and bias["terms"]:
        raise ValidationError("an unavailable Bias List must not contain inferred terms")


def _validate_task_annotations(bundle: dict[str, Any], bias: dict[str, Any], annotations: dict[str, Any]) -> None:
    task_id = bundle["task_id"]
    valued, unvalued = annotations["valued_intents"], annotations["unvalued_intents"]
    by_criterion = _unique_map(valued, "criterion_id", f"annotations[{task_id}].valued_intents")
    criterion_ids = {item["criterion_id"] for item in bundle["scoring_criteria"]}
    if set(by_criterion) != criterion_ids:
        raise ValidationError(f"task {task_id!r} must have exactly one valued intent per Scoring Criterion")
    intent_ids = [item["intent_id"] for item in valued + unvalued]
    if len(intent_ids) != len(set(intent_ids)):
        raise ValidationError(f"task {task_id!r} intent IDs must be unique")
    evidence_ids = {item["evidence_id"] for item in bundle["evidence"] + bundle.get("materials", [])}
    terms = set(bias["terms"])
    for intent in valued + unvalued:
        is_valued = intent in valued
        if "original_allocation" in intent or "shapley_allocation" in intent:
            raise ValidationError("compiler-stage intents cannot supply deterministic allocations")
        if intent["valued"] is not is_valued:
            raise ValidationError(f"intent {intent['intent_id']!r} has inconsistent valued flag")
        if intent["source_role"] in {"prompt", "prompt_derived"} and not intent.get("prompt_quote"):
            raise ValidationError(f"intent {intent['intent_id']!r} requires an Original Prompt quote")
        if not set(intent["evidence_refs"]) <= evidence_ids:
            raise ValidationError(f"intent {intent['intent_id']!r} has unknown evidence refs")
        matched = intent["matched_bias_terms"]
        if not set(matched) <= terms:
            raise ValidationError(f"intent {intent['intent_id']!r} matched terms must be exact Bias List members")
        if bias.get("availability", "available") == "unavailable":
            if intent["bias_relevant"] is not None or matched:
                raise ValidationError(f"intent {intent['intent_id']!r} Bias relevance must be unassessable when the Bias List is unavailable")
        elif intent["bias_relevant"] != bool(matched):
            raise ValidationError(f"intent {intent['intent_id']!r} Bias relevance and matched terms are inconsistent")
        if not is_valued and "criterion_id" in intent:
            raise ValidationError(f"unvalued intent {intent['intent_id']!r} cannot name a Scoring Criterion")
        if intent["source_role"] == "assessment_only" and intent["prompt_projection"] != "not_original_prompt_intent":
            raise ValidationError(f"assessment-only intent {intent['intent_id']!r} cannot be Prompt eligible")


def _validate_review(bundle: dict[str, Any], bias: dict[str, Any], annotation: dict[str, Any], review: dict[str, Any]) -> None:
    evidence_ids = {item["evidence_id"] for item in bundle["evidence"] + bundle.get("materials", [])}
    intents = {item["intent_id"]: item for item in annotation["valued_intents"] + annotation["unvalued_intents"]}
    issue_ids = set()
    for issue in review["issues"]:
        if issue["issue_id"] in issue_ids:
            raise ValidationError("Review Issue IDs must be unique within a task")
        issue_ids.add(issue["issue_id"])
        if not 0 <= issue["confidence"] <= 1:
            raise ValidationError("Review Issue confidence must be in [0, 1]")
        if not set(issue["evidence_refs"]) <= evidence_ids:
            raise ValidationError(f"Review Issue {issue['issue_id']!r} has unknown evidence refs")
        operation, target, proposed = issue["operation"], issue["target_intent_id"], issue["proposed_intent"]
        if operation == "replace_intent" and (target not in intents or proposed is None or proposed["intent_id"] != target):
            raise ValidationError("replace_intent must target an existing intent and preserve its ID")
        if operation == "replace_intent" and (proposed["valued"] != intents[target]["valued"] or proposed.get("criterion_id") != intents[target].get("criterion_id")):
            raise ValidationError("replace_intent must preserve valuation and Scoring Criterion identity")
        if operation == "add_unvalued_intent" and (target is not None or proposed is None or proposed["valued"] is not False):
            raise ValidationError("add_unvalued_intent must propose an unvalued intent without a target")
        if operation == "remove_unvalued_intent" and (target not in intents or intents[target]["valued"] is not False or proposed is not None):
            raise ValidationError("remove_unvalued_intent must target an existing unvalued intent")
        if proposed is not None:
            if "original_allocation" in proposed or "shapley_allocation" in proposed:
                raise ValidationError("Review Issues cannot propose deterministic allocations")
            if not set(proposed["evidence_refs"]) <= evidence_ids:
                raise ValidationError("Review Issue proposed intent has unknown evidence refs")
            if not set(proposed["matched_bias_terms"]) <= set(bias["terms"]):
                raise ValidationError("Review Issue proposed intent uses terms outside the Bias List")
            if bias.get("availability", "available") == "unavailable":
                if proposed["bias_relevant"] is not None or proposed["matched_bias_terms"]:
                    raise ValidationError("Review Issue proposed intent must leave Bias relevance unassessable")
            elif proposed["bias_relevant"] != bool(proposed["matched_bias_terms"]):
                raise ValidationError("Review Issue proposed intent has inconsistent Bias relevance")


def _validate_adjudication(annotation: dict[str, Any], review: dict[str, Any], receipt: dict[str, Any]) -> None:
    issue_ids = {item["issue_id"] for item in review["issues"]}
    decision_ids = [item["issue_id"] for item in receipt["decisions"]]
    if len(decision_ids) != len(set(decision_ids)) or set(decision_ids) != issue_ids:
        raise ValidationError("Adjudication Receipt must decide every Review Issue exactly once")


def _unique_map(items: list[Any], key: str, location: str) -> dict[str, Any]:
    values = [item[key] for item in items]
    duplicates = [value for value, count in Counter(values).items() if count > 1]
    if duplicates:
        raise ValidationError(f"{location} has duplicate {key}: {duplicates}")
    return dict(zip(values, items))


def _validate_model_endpoints(node: Any, criteria: dict[str, dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if node.get("op") == "criterion":
            criterion_id, declared = node["criterion_id"], criteria[node["criterion_id"]]["endpoints"]
            if any(as_fraction(node[endpoint]) != as_fraction(declared[endpoint]) for endpoint in ("unsatisfied", "satisfied")):
                raise ValidationError(f"score-model endpoints disagree with criterion[{criterion_id}].endpoints")
        for child in node.values():
            _validate_model_endpoints(child, criteria)
    elif isinstance(node, list):
        for child in node:
            _validate_model_endpoints(child, criteria)
