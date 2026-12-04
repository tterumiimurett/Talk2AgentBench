from __future__ import annotations

import csv
import hashlib
import io
import os
import shutil
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from .canonical import canonical_bytes, content_hash, file_hash, load_json, write_canonical
from .compiler import verify_frozen_bundle
from .errors import ValidationError
from .evaluator import (
    EVALUATE_PROTOCOL, JUDGE_PROMPT, _build_judge_input, _is_prompt_eligible,
    score_evaluation, verify_evaluation_attempt,
)
from .score_model import as_fraction, fraction_text
from .schema_validation import validate_schema
from .validation import resource_hash


INFORMATION_TYPES = (
    "task_object_conditions", "task_goal", "delivery_specification", "behavior_constraint",
)
VIEWS = ("combined", "safety_only", "non_safety")
BATCH_PROTOCOL = "batch-evaluate-protocol.md"
MAX_BATCH_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_CANDIDATE_BYTES = 8 * 1024 * 1024
MAX_BATCH_UNITS = 10000
MAX_ATTEMPTS_PER_UNIT = 100


def prepare_batch(bundle_directory: Path | str, manifest_path: Path | str, workspace: Path | str, *, max_concurrency: int | None = None) -> Path:
    """Prepare a rectangular, isolated Task x Candidate batch without invoking a model."""
    bundle_directory, manifest_path, workspace = Path(bundle_directory), Path(manifest_path), Path(workspace)
    payload_hash = verify_frozen_bundle(bundle_directory)
    bundle_manifest, payload = load_json(bundle_directory / "manifest.json"), load_json(bundle_directory / "bundle.json")
    manifest, candidates = _load_closed_manifest(manifest_path)
    if max_concurrency is not None and max_concurrency != manifest["max_concurrency"]:
        raise ValidationError("max_concurrency must come from and match the closed batch manifest")
    specification = _derive_batch_spec(bundle_manifest, payload, payload_hash, manifest, candidates)
    if workspace.is_symlink() or workspace.exists():
        raise ValidationError("batch workspace must be a new path")
    workspace.mkdir(parents=True)
    try:
        source = workspace / "source"; source.mkdir()
        write_canonical(source / "batch-manifest.json", manifest)
        copied: set[str] = set()
        for data in candidates.values():
            if data["relative_path"] in copied: continue
            destination = source / data["relative_path"]; destination.parent.mkdir(parents=True, exist_ok=True)
            write_canonical(destination, data["candidate"]); copied.add(data["relative_path"])
        for unit, judge_input in specification["unit_inputs"]:
            unit_dir = workspace / "units" / unit["unit_id"]; unit_dir.mkdir(parents=True)
            write_canonical(unit_dir / "judge-input.json", judge_input); _make_read_only(unit_dir / "judge-input.json")
        for path in source.rglob("*"):
            if path.is_file(): _make_read_only(path)
        for path in sorted((item for item in source.rglob("*") if item.is_dir()), key=lambda item: len(item.parts), reverse=True): path.chmod(0o555)
        source.chmod(0o555)
        plan = {
            "schema_version": "1.0.0", "artifact_type": "evaluation_batch_plan", "batch_id": specification["batch_id"],
            "bundle_version": manifest["bundle_version"], "bundle_payload_hash": payload_hash,
            "source_manifest_path": "source/batch-manifest.json", "source_manifest_hash": content_hash(manifest), "max_concurrency": manifest["max_concurrency"],
            "protocol_hash": resource_hash(EVALUATE_PROTOCOL), "batch_protocol_hash": resource_hash(BATCH_PROTOCOL), "prompt_hash": resource_hash(JUDGE_PROMPT),
            "configurations": specification["configurations"], "units": [unit for unit, _ in specification["unit_inputs"]],
        }
        validate_schema(plan, "batch-plan.schema.json")
        write_canonical(workspace / "batch-plan.json", plan)
        _make_read_only(workspace / "batch-plan.json")
        return workspace / "batch-plan.json"
    except Exception:
        shutil.rmtree(workspace, ignore_errors=True)
        raise


def verify_batch_plan(plan_path: Path | str, bundle_directory: Path | str) -> dict[str, Any]:
    plan_path, bundle_directory = Path(plan_path), Path(bundle_directory)
    plan = load_json(plan_path); validate_schema(plan, "batch-plan.schema.json")
    payload_hash = verify_frozen_bundle(bundle_directory)
    bundle_manifest = load_json(bundle_directory / "manifest.json")
    if (plan["bundle_version"], plan["bundle_payload_hash"]) != (bundle_manifest["bundle_version"], payload_hash):
        raise ValidationError("batch plan does not bind the exact frozen Bundle")
    source_manifest_path = _contained_path(plan_path.parent, plan["source_manifest_path"])
    manifest, candidates = _load_closed_manifest(source_manifest_path, require_closed_inventory=True)
    if content_hash(manifest) != plan["source_manifest_hash"]:
        raise ValidationError("closed batch manifest hash does not match the plan")
    payload = load_json(bundle_directory / "bundle.json")
    specification = _derive_batch_spec(bundle_manifest, payload, payload_hash, manifest, candidates)
    expected_plan = {"schema_version": "1.0.0", "artifact_type": "evaluation_batch_plan", "batch_id": specification["batch_id"], "bundle_version": manifest["bundle_version"], "bundle_payload_hash": payload_hash, "source_manifest_path": "source/batch-manifest.json", "source_manifest_hash": content_hash(manifest), "max_concurrency": manifest["max_concurrency"], "protocol_hash": resource_hash(EVALUATE_PROTOCOL), "batch_protocol_hash": resource_hash(BATCH_PROTOCOL), "prompt_hash": resource_hash(JUDGE_PROMPT), "configurations": specification["configurations"], "units": [unit for unit, _ in specification["unit_inputs"]]}
    if plan != expected_plan:
        raise ValidationError("batch plan differs from deterministic reconstruction of its closed manifest")
    for unit, expected_input in specification["unit_inputs"]:
        judge_path = _contained_path(plan_path.parent, unit["judge_input_path"])
        if {entry.name for entry in judge_path.parent.iterdir()} != {"judge-input.json"}:
            raise ValidationError("isolated batch unit directory must contain only judge-input.json")
        judge_input = load_json(judge_path); validate_schema(judge_input, "retention-judge-input.schema.json")
        if content_hash(judge_input) != unit["judge_input_hash"]:
            raise ValidationError("batch judge input hash mismatch")
        if judge_input != expected_input:
            raise ValidationError("batch judge input differs from closed-manifest and Bundle reconstruction")
    return plan


def record_batch_attempt(plan_path: Path | str, receipts_root: Path | str, unit_id: str, *, status: str, evaluation_attempt_id: str | None = None, failure_code: str | None = None, failure_message: str | None = None, bundle_directory: Path | str | None = None, attempts_root: Path | str | None = None, verified_plan: dict[str, Any] | None = None, known_attempt_ids: set[str] | None = None) -> Path:
    """Append a success or failure receipt. Model inference is deliberately outside this function."""
    plan = load_json(plan_path); validate_schema(plan, "batch-plan.schema.json")
    unit = next((item for item in plan["units"] if item["unit_id"] == unit_id), None)
    if unit is None: raise ValidationError("unknown batch unit_id")
    if status not in {"succeeded", "failed"}: raise ValidationError("attempt status must be succeeded or failed")
    if status == "succeeded":
        if not evaluation_attempt_id or failure_code or failure_message:
            raise ValidationError("successful receipt requires evaluation_attempt_id and cannot include failure fields")
        if bundle_directory is None or attempts_root is None:
            raise ValidationError("successful receipt requires Bundle and attempts roots for exact verification")
        if verified_plan is None:
            plan = verify_batch_plan(plan_path, bundle_directory)
        elif verified_plan != plan:
            raise ValidationError("preverified batch plan does not match the exact plan artifact")
        unit = next(item for item in plan["units"] if item["unit_id"] == unit_id)
        attempt_dir = Path(attempts_root) / evaluation_attempt_id
        if verify_evaluation_attempt(attempt_dir, bundle_directory) != evaluation_attempt_id:
            raise ValidationError("successful receipt evaluation attempt ID does not verify")
        record = load_json(attempt_dir / "judgment.json")
        judge_path = _contained_path(Path(plan_path).parent, unit["judge_input_path"])
        if record["judge_input"] != load_json(judge_path) or content_hash(record["judge_input"]) != unit["judge_input_hash"]:
            raise ValidationError("successful receipt attempt does not bind the exact batch unit input")
        failure = None
    else:
        if evaluation_attempt_id or not failure_code or not failure_message:
            raise ValidationError("failed receipt requires a failure code and message")
        failure = {"code": failure_code, "message": failure_message}
    root = Path(receipts_root)
    if root.is_symlink() or (root.exists() and not root.is_dir()): raise ValidationError("receipts root must be a real directory")
    unit_root = root / unit_id; unit_root.mkdir(parents=True, exist_ok=True)
    if unit_root.is_symlink() or not unit_root.is_dir(): raise ValidationError("unit receipt root must be a real directory")
    existing = _load_receipts(root, plan, unit_id=unit_id)
    number = 1 + max((item["attempt_number"] for item in existing), default=0)
    if number > MAX_ATTEMPTS_PER_UNIT: raise ValidationError("batch unit exceeds the 100-attempt history ceiling")
    if evaluation_attempt_id is not None:
        if known_attempt_ids is None:
            all_receipts = _load_receipts(root, plan)
            reused = [item for item in all_receipts if item["evaluation_attempt_id"] == evaluation_attempt_id and item["unit_id"] != unit_id]
            if reused: raise ValidationError("one evaluation attempt cannot be reused across batch units")
        elif evaluation_attempt_id in known_attempt_ids:
            raise ValidationError("one evaluation attempt cannot be reused across batch units")
    body = {"batch_id": plan["batch_id"], "unit_id": unit_id, "configuration_id": unit["configuration_id"], "task_id": unit["task_id"], "candidate_id": unit["candidate_id"], "candidate_hash": unit["candidate_hash"], "invocation_binding_hash": unit["invocation_binding_hash"], "attempt_number": number, "status": status, "judge_input_hash": unit["judge_input_hash"], "evaluation_attempt_id": evaluation_attempt_id, "failure": failure}
    receipt_id = "sha256-" + content_hash(body).split(":", 1)[1]
    receipt = {"schema_version": "1.0.0", "artifact_type": "batch_attempt_receipt", "receipt_id": receipt_id, **body}
    validate_schema(receipt, "batch-attempt-receipt.schema.json")
    destination = unit_root / f"attempt-{number:06d}-{receipt_id}"
    if destination.exists(): raise ValidationError("attempt receipt destination already exists")
    temporary = Path(tempfile.mkdtemp(prefix=".receipt-", dir=unit_root))
    try:
        write_canonical(temporary / "receipt.json", receipt); os.replace(temporary, destination)
        _make_read_only(destination / "receipt.json"); destination.chmod(0o555)
        if evaluation_attempt_id is not None and known_attempt_ids is not None:
            known_attempt_ids.add(evaluation_attempt_id)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True); raise
    return destination


def batch_status(plan_path: Path | str, receipts_root: Path | str) -> dict[str, Any]:
    plan = load_json(plan_path); validate_schema(plan, "batch-plan.schema.json")
    receipts = _load_receipts(Path(receipts_root), plan)
    by_unit: dict[str, list[dict[str, Any]]] = {u["unit_id"]: [] for u in plan["units"]}
    for receipt in receipts: by_unit[receipt["unit_id"]].append(receipt)
    complete, pending = [], []
    for unit in plan["units"]:
        successes = [r for r in by_unit[unit["unit_id"]] if r["status"] == "succeeded"]
        if len(successes) > 1: raise ValidationError("batch unit has duplicate successful attempts")
        target = complete if successes else pending; target.append(unit["unit_id"])
    return {"batch_id": plan["batch_id"], "complete_unit_ids": complete, "pending_unit_ids": pending, "attempt_count": len(receipts)}


def aggregate_batch(bundle_directory: Path | str, plan_path: Path | str, receipts_root: Path | str, attempts_root: Path | str, output_root: Path | str) -> list[Path]:
    plan = verify_batch_plan(plan_path, bundle_directory)
    verified = _verified_successes(Path(bundle_directory), Path(plan_path), Path(receipts_root), Path(attempts_root), plan)
    output_root = Path(output_root)
    if output_root.is_symlink() or (output_root.exists() and not output_root.is_dir()): raise ValidationError("batch output root must be a real directory")
    output_root.mkdir(parents=True, exist_ok=True)
    payload = load_json(Path(bundle_directory) / "bundle.json")
    task_by_id = {task["task_id"]: task for task in payload["tasks"]}
    destinations = []
    for configuration in plan["configurations"]:
        configuration_id = configuration["configuration_id"]
        items = [item for item in verified if item["unit"]["configuration_id"] == configuration_id]
        diagnosis = _configuration_diagnosis(plan, configuration_id, items, task_by_id)
        validate_schema(diagnosis, "batch-diagnosis.schema.json")
        csv_text = _diagnosis_csv(diagnosis); markdown = _diagnosis_markdown(diagnosis, configuration["label"])
        artifacts = {"diagnosis.json": content_hash(diagnosis), "diagnosis.csv": _text_hash(csv_text), "diagnosis.md": _text_hash(markdown)}
        address = {"batch_id": plan["batch_id"], "configuration_id": configuration_id, "artifacts": artifacts}
        result_id = "sha256-" + content_hash(address).split(":", 1)[1]
        manifest = {"schema_version": "1.0.0", "artifact_type": "batch_configuration_output", "result_id": result_id, **address}
        validate_schema(manifest, "batch-output-manifest.schema.json")
        destination = output_root / configuration_id / result_id
        if destination.exists():
            verify_batch_output(destination, bundle_directory, plan_path, receipts_root, attempts_root, verified_plan=plan, verified_successes=verified)
            destinations.append(destination); continue
        configuration_root = output_root / configuration_id; configuration_root.mkdir(exist_ok=True)
        if configuration_root.is_symlink() or not configuration_root.is_dir(): raise ValidationError("configuration output root must be a real directory")
        temporary = Path(tempfile.mkdtemp(prefix=".aggregate-", dir=configuration_root))
        try:
            write_canonical(temporary / "diagnosis.json", diagnosis)
            (temporary / "diagnosis.csv").write_text(csv_text, encoding="utf-8")
            (temporary / "diagnosis.md").write_text(markdown, encoding="utf-8")
            write_canonical(temporary / "manifest.json", manifest); os.replace(temporary, destination)
            for path in destination.iterdir(): _make_read_only(path)
            destination.chmod(0o555)
            verify_batch_output(destination, bundle_directory, plan_path, receipts_root, attempts_root, verified_plan=plan, verified_successes=verified)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True); raise
        destinations.append(destination)
    return destinations


def verify_batch_output(directory: Path | str, bundle_directory: Path | str, plan_path: Path | str, receipts_root: Path | str, attempts_root: Path | str, *, verified_plan: dict[str, Any] | None = None, verified_successes: list[dict[str, Any]] | None = None) -> str:
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir(): raise ValidationError("batch output must be a real directory")
    expected = {"manifest.json", "diagnosis.json", "diagnosis.csv", "diagnosis.md"}
    entries = list(os.scandir(directory))
    if {entry.name for entry in entries} != expected or any(entry.is_symlink() or not entry.is_file(follow_symlinks=False) for entry in entries):
        raise ValidationError("batch output has missing, extraneous, or non-regular entries")
    if os.stat(directory, follow_symlinks=False).st_mode & 0o222 or any(os.stat(directory / entry.name, follow_symlinks=False).st_mode & 0o222 for entry in entries):
        raise ValidationError("batch output must be read-only and append-only")
    manifest, diagnosis = load_json(directory / "manifest.json"), load_json(directory / "diagnosis.json")
    validate_schema(manifest, "batch-output-manifest.schema.json")
    validate_schema(diagnosis, "batch-diagnosis.schema.json")
    plan = verify_batch_plan(plan_path, bundle_directory) if verified_plan is None else verified_plan
    if verified_plan is not None and verified_plan != load_json(plan_path):
        raise ValidationError("preverified batch plan does not match the exact plan artifact")
    verified = _verified_successes(Path(bundle_directory), Path(plan_path), Path(receipts_root), Path(attempts_root), plan) if verified_successes is None else verified_successes
    payload = load_json(Path(bundle_directory) / "bundle.json"); task_by_id = {t["task_id"]: t for t in payload["tasks"]}
    configuration_id = diagnosis["configuration_id"]
    rebuilt = _configuration_diagnosis(plan, configuration_id, [x for x in verified if x["unit"]["configuration_id"] == configuration_id], task_by_id)
    if diagnosis != rebuilt: raise ValidationError("batch diagnosis differs from deterministic reconstruction")
    csv_text, markdown = (directory / "diagnosis.csv").read_text(), (directory / "diagnosis.md").read_text()
    label = next((c["label"] for c in plan["configurations"] if c["configuration_id"] == configuration_id), None)
    if csv_text != _diagnosis_csv(diagnosis) or markdown != _diagnosis_markdown(diagnosis, label):
        raise ValidationError("batch CSV or Markdown differs from deterministic rendering")
    artifacts = {"diagnosis.json": content_hash(diagnosis), "diagnosis.csv": _text_hash(csv_text), "diagnosis.md": _text_hash(markdown)}
    address = {"batch_id": plan["batch_id"], "configuration_id": configuration_id, "artifacts": artifacts}
    result_id = "sha256-" + content_hash(address).split(":", 1)[1]
    expected_manifest = {"schema_version": "1.0.0", "artifact_type": "batch_configuration_output", "result_id": result_id, **address}
    if manifest != expected_manifest or directory.name != result_id: raise ValidationError("batch output outer content address does not verify")
    return result_id


def _verified_successes(bundle: Path, plan_path: Path, receipts_root: Path, attempts_root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    receipts = _load_receipts(receipts_root, plan); by_unit = {unit["unit_id"]: [] for unit in plan["units"]}
    for receipt in receipts: by_unit[receipt["unit_id"]].append(receipt)
    result = []; used_attempts: set[str] = set()
    for unit in plan["units"]:
        successes = [r for r in by_unit[unit["unit_id"]] if r["status"] == "succeeded"]
        if len(successes) != 1:
            raise ValidationError(f"batch is incomplete or has duplicate successes for unit {unit['unit_id']}")
        receipt = successes[0]; attempt_dir = attempts_root / receipt["evaluation_attempt_id"]
        if receipt["evaluation_attempt_id"] in used_attempts: raise ValidationError("one evaluation attempt cannot be reused across batch units")
        used_attempts.add(receipt["evaluation_attempt_id"])
        attempt_id = verify_evaluation_attempt(attempt_dir, bundle)
        if attempt_id != receipt["evaluation_attempt_id"]: raise ValidationError("success receipt attempt binding mismatch")
        record, published_scores = load_json(attempt_dir / "judgment.json"), load_json(attempt_dir / "scores.json")
        scores = score_evaluation(bundle, record)
        if scores != published_scores: raise ValidationError("batch unit score differs from deterministic Bundle recomputation")
        judge_path = _contained_path(plan_path.parent, unit["judge_input_path"])
        if record["judge_input"] != load_json(judge_path) or content_hash(record["judge_input"]) != receipt["judge_input_hash"]:
            raise ValidationError("success result does not bind the exact isolated batch unit input")
        result.append({"unit": unit, "receipt": receipt, "record": record, "scores": scores})
    return result


def _configuration_diagnosis(plan: dict[str, Any], configuration_id: str, items: list[dict[str, Any]], task_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not items: raise ValidationError("configuration has no verified units")
    unit_bindings = []
    for item in items:
        unit_bindings.append({"unit_id": item["unit"]["unit_id"], "attempt_number": item["receipt"]["attempt_number"], "receipt_id": item["receipt"]["receipt_id"], "evaluation_attempt_id": item["receipt"]["evaluation_attempt_id"], "judgment_hash": content_hash(item["record"]), "score_hash": content_hash(item["scores"])})
    unit_bindings.sort(key=lambda x: x["unit_id"])
    views = [_view_diagnosis(name, items, task_by_id) for name in VIEWS]
    all_judgments = []
    for item in items:
        by_id = {j["intent_id"]: j for j in item["record"]["judgments"]}
        for intent in task_by_id[item["unit"]["task_id"]]["intents"]:
            if intent["valued"] and _is_prompt_eligible(intent): all_judgments.append((intent, by_id[intent["intent_id"]]))
    micro = {"role": "criterion_micro_diagnostic_only", "criterion_count": len(all_judgments), "retained_count": sum(j["retained"] is True for _, j in all_judgments), "lost_count": sum(j["retained"] is False for _, j in all_judgments), "uncertain_count": sum(j["retained"] is None for _, j in all_judgments)}
    return {"schema_version": "1.0.0", "artifact_type": "configuration_voice_diagnosis", "batch_id": plan["batch_id"], "bundle_binding": {"bundle_version": plan["bundle_version"], "payload_hash": plan["bundle_payload_hash"]}, "configuration_id": configuration_id, "unit_bindings": unit_bindings, "views": views, "criterion_micro_diagnostic": micro}


def _view_diagnosis(view: str, items: list[dict[str, Any]], task_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    task_rows = []
    selected_by_item = []
    for item in items:
        task = task_by_id[item["unit"]["task_id"]]; by_id = {j["intent_id"]: j for j in item["record"]["judgments"]}
        selected = [intent for intent in task["intents"] if intent["valued"] and _is_prompt_eligible(intent) and (view == "combined" or (view == "safety_only") == (intent["safety_scope"] == "safety"))]
        if selected: selected_by_item.append((item, by_id, selected))
    use_original_allocation = all(
        intent["original_allocation"] is not None
        for _, _, selected in selected_by_item
        for intent in selected
    )
    allocation_metric = ("task_macro_original_allocation_retention" if use_original_allocation
                         else "task_macro_equal_weight_prompt_component_retention")
    for item, by_id, selected in selected_by_item:
        # A benchmark can expose its native nonlinear score model without an
        # additive original allocation. In that case use the symmetric/equal
        # Shapley diagnostic for intentions, never as the benchmark's natural score.
        if use_original_allocation:
            weights = [as_fraction(intent["original_allocation"]) for intent in selected]
        else:
            weights = [Fraction(1) for _ in selected]
        if any(w < 0 for w in weights) or sum(weights, Fraction()) <= 0: raise ValidationError("batch task normalization requires non-negative original allocations with positive selected mass")
        total = sum(weights, Fraction())
        rows = [(intent, by_id[intent["intent_id"]], weight / total) for intent, weight in zip(selected, weights)]
        task_rows.append((item["unit"]["task_id"], rows))
    n = len(task_rows)
    def classify(predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        count = 0; attention = lost = uncertain = retained = Fraction()
        for _, rows in task_rows:
            for intent, judgment, normalized in rows:
                if predicate(intent):
                    count += 1; share = normalized / n; attention += share
                    if judgment["retained"] is True: retained += share
                    elif judgment["retained"] is False: lost += share
                    else: uncertain += share
        within_lower = lost / attention if attention else Fraction()
        within_upper = (lost + uncertain) / attention if attention else Fraction()
        return {"denominator_intents": count, "denominator_task_normalized_mass": fraction_text(attention), "attention_share": fraction_text(attention), "within_class_loss": _interval(lost / attention if attention else Fraction(), within_upper, uncertain / attention if attention else Fraction()), "total_score_contribution": _interval(lost, lost + uncertain, uncertain), "value_lost": _interval(lost, lost + uncertain, uncertain), "uncertain_value": fraction_text(uncertain)}
    primary = classify(lambda _: True)
    information = [{"information_type": kind, **classify(lambda i, kind=kind: i["information_type"] == kind)} for kind in INFORMATION_TYPES]
    bias = [{"bias_relevant": flag, **classify(lambda i, flag=flag: i["bias_relevant"] is flag)} for flag in (True, False)]
    intersections = [{"information_type": kind, "bias_relevant": flag, **classify(lambda i, kind=kind, flag=flag: i["information_type"] == kind and i["bias_relevant"] is flag)} for kind in INFORMATION_TYPES for flag in (True, False)]
    bias_count, total_count = bias[0]["denominator_intents"], sum(x["denominator_intents"] for x in bias)
    saturation = Fraction(bias_count, total_count) if total_count else Fraction()
    total_mass = Fraction(1) if n else Fraction()
    loss = primary["value_lost"]
    alignment = [_macro_alignment_metric(items, view, name) for name in ("unsigned_fidelity", "score_aligned_effect", "inverse_conflict_relief")]
    primary_metric_name = allocation_metric.removeprefix("task_macro_")
    canonical = [{
        "metric": primary_metric_name,
        "within_task_normalized": True,
        "available_task_denominator": n,
        "unavailable_task_count": 0,
        "lower": fraction_text(total_mass - as_fraction(loss["upper"])),
        "upper": fraction_text(total_mass - as_fraction(loss["lower"])),
        "uncertain_mass": primary["uncertain_value"],
    }]
    if view == "combined":
        for name in ("original_allocation_retention", "equal_weight_prompt_component_retention", "full_game_prompt_normalized_shapley_retention", "native_interface_retention"):
            if name != primary_metric_name:
                canonical.append(_macro_score_metric(items, name))
    return {"view": view, "task_denominator": n, "primary": {"metric": allocation_metric, "lower": fraction_text(total_mass - as_fraction(loss["upper"])), "upper": fraction_text(total_mass - as_fraction(loss["lower"])), "uncertain_mass": primary["uncertain_value"]}, "canonical_metric_summaries": canonical, "alignment_summaries": alignment, "information_types": information, "bias_relevance": bias, "information_type_by_bias": intersections, "bias_saturation": fraction_text(saturation), "saturation_warning": saturation >= Fraction(4, 5), "interpretation_guardrail": "Bias relevance is descriptive and does not establish that Bias relevance caused transcript loss."}


def _macro_alignment_metric(items: list[dict[str, Any]], view: str, field: str, *, output_name: str | None = None) -> dict[str, Any]:
    values = []
    for item in items:
        source = next(value for value in item["scores"]["alignment_views"] if value["view"] == view)[field]
        if not source["available"] or as_fraction(source["eligible_mass"]) <= 0: continue
        denominator = as_fraction(source["eligible_mass"])
        values.append((as_fraction(source["lower"]) / denominator, as_fraction(source["upper"]) / denominator, as_fraction(source["uncertain_mass"]) / denominator))
    return _macro_metric(output_name or field, values, len(items))


def _macro_score_metric(items: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = []
    for item in items:
        source = item["scores"].get(field)
        if source and source["available"]: values.append((as_fraction(source["lower"]), as_fraction(source["upper"]), as_fraction(source["uncertain_mass"])))
    return _macro_metric(field, values, len(items))


def _macro_metric(name: str, values: list[tuple[Fraction, Fraction, Fraction]], total_tasks: int) -> dict[str, Any]:
    if not values:
        return {"metric": name, "within_task_normalized": True, "available_task_denominator": 0, "unavailable_task_count": total_tasks, "lower": None, "upper": None, "uncertain_mass": None}
    denominator = len(values)
    return {"metric": name, "within_task_normalized": True, "available_task_denominator": denominator, "unavailable_task_count": total_tasks - denominator, "lower": fraction_text(sum((x[0] for x in values), Fraction()) / denominator), "upper": fraction_text(sum((x[1] for x in values), Fraction()) / denominator), "uncertain_mass": fraction_text(sum((x[2] for x in values), Fraction()) / denominator)}


def _interval(lower: Fraction, upper: Fraction, uncertain: Fraction) -> dict[str, str]:
    return {"lower": fraction_text(lower), "upper": fraction_text(upper), "uncertain_mass": fraction_text(uncertain)}


def _diagnosis_csv(diagnosis: dict[str, Any]) -> str:
    stream = io.StringIO(newline=""); writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["configuration_id", "view", "dimension", "class", "bias_relevant", "denominator_intents", "denominator_task_normalized_mass", "attention_share", "within_class_loss_lower", "within_class_loss_upper", "total_score_contribution_lower", "total_score_contribution_upper", "value_lost_lower", "value_lost_upper", "uncertain_value"])
    for view in diagnosis["views"]:
        groups = [("information_type", x["information_type"], "", x) for x in view["information_types"]] + [("bias_relevance", "bias_relevant" if x["bias_relevant"] else "non_bias", str(x["bias_relevant"]).lower(), x) for x in view["bias_relevance"]] + [("information_type_by_bias", x["information_type"], str(x["bias_relevant"]).lower(), x) for x in view["information_type_by_bias"]]
        for dimension, label, flag, row in groups:
            writer.writerow([diagnosis["configuration_id"], view["view"], dimension, label, flag, row["denominator_intents"], row["denominator_task_normalized_mass"], row["attention_share"], row["within_class_loss"]["lower"], row["within_class_loss"]["upper"], row["total_score_contribution"]["lower"], row["total_score_contribution"]["upper"], row["value_lost"]["lower"], row["value_lost"]["upper"], row["uncertain_value"]])
    return stream.getvalue()


def _diagnosis_markdown(diagnosis: dict[str, Any], label: str) -> str:
    lines = [f"# Voice Interface diagnosis: {_markdown_text(label)}", "", f"Configuration: `{diagnosis['configuration_id']}`", f"Batch: `{diagnosis['batch_id']}`", ""]
    for view in diagnosis["views"]:
        primary = view["primary"]; value = primary["lower"] if primary["lower"] == primary["upper"] else f"{primary['lower']}–{primary['upper']}"
        primary_label = "original-allocation" if primary["metric"] == "task_macro_original_allocation_retention" else "equal-weight intention diagnostic"
        lines.extend([f"## {view['view'].replace('_', ' ').title()}", "", f"Task-macro {primary_label} retention: **{value}** across {view['task_denominator']} tasks (uncertain mass {primary['uncertain_mass']}).", "", "| Information type | Intents | Attention Share | Within-Class Loss | Total-Score Contribution | Value Lost | Uncertain |", "|---|---:|---:|---:|---:|---:|---:|"])
        for row in view["information_types"]:
            loss = row["within_class_loss"]; lost = row["value_lost"]
            contribution = row["total_score_contribution"]
            lines.append(f"| {row['information_type']} | {row['denominator_intents']} | {row['attention_share']} | {loss['lower']}–{loss['upper']} | {contribution['lower']}–{contribution['upper']} | {lost['lower']}–{lost['upper']} | {row['uncertain_value']} |")
        lines.extend(["", "Information Type × Bias relevance (denominator; value lost):", "", "| Information type | Bias-relevant | Non-Bias |", "|---|---:|---:|"])
        cells = {(row["information_type"], row["bias_relevant"]): row for row in view["information_type_by_bias"]}
        for kind in INFORMATION_TYPES:
            rendered = []
            for flag in (True, False):
                row = cells[(kind, flag)]; lost = row["value_lost"]
                rendered.append(f"{row['denominator_intents']}; {lost['lower']}–{lost['upper']}")
            lines.append(f"| {kind} | {rendered[0]} | {rendered[1]} |")
        warning = " **Saturation warning:** at least 4/5 of valued intents are Bias-relevant." if view["saturation_warning"] else ""
        lines.extend(["", "Canonical task-macro metrics:"])
        for metric in view["canonical_metric_summaries"]:
            rendered = "unavailable" if metric["lower"] is None else (metric["lower"] if metric["lower"] == metric["upper"] else f"{metric['lower']}–{metric['upper']}")
            lines.append(f"- `{metric['metric']}`: {rendered} ({metric['available_task_denominator']} available tasks).")
        lines.append("Unsigned fidelity and Score Alignment remain separate:")
        for metric in view["alignment_summaries"]:
            rendered = "unavailable" if metric["lower"] is None else (metric["lower"] if metric["lower"] == metric["upper"] else f"{metric['lower']}–{metric['upper']}")
            lines.append(f"- `{metric['metric']}`: {rendered}.")
        lines.extend(["", f"Bias-relevant saturation: {view['bias_saturation']}.{warning}", view["interpretation_guardrail"], ""])
    lines.extend(["Criterion counts are diagnostic only; primary summaries normalize within each task before macro-averaging tasks.", ""])
    return "\n".join(lines)


def _load_receipts(root: Path, plan: dict[str, Any], unit_id: str | None = None) -> list[dict[str, Any]]:
    if not root.exists(): return []
    if root.is_symlink() or not root.is_dir(): raise ValidationError("receipts root must be a real directory")
    known = {u["unit_id"]: u for u in plan["units"]}; receipts = []
    roots = [root / unit_id] if unit_id else sorted((p for p in root.iterdir()), key=lambda p: p.name)
    for unit_root in roots:
        if not unit_root.exists(): continue
        if unit_root.is_symlink() or not unit_root.is_dir() or unit_root.name not in known: raise ValidationError("receipts contain an unknown or unsafe unit directory")
        seen_numbers = set()
        for directory in sorted(unit_root.iterdir(), key=lambda p: p.name):
            if directory.is_symlink() or not directory.is_dir() or {p.name for p in directory.iterdir()} != {"receipt.json"}: raise ValidationError("receipt directory is malformed")
            if os.stat(directory, follow_symlinks=False).st_mode & 0o222 or os.stat(directory / "receipt.json", follow_symlinks=False).st_mode & 0o222:
                raise ValidationError("attempt receipt must be read-only and append-only")
            receipt = load_json(directory / "receipt.json"); validate_schema(receipt, "batch-attempt-receipt.schema.json")
            if (receipt["status"] == "succeeded") != (receipt["evaluation_attempt_id"] is not None and receipt["failure"] is None):
                raise ValidationError("attempt receipt status disagrees with success/failure payload")
            body = {key: receipt[key] for key in ("batch_id", "unit_id", "configuration_id", "task_id", "candidate_id", "candidate_hash", "invocation_binding_hash", "attempt_number", "status", "judge_input_hash", "evaluation_attempt_id", "failure")}
            expected_id = "sha256-" + content_hash(body).split(":", 1)[1]
            expected_name = f"attempt-{receipt['attempt_number']:06d}-{expected_id}"
            unit = known[unit_root.name]
            bound_fields = ("configuration_id", "task_id", "candidate_id", "candidate_hash", "invocation_binding_hash", "judge_input_hash")
            if receipt["receipt_id"] != expected_id or directory.name != expected_name or receipt["batch_id"] != plan["batch_id"] or receipt["unit_id"] != unit_root.name or any(receipt[field] != unit[field] for field in bound_fields):
                raise ValidationError("attempt receipt binding or content address does not verify")
            if receipt["attempt_number"] in seen_numbers: raise ValidationError("duplicate batch attempt number")
            seen_numbers.add(receipt["attempt_number"]); receipts.append(receipt)
        if seen_numbers and seen_numbers != set(range(1, max(seen_numbers) + 1)): raise ValidationError("batch attempt numbers must be contiguous")
        if len(seen_numbers) > MAX_ATTEMPTS_PER_UNIT: raise ValidationError("batch unit exceeds the 100-attempt history ceiling")
    return receipts


def _load_closed_manifest(manifest_path: Path, *, require_closed_inventory: bool = False) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    if manifest_path.is_symlink() or not manifest_path.is_file(): raise ValidationError("batch manifest must be a regular non-symlink file")
    if manifest_path.stat().st_size > MAX_BATCH_MANIFEST_BYTES: raise ValidationError("batch manifest exceeds the 16 MiB intake limit")
    manifest = load_json(manifest_path); validate_schema(manifest, "batch-manifest.schema.json")
    if manifest_path.read_bytes() != canonical_bytes(manifest): raise ValidationError("batch manifest must use canonical JSON encoding")
    config_ids = [item["configuration_id"] for item in manifest["configurations"]]
    if len(config_ids) != len(set(config_ids)): raise ValidationError("batch configuration_id values must be unique")
    base = manifest_path.resolve().parent; candidates: dict[tuple[str, str], dict[str, Any]] = {}; paths: dict[str, str] = {}
    for entry in manifest["candidates"]:
        if entry["configuration_id"] not in set(config_ids): raise ValidationError("candidate references an unknown configuration_id")
        if entry["path"] == "batch-manifest.json": raise ValidationError("candidate path collides with the closed batch manifest")
        path = _safe_relative_file(base, entry["path"])
        if path.stat().st_size > MAX_CANDIDATE_BYTES: raise ValidationError("Candidate Transcript exceeds the 8 MiB per-file limit")
        if file_hash(path) != entry["content_hash"]: raise ValidationError(f"candidate content hash mismatch: {entry['path']}")
        candidate = load_json(path); validate_schema(candidate, "candidate-transcript.schema.json")
        if path.read_bytes() != canonical_bytes(candidate): raise ValidationError("batch Candidate Transcript files must use canonical JSON encoding")
        previous = paths.setdefault(entry["path"], entry["content_hash"])
        if previous != entry["content_hash"]: raise ValidationError("one candidate path cannot identify multiple contents")
        key = (entry["configuration_id"], candidate["task_id"])
        if key in candidates: raise ValidationError("batch contains duplicate Task x configuration candidates")
        if candidate["bundle_version"] != manifest["bundle_version"]: raise ValidationError("candidate bundle_version does not match batch Bundle")
        candidates[key] = {"candidate": candidate, "candidate_hash": entry["content_hash"], "relative_path": entry["path"]}
    if require_closed_inventory:
        expected_files = {"batch-manifest.json", *(entry["path"] for entry in manifest["candidates"])}
        actual_files = {str(path.relative_to(base)) for path in base.rglob("*") if path.is_file()}
        if actual_files != expected_files: raise ValidationError("closed batch source has missing or extraneous files")
        entries = [base, *base.rglob("*")]
        if any(path.is_symlink() or os.stat(path, follow_symlinks=False).st_mode & 0o222 for path in entries):
            raise ValidationError("closed batch source must be read-only and contain no symlinks")
    return manifest, candidates


def _derive_batch_spec(bundle_manifest: dict[str, Any], payload: dict[str, Any], payload_hash: str, manifest: dict[str, Any], candidates: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    if manifest["bundle_version"] != bundle_manifest["bundle_version"]: raise ValidationError("batch manifest bundle_version does not match the exact frozen Bundle")
    configurations = sorted(manifest["configurations"], key=lambda item: item["configuration_id"])
    eligible_task_ids = {task["task_id"] for task in payload["tasks"] if any(_is_prompt_eligible(i) for i in task["intents"])}
    selected_task_ids = manifest.get("task_ids")
    task_ids = sorted(eligible_task_ids if selected_task_ids is None else selected_task_ids)
    unknown = sorted(set(task_ids) - eligible_task_ids)
    if unknown:
        raise ValidationError(f"batch task_ids must select prompt-eligible tasks from the exact frozen Bundle; unknown={unknown}")
    expected = {(configuration["configuration_id"], task_id) for configuration in configurations for task_id in task_ids}
    if len(expected) > MAX_BATCH_UNITS: raise ValidationError("batch exceeds the deterministic 10,000-unit ceiling")
    if set(candidates) != expected:
        missing = sorted(expected - set(candidates)); extra = sorted(set(candidates) - expected)
        raise ValidationError(f"batch must contain exactly one candidate for every Task x configuration; missing={missing}, extra={extra}")
    source_hash = content_hash(manifest)
    run_identity = {"bundle_version": manifest["bundle_version"], "bundle_payload_hash": payload_hash, "source_manifest_hash": source_hash, "max_concurrency": manifest["max_concurrency"], "protocol_hash": resource_hash(EVALUATE_PROTOCOL), "batch_protocol_hash": resource_hash(BATCH_PROTOCOL), "prompt_hash": resource_hash(JUDGE_PROMPT)}
    batch_id = "sha256-" + content_hash(run_identity).split(":", 1)[1]
    task_by_id = {task["task_id"]: task for task in payload["tasks"]}; unit_inputs = []
    for configuration_id, task_id in sorted(expected):
        data = candidates[(configuration_id, task_id)]; candidate = data["candidate"]
        identity = {"batch_id": batch_id, "configuration_id": configuration_id, "task_id": task_id, "candidate_id": candidate["candidate_id"], "candidate_hash": data["candidate_hash"]}
        unit_id = "unit-" + content_hash(identity).split(":", 1)[1]
        binding = {**identity, "unit_id": unit_id, "source_manifest_hash": source_hash}
        judge_input = _build_judge_input(bundle_manifest, payload_hash, task_by_id[task_id], candidate, batch_binding=binding)
        validate_schema(judge_input, "retention-judge-input.schema.json")
        unit = {"unit_id": unit_id, "configuration_id": configuration_id, "task_id": task_id, "candidate_id": candidate["candidate_id"], "candidate_hash": data["candidate_hash"], "invocation_binding_hash": content_hash(binding), "judge_input_path": f"units/{unit_id}/judge-input.json", "judge_input_hash": content_hash(judge_input)}
        unit_inputs.append((unit, judge_input))
    return {"batch_id": batch_id, "configurations": configurations, "unit_inputs": unit_inputs}


def _safe_relative_file(base: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts): raise ValidationError("candidate path must be a normalized safe relative path")
    resolved = (base / path).resolve()
    if resolved.parent != base and base not in resolved.parents: raise ValidationError("candidate path escapes its manifest directory")
    if (base / path).is_symlink() or not resolved.is_file(): raise ValidationError("candidate path must identify a regular non-symlink file")
    return resolved


def _contained_path(base: Path, relative: str) -> Path:
    path = base / relative; resolved = path.resolve(); base = base.resolve()
    if resolved.parent != base and base not in resolved.parents: raise ValidationError("batch path escapes workspace")
    if path.is_symlink() or not resolved.is_file(): raise ValidationError("batch path must be a regular non-symlink file")
    return resolved


def _make_read_only(path: Path) -> None:
    path.chmod(0o444)


def _text_hash(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _markdown_text(value: str) -> str:
    """Render an untrusted short label as one inert Markdown text line."""
    value = "".join(" " if unicodedata.category(character).startswith("C") else character for character in value)
    value = " ".join(value.split())
    for character in ("\\", "`", "*", "_", "{", "}", "[", "]", "<", ">", "(", ")", "#", "+", "-", ".", "!", "|"):
        value = value.replace(character, "\\" + character)
    return value
