from __future__ import annotations

import copy
import hashlib
import os
import shutil
import tempfile
from functools import lru_cache
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

from .canonical import canonical_bytes, content_hash, file_hash, load_json, write_canonical
from .errors import ValidationError
from .schema_validation import validate_schema
from .score_model import evaluate_score_model, fraction_text, referenced_criteria
from .shapley import exact_shapley_score_model
from .validation import (
    INFORMATION_TYPES,
    build_compiler_input,
    load_compile_sources,
    resource_hash,
    static_adapter_identity,
    validate_compile_inputs,
    validate_review_records,
    validate_task_annotations,
)


def prepare_compile(manifest_path: Path | str, workspace: Path | str) -> Path:
    """Validate public inputs and materialize outcome-free per-task compiler inputs."""
    manifest_path, workspace = Path(manifest_path), Path(workspace)
    manifest, bundles, biases = load_compile_sources(manifest_path)
    workspace.mkdir(parents=True, exist_ok=True)
    task_dir = workspace / "compiler-inputs"
    task_dir.mkdir(exist_ok=True)
    plan_tasks = []
    for index, bundle in enumerate(bundles):
        task_id = bundle["task_id"]
        compiler_input = build_compiler_input(manifest, bundle, biases[task_id])
        safe_filename = f"{index:06d}-{hashlib.sha256(task_id.encode('ascii')).hexdigest()[:16]}.json"
        path = task_dir / safe_filename
        write_canonical(path, compiler_input)
        plan_tasks.append({
            "task_id": task_id,
            "compiler_input_path": str(path.relative_to(workspace)),
            "compiler_input_hash": content_hash(compiler_input),
        })
    plan = {
        "schema_version": "1.0.0",
        "artifact_type": "compile_plan",
        "manifest_hash": content_hash(manifest),
        "tasks": plan_tasks,
    }
    validate_schema(plan, "compile-plan.schema.json")
    plan_path = workspace / "compile-plan.json"
    write_canonical(plan_path, plan)
    return plan_path


def finalize_bundle(
    manifest_path: Path | str,
    annotations_path: Path | str,
    review_path: Path | str,
    adjudication_path: Path | str,
) -> dict[str, Any]:
    """Finalize validated internal Skill-stage artifacts into a frozen payload."""
    manifest, task_bundles, biases, annotations, reviews, adjudication = validate_compile_inputs(
        manifest_path, annotations_path, review_path, adjudication_path
    )
    annotation_by_task = {item["task_id"]: item for item in annotations["tasks"]}
    review_by_task = {item["task_id"]: item for item in reviews["tasks"]}
    receipt_by_task = {item["task_id"]: item for item in adjudication["tasks"]}
    compiled_tasks = []
    for task in task_bundles:
        task_id = task["task_id"]
        annotation = _apply_adjudication(annotation_by_task[task_id], review_by_task[task_id], receipt_by_task[task_id])
        validate_task_annotations(task, biases[task_id], annotation)
        criteria = task["scoring_criteria"]
        criterion_by_id = {item["criterion_id"]: item for item in criteria}
        modeled_players = sorted(referenced_criteria(task["score_model"]))
        unmodeled_players = sorted(set(criterion_by_id) - set(modeled_players))
        game = lambda coalition, model=task["score_model"]: evaluate_score_model(model, coalition)
        shapley, shapley_method = exact_shapley_score_model(task["score_model"], modeled_players)
        intents = []
        for intent in annotation["valued_intents"]:
            criterion_id = intent["criterion_id"]
            criterion = criterion_by_id[criterion_id]
            compiled = dict(intent)
            compiled["original_allocation"] = fraction_text(Fraction(str(criterion["original_allocation"]))) if "original_allocation" in criterion else None
            compiled["shapley_allocation"] = fraction_text(shapley[criterion_id]) if criterion_id in shapley else None
            intents.append(compiled)
        for intent in annotation["unvalued_intents"]:
            compiled = dict(intent)
            compiled["original_allocation"] = "0"
            compiled["shapley_allocation"] = "0"
            intents.append(compiled)
        prompt_criterion_ids = {
            item["criterion_id"] for item in intents
            if item["valued"] and item["source_role"] in {"prompt", "prompt_derived"}
            and item["prompt_projection"] != "not_original_prompt_intent"
        }
        non_prompt_criterion_ids = set(criterion_by_id) - prompt_criterion_ids
        projection_config = copy.deepcopy(task.get("projection_config"))
        fixed_ids = {item["criterion_id"] for item in projection_config["fixed_criterion_states"]} if projection_config else set()
        projection_config_complete = fixed_ids == non_prompt_criterion_ids
        unresolved = task["unresolved_scoring_logic"]
        full_efficiency = not unresolved and not unmodeled_players
        native_available = full_efficiency and projection_config_complete
        projected_available = native_available and projection_config is not None
        unavailable_reasons = []
        if not full_efficiency:
            unavailable_reasons.append("unresolved_scoring_logic")
        if not projection_config_complete:
            unavailable_reasons.append("missing_fixed_criterion_states")
        if projection_config is None:
            unavailable_reasons.append("projection_config_undeclared")
        model_delta = game(frozenset(modeled_players)) - game(frozenset())
        task_ref = next(item for item in manifest["tasks"] if item["task_id"] == task_id)
        compiler_input = build_compiler_input(manifest, task, biases[task_id])
        compiled_tasks.append({
            "task_id": task_id,
            "input_source_hashes": {"task_bundle": task_ref["task_bundle_hash"], "bias_list": task_ref["bias_list_hash"]},
            "compiler_input": compiler_input,
            "original_instruction": task["original_instruction"],
            "evidence": task["evidence"],
            "materials": task.get("materials", []),
            "scoring_criteria": criteria,
            "score_model": task["score_model"],
            "score_projection": {
                "coverage": "complete" if full_efficiency else "partial",
                "modeled_criterion_ids": modeled_players,
                "unmodeled_criterion_ids": unmodeled_players,
                "native_interface_retention_available": native_available,
                "native_conditional_coverage_available": native_available,
                "full_game_prompt_normalized_shapley_retention_available": full_efficiency and bool(modeled_players),
                "projection_config_complete": projection_config_complete,
                "projection_config_declared": projection_config is not None,
                "native_projected_score_available": projected_available,
                "missing_fixed_criterion_ids": sorted(non_prompt_criterion_ids - fixed_ids),
                "unavailable_reasons": unavailable_reasons,
            },
            "score_model_values": {
                "modeled_empty": fraction_text(game(frozenset())),
                "modeled_full": fraction_text(game(frozenset(modeled_players))),
                "modeled_full_minus_empty": fraction_text(model_delta),
                "modeled_shapley_sum": fraction_text(sum(shapley.values(), Fraction())),
                "modeled_efficiency_verified": True,
                "full_efficiency_verified": full_efficiency,
                "shapley_method": shapley_method,
            },
            "scoring_assumptions": task["scoring_assumptions"],
            "unresolved_scoring_logic": unresolved,
            "equivalence_rules": copy.deepcopy(task.get("equivalence_rules", [])),
            "projection_config": projection_config,
            "bias_list": biases[task_id],
            "bias_coverage": _bias_coverage(intents),
            "intents": intents,
            "compiler_annotations": {
                "valued_intents": annotation_by_task[task_id]["valued_intents"],
                "unvalued_intents": annotation_by_task[task_id]["unvalued_intents"],
            },
            "annotation_provenance": annotation["provenance"],
            "review_issues": review_by_task[task_id]["issues"],
            "review_provenance": review_by_task[task_id]["provenance"],
            "adjudication_decisions": receipt_by_task[task_id]["decisions"],
            "adjudication_provenance": receipt_by_task[task_id]["provenance"],
        })
    payload = {
        "schema_version": "1.0.0",
        "artifact_type": "original_intent_bundle_payload",
        "benchmark": {
            "benchmark_id": manifest["benchmark_id"], "benchmark_release": manifest["benchmark_release"],
            "target_metric": manifest["target_metric"], "adapter": static_adapter_identity(manifest),
            "source_manifest_hash": content_hash(manifest),
        },
        "compile_provenance": {
            "compiler_output_hash": content_hash(annotations),
            "review_issues_hash": content_hash(reviews),
            "adjudication_receipt_hash": content_hash(adjudication),
        },
        "tasks": compiled_tasks,
    }
    validate_schema(payload, "original-intent-bundle.schema.json")
    _validate_frozen_payload(payload)
    return payload


def freeze_bundle(payload: dict[str, Any], output_root: Path | str) -> Path:
    validate_schema(payload, "original-intent-bundle.schema.json")
    _validate_frozen_payload(payload)
    output_root = Path(output_root)
    payload_hash = content_hash(payload)
    artifacts = [{"path": "bundle.json", "content_hash": payload_hash, "media_type": "application/json"}]
    address_material = {
        "schema_version": "1.0.0", "artifact_type": "original_intent_bundle_address",
        "payload_hash": payload_hash, "artifacts": artifacts,
    }
    bundle_version = "sha256-" + content_hash(address_material).split(":", 1)[1]
    destination = output_root / bundle_version
    manifest_without_hash = {
        "schema_version": "1.0.0", "artifact_type": "original_intent_bundle_manifest",
        "bundle_version": bundle_version, "payload_hash": payload_hash, "artifacts": artifacts,
    }
    frozen_manifest = {**manifest_without_hash, "manifest_hash": content_hash(manifest_without_hash)}
    validate_schema(frozen_manifest, "frozen-bundle-manifest.schema.json")
    if destination.exists():
        if verify_frozen_bundle(destination) == payload_hash:
            return destination
        raise ValidationError(f"content address already exists with conflicting content: {destination}")
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".freeze-", dir=output_root))
    created = False
    try:
        write_canonical(temporary / "bundle.json", payload)
        write_canonical(temporary / "manifest.json", frozen_manifest)
        os.replace(temporary, destination)
        created = True
        verify_frozen_bundle(destination)
        for path in destination.iterdir():
            path.chmod(0o444)
        destination.chmod(0o555)
    except Exception:
        cleanup = destination if created else temporary
        if cleanup.exists():
            cleanup.chmod(0o755)
            shutil.rmtree(cleanup)
        raise
    return destination


def verify_frozen_bundle(bundle_directory: Path | str) -> str:
    """Verify a frozen Bundle, caching full schema work by exact file content and mode."""
    bundle_directory = Path(bundle_directory)
    if bundle_directory.is_symlink() or not bundle_directory.is_dir():
        raise ValidationError(f"frozen bundle root must be a real directory: {bundle_directory}")
    root_entries = list(os.scandir(bundle_directory))
    if {entry.name for entry in root_entries} != {"manifest.json", "bundle.json"}:
        raise ValidationError("frozen Bundle contains extraneous or missing filesystem entries")
    if any(entry.is_symlink() or not entry.is_file(follow_symlinks=False) for entry in root_entries):
        raise ValidationError("frozen Bundle entries must be declared regular files")
    signature = tuple(sorted(
        (entry.name, os.stat(entry.path, follow_symlinks=False).st_mode, os.stat(entry.path, follow_symlinks=False).st_size, file_hash(Path(entry.path)))
        for entry in root_entries
    ))
    return _verify_frozen_bundle_cached(str(bundle_directory.resolve()), signature)


@lru_cache(maxsize=32)
def _verify_frozen_bundle_cached(bundle_directory_value: str, signature: tuple[tuple[str, int, int, str], ...]) -> str:
    del signature
    bundle_directory = Path(bundle_directory_value)
    root_entries = list(os.scandir(bundle_directory))
    manifest_path, payload_path = bundle_directory / "manifest.json", bundle_directory / "bundle.json"
    if not manifest_path.is_file() or not payload_path.is_file():
        raise ValidationError(f"frozen bundle is incomplete: {bundle_directory}")
    manifest, payload = load_json(manifest_path), load_json(payload_path)
    validate_schema(manifest, "frozen-bundle-manifest.schema.json")
    validate_schema(payload, "original-intent-bundle.schema.json")
    _validate_frozen_payload(payload)
    unhashed_manifest = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    if manifest["manifest_hash"] != content_hash(unhashed_manifest):
        raise ValidationError("frozen Bundle manifest hash mismatch")
    payload_hash = content_hash(payload)
    if manifest["payload_hash"] != payload_hash:
        raise ValidationError("frozen Bundle payload hash mismatch")
    artifacts = manifest["artifacts"]
    artifact_paths = [item["path"] for item in artifacts]
    if len(artifact_paths) != len(set(artifact_paths)):
        raise ValidationError("frozen Bundle artifact inventory contains duplicate paths")
    root = bundle_directory.resolve()
    for artifact in artifacts:
        logical = PurePosixPath(artifact["path"])
        if logical.is_absolute() or not logical.parts or any(part in {"", ".", ".."} for part in logical.parts):
            raise ValidationError("frozen Bundle artifact inventory contains an unsafe path")
        raw_candidate = bundle_directory / Path(*logical.parts)
        candidate = raw_candidate.resolve()
        if candidate.parent != root or raw_candidate.is_symlink() or not candidate.is_file():
            raise ValidationError(f"frozen Bundle artifact is missing or outside its root: {artifact['path']}")
        if file_hash(candidate) != artifact["content_hash"]:
            raise ValidationError(f"frozen Bundle artifact hash mismatch: {artifact['path']}")
    if artifacts != [{"path": "bundle.json", "content_hash": payload_hash, "media_type": "application/json"}]:
        raise ValidationError("frozen Bundle artifact inventory does not match the expected contract")
    expected_files = {"manifest.json", *artifact_paths}
    if {entry.name for entry in root_entries} != expected_files:
        raise ValidationError("frozen Bundle contains extraneous or missing artifacts")
    address_material = {
        "schema_version": "1.0.0", "artifact_type": "original_intent_bundle_address",
        "payload_hash": payload_hash, "artifacts": artifacts,
    }
    expected_version = "sha256-" + content_hash(address_material).split(":", 1)[1]
    if manifest["bundle_version"] != expected_version or bundle_directory.name != expected_version:
        raise ValidationError("frozen Bundle version does not match its content address")
    return payload_hash


def _validate_frozen_payload(payload: dict[str, Any]) -> None:
    compiler_tasks = []
    review_tasks = []
    adjudication_tasks = []
    for task in payload["tasks"]:
        criteria = {item["criterion_id"]: item for item in task["scoring_criteria"]}
        modeled = set(task["score_projection"]["modeled_criterion_ids"])
        unmodeled = set(task["score_projection"]["unmodeled_criterion_ids"])
        if modeled & unmodeled or modeled | unmodeled != set(criteria):
            raise ValidationError("frozen score projection must partition all Scoring Criteria")
        complete = task["score_projection"]["coverage"] == "complete"
        if complete != (not unmodeled and not task["unresolved_scoring_logic"]):
            raise ValidationError("frozen score projection coverage disagrees with unresolved scoring logic")
        if task["score_model_values"]["full_efficiency_verified"] is not complete:
            raise ValidationError("full efficiency may be verified only for complete score coverage")
        native_expected = complete and task["score_projection"]["projection_config_complete"]
        if task["score_projection"]["native_interface_retention_available"] is not native_expected:
            raise ValidationError("native_interface_retention availability requires complete score coverage and fixed non-Prompt states")
        if task["score_projection"]["native_conditional_coverage_available"] is not native_expected:
            raise ValidationError("native_conditional_coverage availability requires complete score coverage and fixed non-Prompt states")
        projected_expected = native_expected and task["projection_config"] is not None
        if task["score_projection"]["native_projected_score_available"] is not projected_expected:
            raise ValidationError("projected score availability requires an explicit complete projection configuration")
        expected_full_game = complete and bool(modeled)
        if task["score_projection"]["full_game_prompt_normalized_shapley_retention_available"] is not expected_full_game:
            raise ValidationError("full-game prompt-normalized Shapley retention availability disagrees with score coverage")
        game = lambda coalition, model=task["score_model"]: evaluate_score_model(model, coalition)
        empty_value = game(frozenset())
        full_value = game(frozenset(modeled))
        declared_values = task["score_model_values"]
        expected_values = {
            "modeled_empty": fraction_text(empty_value),
            "modeled_full": fraction_text(full_value),
            "modeled_full_minus_empty": fraction_text(full_value - empty_value),
        }
        for field, expected in expected_values.items():
            if declared_values[field] != expected:
                raise ValidationError(f"frozen {field} disagrees with the score model")
        intents = task["intents"]
        prompt_criteria = {
            item["criterion_id"] for item in intents
            if item["valued"] and item["source_role"] in {"prompt", "prompt_derived"}
            and item["prompt_projection"] != "not_original_prompt_intent"
        }
        fixed_states = task["projection_config"]["fixed_criterion_states"] if task["projection_config"] else []
        fixed_ids = [item["criterion_id"] for item in fixed_states]
        if len(fixed_ids) != len(set(fixed_ids)) or set(fixed_ids) & prompt_criteria:
            raise ValidationError("frozen projection configuration must fix each non-Prompt criterion at most once")
        config_complete = set(fixed_ids) == set(criteria) - prompt_criteria
        if task["score_projection"]["projection_config_complete"] is not config_complete:
            raise ValidationError("frozen projection configuration completeness is incorrect")
        if task["score_projection"]["projection_config_declared"] is not (task["projection_config"] is not None):
            raise ValidationError("frozen projection declaration flag is incorrect")
        if task["score_projection"]["missing_fixed_criterion_ids"] != sorted(set(criteria) - prompt_criteria - set(fixed_ids)):
            raise ValidationError("frozen missing fixed-criterion inventory is incorrect")
        expected_reasons = []
        if not complete: expected_reasons.append("unresolved_scoring_logic")
        if not config_complete: expected_reasons.append("missing_fixed_criterion_states")
        if task["projection_config"] is None: expected_reasons.append("projection_config_undeclared")
        if task["score_projection"]["unavailable_reasons"] != expected_reasons:
            raise ValidationError("frozen projection unavailability reasons are incorrect")
        modeled_shapley_sum = Fraction()
        for intent in intents:
            if not intent["valued"]:
                if intent["original_allocation"] != "0" or intent["shapley_allocation"] != "0":
                    raise ValidationError("unvalued intents must have explicit zero allocations")
                continue
            criterion_id = intent["criterion_id"]
            criterion = criteria[criterion_id]
            expected_original = fraction_text(Fraction(str(criterion["original_allocation"]))) if "original_allocation" in criterion else None
            if intent["original_allocation"] != expected_original:
                raise ValidationError("frozen original allocation disagrees with the Scoring Criterion")
            if (criterion_id in unmodeled) != (intent["shapley_allocation"] is None):
                raise ValidationError("Shapley allocation nullability must exactly identify unmodeled criteria")
            if intent["shapley_allocation"] is not None:
                modeled_shapley_sum += Fraction(str(intent["shapley_allocation"]))
        if declared_values["modeled_shapley_sum"] != fraction_text(modeled_shapley_sum):
            raise ValidationError("frozen modeled Shapley sum disagrees with intent allocations")
        if modeled_shapley_sum != full_value - empty_value:
            raise ValidationError("frozen modeled Shapley allocations fail efficiency")
        if task["bias_coverage"] != _bias_coverage(intents):
            raise ValidationError("frozen Bias coverage does not match the intent population")
        issue_ids = [item["issue_id"] for item in task["review_issues"]]
        decision_ids = [item["issue_id"] for item in task["adjudication_decisions"]]
        if len(issue_ids) != len(set(issue_ids)) or len(decision_ids) != len(set(decision_ids)) or set(issue_ids) != set(decision_ids):
            raise ValidationError("frozen adjudication decisions must cover every Review Issue exactly once")
        source_annotations = task["compiler_annotations"]
        review = {"issues": task["review_issues"]}
        receipt = {"decisions": task["adjudication_decisions"]}
        compiler_input = task["compiler_input"]
        context = compiler_input["benchmark_context"]
        task_ref = context["task_ref"]
        expected_context = {
            "benchmark_id": payload["benchmark"]["benchmark_id"],
            "benchmark_release": payload["benchmark"]["benchmark_release"],
            "target_metric": payload["benchmark"]["target_metric"],
            "adapter": payload["benchmark"]["adapter"],
            "manifest_hash": payload["benchmark"]["source_manifest_hash"],
            "task_ref": task_ref,
        }
        if context != expected_context or task_ref["task_id"] != task["task_id"] or task_ref["task_bundle_hash"] != task["input_source_hashes"]["task_bundle"] or task_ref["bias_list_hash"] != task["input_source_hashes"]["bias_list"]:
            raise ValidationError("frozen compiler input benchmark context disagrees with its source identity")
        source_bundle = compiler_input["task_bundle"]
        source_fields = {
            "task_id": task["task_id"], "original_instruction": task["original_instruction"],
            "evidence": task["evidence"], "materials": task["materials"],
            "scoring_criteria": task["scoring_criteria"], "score_model": task["score_model"],
            "scoring_assumptions": task["scoring_assumptions"], "unresolved_scoring_logic": task["unresolved_scoring_logic"],
            "equivalence_rules": task["equivalence_rules"],
        }
        defaults = {"materials": [], "equivalence_rules": []}
        if any(source_bundle.get(field, defaults.get(field)) != value for field, value in source_fields.items()) or compiler_input["bias_list"] != task["bias_list"]:
            raise ValidationError("frozen compiler input does not match its Task Bundle or Bias List")
        if "projection_config" in source_bundle and source_bundle["projection_config"] != task["projection_config"]:
            raise ValidationError("frozen projection configuration does not match its Task Bundle")
        if "projection_config" not in source_bundle and task["projection_config"] is not None:
            raise ValidationError("frozen Bundle synthesized an undeclared projection configuration")
        validate_task_annotations(task, task["bias_list"], source_annotations)
        validate_review_records(task, task["bias_list"], source_annotations, review, receipt)
        applied = _apply_adjudication(source_annotations, review, receipt)
        final_without_allocations = [
            {key: value for key, value in intent.items() if key not in {"original_allocation", "shapley_allocation"}}
            for intent in intents
        ]
        if applied["valued_intents"] + applied["unvalued_intents"] != final_without_allocations:
            raise ValidationError("frozen final intents do not match review and adjudication records")
        compiler_task = {"task_id": task["task_id"], **source_annotations, "provenance": task["annotation_provenance"]}
        review_task = {"task_id": task["task_id"], **review, "provenance": task["review_provenance"]}
        role_checks = (
            ("compiler", "compiler-prompt.md", task["annotation_provenance"], compiler_input, source_annotations),
            ("reviewer", "reviewer-prompt.md", task["review_provenance"], {**compiler_input, "compiler_output": compiler_task}, review),
            ("adjudicator", "adjudicator-prompt.md", task["adjudication_provenance"], {**compiler_input, "compiler_output": compiler_task, "review_issues": review_task}, receipt),
        )
        for role, prompt_name, provenance, role_input, output in role_checks:
            expected_input = content_hash(role_input)
            expected_output = content_hash(output)
            if provenance["role"] != role or provenance["protocol_hash"] != resource_hash("compile-protocol.md") or provenance["prompt_hash"] != resource_hash(prompt_name) or provenance["input_hash"] != expected_input or provenance["output_hash"] != expected_output:
                raise ValidationError(f"frozen {role} provenance does not match its protocol, prompt, role, input, or output")
        compiler_tasks.append({"task_id": task["task_id"], **source_annotations, "provenance": task["annotation_provenance"]})
        review_tasks.append({"task_id": task["task_id"], **review, "provenance": task["review_provenance"]})
        adjudication_tasks.append({"task_id": task["task_id"], **receipt, "provenance": task["adjudication_provenance"]})
    reconstructed = {
        "compiler_output_hash": content_hash({"schema_version": "1.0.0", "artifact_type": "compiled_annotations", "tasks": compiler_tasks}),
        "review_issues_hash": content_hash({"schema_version": "1.0.0", "artifact_type": "review_issues", "tasks": review_tasks}),
        "adjudication_receipt_hash": content_hash({"schema_version": "1.0.0", "artifact_type": "adjudication_receipt", "tasks": adjudication_tasks}),
    }
    if payload["compile_provenance"] != reconstructed:
        raise ValidationError("frozen compile provenance does not hash-bind its staged artifacts")


def _apply_adjudication(annotation: dict[str, Any], review: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(annotation)
    decisions = {item["issue_id"]: item for item in receipt["decisions"]}
    for issue in review["issues"]:
        if not decisions[issue["issue_id"]]["accepted"]:
            continue
        operation, target, proposed = issue["operation"], issue["target_intent_id"], issue["proposed_intent"]
        if operation == "replace_intent":
            for collection in (result["valued_intents"], result["unvalued_intents"]):
                for index, intent in enumerate(collection):
                    if intent["intent_id"] == target:
                        collection[index] = proposed
        elif operation == "add_unvalued_intent":
            result["unvalued_intents"].append(proposed)
        else:
            result["unvalued_intents"] = [item for item in result["unvalued_intents"] if item["intent_id"] != target]
    return result


def _bias_coverage(intents: list[dict[str, Any]]) -> dict[str, Any]:
    cells = []
    for information_type in sorted(INFORMATION_TYPES):
        for bias_relevant in (True, False):
            subset = [item for item in intents if item["information_type"] == information_type and item["bias_relevant"] is bias_relevant]
            cells.append({"information_type": information_type, "bias_relevant": bias_relevant, "intent_count": len(subset)})
    valued = [item for item in intents if item["valued"]]
    assessable = [item for item in valued if item["bias_relevant"] is not None]
    relevant = [item for item in assessable if item["bias_relevant"]]
    non_bias = [item for item in assessable if item["bias_relevant"] is False]
    ratio = Fraction(len(relevant), len(assessable)) if assessable else Fraction()
    return {
        "valued_intent_count": len(valued),
        "bias_assessable_valued_count": len(assessable),
        "bias_unassessable_valued_count": len(valued) - len(assessable),
        "bias_relevant_valued_count": len(relevant),
        "non_bias_valued_count": len(non_bias), "bias_saturation": fraction_text(ratio),
        "saturation_warning": ratio >= Fraction(4, 5), "information_type_by_bias": cells,
    }
