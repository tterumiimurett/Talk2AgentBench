"""Deterministic OSWorld Benchmark Setup for Rubric-to-Voice Compile."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .canonical import content_hash, file_hash, load_json, write_canonical
from .schema_validation import validate_schema
from .validation import precheck_compile_sources

SETUP_SCHEMA_VERSION = "1.0.0"
OSWORLD_ADAPTER_VERSION = "0.2.0"
EVALUATOR_CATALOG = {
    "exact_match": {
        "criterion_type": "binary",
        "description": "Satisfy the prompt-requested state checked by the OSWorld exact-match evaluator.",
    },
    "compare_table": {
        "criterion_type": "conjunction",
        "description": "Produce the prompt-requested table state; OSWorld evaluates all declared table rules as one binary conjunction.",
    },
    "compare_pptx_files": {
        "criterion_type": "conjunction",
        "description": "Produce the prompt-requested presentation state; OSWorld returns one binary result after checking every enabled presentation comparison.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_include_exclude": {
        "criterion_type": "conjunction",
        "description": "Satisfy every required include condition and every required exclude condition; OSWorld returns one binary result for the invocation.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_direct_json_object": {
        "criterion_type": "conjunction",
        "description": "Satisfy every declared JSON field comparison; OSWorld returns one binary result for the invocation.",
        "repeated_or_is_alternative_reference": True,
    },
    "compare_docx_files": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested document outcome as one binary intention-level endpoint; raw document similarity is downstream execution evidence, not intention retention.",
        "repeated_or_is_alternative_reference": True,
    },
    "compare_pdfs": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested PDF outcome as one binary intention-level endpoint; raw PDF similarity is downstream execution evidence, not intention retention.",
        "repeated_or_is_alternative_reference": True,
    },
    "compare_images": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested image outcome as one binary intention-level endpoint; raw image similarity is downstream execution evidence, not intention retention.",
        "repeated_or_is_alternative_reference": True,
    },
    "is_expected_url_pattern_match": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested URL state as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_list": {
        "criterion_type": "conjunction",
        "description": "Express every prompt-requested included and excluded list condition as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_json_settings": {
        "criterion_type": "conjunction",
        "description": "Express every prompt-requested JSON setting as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_url_and_content_include": {
        "criterion_type": "conjunction",
        "description": "Express every prompt-requested URL and page-content condition as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "compare_text_file": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested text-file outcome as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "is_extension_installed": {
        "criterion_type": "binary",
        "description": "Express the prompt-requested extension installation state as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_mp3_meta": {
        "criterion_type": "conjunction",
        "description": "Express every prompt-requested MP3 metadata condition as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "compare_docx_tables": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested document-table outcome as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "diff_text_file": {
        "criterion_type": "conjunction",
        "description": "Express the complete prompt-requested text-file outcome as one binary intention-level endpoint; raw line similarity is downstream execution evidence.",
        "repeated_or_is_alternative_reference": True,
    },
    "is_expected_active_tab": {
        "criterion_type": "binary",
        "description": "Express the prompt-requested active-tab state as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_config_status": {
        "criterion_type": "binary",
        "description": "Express the prompt-requested configuration state as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
    "check_thunderbird_prefs": {
        "criterion_type": "conjunction",
        "description": "Express every prompt-requested Thunderbird preference condition as one binary intention-level endpoint.",
        "repeated_or_is_alternative_reference": True,
    },
}
DEFAULT_EVALUATOR_MAPPING = {
    "criterion_type": "conjunction",
    "description": "Express the complete prompt-requested outcome checked by this scalar evaluator as one binary intention-level endpoint; downstream execution quality is not intention retention.",
}


def prepare_osworld_benchmark(
    osworld_root: Path | str,
    bias_list_path: Path | str,
    output_directory: Path | str,
    *,
    benchmark_release: str,
    bias_source_revision: str,
    suite_path: Path | str | None = None,
    task_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Scan a selection and emit artifacts only when every task is setup-ready."""
    root = Path(osworld_root).resolve()
    bias_source = Path(bias_list_path).resolve()
    output = Path(output_directory)
    if output.exists():
        raise ValueError(f"Setup output directory must be fresh and must not already exist: {output}")
    if not benchmark_release.strip():
        raise ValueError("benchmark_release must not be empty")
    if not bias_source_revision.strip():
        raise ValueError("bias_source_revision must not be empty")
    suite = Path(suite_path).resolve() if suite_path else root / "evaluation_examples" / "test_all.json"
    selected = _selected_task_ids(suite, task_ids)
    bias_document = load_json(bias_source)
    bias_source_hash = file_hash(bias_source)
    bias_by_task = _load_bias_tasks(bias_document)
    issues: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    ready_tasks: list[tuple[Path, dict[str, Any], dict[str, Any] | None]] = []

    for task_id in selected:
        matches = sorted((root / "evaluation_examples" / "examples").glob(f"*/{task_id}.json"))
        if len(matches) != 1:
            issues.append(_issue(task_id, "task_source_missing", f"Expected one OSWorld task JSON, found {len(matches)}.", "Restore the selected task JSON or correct the suite selection."))
            continue
        task_path = matches[0]
        try:
            task = load_json(task_path)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            issues.append(_issue(task_id, "task_source_invalid", str(exc), "Repair the OSWorld task JSON."))
            continue
        if task.get("evaluator", {}).get("func") == "infeasible":
            exclusions.append({
                "task_id": task_id,
                "code": "infeasible_task_excluded",
                "reason": "OSWorld rewards the Agent's FAIL action rather than a task-result evaluator; the primary retention benchmark excludes this task by policy.",
            })
            continue
        task_issues = _scan_task(task_id, task, bias_by_task)
        issues.extend(task_issues)
        if not task_issues:
            ready_tasks.append((task_path, task, bias_by_task.get(task_id)))

    report = {
        "schema_version": SETUP_SCHEMA_VERSION,
        "artifact_type": "benchmark_setup_report",
        "benchmark_id": "osworld",
        "benchmark_release": benchmark_release,
        "bias_source_revision": bias_source_revision,
        "bias_source_content_hash": bias_source_hash,
        "selected_task_count": len(selected),
        "ready_task_count": len(ready_tasks),
        "excluded_task_count": len(exclusions),
        "bias_available_task_count": sum(task_id in bias_by_task for task_id in selected),
        "bias_unavailable_task_count": sum(task_id not in bias_by_task for task_id in selected),
        "ready": not issues and len(ready_tasks) + len(exclusions) == len(selected),
        "remote_material_policy": "static_metadata_only",
        "issues": issues,
        "exclusions": exclusions,
    }
    validate_schema(report, "benchmark-setup-report.schema.json")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "setup-report.json"
    write_canonical(report_path, report)
    if not report["ready"]:
        return {"report": report_path, "manifest": None, "ready": False}
    if not ready_tasks:
        return {"report": report_path, "manifest": None, "ready": True}

    task_dir, bias_dir = output / "tasks", output / "bias-lists"
    task_dir.mkdir(exist_ok=True)
    bias_dir.mkdir(exist_ok=True)
    manifest_tasks = []
    for task_path, task, bias_record in ready_tasks:
        task_id = task["id"]
        bundle = _task_bundle(root, task_path, task)
        bias = _bias_artifact(task_id, bias_record, bias_document, bias_source_revision, bias_source_hash)
        validate_schema(bundle, "task-bundle.schema.json")
        validate_schema(bias, "bias-list.schema.json")
        task_output, bias_output = task_dir / f"{task_id}.json", bias_dir / f"{task_id}.json"
        write_canonical(task_output, bundle)
        write_canonical(bias_output, bias)
        manifest_tasks.append({
            "task_id": task_id,
            "task_bundle_path": task_output.relative_to(output).as_posix(),
            "task_bundle_hash": file_hash(task_output),
            "bias_list_path": bias_output.relative_to(output).as_posix(),
            "bias_list_hash": file_hash(bias_output),
        })

    adapter_source = Path(__file__)
    manifest = {
        "schema_version": "1.0.0",
        "benchmark_id": "osworld",
        "benchmark_release": benchmark_release,
        "target_metric": "DesktopEnv.evaluate",
        "adapter": {
            "name": "rubric-to-voice-osworld-static-adapter",
            "version": OSWORLD_ADAPTER_VERSION,
            "revision": benchmark_release,
            "content_hash": file_hash(adapter_source),
        },
        "tasks": manifest_tasks,
    }
    validate_schema(manifest, "benchmark-manifest.schema.json")
    manifest_path = output / "benchmark-manifest.json"
    write_canonical(manifest_path, manifest)
    precheck = precheck_compile_sources(manifest_path)
    if not precheck["ready"]:
        raise RuntimeError(f"Setup emitted a Benchmark Manifest that failed Compile precheck: {precheck['issues']}")
    return {"report": report_path, "manifest": manifest_path, "ready": True}


def _selected_task_ids(suite_path: Path, task_ids: list[str] | None) -> list[str]:
    if task_ids:
        values = task_ids
    else:
        suite = load_json(suite_path)
        values = [task_id for group in suite.values() for task_id in group]
    return list(dict.fromkeys(values))


def _load_bias_tasks(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict) or not isinstance(value.get("tasks"), list):
        raise ValueError("OSWorld Bias List must contain a tasks array")
    result: dict[str, dict[str, Any]] = {}
    for record in value["tasks"]:
        task_id = record.get("task_id")
        terms = record.get("biasing_list")
        if not isinstance(task_id, str) or not isinstance(terms, list) or any(not isinstance(term, str) or not term for term in terms):
            raise ValueError("OSWorld Bias List contains an invalid task record")
        if task_id in result:
            raise ValueError(f"OSWorld Bias List contains duplicate task_id {task_id!r}")
        result[task_id] = record
    return result


def _scan_task(task_id: str, task: dict[str, Any], bias_by_task: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    issues = []
    if task.get("id") != task_id or not isinstance(task.get("instruction"), str) or not task["instruction"].strip():
        issues.append(_issue(task_id, "task_contract_invalid", "Task identity or instruction is invalid.", "Repair the OSWorld task definition."))
    evaluator = task.get("evaluator")
    if not isinstance(evaluator, dict) or "func" not in evaluator:
        issues.append(_issue(task_id, "evaluator_missing", "Task has no usable evaluator declaration.", "Add or restore the OSWorld evaluator declaration."))
        return issues
    functions = evaluator["func"] if isinstance(evaluator["func"], list) else [evaluator["func"]]
    if any(not isinstance(name, str) for name in functions):
        issues.append(_issue(task_id, "evaluator_invalid", "Evaluator function names must be strings.", "Repair the evaluator declaration."))
    for index, name in enumerate(functions):
        if name == "compare_table":
            options = evaluator.get("options", {})
            metric_options = options[index] if isinstance(options, list) and index < len(options) else options
            rules = metric_options.get("rules") if isinstance(metric_options, dict) else None
            if not isinstance(rules, list) or not rules or any(not isinstance(rule, dict) or not isinstance(rule.get("type"), str) for rule in rules):
                issues.append(_issue(task_id, "evaluator_contract_invalid", "compare_table requires a non-empty options.rules list with named rule types.", "Repair or explicitly review this task's compare_table declaration before compiling it."))
    return issues


def _bias_artifact(task_id: str, record: dict[str, Any] | None, document: dict[str, Any], revision: str, source_hash: str) -> dict[str, Any]:
    available = record is not None
    provenance = {
        "source": "hf://datasets/tterumiimurett1/agentic-asr/osworld/bias_lists/OSWorld_biasing_list.json",
        "source_revision": revision,
        "source_content_hash": source_hash,
        "source_task_id": task_id,
        "leakage_policy": document.get("metadata", {}).get("leakage_policy"),
    }
    if not available:
        provenance["availability_reason"] = "The supplied source has no task-local Bias List entry; no terms were inferred."
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "availability": "available" if available else "unavailable",
        "list_version": f"sha256-{source_hash.split(':', 1)[1]}" if available else f"unavailable-at-{revision}",
        "terms": record["biasing_list"] if record else [],
        "provenance": provenance,
    }


def _task_bundle(root: Path, task_path: Path, task: dict[str, Any]) -> dict[str, Any]:
    task_id, evaluator = task["id"], task["evaluator"]
    functions = evaluator["func"] if isinstance(evaluator["func"], list) else [evaluator["func"]]
    alternative_routes = len(functions) > 1 and evaluator.get("conj") == "or"
    criterion_functions = functions
    if alternative_routes:
        criterion_functions = [functions[0]]
    relative = task_path.relative_to(root).as_posix()
    prompt_evidence = "prompt"
    evaluator_evidence = "evaluator"
    criteria = []
    for index, name in enumerate(criterion_functions):
        mapping = (
            {
                "criterion_type": "conjunction",
                "description": "Express the complete prompt-requested outcome as one binary intention-level endpoint; the declared OR evaluators are alternative validation routes, not separate intentions.",
            }
            if alternative_routes
            else EVALUATOR_CATALOG.get(name, DEFAULT_EVALUATOR_MAPPING)
        )
        criterion_id = _safe_id("01-alternative-evaluators" if alternative_routes else f"{index + 1:02d}-{name}")
        criteria.append({
            "criterion_id": criterion_id,
            "description": mapping["description"],
            "source_role": "prompt",
            "evidence_refs": [prompt_evidence, evaluator_evidence],
            "endpoints": {"unsatisfied": "0", "satisfied": "1"},
            "criterion_type": mapping["criterion_type"],
        })
    criterion_nodes = [{"op": "criterion", "criterion_id": item["criterion_id"], "unsatisfied": "0", "satisfied": "1"} for item in criteria]
    if len(criterion_nodes) == 1:
        score_model = criterion_nodes[0]
    elif evaluator.get("conj", "and") == "or":
        score_model = {"op": "maximum", "args": criterion_nodes}
    else:
        condition = {"op": "all", "args": [{"op": "criterion_satisfied", "criterion_id": item["criterion_id"]} for item in criteria]}
        score_model = {"op": "branch", "condition": condition, "when_true": {"op": "constant", "value": "1"}, "when_false": {"op": "constant", "value": "0"}}
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "original_instruction": task["instruction"],
        "evidence": [
            {
                "evidence_id": prompt_evidence,
                "source_role": "prompt",
                "uri": relative,
                "revision": file_hash(task_path),
                "content_hash": content_hash(task["instruction"]),
                "excerpt": task["instruction"],
            },
            {
                "evidence_id": evaluator_evidence,
                "source_role": "expected_behavior",
                "uri": relative,
                "revision": file_hash(task_path),
                "content_hash": content_hash(evaluator),
                "excerpt": json.dumps(evaluator, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            },
        ],
        "materials": [],
        "scoring_criteria": criteria,
        "score_model": score_model,
        "scoring_assumptions": [{
            "assumption_id": "osworld-desktop-env-evaluate",
            "statement": "Endpoint composition follows the selected OSWorld task evaluator declaration and DesktopEnv.evaluate semantics.",
            "provenance": "benchmark",
        }],
        "unresolved_scoring_logic": [],
        "projection_config": {
            "view_id": "perfect_agent_endpoint_with_fixed_non_prompt_coalition",
            "projected_score_name": "perfect_agent_endpoint_projected_score",
            "fixed_criterion_states": [],
        },
    }


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")[:128]


def _issue(task_id: str, code: str, message: str, required_action: str) -> dict[str, Any]:
    return {"task_id": task_id, "code": code, "message": message, "required_action": required_action}
