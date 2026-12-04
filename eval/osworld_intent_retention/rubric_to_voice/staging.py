from __future__ import annotations

from pathlib import Path
from typing import Any

from .canonical import content_hash, load_json, write_canonical
from .errors import ValidationError
from .schema_validation import validate_schema
from .validation import resource_hash

ROLE_CONFIG = {
    "compiler": ("compiled_annotations", "compiler-prompt.md", ("valued_intents", "unvalued_intents")),
    "reviewer": ("review_issues", "reviewer-prompt.md", ("issues",)),
    "adjudicator": ("adjudication_receipt", "adjudicator-prompt.md", ("decisions",)),
}


def compose_stage_input(
    role: str,
    *,
    compiler_input: dict[str, Any] | None = None,
    compiler_task: dict[str, Any] | None = None,
    review_task: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if role == "compiler" and compiler_input is not None:
        return compiler_input
    if role == "reviewer" and compiler_input is not None and compiler_task is not None:
        return {**compiler_input, "compiler_output": compiler_task}
    if role == "adjudicator" and compiler_task is not None and review_task is not None:
        if compiler_input is None:
            raise ValidationError("adjudicator stage requires the frozen benchmark compiler input")
        return {**compiler_input, "compiler_output": compiler_task, "review_issues": review_task}
    raise ValidationError(f"incomplete inputs for {role!r} stage")


def stamp_stage_task(
    role: str,
    task_id: str,
    stage_input: dict[str, Any],
    semantic_output: dict[str, Any],
    *,
    provider: str,
    model_id: str,
    reasoning_effort: str,
    model_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if role not in ROLE_CONFIG:
        raise ValidationError(f"unknown stage role {role!r}")
    _, prompt_name, semantic_keys = ROLE_CONFIG[role]
    if set(semantic_output) != set(semantic_keys):
        raise ValidationError(f"{role} semantic output must contain exactly {semantic_keys}")
    settings = dict(model_settings or {})
    settings["reasoning_effort"] = reasoning_effort
    return {
        "task_id": task_id,
        **semantic_output,
        "provenance": {
            "role": role,
            "model": {"provider": provider, "model_id": model_id, "settings": settings},
            "protocol_hash": resource_hash("compile-protocol.md"),
            "prompt_hash": resource_hash(prompt_name),
            "input_hash": content_hash(stage_input),
            "output_hash": content_hash(semantic_output),
        },
    }


def assemble_stage_artifact(role: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
    if role not in ROLE_CONFIG:
        raise ValidationError(f"unknown stage role {role!r}")
    artifact_type, _, _ = ROLE_CONFIG[role]
    artifact = {"schema_version": "1.0.0", "artifact_type": artifact_type, "tasks": tasks}
    schema = {"compiler": "compiled-annotations.schema.json", "reviewer": "review-issues.schema.json", "adjudicator": "adjudication-receipt.schema.json"}[role]
    validate_schema(artifact, schema)
    return artifact


def load_and_compose(role: str, compiler_input_path: Path | None, compiler_task_path: Path | None, review_task_path: Path | None) -> dict[str, Any]:
    return compose_stage_input(
        role,
        compiler_input=load_json(compiler_input_path) if compiler_input_path else None,
        compiler_task=load_json(compiler_task_path) if compiler_task_path else None,
        review_task=load_json(review_task_path) if review_task_path else None,
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_canonical(path, value)
