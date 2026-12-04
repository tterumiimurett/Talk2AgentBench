from __future__ import annotations

import json
import re
from urllib.parse import urlparse
from pathlib import Path
from typing import Any

from .errors import ValidationError

SCHEMA_DIR = Path(__file__).with_name("schemas")
MAX_INSTANCE_DEPTH = 256
MAX_INSTANCE_NODES = 1_000_000


def validate_schema(instance: Any, schema_name: str) -> None:
    """Validate against the shipped JSON Schema subset used by this package.

    The implementation is dependency-free so extracted Skills can validate their
    boundary offline. It supports every keyword present in the published schemas.
    """
    _validate_instance_resources(instance)
    path = SCHEMA_DIR / schema_name
    schema = json.loads(path.read_text(encoding="utf-8"))
    _validate(instance, schema, schema, path, "$", [])


def _validate_instance_resources(instance: Any) -> None:
    stack = [(instance, 0)]; count = 0
    while stack:
        value, depth = stack.pop(); count += 1
        if count > MAX_INSTANCE_NODES:
            raise ValidationError(f"JSON artifact exceeds {MAX_INSTANCE_NODES} nodes")
        if depth > MAX_INSTANCE_DEPTH:
            raise ValidationError(f"JSON artifact exceeds maximum depth {MAX_INSTANCE_DEPTH}")
        if isinstance(value, dict): stack.extend((child, depth + 1) for child in value.values())
        elif isinstance(value, list): stack.extend((child, depth + 1) for child in value)


def _validate(instance: Any, schema: Any, root: dict[str, Any], schema_path: Path, location: str, ref_stack: list[str]) -> None:
    if isinstance(schema, bool):
        if not schema:
            raise ValidationError(f"{location} is rejected by schema")
        return
    if "$ref" in schema:
        ref = schema["$ref"]
        marker = f"{schema_path}:{ref}"
        if marker in ref_stack:
            # Recursive schemas recur through instances, not at one schema node.
            pass
        target, target_root, target_path = _resolve_ref(ref, root, schema_path)
        _validate(instance, target, target_root, target_path, location, ref_stack + [marker])
        remaining = {key: value for key, value in schema.items() if key != "$ref"}
        if remaining:
            _validate(instance, remaining, root, schema_path, location, ref_stack)
        return
    if "allOf" in schema:
        for branch in schema["allOf"]:
            _validate(instance, branch, root, schema_path, location, ref_stack)
    if "oneOf" in schema:
        matches = 0
        failures = []
        for branch in schema["oneOf"]:
            try:
                _validate(instance, branch, root, schema_path, location, ref_stack)
                matches += 1
            except ValidationError as exc:
                failures.append(str(exc))
        if matches != 1:
            detail = failures[0] if failures else "multiple branches matched"
            raise ValidationError(f"{location} must match exactly one schema branch: {detail}")
    if "const" in schema and instance != schema["const"]:
        raise ValidationError(f"{location} must equal {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        raise ValidationError(f"{location} must be one of {schema['enum']!r}")
    expected_type = schema.get("type")
    if expected_type is not None and not _has_type(instance, expected_type):
        raise ValidationError(f"{location} must have JSON type {expected_type}")
    if isinstance(instance, dict):
        required = schema.get("required", [])
        missing = [key for key in required if key not in instance]
        if missing:
            raise ValidationError(f"{location} is missing required properties: {missing}")
        properties = schema.get("properties", {})
        for key, value in instance.items():
            if key in properties:
                _validate(value, properties[key], root, schema_path, f"{location}.{key}", ref_stack)
            elif schema.get("additionalProperties") is False:
                raise ValidationError(f"{location} contains unsupported property {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate(value, schema["additionalProperties"], root, schema_path, f"{location}.{key}", ref_stack)
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise ValidationError(f"{location} must contain at least {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise ValidationError(f"{location} must contain at most {schema['maxItems']} items")
        if schema.get("uniqueItems"):
            serialized = [json.dumps(item, sort_keys=True, separators=(",", ":")) for item in instance]
            if len(serialized) != len(set(serialized)):
                raise ValidationError(f"{location} must contain unique items")
        if "items" in schema:
            for index, value in enumerate(instance):
                _validate(value, schema["items"], root, schema_path, f"{location}[{index}]", ref_stack)
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise ValidationError(f"{location} is shorter than {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise ValidationError(f"{location} is longer than {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            raise ValidationError(f"{location} does not match {schema['pattern']!r}")
        if schema.get("format") in {"uri", "uri-reference"}:
            parsed = urlparse(instance)
            if any(character.isspace() for character in instance) or (schema["format"] == "uri" and not parsed.scheme):
                raise ValidationError(f"{location} is not a valid {schema['format']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise ValidationError(f"{location} must be at least {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise ValidationError(f"{location} must be at most {schema['maximum']}")


def _resolve_ref(ref: str, root: dict[str, Any], schema_path: Path) -> tuple[Any, dict[str, Any], Path]:
    filename, _, fragment = ref.partition("#")
    if filename:
        target_path = schema_path.parent / filename
        target_root = json.loads(target_path.read_text(encoding="utf-8"))
    else:
        target_path, target_root = schema_path, root
    target: Any = target_root
    if fragment:
        if not fragment.startswith("/"):
            raise ValidationError(f"unsupported JSON Schema reference: {ref}")
        for part in fragment[1:].split("/"):
            target = target[part.replace("~1", "/").replace("~0", "~")]
    return target, target_root, target_path


def _has_type(value: Any, expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        return any(_has_type(value, item) for item in expected)
    return {
        "object": lambda: isinstance(value, dict),
        "array": lambda: isinstance(value, list),
        "string": lambda: isinstance(value, str),
        "boolean": lambda: isinstance(value, bool),
        "null": lambda: value is None,
        "integer": lambda: isinstance(value, int) and not isinstance(value, bool),
        "number": lambda: isinstance(value, (int, float)) and not isinstance(value, bool),
    }[expected]()
