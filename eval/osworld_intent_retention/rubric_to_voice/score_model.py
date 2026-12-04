from __future__ import annotations

from fractions import Fraction
from typing import Any, AbstractSet

from .errors import ValidationError

MAX_SCORE_MODEL_DEPTH = 128
MAX_SCORE_MODEL_NODES = 10_000
MAX_SCORE_MODEL_ARITY = 256


def as_fraction(value: Any, location: str = "number") -> Fraction:
    if isinstance(value, bool):
        raise ValidationError(f"{location} must be a rational number, not Boolean")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValidationError(f"{location} is not a rational number: {value!r}") from exc


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def evaluate_score_model(node: dict[str, Any], satisfied: AbstractSet[str]) -> Fraction:
    """Evaluate the declared endpoint game without executing benchmark code."""
    validate_score_model_resources(node)
    return _evaluate_score_model(node, satisfied)


def _evaluate_score_model(node: dict[str, Any], satisfied: AbstractSet[str]) -> Fraction:
    op = node.get("op")
    if op == "constant":
        return as_fraction(node.get("value"), "constant.value")
    if op == "criterion":
        criterion_id = node.get("criterion_id")
        endpoint = "satisfied" if criterion_id in satisfied else "unsatisfied"
        return as_fraction(node.get(endpoint), f"criterion[{criterion_id}].{endpoint}")
    if op in {"add", "multiply", "minimum", "maximum"}:
        args = node.get("args")
        if not isinstance(args, list) or not args:
            raise ValidationError(f"{op}.args must be a nonempty array")
        values = [_evaluate_score_model(arg, satisfied) for arg in args]
        if op == "add":
            return sum(values, Fraction())
        if op == "multiply":
            result = Fraction(1)
            for value in values:
                result *= value
            return result
        return min(values) if op == "minimum" else max(values)
    if op == "subtract":
        return _evaluate_score_model(node["left"], satisfied) - _evaluate_score_model(node["right"], satisfied)
    if op == "gate":
        gate_id = node.get("criterion_id")
        branch = node.get("when_satisfied") if gate_id in satisfied else node.get("when_unsatisfied")
        return _evaluate_score_model(branch, satisfied)
    if op == "branch":
        condition = _evaluate_condition(node.get("condition"), satisfied)
        return _evaluate_score_model(node["when_true"] if condition else node["when_false"], satisfied)
    raise ValidationError(f"unsupported score-model op: {op!r}")


def evaluate_score_model_interval(
    node: dict[str, Any], satisfied: AbstractSet[str], uncertain: AbstractSet[str]
) -> tuple[Fraction, Fraction]:
    """Conservatively bound a score AST when criteria have unknown endpoints."""
    validate_score_model_resources(node)
    return _evaluate_score_model_interval(node, satisfied, uncertain)


def _evaluate_score_model_interval(node: dict[str, Any], satisfied: AbstractSet[str], uncertain: AbstractSet[str]) -> tuple[Fraction, Fraction]:
    op = node.get("op")
    if op == "constant":
        value = as_fraction(node.get("value"), "constant.value")
        return value, value
    if op == "criterion":
        criterion_id = node.get("criterion_id")
        if criterion_id in uncertain:
            values = (as_fraction(node.get("unsatisfied")), as_fraction(node.get("satisfied")))
            return min(values), max(values)
        value = as_fraction(node.get("satisfied" if criterion_id in satisfied else "unsatisfied"))
        return value, value
    if op in {"add", "multiply", "minimum", "maximum"}:
        intervals = [_evaluate_score_model_interval(arg, satisfied, uncertain) for arg in node.get("args", [])]
        if not intervals:
            raise ValidationError(f"{op}.args must be a nonempty array")
        if op == "add":
            return sum((x[0] for x in intervals), Fraction()), sum((x[1] for x in intervals), Fraction())
        if op == "multiply":
            result = (Fraction(1), Fraction(1))
            for interval in intervals:
                products = [left * right for left in result for right in interval]
                result = (min(products), max(products))
            return result
        if op == "minimum":
            return min(x[0] for x in intervals), min(x[1] for x in intervals)
        return max(x[0] for x in intervals), max(x[1] for x in intervals)
    if op == "subtract":
        left = _evaluate_score_model_interval(node["left"], satisfied, uncertain)
        right = _evaluate_score_model_interval(node["right"], satisfied, uncertain)
        return left[0] - right[1], left[1] - right[0]
    if op == "gate":
        criterion_id = node.get("criterion_id")
        if criterion_id in uncertain:
            branches = [_evaluate_score_model_interval(node[name], satisfied, uncertain) for name in ("when_satisfied", "when_unsatisfied")]
            return min(x[0] for x in branches), max(x[1] for x in branches)
        name = "when_satisfied" if criterion_id in satisfied else "when_unsatisfied"
        return _evaluate_score_model_interval(node[name], satisfied, uncertain)
    if op == "branch":
        condition = _evaluate_condition_partial(node.get("condition"), satisfied, uncertain)
        if condition is None:
            branches = [_evaluate_score_model_interval(node[name], satisfied, uncertain) for name in ("when_true", "when_false")]
            return min(x[0] for x in branches), max(x[1] for x in branches)
        return _evaluate_score_model_interval(node["when_true" if condition else "when_false"], satisfied, uncertain)
    raise ValidationError(f"unsupported score-model op: {op!r}")


def _evaluate_condition(condition: Any, satisfied: AbstractSet[str]) -> bool:
    if not isinstance(condition, dict):
        raise ValidationError("branch.condition must be an object")
    op = condition.get("op")
    if op == "criterion_satisfied":
        return condition.get("criterion_id") in satisfied
    if op in {"all", "any"}:
        args = condition.get("args")
        if not isinstance(args, list) or not args:
            raise ValidationError(f"condition {op}.args must be nonempty")
        values = [_evaluate_condition(arg, satisfied) for arg in args]
        return all(values) if op == "all" else any(values)
    if op == "not":
        return not _evaluate_condition(condition.get("arg"), satisfied)
    raise ValidationError(f"unsupported score-model condition op: {op!r}")


def _evaluate_condition_partial(condition: Any, satisfied: AbstractSet[str], uncertain: AbstractSet[str]) -> bool | None:
    if not isinstance(condition, dict):
        raise ValidationError("branch.condition must be an object")
    op = condition.get("op")
    if op == "criterion_satisfied":
        criterion_id = condition.get("criterion_id")
        return None if criterion_id in uncertain else criterion_id in satisfied
    if op in {"all", "any"}:
        values = [_evaluate_condition_partial(arg, satisfied, uncertain) for arg in condition.get("args", [])]
        if not values:
            raise ValidationError(f"condition {op}.args must be nonempty")
        if op == "all":
            return False if False in values else (None if None in values else True)
        return True if True in values else (None if None in values else False)
    if op == "not":
        value = _evaluate_condition_partial(condition.get("arg"), satisfied, uncertain)
        return None if value is None else not value
    raise ValidationError(f"unsupported score-model condition op: {op!r}")


def referenced_criteria(node: Any) -> set[str]:
    validate_score_model_resources(node)
    result: set[str] = set(); stack = [node]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            if value.get("op") in {"criterion", "gate", "criterion_satisfied"} and isinstance(value.get("criterion_id"), str): result.add(value["criterion_id"])
            stack.extend(value.values())
        elif isinstance(value, list): stack.extend(value)
    return result


def validate_score_model_resources(node: Any) -> None:
    """Fail before recursion or symbolic expansion can exhaust process resources."""
    stack = [(node, 1)]; count = 0
    while stack:
        value, depth = stack.pop(); count += 1
        if count > MAX_SCORE_MODEL_NODES:
            raise ValidationError(f"score model exceeds {MAX_SCORE_MODEL_NODES} nodes; declare affected scoring logic unresolved")
        if depth > MAX_SCORE_MODEL_DEPTH:
            raise ValidationError(f"score model exceeds depth {MAX_SCORE_MODEL_DEPTH}; declare affected scoring logic unresolved")
        if isinstance(value, dict):
            args = value.get("args")
            if isinstance(args, list) and len(args) > MAX_SCORE_MODEL_ARITY:
                raise ValidationError(f"score model exceeds arity {MAX_SCORE_MODEL_ARITY}; declare affected scoring logic unresolved")
            stack.extend((child, depth + 1) for child in value.values() if isinstance(child, (dict, list)))
        elif isinstance(value, list):
            if len(value) > MAX_SCORE_MODEL_ARITY:
                raise ValidationError(f"score model exceeds arity {MAX_SCORE_MODEL_ARITY}; declare affected scoring logic unresolved")
            stack.extend((child, depth + 1) for child in value if isinstance(child, (dict, list)))
