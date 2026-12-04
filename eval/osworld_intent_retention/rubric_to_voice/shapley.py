from __future__ import annotations

import math
from fractions import Fraction
from itertools import combinations
from typing import Any, Callable, Iterable

from .errors import ValidationError
from .score_model import as_fraction, evaluate_score_model, validate_score_model_resources

Polynomial = dict[frozenset[str], Fraction]
MAX_POLYNOMIAL_TERMS = 65_536
MAX_POLYNOMIAL_OPERATIONS = 500_000


class _PolynomialBudget:
    def __init__(self) -> None: self.operations = 0
    def charge(self, operations: int, projected_terms: int = 0) -> None:
        self.operations += operations
        if self.operations > MAX_POLYNOMIAL_OPERATIONS or projected_terms > MAX_POLYNOMIAL_TERMS:
            raise ValidationError("score-model polynomial expansion exceeds deterministic resource budget; declare affected scoring logic unresolved")


def exact_shapley(players: Iterable[str], game: Callable[[frozenset[str]], Fraction], *, direct_limit: int = 16) -> dict[str, Fraction]:
    """Bounded direct exact enumeration, retained as the reference cross-check."""
    ordered = tuple(players)
    if len(set(ordered)) != len(ordered):
        raise ValidationError("Shapley players must be unique")
    n = len(ordered)
    if n > direct_limit:
        raise ValidationError(f"direct exact Shapley is bounded to {direct_limit} players; declare unsupported composition as unresolved scoring logic")
    denominator = math.factorial(n) if n else 1
    result: dict[str, Fraction] = {}
    for player in ordered:
        others = tuple(item for item in ordered if item != player)
        allocation = Fraction()
        for size in range(n):
            coefficient = Fraction(math.factorial(size) * math.factorial(n - size - 1), denominator)
            for subset in combinations(others, size):
                coalition = frozenset(subset)
                allocation += coefficient * (game(coalition | {player}) - game(coalition))
        result[player] = allocation
    _check_efficiency(ordered, result, game(frozenset(ordered)) - game(frozenset()))
    return result


def exact_shapley_score_model(model: dict[str, Any], players: Iterable[str], *, crosscheck_limit: int = 12, direct_limit: int = 16) -> tuple[dict[str, Fraction], str]:
    """Compute exact Shapley at WCB scale through a multilinear score polynomial."""
    ordered = tuple(players)
    if len(set(ordered)) != len(ordered):
        raise ValidationError("Shapley players must be unique")
    try:
        polynomial = score_model_polynomial(model)
    except _PolynomialUnsupported:
        subset_sum = _subset_sum_shapley(model, ordered)
        if subset_sum is not None:
            allocation = subset_sum
            expected = evaluate_score_model(model, frozenset(ordered)) - evaluate_score_model(model, frozenset())
            _check_efficiency(ordered, allocation, expected)
            if len(ordered) <= crosscheck_limit:
                direct = exact_shapley(ordered, lambda coalition: evaluate_score_model(model, coalition))
                if direct != allocation:
                    raise ValidationError("subset-sum and direct exact-Shapley algorithms disagree")
            return allocation, "symmetry_grouped_subset_sum_dynamic_programming"
        if len(ordered) > direct_limit:
            raise ValidationError(f"score-model composition has no scalable exact Shapley algorithm above {direct_limit} players; declare affected criteria as unresolved scoring logic")
        return exact_shapley(ordered, lambda coalition: evaluate_score_model(model, coalition), direct_limit=direct_limit), "direct_coalition_enumeration"
    allocation = {player: Fraction() for player in ordered}
    for monomial, coefficient in polynomial.items():
        if not monomial:
            continue
        share = coefficient / len(monomial)
        for player in monomial:
            if player not in allocation:
                raise ValidationError(f"polynomial references unknown Shapley player {player!r}")
            allocation[player] += share
    expected = evaluate_score_model(model, frozenset(ordered)) - evaluate_score_model(model, frozenset())
    _check_efficiency(ordered, allocation, expected)
    if len(ordered) <= crosscheck_limit:
        direct = exact_shapley(ordered, lambda coalition: evaluate_score_model(model, coalition))
        if direct != allocation:
            raise ValidationError("polynomial and direct exact-Shapley algorithms disagree")
        return allocation, "polynomial_expansion_crosschecked_direct"
    return allocation, "polynomial_expansion"


def score_model_polynomial(node: dict[str, Any]) -> Polynomial:
    validate_score_model_resources(node)
    return _score_model_polynomial(node, _PolynomialBudget())


def _score_model_polynomial(node: dict[str, Any], budget: _PolynomialBudget) -> Polynomial:
    op = node.get("op")
    if op == "constant":
        return {frozenset(): as_fraction(node["value"])}
    if op == "criterion":
        unsatisfied = as_fraction(node["unsatisfied"])
        return _clean({frozenset(): unsatisfied, frozenset({node["criterion_id"]}): as_fraction(node["satisfied"]) - unsatisfied})
    if op == "add":
        result: Polynomial = {}
        for arg in node["args"]:
            result = _add(result, _score_model_polynomial(arg, budget), budget)
        return result
    if op == "subtract":
        return _add(_score_model_polynomial(node["left"], budget), _scale(_score_model_polynomial(node["right"], budget), Fraction(-1), budget), budget)
    if op == "multiply":
        result: Polynomial = {frozenset(): Fraction(1)}
        for arg in node["args"]:
            result = _multiply(result, _score_model_polynomial(arg, budget), budget)
        return result
    if op == "gate":
        indicator = {frozenset({node["criterion_id"]}): Fraction(1)}
        unsatisfied = _score_model_polynomial(node["when_unsatisfied"], budget)
        difference = _add(_score_model_polynomial(node["when_satisfied"], budget), _scale(unsatisfied, Fraction(-1), budget), budget)
        return _add(unsatisfied, _multiply(indicator, difference, budget), budget)
    if op == "branch":
        condition = _condition_polynomial(node["condition"], budget)
        false_branch = _score_model_polynomial(node["when_false"], budget)
        difference = _add(_score_model_polynomial(node["when_true"], budget), _scale(false_branch, Fraction(-1), budget), budget)
        return _add(false_branch, _multiply(condition, difference, budget), budget)
    if op in {"minimum", "maximum"}:
        raise _PolynomialUnsupported
    raise ValidationError(f"unsupported score-model op: {op!r}")


def condition_polynomial(node: dict[str, Any]) -> Polynomial:
    validate_score_model_resources(node)
    return _condition_polynomial(node, _PolynomialBudget())


def _condition_polynomial(node: dict[str, Any], budget: _PolynomialBudget) -> Polynomial:
    op = node.get("op")
    if op == "criterion_satisfied":
        return {frozenset({node["criterion_id"]}): Fraction(1)}
    if op == "not":
        return _add({frozenset(): Fraction(1)}, _scale(_condition_polynomial(node["arg"], budget), Fraction(-1), budget), budget)
    if op == "all":
        result: Polynomial = {frozenset(): Fraction(1)}
        for arg in node["args"]:
            result = _multiply(result, _condition_polynomial(arg, budget), budget)
        return result
    if op == "any":
        none: Polynomial = {frozenset(): Fraction(1)}
        for arg in node["args"]:
            none = _multiply(none, _add({frozenset(): Fraction(1)}, _scale(_condition_polynomial(arg, budget), Fraction(-1), budget), budget), budget)
        return _add({frozenset(): Fraction(1)}, _scale(none, Fraction(-1), budget), budget)
    raise ValidationError(f"unsupported condition op: {op!r}")


def _add(left: Polynomial, right: Polynomial, budget: _PolynomialBudget) -> Polynomial:
    budget.charge(len(right), len(left) + len(right))
    result = dict(left)
    for monomial, coefficient in right.items():
        result[monomial] = result.get(monomial, Fraction()) + coefficient
    return _clean(result)


def _scale(polynomial: Polynomial, scalar: Fraction, budget: _PolynomialBudget) -> Polynomial:
    budget.charge(len(polynomial), len(polynomial))
    return _clean({monomial: coefficient * scalar for monomial, coefficient in polynomial.items()})


def _multiply(left: Polynomial, right: Polynomial, budget: _PolynomialBudget) -> Polynomial:
    budget.charge(len(left) * len(right), len(left) * len(right))
    result: Polynomial = {}
    for left_term, left_coefficient in left.items():
        for right_term, right_coefficient in right.items():
            term = left_term | right_term
            result[term] = result.get(term, Fraction()) + left_coefficient * right_coefficient
    return _clean(result)


def _clean(polynomial: Polynomial) -> Polynomial:
    return {monomial: coefficient for monomial, coefficient in polynomial.items() if coefficient}


def _check_efficiency(players: tuple[str, ...], allocation: dict[str, Fraction], expected: Fraction) -> None:
    actual = sum(allocation.values(), Fraction())
    if set(allocation) != set(players) or actual != expected:
        raise ValidationError(f"Shapley efficiency failed: allocations={actual}, full-minus-empty={expected}")


def _subset_sum_shapley(model: dict[str, Any], players: tuple[str, ...]) -> dict[str, Fraction] | None:
    """Exact cap/floor allocations with subset-sum DP and weight symmetry."""
    if model.get("op") not in {"minimum", "maximum"} or len(model.get("args", [])) != 2:
        return None
    left, right = model["args"]
    if left.get("op") == "constant":
        boundary, linear = as_fraction(left["value"]), right
    elif right.get("op") == "constant":
        boundary, linear = as_fraction(right["value"]), left
    else:
        return None
    try:
        polynomial = score_model_polynomial(linear)
    except _PolynomialUnsupported:
        return None
    if any(len(term) > 1 for term in polynomial):
        return None
    base = polynomial.get(frozenset(), Fraction())
    weights = {player: polynomial.get(frozenset({player}), Fraction()) for player in players}
    represented = {next(iter(term)) for term in polynomial if term}
    if represented - set(players):
        return None
    transform = min if model["op"] == "minimum" else max
    factorial, n = math.factorial, len(players)
    denominator = factorial(n) if n else 1
    result: dict[str, Fraction] = {}
    by_weight: dict[Fraction, list[str]] = {}
    for player, weight in weights.items():
        by_weight.setdefault(weight, []).append(player)
    for weight, symmetric_players in by_weight.items():
        representative = symmetric_players[0]
        states: dict[tuple[int, Fraction], int] = {(0, Fraction()): 1}
        for other in (item for item in players if item != representative):
            other_weight = weights[other]
            updated = dict(states)
            for (size, total), count in states.items():
                key = (size + 1, total + other_weight)
                updated[key] = updated.get(key, 0) + count
            states = updated
        allocation = Fraction()
        for (size, total), count in states.items():
            coefficient = Fraction(factorial(size) * factorial(n - size - 1), denominator)
            allocation += count * coefficient * (transform(base + total + weight, boundary) - transform(base + total, boundary))
        for player in symmetric_players:
            result[player] = allocation
    return result


class _PolynomialUnsupported(Exception):
    pass
