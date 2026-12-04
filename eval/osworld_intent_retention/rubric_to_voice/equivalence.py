from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable
from urllib.parse import urlsplit

from .errors import ValidationError


OBJECT_TYPES = {
    "path", "url", "json_key", "opaque_identifier", "entity", "numeric_array",
    "date", "negation", "verbatim_text",
}
POLICY_VERSION = "typed-equivalence/v1"

_SPOKEN_SYMBOLS = {
    "slash": "/", "斜杠": "/", "underscore": "_", "下划线": "_",
    "dash": "-", "hyphen": "-", "连字符": "-", "dot": ".", "点": ".",
    "star": "*", "asterisk": "*", "星号": "*",
}
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_SMALL_NUMBERS = {name: value for value, name in enumerate((
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
))}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def policy_descriptor() -> dict[str, Any]:
    """Return the stable global policy sent to every retention judge."""
    return {
        "policy_version": POLICY_VERSION,
        "object_types": sorted(OBJECT_TYPES),
        "principles": [
            "Exact paths, JSON keys, opaque identifiers, and verbatim text remain case-sensitive after explicitly signaled spoken-symbol decoding.",
            "URL scheme and host are case-insensitive; user info, port, path, query, and fragment remain exact.",
            "Entity ASCII capitalization and spacing may vary only when the same constituent code points and order remain; Unicode compatibility characters remain distinct.",
            "Numeric arrays preserve shape, order, and every numeric value; dates must be unambiguous; negation polarity must survive.",
            "Never infer an expected answer, insert missing letters or values, or use the expected value to repair observed text.",
        ],
    }


def compare_typed(
    object_type: str,
    expected: Any,
    observed: Any,
    *,
    observed_form: str = "literal",
    task_rules: Iterable[dict[str, Any]] = (),
) -> bool | None:
    """Compare one explicitly observed value without fuzzy or expected-answer repair.

    ``None`` means the representation is genuinely ambiguous (currently ambiguous
    numeric dates), rather than permission to guess. Spoken-symbol decoding is
    opt-in so literal namespace components such as ``/tmp/slash`` stay literal.
    """
    if object_type not in OBJECT_TYPES:
        raise ValidationError(f"unknown equivalence object type {object_type!r}")
    if observed_form not in {"literal", "spoken_symbol_sequence"}:
        raise ValidationError("observed_form must be literal or spoken_symbol_sequence")
    for rule in task_rules:
        validate_equivalence_rule(rule)
        if rule.get("object_type") == object_type and rule.get("expected") == expected and rule.get("accepted") == observed:
            return True
    if not isinstance(expected, str) or not isinstance(observed, str):
        if object_type != "numeric_array":
            raise ValidationError(f"{object_type} comparison requires string values")
    decoded = decode_spoken_symbols(observed) if observed_form == "spoken_symbol_sequence" else observed
    if object_type in {"path", "json_key", "opaque_identifier", "verbatim_text"}:
        return expected == decoded
    if object_type == "url":
        return _url_key(expected) == _url_key(decoded)
    if object_type == "entity":
        return _entity_key(expected) == _entity_key(decoded)
    if object_type == "numeric_array":
        return _numeric_array(expected) == _numeric_array(decoded)
    if object_type == "date":
        left, right = _date_value(expected), _date_value(decoded)
        return None if left is None or right is None else left == right
    return _negation_value(expected) == _negation_value(decoded)


def decode_spoken_symbols(text: str) -> str:
    """Decode explicit, whitespace-delimited symbol words only."""
    if not isinstance(text, str):
        raise ValidationError("spoken-symbol input must be text")
    tokens = re.split(r"\s+", text.strip())
    return "".join(_SPOKEN_SYMBOLS.get(token.casefold(), token) for token in tokens)


def validate_equivalence_rule(rule: dict[str, Any]) -> None:
    """Reject aliases whose exact values do not belong to their declared type."""
    object_type = rule.get("object_type")
    if object_type not in OBJECT_TYPES:
        raise ValidationError(f"unknown equivalence object type {object_type!r}")
    expected, accepted = rule.get("expected"), rule.get("accepted")
    if object_type == "numeric_array":
        _numeric_array(expected); _numeric_array(accepted)
    elif not isinstance(expected, str) or not isinstance(accepted, str):
        raise ValidationError(f"{object_type} equivalence aliases require string values")
    elif object_type == "url":
        _url_key(expected); _url_key(accepted)
    elif object_type == "date":
        if _date_value(expected) is None or _date_value(accepted) is None:
            raise ValidationError("date equivalence aliases must use unambiguous valid dates")
    elif object_type == "negation":
        _negation_value(expected); _negation_value(accepted)


def _url_key(value: str) -> tuple[Any, ...]:
    try:
        parsed = urlsplit(value)
        if not parsed.scheme or not parsed.hostname:
            raise ValidationError(f"invalid absolute URL for typed comparison: {value!r}")
        return (
            parsed.scheme.casefold(), parsed.username, parsed.password, parsed.hostname.casefold(),
            parsed.port, parsed.path, parsed.query, parsed.fragment,
        )
    except ValueError as exc:
        raise ValidationError(f"invalid absolute URL for typed comparison: {value!r}") from exc


def _entity_key(value: str) -> str:
    # Entity policy permits spacing and ordinary ASCII capitalization changes.
    # Do not normalize or casefold Unicode: both operations can erase meaningful
    # compatibility distinctions (for example K/K, IV/Ⅳ, or ffi/ﬃ).
    compact = re.sub(r"\s+", "", value)
    return compact.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))


def _numeric_array(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = _spoken_number_array(value)
    if not isinstance(value, list):
        raise ValidationError("numeric_array must be an array")
    def normalize(item: Any) -> Any:
        if isinstance(item, list):
            return tuple(normalize(child) for child in item)
        if isinstance(item, bool):
            raise ValidationError("numeric_array cannot contain Boolean values")
        try:
            return Decimal(str(item))
        except (InvalidOperation, ValueError) as exc:
            raise ValidationError("numeric_array can contain only numbers and arrays") from exc
    return normalize(value)


def _spoken_number_array(value: str) -> list[Decimal]:
    match = re.fullmatch(r"\s*\[([^\[\]]*)\]\s*", value)
    if not match:
        raise ValidationError("numeric_array must be JSON or an explicit flat spoken-number array")
    elements = [item.strip() for item in match.group(1).split(",")]
    if not elements or any(not item for item in elements):
        raise ValidationError("spoken numeric_array has an empty element")
    return [_spoken_number(item) for item in elements]


def _spoken_number(value: str) -> Decimal:
    tokens = [token for token in re.split(r"[\s-]+", value.casefold()) if token and token != "and"]
    negative = bool(tokens and tokens[0] == "minus")
    if negative: tokens.pop(0)
    if not tokens:
        raise ValidationError("spoken number is empty")
    if "point" in tokens:
        point = tokens.index("point"); integer_tokens, decimal_tokens = tokens[:point], tokens[point + 1:]
        if not decimal_tokens or any(token not in _SMALL_NUMBERS or _SMALL_NUMBERS[token] > 9 for token in decimal_tokens):
            raise ValidationError("spoken decimal digits must be zero through nine")
    else:
        integer_tokens, decimal_tokens = tokens, []
    total = current = 0
    for token in integer_tokens or ["zero"]:
        if token in _SMALL_NUMBERS: current += _SMALL_NUMBERS[token]
        elif token in _TENS: current += _TENS[token]
        elif token == "hundred":
            if not current: raise ValidationError("hundred requires a leading number")
            current *= 100
        elif token == "thousand":
            if not current: raise ValidationError("thousand requires a leading number")
            total += current * 1000; current = 0
        else: raise ValidationError(f"unsupported spoken number token {token!r}")
    result = Decimal(total + current)
    if decimal_tokens:
        result += Decimal("0." + "".join(str(_SMALL_NUMBERS[token]) for token in decimal_tokens))
    return -result if negative else result


def _date_value(value: str) -> date | None:
    normalized = unicodedata.normalize("NFKC", value).strip()
    try:
        return date.fromisoformat(normalized)
    except ValueError:
        pass
    match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})(?:,)?\s+(\d{4})", normalized)
    if match and match.group(1).casefold() in _MONTHS:
        try:
            return date(int(match.group(3)), _MONTHS[match.group(1).casefold()], int(match.group(2)))
        except ValueError:
            return None
    # Slash-only numeric dates are deliberately ambiguous across locales.
    return None


def _negation_value(value: str) -> bool:
    normalized = re.sub(r"\s+", " ", value.strip().casefold())
    positive = {"affirmative", "positive", "must", "required", "allow", "allowed", "true"}
    negative = {"negative", "negated", "must not", "do not", "don't", "forbidden", "disallow", "false", "no"}
    if normalized in positive:
        return True
    if normalized in negative:
        return False
    raise ValidationError("negation comparison requires an explicit polarity value")
