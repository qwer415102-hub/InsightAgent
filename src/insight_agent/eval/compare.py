import re
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel

from insight_agent.mcp_server.contracts import Cell

_INTEGER = re.compile(r"U?(?:TINY|SMALL|BIG|HUGE)?INT(?:EGER)?$")
_FLOAT_ABSOLUTE = Decimal("0.0000001")
_FLOAT_RELATIVE = Decimal("0.000000001")


class Rows(BaseModel, frozen=True):
    column_types: list[str]
    rows: list[list[Cell]]


def wire_cell(value) -> Cell:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _family(column_type: str) -> str:
    if _INTEGER.fullmatch(column_type):
        return "integer"
    if column_type.startswith("DECIMAL("):
        return "decimal"
    if column_type in {"FLOAT", "DOUBLE"}:
        return "float"
    if column_type in {"TIMESTAMP WITH TIME ZONE", "TIMESTAMPTZ"}:
        return "timestamp_tz"
    if column_type.startswith("TIMESTAMP"):
        return "timestamp"
    return column_type


def _cell(value: Cell, family: str):
    if value is None:
        return None
    if family in {"integer", "decimal", "float"}:
        if type(value) is bool:
            raise ValueError("Boolean is not a numeric result.")
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError("Non-finite numeric result.")
        if family == "integer" and number != number.to_integral_value():
            raise ValueError("Integer column contains a non-integer.")
        return number
    if family == "DATE":
        return date.fromisoformat(value)
    if family in {"timestamp", "timestamp_tz"}:
        timestamp = datetime.fromisoformat(value)
        if (timestamp.tzinfo is not None) != (family == "timestamp_tz"):
            raise ValueError("Unexpected timestamp time zone.")
        return timestamp.astimezone(timezone.utc) if timestamp.tzinfo else timestamp
    if family == "BOOLEAN" and type(value) is not bool:
        raise ValueError("Non-boolean in BOOLEAN column.")
    if family == "VARCHAR" and not isinstance(value, str):
        raise ValueError("Non-text in VARCHAR column.")
    return value


def _floating_equal(first, second, approximate: list[int]) -> bool:
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        if index not in approximate or left is None or right is None:
            if left != right:
                return False
        elif abs(left - right) > max(_FLOAT_ABSOLUTE, _FLOAT_RELATIVE * max(abs(left), abs(right))):
            return False
    return True


def results_equal(expected: Rows, actual: Rows, ordered: bool) -> bool:
    families = [_family(name) for name in expected.column_types]
    if families != [_family(name) for name in actual.column_types] or len(expected.rows) != len(actual.rows):
        return False
    try:
        left = [tuple(_cell(value, family) for value, family in zip(row, families, strict=True))
                for row in expected.rows]
        right = [tuple(_cell(value, family) for value, family in zip(row, families, strict=True))
                 for row in actual.rows]
    except (InvalidOperation, ValueError, TypeError):
        return False
    approximate = [index for index, family in enumerate(families) if family == "float"]
    if ordered:
        return all(_floating_equal(a, b, approximate) for a, b in zip(left, right, strict=True))
    if not approximate:
        return Counter(left) == Counter(right)

    # Match multiplicities even when several values fit a single floating-point tolerance.
    candidates = [[index for index, row in enumerate(right) if _floating_equal(value, row, approximate)]
                  for value in left]
    matched: dict[int, int] = {}

    def augment(index: int, seen: set[int]) -> bool:
        for target in candidates[index]:
            if target not in seen:
                seen.add(target)
                if target not in matched or augment(matched[target], seen):
                    matched[target] = index
                    return True
        return False

    return all(augment(index, set()) for index in range(len(left)))
