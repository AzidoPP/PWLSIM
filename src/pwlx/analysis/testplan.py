"""Plain-text and JSON verification-plan runner."""

from __future__ import annotations

from dataclasses import dataclass, field
import ast
import csv
import json
import math
import operator
from pathlib import Path

@dataclass(frozen=True)
class PlanTest:
    name: str
    analysis: str = ""
    parameters: dict = field(default_factory=dict)
    measure: object = None
    limit: object = None
    condition: object = None
    objective: str = ""


@dataclass
class PlanResult:
    rows: list[dict]

    @property
    def passed(self):
        return sum(bool(row["pass"]) for row in self.rows)

    @property
    def failed(self):
        return len(self.rows) - self.passed

    def csv(self):
        if not self.rows:
            return ""
        fields = list(self.rows[0])
        lines = []
        from io import StringIO
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(self.rows)
        return stream.getvalue()

    def text(self):
        lines = [f"{self.passed}/{len(self.rows)} tests passed"]
        for row in self.rows:
            lines.append(f"{'PASS' if row['pass'] else 'FAIL'} {row['name']}: {row['value']} ({row.get('reason','')})")
        return "\n".join(lines)


def _from_json(value):
    if isinstance(value, dict):
        tests = value.get("tests", [value])
    else:
        tests = value
    return tuple(PlanTest(str(item.get("name", item.get("label", f"test_{i}"))),
                          str(item.get("analysis", "")), dict(item.get("parameters", item.get("params", {}))),
                          item.get("measure"), item.get("limit"), item.get("condition"),
                          str(item.get("objective", ""))) for i, item in enumerate(tests))


def parse_plan(plan):
    """Parse JSON or a pipe/tab-separated plain-text plan.

    Plain-text rows use ``name | analysis | measure | limit``.  Additional
    ``key=value`` fields in the row become analysis parameters.
    """
    if isinstance(plan, (tuple, list)) and all(isinstance(item, PlanTest) for item in plan):
        return tuple(plan)
    # a plan text (it has line breaks) is never taken for a file name: on Linux a long text is an invalid path
    if isinstance(plan, Path) or (isinstance(plan, str) and chr(10) not in plan and Path(plan).exists()):
        text = Path(plan).read_text(encoding="utf-8")
    else:
        text = str(plan)
    try:
        return _from_json(json.loads(text))
    except (json.JSONDecodeError, TypeError):
        tests = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("*"):
                continue
            sep = "|" if "|" in line else "\t"
            parts = [part.strip() for part in line.split(sep)]
            if len(parts) < 2:
                continue
            params = {}
            for item in parts[4:]:
                if "=" in item:
                    name, value = item.split("=", 1)
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                    params[name.strip()] = value
            tests.append(PlanTest(parts[0], parts[1], params,
                                  parts[2] if len(parts) > 2 and parts[2] else None,
                                  parts[3] if len(parts) > 3 and parts[3] else None))
        return tuple(tests)


_EQUAL_RTOL = 1e-9

_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: None, ast.NotEq: None}


def _number(item, what):
    if isinstance(item, bool) or not isinstance(item, (int, float, str)):
        raise ValueError(f"limit {what} must be a number, got {item!r}")
    number = float(item)
    if not math.isfinite(number):
        raise ValueError(f"limit {what} must be finite, got {item!r}")
    return number


def _equal(value, target):
    return abs(value - target) <= _EQUAL_RTOL * abs(target)


def _expression(value, text):
    """A comparison limit such as 'x < 5', 'value >= 1e-3', '1 <= x <= 2', 'x > 0 and x < 3' or '< 5' (the measured
    value implied on the left).  Only comparisons of the measured value (x / value) with numeric constants, joined by
    and / or / not, are accepted; anything else is an error, nothing is executed."""
    source = text.strip()
    if source[:1] in "<>=!":
        source = "x " + source
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"limit {text!r} is not a comparison: {error.msg}") from None

    def operand(node):
        if isinstance(node, ast.Name) and node.id in ("x", "value"):
            return value
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and \
                isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = operand(node.operand)
            return -inner if isinstance(node.op, ast.USub) else inner
        raise ValueError(f"limit {text!r}: only the measured value (x / value) and numbers may be compared")

    def truth(node):
        if isinstance(node, ast.BoolOp):
            parts = [truth(item) for item in node.values]
            return all(parts) if isinstance(node.op, ast.And) else any(parts)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not truth(node.operand)
        if isinstance(node, ast.Compare):
            left = operand(node.left)
            for op, right_node in zip(node.ops, node.comparators):
                right = operand(right_node)
                kind = type(op)
                if kind not in _COMPARE:
                    raise ValueError(f"limit {text!r}: unsupported comparison {kind.__name__}")
                if kind is ast.Eq:
                    held = _equal(left, right)
                elif kind is ast.NotEq:
                    held = not _equal(left, right)
                else:
                    held = _COMPARE[kind](left, right)
                if not held:
                    return False
                left = right
            return True
        raise ValueError(f"limit {text!r} is not a comparison of the measured value")

    return truth(tree.body)


def _limit(value, limit):
    """(pass, reason) of a measured value against a limit: None / '' (no limit), a number or numeric text
    (equality within 1e-9 of |target|: a target 0 needs exactly 0), a pair [low, high], a dict with keys min / max /
    equals, JSON of a dict or a pair in text, or a comparison expression of the measured value (see _expression).  A
    limit that is none of these, a range or dict whose minimum exceeds its maximum, and a non-finite measured value
    raise ValueError (the plan row fails with that reason) -- it never passes by default."""
    if not math.isfinite(value):
        raise ValueError("a measurement must be finite")
    if limit is None or (isinstance(limit, str) and not limit.strip()):
        return True, ""
    if isinstance(limit, str):
        text = limit.strip()
        if text[:1] in "{[":
            try:
                limit = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"limit {text!r} is not valid JSON: {error.msg}") from None
        else:
            try:
                limit = float(text)
            except ValueError:
                ok = _expression(value, text)
                return ok, "" if ok else f"not {text}"
    if isinstance(limit, dict):
        unknown = set(limit) - {"min", "max", "equals"}
        if unknown or not limit:
            raise ValueError(f"limit keys must be min / max / equals, got {sorted(limit) or 'none'}")
        if "min" in limit and "max" in limit and _number(limit["min"], "min") > _number(limit["max"], "max"):
            raise ValueError("minimum exceeds maximum")
        if "min" in limit and value < _number(limit["min"], "min"):
            return False, f"below min {limit['min']}"
        if "max" in limit and value > _number(limit["max"], "max"):
            return False, f"above max {limit['max']}"
        if "equals" in limit and not _equal(value, _number(limit["equals"], "equals")):
            return False, f"!= {limit['equals']}"
        return True, ""
    if isinstance(limit, (list, tuple)):
        if len(limit) != 2:
            raise ValueError(f"a range limit needs [low, high], got {limit!r}")
        low, high = _number(limit[0], "low"), _number(limit[1], "high")
        if low > high:
            raise ValueError("minimum exceeds maximum")
        ok = low <= value <= high
        return ok, "" if ok else f"outside [{limit[0]}, {limit[1]}]"
    target = _number(limit, "target")
    ok = _equal(value, target)
    return ok, "" if ok else f"!= {limit}"


def run_plan(plan, *, runner=None, analyse=None, output_csv=None, output_text=None):
    """Run arbitrary tests and optionally write CSV and human-readable tables."""
    tests = parse_plan(plan)
    if runner is None:
        if analyse is None:
            raise ValueError("provide runner(test) or analyse")
        runner = lambda test: analyse(test.parameters)
    rows = []
    for test in tests:
        try:
            result = runner(test)
            if test.measure is None:
                value = result
            elif callable(test.measure):
                value = test.measure(result)
            elif hasattr(result, "scalars") and test.measure in result.scalars:
                value = result.scalars[test.measure]
            elif hasattr(result, "avg"):
                value = result.avg(test.measure)
            else:
                from .measure import measure
                value = measure(result, test.measure)
            ok, reason = _limit(float(value), test.limit)
            rows.append({"name": test.name, "analysis": test.analysis, "value": float(value),
                         "pass": bool(ok), "reason": reason})
        except Exception as error:
            rows.append({"name": test.name, "analysis": test.analysis, "value": "",
                         "pass": False, "reason": f"{type(error).__name__}: {error}"})
    result = PlanResult(rows)
    if output_csv is not None:
        Path(output_csv).write_text(result.csv(), encoding="utf-8")
    if output_text is not None:
        Path(output_text).write_text(result.text(), encoding="utf-8")
    return result


__all__ = ["PlanTest", "PlanResult", "parse_plan", "run_plan"]
