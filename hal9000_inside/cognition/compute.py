"""Bounded safe local computation engine for HAL 9000 (Run E).

Supports exact Decimal percentages, compound interest, unit conversions,
dates/timezones, descriptive statistics, and safe AST math expressions.
Strictly forbids eval(), exec(), attribute access, and shell execution.
"""

from __future__ import annotations

import ast
import datetime
import math
import operator
import re
import statistics
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Callable, Dict, Optional
from zoneinfo import ZoneInfo

_MAX_AST_NODES = 128
_MAX_EXPONENT = 1000

_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


@dataclass
class ComputeResult:
    kind: str
    value: Any
    formatted: str
    expression: str


def safe_eval_ast(expr: str) -> float:
    """Safely evaluate a bounded arithmetic expression using Python's ast module (no eval)."""
    cleaned = (expr or "").strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    tree = ast.parse(cleaned, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise ValueError("Expression exceeds AST node limit")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > _MAX_EXPONENT:
                    raise ValueError("Exponent out of safe bounds")
                return float(left ** right)
            if type(node.op) in _BIN_OPS:
                return float(_BIN_OPS[type(node.op)](left, right))
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f"Unsupported function: {node.func.id}")
            args = [_eval(a) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)


def _fmt_number(val: float | Decimal, decimals: int = 4) -> str:
    if isinstance(val, Decimal):
        q = val.normalize()
        s = format(q, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.{decimals}f}".rstrip("0").rstrip(".")


def compute_percentage(pct: str | float, base: str | float) -> ComputeResult:
    p = Decimal(str(pct))
    b = Decimal(str(base))
    res = (p * b / Decimal("100")).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return ComputeResult(
        kind="percentage",
        value=float(res),
        formatted=_fmt_number(res),
        expression=f"{p}% of {b}",
    )


def compute_compound_interest(
    principal: str | float,
    annual_rate_pct: str | float,
    years: str | float,
    compounds_per_year: int = 1,
) -> ComputeResult:
    p = Decimal(str(principal))
    r = Decimal(str(annual_rate_pct)) / Decimal("100")
    n = Decimal(str(max(1, int(compounds_per_year))))
    t = int(round(float(years)))
    if t < 0 or t > 200:
        raise ValueError("Years out of safe bounds")
    amount = (p * ((Decimal("1") + r / n) ** (int(n) * t))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ComputeResult(
        kind="compound_interest",
        value=float(amount),
        formatted=f"{amount:.2f}",
        expression=f"{p} * (1 + {annual_rate_pct}%/{n})^({n}*{t})",
    )


_LINEAR_UNITS: Dict[str, tuple[str, float]] = {
    # Length -> meters
    "m": ("length", 1.0),
    "meter": ("length", 1.0),
    "meters": ("length", 1.0),
    "km": ("length", 1000.0),
    "kilometer": ("length", 1000.0),
    "kilometers": ("length", 1000.0),
    "cm": ("length", 0.01),
    "mm": ("length", 0.001),
    "mi": ("length", 1609.344),
    "mile": ("length", 1609.344),
    "miles": ("length", 1609.344),
    "ft": ("length", 0.3048),
    "feet": ("length", 0.3048),
    "in": ("length", 0.0254),
    "inch": ("length", 0.0254),
    "inches": ("length", 0.0254),
    # Mass -> kg
    "kg": ("mass", 1.0),
    "g": ("mass", 0.001),
    "lb": ("mass", 0.45359237),
    "lbs": ("mass", 0.45359237),
    "pound": ("mass", 0.45359237),
    "pounds": ("mass", 0.45359237),
    "oz": ("mass", 0.028349523125),
    # Data -> bytes
    "b": ("data", 1.0),
    "kb": ("data", 1e3),
    "mb": ("data", 1e6),
    "gb": ("data", 1e9),
    "tb": ("data", 1e12),
    "kib": ("data", 1024.0),
    "mib": ("data", 1024.0 ** 2),
    "gib": ("data", 1024.0 ** 3),
    # Speed -> m/s
    "m/s": ("speed", 1.0),
    "km/h": ("speed", 1.0 / 3.6),
    "kph": ("speed", 1.0 / 3.6),
    "mph": ("speed", 0.44704),
}


def convert_units(value: float, src_unit: str, dst_unit: str) -> ComputeResult:
    u1 = src_unit.strip().lower()
    u2 = dst_unit.strip().lower()
    temp_aliases = {"c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k"}
    if u1 in temp_aliases and u2 in temp_aliases:
        t1, t2 = temp_aliases[u1], temp_aliases[u2]
        c = value if t1 == "c" else ((value - 32.0) * 5.0 / 9.0 if t1 == "f" else value - 273.15)
        out = c if t2 == "c" else (c * 9.0 / 5.0 + 32.0 if t2 == "f" else c + 273.15)
        return ComputeResult(
            kind="unit_conversion",
            value=round(out, 4),
            formatted=f"{_fmt_number(out, 2)} {dst_unit}",
            expression=f"{value} {src_unit} -> {dst_unit}",
        )
    if u1 not in _LINEAR_UNITS or u2 not in _LINEAR_UNITS:
        raise ValueError(f"Unsupported unit conversion: {src_unit} -> {dst_unit}")
    dim1, f1 = _LINEAR_UNITS[u1]
    dim2, f2 = _LINEAR_UNITS[u2]
    if dim1 != dim2:
        raise ValueError(f"Incompatible dimensions: {dim1} vs {dim2}")
    out = value * f1 / f2
    return ComputeResult(
        kind="unit_conversion",
        value=round(out, 6),
        formatted=f"{_fmt_number(out, 4)} {dst_unit}",
        expression=f"{value} {src_unit} -> {dst_unit}",
    )


def compute_days_between(date1_iso: str, date2_iso: str) -> ComputeResult:
    d1 = datetime.date.fromisoformat(date1_iso)
    d2 = datetime.date.fromisoformat(date2_iso)
    delta = abs((d2 - d1).days)
    return ComputeResult(
        kind="date_diff",
        value=delta,
        formatted=f"{delta} days",
        expression=f"|{date2_iso} - {date1_iso}|",
    )


def convert_timezone_time(iso_dt: str, src_tz: str, dst_tz: str) -> ComputeResult:
    dt = datetime.datetime.fromisoformat(iso_dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(src_tz))
    converted = dt.astimezone(ZoneInfo(dst_tz))
    return ComputeResult(
        kind="timezone",
        value=converted.isoformat(),
        formatted=converted.strftime("%Y-%m-%d %H:%M %Z"),
        expression=f"{iso_dt} {src_tz} -> {dst_tz}",
    )


def compute_stats(stat_name: str, numbers: list[float]) -> ComputeResult:
    if not numbers:
        raise ValueError("Empty number list")
    key = stat_name.strip().lower()
    if key in ("mean", "average", "avg", "moyenne"):
        val = statistics.mean(numbers)
    elif key in ("median", "médiane"):
        val = statistics.median(numbers)
    elif key in ("stdev", "std"):
        val = statistics.stdev(numbers) if len(numbers) >= 2 else 0.0
    elif key == "min":
        val = min(numbers)
    elif key == "max":
        val = max(numbers)
    elif key in ("sum", "somme"):
        val = sum(numbers)
    else:
        raise ValueError(f"Unsupported statistic: {stat_name}")
    return ComputeResult(
        kind="statistics",
        value=round(float(val), 6),
        formatted=_fmt_number(float(val), 4),
        expression=f"{key}({numbers})",
    )


def try_local_compute(query: str) -> Optional[ComputeResult]:
    """Attempt deterministic bounded local computation for a natural-language EN/FR query."""
    text = (query or "").strip()
    if not text:
        return None
    low = text.lower()

    # 1. Compound interest (EN/FR)
    m_ci = re.search(
        r"(?:compound interest|intérêts composés).*?(\d+(?:\.\d+)?).*?(?:at|à)\s*(\d+(?:\.\d+)?)\s*%.*?(?:for|over|sur)\s*(\d+)\s*(?:years?|ans?)",
        low,
    )
    if m_ci:
        try:
            return compute_compound_interest(m_ci.group(1), m_ci.group(2), m_ci.group(3))
        except (ValueError, InvalidOperation):
            pass

    # 2. Percentage: "15% of 480" or "20% de 350"
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:of|de|d')\s*(\d+(?:\.\d+)?)", low)
    if m_pct:
        try:
            return compute_percentage(m_pct.group(1), m_pct.group(2))
        except (ValueError, InvalidOperation):
            pass

    # 3. Unit conversion: "convert 42 km to miles" / "100 C to F"
    m_unit = re.search(
        r"(?:convert|convertis)?\s*(-?\d+(?:\.\d+)?)\s*([a-z/]+)\s*(?:to|in|en|vers)\s*([a-z/]+)",
        low,
    )
    if m_unit:
        try:
            return convert_units(float(m_unit.group(1)), m_unit.group(2), m_unit.group(3))
        except ValueError:
            pass

    # 4. Date difference: "days between 2026-01-01 and 2026-03-01"
    m_dates = re.search(r"(\d{4}-\d{2}-\d{2}).*?(\d{4}-\d{2}-\d{2})", low)
    if m_dates and any(w in low for w in ("days", "jours", "between", "entre")):
        try:
            return compute_days_between(m_dates.group(1), m_dates.group(2))
        except ValueError:
            pass

    # 5. Statistics: "mean of 10, 20, 30"
    m_stat = re.search(r"\b(mean|average|avg|moyenne|median|médiane|stdev|min|max|sum|somme)\b.*?(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)+)", low)
    if m_stat:
        nums = [float(x.strip()) for x in m_stat.group(2).split(",")]
        try:
            return compute_stats(m_stat.group(1), nums)
        except ValueError:
            pass

    # 6. Pure arithmetic expression
    m_expr = re.search(r"([\d\.\(\)\s]+(?:[\+\-\*/\^×÷][\d\.\(\)\s]+)+)", text)
    if m_expr:
        expr = m_expr.group(1).strip()
        if any(op in expr for op in "+-*/^×÷") and re.search(r"\d", expr):
            try:
                val = safe_eval_ast(expr)
                return ComputeResult(
                    kind="arithmetic",
                    value=val,
                    formatted=_fmt_number(val, 6),
                    expression=expr,
                )
            except Exception:
                pass

    return None
