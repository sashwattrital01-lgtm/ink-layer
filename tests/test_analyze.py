"""Tests for the analyze module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))

from engine.predict import analyze


def test_analyze_returns_dict():
    """analyze({}) must return a dict with required top-level keys."""
    result = analyze({})
    required = {"metrics", "chart", "rows", "note", "extra"}
    for key in required:
        assert key in result, f"Missing key: {key}"


def test_analyze_metrics_four():
    """metrics must be a list of exactly four items."""
    result = analyze({})
    assert isinstance(result["metrics"], list)
    assert len(result["metrics"]) == 4


def test_analyze_metrics_structure():
    """Each metric must have label, value, unit, detail."""
    result = analyze({})
    for m in result["metrics"]:
        assert "label" in m
        assert "value" in m
        assert "unit" in m
        assert "detail" in m
        # value must be numeric or None
        v = m["value"]
        assert v is None or isinstance(v, (float, int))
        # math.finite check
        if v is not None:
            import math
            assert math.isfinite(v), f"Non-finite value: {v}"
        assert isinstance(m["label"], str)
        assert isinstance(m["detail"], str)
        assert isinstance(m["unit"], str)


def test_analyze_chart():
    """chart must have title, unit, a, b, points."""
    result = analyze({})
    ch = result["chart"]
    assert isinstance(ch["title"], str)
    assert isinstance(ch["unit"], str)
    assert isinstance(ch["a"], str)
    assert isinstance(ch["b"], str)
    assert isinstance(ch["points"], list)
    assert len(ch["points"]) > 0


def test_analyze_rows():
    """rows must be a list of flat dicts with consistent keys."""
    result = analyze({})
    assert isinstance(result["rows"], list)
    if result["rows"]:
        first_keys = set(result["rows"][0].keys())
        for row in result["rows"]:
            assert set(row.keys()) == first_keys


def test_analyze_extra():
    """extra must be a dict, note must be a string."""
    result = analyze({})
    assert isinstance(result["extra"], dict)
    assert isinstance(result["note"], str)


def test_analyze_with_params():
    """analyze with some params should still work."""
    result = analyze({"hidden_size": 256, "epochs": 3})
    assert "metrics" in result
    assert "chart" in result