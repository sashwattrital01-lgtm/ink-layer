"""Tests for the catalog module."""

import sys
from pathlib import Path

# Ensure engine is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))

from engine.catalog import catalog


def test_catalog_returns_all_keys():
    """catalog() must return all required keys."""
    c = catalog()
    required = ["title", "description", "source", "source_url", "snapshot", "methods", "controls"]
    for key in required:
        assert key in c, f"Missing key: {key}"


def test_catalog_types():
    """Check catalog key types."""
    c = catalog()
    assert isinstance(c["title"], str)
    assert isinstance(c["description"], str)
    assert isinstance(c["source"], str)
    assert isinstance(c["source_url"], str)
    assert isinstance(c["snapshot"], str)
    assert isinstance(c["methods"], list)
    assert isinstance(c["controls"], list)


def test_catalog_source_url():
    """source_url must be an absolute public URL."""
    c = catalog()
    assert c["source_url"].startswith("http")


def test_catalog_methods_nonempty():
    """methods list must be non-empty."""
    c = catalog()
    assert len(c["methods"]) > 0


def test_catalog_controls_nonempty():
    """controls list must be non-empty and each must have a key."""
    c = catalog()
    assert len(c["controls"]) > 0
    for ctrl in c["controls"]:
        assert "key" in ctrl