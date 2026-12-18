"""Shared pytest fixtures: a trained classifier and a TestClient.

Tests always run without an LLM key so the deterministic fallback explainer
is exercised and results are reproducible offline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Make the project root importable and guarantee offline (fallback) mode.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.pop("LLM_API_KEY", None)

from threatlens.ml import ThreatClassifier  # noqa: E402


@pytest.fixture(scope="session")
def classifier() -> ThreatClassifier:
    clf = ThreatClassifier()
    clf.ensure_loaded()
    return clf


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from threatlens.api import app

    with TestClient(app) as test_client:
        yield test_client
