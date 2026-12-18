"""Tests for the explanation layer, focused on the offline fallback."""

import os

from threatlens.features import extract_indicators
from threatlens.llm import explain, fallback_explanation, llm_configured
from threatlens.ml import Prediction

PHISHING_TEXT = (
    "Your account will be closed within 24 hours. Verify your identity at "
    "http://secure-verify-login.com/verify and enter your password."
)
LEGIT_TEXT = "Reminder: your assignment is due this Sunday at 11:59 PM."


def _prediction(label: str, confidence: float = 0.9) -> Prediction:
    probs = {"legit": 0.05, "phishing": 0.05, "spam": 0.05}
    probs[label] = confidence
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}
    return Prediction(label=label, confidence=probs[label], probabilities=probs)


def test_no_key_means_not_configured(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert llm_configured() is False


def test_fallback_phishing_mentions_risk_and_action():
    indicators = extract_indicators(PHISHING_TEXT)
    result = fallback_explanation(PHISHING_TEXT, _prediction("phishing"), indicators)
    assert result.source == "fallback"
    assert "phishing" in result.explanation.lower()
    assert "do not click" in result.recommended_action.lower()


def test_fallback_legit_is_reassuring():
    indicators = extract_indicators(LEGIT_TEXT)
    result = fallback_explanation(LEGIT_TEXT, _prediction("legit"), indicators)
    assert "legitimate" in result.explanation.lower()
    assert "no action needed" in result.recommended_action.lower()


def test_fallback_spam_advises_delete():
    indicators = extract_indicators("Win $5,000 now! Limited offer, claim your prize!")
    result = fallback_explanation("Win $5,000 now!", _prediction("spam"), indicators)
    assert "spam" in result.explanation.lower()
    assert "delete" in result.recommended_action.lower()


def test_explain_uses_fallback_without_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    indicators = extract_indicators(PHISHING_TEXT)
    result = explain(PHISHING_TEXT, _prediction("phishing"), indicators)
    assert result.source == "fallback"


def test_explain_falls_back_when_llm_unreachable(monkeypatch):
    # A bogus key + unreachable base URL must degrade gracefully to fallback.
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-real")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    indicators = extract_indicators(PHISHING_TEXT)
    result = explain(PHISHING_TEXT, _prediction("phishing"), indicators)
    assert result.source == "fallback"
    assert result.explanation
