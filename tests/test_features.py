"""Tests for rule-based indicator extraction."""

from threatlens.features import extract_indicators

PHISHING_TEXT = (
    "Dear Customer, your PayPal account has been temporarily suspended due to "
    "unusual activity. Verify your identity immediately at "
    "http://paypa1-secure.com/verify or your account will be closed within 24 hours."
)

LEGIT_TEXT = (
    "Hi Priya, the project review meeting has been rescheduled to Friday at 3 PM "
    "in Room 204. Please update your calendar and bring the latest report draft."
)


def test_extracts_urls():
    indicators = extract_indicators(PHISHING_TEXT)
    assert indicators.urls == ["http://paypa1-secure.com/verify"]


def test_flags_suspicious_domain():
    indicators = extract_indicators(PHISHING_TEXT)
    assert indicators.suspicious_domains, "lookalike domain should be flagged"
    assert any("suspicious-looking domain" in h for h in indicators.highlights)


def test_detects_suspicious_phrases_and_credentials():
    indicators = extract_indicators(PHISHING_TEXT)
    assert "verify your identity" in indicators.suspicious_phrases
    assert indicators.asks_for_credentials is True


def test_detects_urgency():
    indicators = extract_indicators(PHISHING_TEXT)
    assert indicators.urgency_score >= 2


def test_detects_money_and_payment():
    indicators = extract_indicators(
        "You won $5,000! Pay a small processing fee of $50 to claim your prize now."
    )
    assert indicators.money_mentions
    assert indicators.asks_for_payment is True


def test_legit_message_has_few_signals():
    indicators = extract_indicators(LEGIT_TEXT)
    assert indicators.urls == []
    assert indicators.asks_for_credentials is False
    assert indicators.asks_for_payment is False
    assert indicators.suspicious_domains == []


def test_empty_text_is_safe():
    indicators = extract_indicators("")
    assert indicators.urls == []
    assert indicators.highlights == []


def test_to_dict_shape():
    data = extract_indicators(PHISHING_TEXT).to_dict()
    for key in ["urls", "url_count", "suspicious_phrases", "highlights", "urgency_score"]:
        assert key in data
    assert data["url_count"] == 1
