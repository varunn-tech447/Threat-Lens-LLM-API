"""Explanation layer: LLM-generated plain-English explanations.

If an OpenAI-compatible API key is configured via environment variables
(``LLM_API_KEY``, ``LLM_BASE_URL``, ``LLM_MODEL``), the explainer asks the
model to explain the classification and recommend an action. Without a key
— or if the call fails for any reason — it falls back to a deterministic,
template-based explainer, so the demo runs fully offline and tests are
reproducible. No API key is ever hardcoded.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import httpx

from .features import Indicators
from .ml import Prediction

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
REQUEST_TIMEOUT_SECONDS = 20.0


@dataclass
class Explanation:
    explanation: str
    recommended_action: str
    source: str  # "llm" or "fallback"

    def to_dict(self) -> dict:
        return {
            "explanation": self.explanation,
            "recommended_action": self.recommended_action,
            "explanation_source": self.source,
        }


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY", "").strip())


# ---------------------------------------------------------------------------
# Deterministic fallback explainer (offline, no key required)
# ---------------------------------------------------------------------------

def fallback_explanation(text: str, prediction: Prediction, indicators: Indicators) -> Explanation:
    """Build an explanation from the classification + extracted indicators."""
    label = prediction.label
    pct = round(prediction.confidence * 100)
    reasons = indicators.highlights[:3]

    if label == "phishing":
        opening = (
            f"This message looks like a phishing attempt (model confidence {pct}%). "
            "Phishing messages try to trick you into revealing passwords, OTPs, "
            "card or bank details, or into clicking a fake login link."
        )
        action = (
            "Do not click any links or share any codes. Open the official app or "
            "website yourself to check your account, and report the message as phishing."
        )
    elif label == "spam":
        opening = (
            f"This message looks like spam (model confidence {pct}%). "
            "It is promotional or scam-style content designed to get you to "
            "spend money, join a scheme, or hand over personal details."
        )
        action = (
            "Ignore and delete it. Do not pay any fee, join the scheme, or share "
            "personal details. Mark it as spam so similar messages are filtered."
        )
    else:
        opening = (
            f"This message looks legitimate (model confidence {pct}%). "
            "It reads like normal communication without the pressure tactics, "
            "credential requests, or suspicious links seen in scam messages."
        )
        action = (
            "No action needed. As always, if a message ever asks for passwords "
            "or OTPs, verify through the official app or website instead."
        )

    if reasons:
        reason_text = " Signals detected: " + "; ".join(reasons) + "."
    else:
        reason_text = " No strong scam signals were detected in the text."

    return Explanation(
        explanation=opening + reason_text,
        recommended_action=action,
        source="fallback",
    )


# ---------------------------------------------------------------------------
# LLM explainer (OpenAI-compatible chat completions)
# ---------------------------------------------------------------------------

def _build_prompt(text: str, prediction: Prediction, indicators: Indicators) -> str:
    probs = ", ".join(f"{k}={v:.2f}" for k, v in prediction.probabilities.items())
    signals = "; ".join(indicators.highlights) or "none detected"
    return (
        "You are a cybersecurity assistant explaining an automated email threat "
        "classification to a non-technical user.\n\n"
        f"Message:\n\"\"\"\n{text}\n\"\"\"\n\n"
        f"Classifier result: label={prediction.label}, confidence={prediction.confidence:.2f} "
        f"(probabilities: {probs}).\n"
        f"Detected signals: {signals}.\n\n"
        "Respond with ONLY a JSON object with two keys:\n"
        '{"explanation": "<2-3 plain-English sentences on why this classification '
        'makes sense, referencing the signals>", "recommended_action": "<1-2 sentences '
        'telling the user exactly what to do next>"}\n'
        "Do not repeat the whole message. Do not invent facts not present above."
    )


def _parse_llm_response(content: str) -> Explanation | None:
    try:
        data = json.loads(content)
        explanation = str(data.get("explanation", "")).strip()
        action = str(data.get("recommended_action", "")).strip()
        if explanation and action:
            return Explanation(explanation=explanation, recommended_action=action, source="llm")
    except (json.JSONDecodeError, AttributeError):
        pass
    # If the model ignored the JSON instruction, use its text as the explanation.
    cleaned = content.strip()
    if cleaned:
        return Explanation(
            explanation=cleaned,
            recommended_action="Follow the guidance above, and verify anything account-related through the official app or website.",
            source="llm",
        )
    return None


def llm_explanation(text: str, prediction: Prediction, indicators: Indicators) -> Explanation | None:
    """Call the configured LLM; return None on any failure (caller falls back)."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)

    try:
        response = httpx.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": "You explain email threat classifications clearly and concisely."},
                    {"role": "user", "content": _build_prompt(text, prediction, indicators)},
                ],
                "temperature": 0.2,
                "max_tokens": 300,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except Exception:
        # Network error, bad key, rate limit, malformed payload — all fall back.
        return None

    return _parse_llm_response(content)


def explain(text: str, prediction: Prediction, indicators: Indicators) -> Explanation:
    """Explain a classification, preferring the LLM when configured."""
    result = llm_explanation(text, prediction, indicators)
    if result is not None:
        return result
    return fallback_explanation(text, prediction, indicators)
