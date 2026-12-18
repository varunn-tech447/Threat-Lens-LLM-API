"""Streamlit UI for ThreatLens.

Run the API first (uvicorn threatlens.api:app --port 8000), then:
    streamlit run app.py

The API base URL can be overridden with the THREATLENS_API_URL env var.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("THREATLENS_API_URL", "http://localhost:8000").rstrip("/")

SAMPLES = {
    "Phishing example": (
        "Dear Customer, your PayPal account has been temporarily suspended due to "
        "unusual activity. Verify your identity immediately at "
        "http://paypa1-secure.com/verify or your account will be closed within 24 hours."
    ),
    "Spam example": (
        "Congratulations! You have won $5,000 in our international lottery draw. "
        "Claim your prize now before it expires! Pay only a small processing fee to receive it."
    ),
    "Legit example": (
        "Hi Priya, the project review meeting has been rescheduled to Friday at 3 PM "
        "in Room 204. Please update your calendar and bring the latest report draft."
    ),
}

LABEL_STYLE = {
    "phishing": ("🔴 Phishing", "error"),
    "spam": ("🟠 Spam", "warning"),
    "legit": ("🟢 Legitimate", "success"),
}


def call_api(text: str, subject: str | None) -> dict | None:
    payload: dict = {"text": text}
    if subject:
        payload["subject"] = subject
    try:
        response = httpx.post(f"{API_URL}/analyze", json=payload, timeout=30.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as exc:
        st.error(
            f"Could not reach the ThreatLens API at {API_URL}. "
            f"Start it with: uvicorn threatlens.api:app --port 8000\n\nDetails: {exc}"
        )
        return None


def render_result(result: dict) -> None:
    label = result["label"]
    title, kind = LABEL_STYLE.get(label, (label, "info"))
    getattr(st, kind)(f"**{title}** — confidence {result['confidence']:.0%}")

    probs = result["probabilities"]
    cols = st.columns(3)
    for col, name in zip(cols, ["legit", "phishing", "spam"]):
        col.metric(name.title(), f"{probs.get(name, 0):.0%}")

    indicators = result["indicators"]
    st.subheader("Detected indicators")
    if indicators["highlights"]:
        for item in indicators["highlights"]:
            st.markdown(f"- {item}")
    else:
        st.markdown("- No strong scam signals detected.")

    detail_cols = st.columns(2)
    with detail_cols[0]:
        st.markdown("**Links found**")
        st.write(indicators["urls"] or "None")
        st.markdown("**Suspicious phrases**")
        st.write(indicators["suspicious_phrases"] or "None")
    with detail_cols[1]:
        st.markdown("**Asks for credentials**")
        st.write("Yes" if indicators["asks_for_credentials"] else "No")
        st.markdown("**Asks for payment**")
        st.write("Yes" if indicators["asks_for_payment"] else "No")
        st.markdown("**Urgency score**")
        st.write(indicators["urgency_score"])

    st.subheader("Explanation")
    st.write(result["explanation"])
    st.caption(f"Explanation source: {result['explanation_source']}")

    st.subheader("Recommended action")
    st.info(result["recommended_action"])


def main() -> None:
    st.set_page_config(page_title="ThreatLens", page_icon="🛡️", layout="centered")
    st.title("🛡️ ThreatLens")
    st.markdown(
        "AI-powered email & message threat analysis — ML classification "
        "(spam / phishing / legit) with an LLM explanation layer."
    )

    if "message_text" not in st.session_state:
        st.session_state.message_text = ""

    st.markdown("**Try a sample:**")
    sample_cols = st.columns(len(SAMPLES))
    for col, (name, text) in zip(sample_cols, SAMPLES.items()):
        if col.button(name):
            st.session_state.message_text = text

    subject = st.text_input("Subject (optional)", placeholder="e.g. Urgent: verify your account")
    text = st.text_area(
        "Message text",
        key="message_text",
        height=180,
        placeholder="Paste an email or message here…",
    )

    if st.button("Analyse message", type="primary"):
        if not text.strip():
            st.warning("Please paste a message first.")
        else:
            with st.spinner("Analysing…"):
                result = call_api(text, subject or None)
            if result:
                render_result(result)

    with st.sidebar:
        st.markdown("### About")
        st.markdown(
            "ThreatLens combines a TF-IDF + Logistic Regression classifier "
            "with rule-based indicator extraction and an LLM explainer "
            "(offline template fallback when no API key is configured)."
        )
        st.markdown(f"API: `{API_URL}`")


if __name__ == "__main__":
    main()
