"""Rule-based indicator extraction for suspicious messages.

These indicators complement the ML classifier: they surface *why* a message
looks risky (links, urgency language, credential requests, money mentions)
in a form the explanation layer and the UI can show to the user.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

URL_RE = re.compile(r"https?://[^\s)\"'<>]+|www\.[^\s)\"'<>]+", re.IGNORECASE)
MONEY_RE = re.compile(
    r"(\$|Rs\.?|INR|₹)\s?[\d,]+(?:\.\d+)?|\b\d+\s?(?:dollars|rupees|lakh|crore)\b",
    re.IGNORECASE,
)

# Phrases that commonly appear in phishing / social-engineering messages.
SUSPICIOUS_PHRASES = [
    "verify your account",
    "verify your identity",
    "account suspended",
    "account will be closed",
    "account will be frozen",
    "account locked",
    "unusual activity",
    "suspicious activity",
    "click here",
    "click the link",
    "enter your password",
    "re-enter your",
    "confirm your identity",
    "update your billing",
    "payment failed",
    "share the otp",
    "share your otp",
    "one-time password",
    "password will expire",
    "password expires",
    "within 24 hours",
    "within 12 hours",
    "within 48 hours",
    "immediately",
    "action required",
    "final notice",
    "permanent lockout",
    "permanent account closure",
    "dear customer",
    "dear user",
    "confirm your bank details",
    "enter your card",
    "card cvv",
    "processing fee",
    "redelivery fee",
    "customs fee",
    "kyc verification",
    "complete your verification",
]

# Words that create time pressure.
URGENCY_WORDS = [
    "urgent", "immediately", "today", "now", "expires", "expire", "hurry",
    "limited", "deadline", "final notice", "last chance", "within 24 hours",
    "within 12 hours", "act now", "don't wait", "do not wait",
]

# Brands frequently impersonated; a brand mention + a link is a useful signal.
BRANDS = [
    "paypal", "microsoft", "apple", "amazon", "netflix", "google", "hdfc",
    "sbi", "icici", "axis bank", "facebook", "instagram", "whatsapp",
]

# Domains that look like lookalikes / throwaway hosts rather than real brands.
SUSPICIOUS_DOMAIN_HINTS = [
    "verify", "secure-login", "account-update", "login-confirm", "paypa1",
    ".xyz", ".top", ".click", "-secure.", "support-verify", "alert-verify",
]


@dataclass
class Indicators:
    """Structured indicators extracted from one message."""

    urls: list[str] = field(default_factory=list)
    suspicious_phrases: list[str] = field(default_factory=list)
    money_mentions: list[str] = field(default_factory=list)
    brands_mentioned: list[str] = field(default_factory=list)
    suspicious_domains: list[str] = field(default_factory=list)
    urgency_score: int = 0
    exclamation_count: int = 0
    caps_ratio: float = 0.0
    asks_for_credentials: bool = False
    asks_for_payment: bool = False
    highlights: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "urls": self.urls,
            "url_count": len(self.urls),
            "suspicious_phrases": self.suspicious_phrases,
            "money_mentions": self.money_mentions,
            "brands_mentioned": self.brands_mentioned,
            "suspicious_domains": self.suspicious_domains,
            "urgency_score": self.urgency_score,
            "exclamation_count": self.exclamation_count,
            "caps_ratio": round(self.caps_ratio, 3),
            "asks_for_credentials": self.asks_for_credentials,
            "asks_for_payment": self.asks_for_payment,
            "highlights": self.highlights,
        }


def _find_phrases(text_lower: str, phrases: list[str]) -> list[str]:
    return [p for p in phrases if p in text_lower]


def extract_indicators(text: str) -> Indicators:
    """Extract security indicators from raw message text."""
    if not text:
        return Indicators()

    lower = text.lower()
    urls = URL_RE.findall(text)
    money = MONEY_RE.findall(text)
    # findall with groups returns tuples; normalise to strings
    money_mentions = sorted({m[0] if isinstance(m, tuple) else m for m in money if m})
    if not money_mentions:
        money_mentions = sorted({m.group(0) for m in MONEY_RE.finditer(text)})

    suspicious = _find_phrases(lower, SUSPICIOUS_PHRASES)
    brands = [b for b in BRANDS if b in lower]
    suspicious_domains = [
        url for url in urls
        if any(hint in url.lower() for hint in SUSPICIOUS_DOMAIN_HINTS)
    ]
    urgency_score = sum(lower.count(w) for w in URGENCY_WORDS)
    exclamation_count = text.count("!")

    letters = [c for c in text if c.isalpha()]
    caps_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0

    credential_hints = [
        "password", "otp", "cvv", "pin", "credentials", "sign in to view",
        "enter your card", "bank details", "account number", "ifsc",
        # Identity/account "verification" via a link is credential harvesting.
        "verify your identity", "verify your account", "confirm your identity",
        "complete your verification", "kyc verification",
    ]
    asks_for_credentials = any(h in lower for h in credential_hints)
    payment_hints = [
        "pay a", "pay the", "processing fee", "redelivery fee", "customs fee",
        "make the payment", "pay now", "payment of", "small fee",
    ]
    asks_for_payment = any(h in lower for h in payment_hints) or (
        bool(money_mentions) and any(w in lower for w in ["pay", "fee", "charge"])
    )

    highlights: list[str] = []
    if suspicious_domains:
        highlights.append(
            f"Contains a link to a suspicious-looking domain: {suspicious_domains[0]}"
        )
    elif urls:
        highlights.append(f"Contains {len(urls)} link(s) — check the destination before clicking")
    if asks_for_credentials:
        highlights.append("Asks for credentials or sensitive details (password/OTP/card/bank info)")
    if asks_for_payment:
        highlights.append("Asks for a payment or fee")
    if suspicious:
        highlights.append(f"Uses pressure phrases such as '{suspicious[0]}'")
    if urgency_score >= 2:
        highlights.append("Creates urgency to make you act quickly")
    if brands and urls:
        highlights.append(f"Mentions {brands[0].title()} together with a link — possible impersonation")
    if money_mentions:
        highlights.append(f"Mentions money: {money_mentions[0]}")
    if exclamation_count >= 3:
        highlights.append("Heavy use of exclamation marks, common in spam")
    if caps_ratio > 0.3 and len(letters) > 20:
        highlights.append("Large amounts of capitalised text, common in spam")

    return Indicators(
        urls=urls,
        suspicious_phrases=suspicious,
        money_mentions=money_mentions,
        brands_mentioned=brands,
        suspicious_domains=suspicious_domains,
        urgency_score=urgency_score,
        exclamation_count=exclamation_count,
        caps_ratio=caps_ratio,
        asks_for_credentials=asks_for_credentials,
        asks_for_payment=asks_for_payment,
        highlights=highlights,
    )
