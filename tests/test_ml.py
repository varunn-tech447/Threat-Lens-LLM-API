"""Tests for the TF-IDF + Logistic Regression classifier."""

from threatlens.ml import LABELS, load_dataset

PHISHING_TEXT = (
    "Dear Customer, your bank account will be frozen unless you complete KYC "
    "verification. Submit your details here: http://bank-alert-verify.xyz/kyc"
)
SPAM_TEXT = (
    "Congratulations! You have won $10,000 in our international lottery draw. "
    "Claim your prize now before it expires!"
)
LEGIT_TEXT = (
    "Hi team, please find the minutes of today's meeting attached. "
    "Action items are listed on page 2."
)


def test_dataset_loads_balanced():
    df = load_dataset()
    assert len(df) >= 150
    counts = df["label"].value_counts()
    for label in LABELS:
        assert counts[label] >= 40, f"too few examples for {label}"


def test_predicts_phishing(classifier):
    prediction = classifier.predict(PHISHING_TEXT)
    assert prediction.label == "phishing"
    assert prediction.confidence > 0.5


def test_predicts_spam(classifier):
    prediction = classifier.predict(SPAM_TEXT)
    assert prediction.label == "spam"


def test_predicts_legit(classifier):
    prediction = classifier.predict(LEGIT_TEXT)
    assert prediction.label == "legit"


def test_probabilities_sum_to_one(classifier):
    prediction = classifier.predict(PHISHING_TEXT)
    assert set(prediction.probabilities) == set(LABELS)
    assert abs(sum(prediction.probabilities.values()) - 1.0) < 1e-6
    assert 0.0 <= prediction.confidence <= 1.0


def test_model_info(classifier):
    info = classifier.model_info()
    assert "Logistic Regression" in info["model_type"]
    assert info["labels"] == LABELS
    assert info["dataset_rows"] >= 150
    assert info["held_out_accuracy"] > 0.8
