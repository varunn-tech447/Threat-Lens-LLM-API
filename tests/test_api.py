"""End-to-end API tests using FastAPI's TestClient."""

PHISHING_TEXT = (
    "Dear Customer, your PayPal account has been temporarily suspended. "
    "Verify your identity immediately at http://paypa1-secure.com/verify"
)
LEGIT_TEXT = (
    "Hi Priya, the project review meeting has been rescheduled to Friday at 3 PM. "
    "Please update your calendar."
)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["labels"] == ["legit", "phishing", "spam"]
    assert data["held_out_accuracy"] > 0.8
    assert "explanation_mode" in data


def test_analyze_phishing(client):
    response = client.post("/analyze", json={"text": PHISHING_TEXT})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "phishing"
    assert data["confidence"] > 0.5
    assert data["indicators"]["url_count"] == 1
    assert data["indicators"]["asks_for_credentials"] is True
    assert data["explanation"]
    assert data["recommended_action"]
    assert data["explanation_source"] == "fallback"


def test_analyze_legit(client):
    response = client.post("/analyze", json={"text": LEGIT_TEXT})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "legit"
    assert data["indicators"]["url_count"] == 0


def test_analyze_with_subject(client):
    response = client.post(
        "/analyze",
        json={"subject": "Urgent: verify your account", "text": PHISHING_TEXT},
    )
    assert response.status_code == 200
    assert response.json()["label"] == "phishing"


def test_analyze_rejects_empty_text(client):
    response = client.post("/analyze", json={"text": ""})
    assert response.status_code == 422
