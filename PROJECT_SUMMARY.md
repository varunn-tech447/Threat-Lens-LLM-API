# ThreatLens — AI-Powered Email & Message Threat Analysis API

**One-line summary:** A FastAPI service that classifies emails/messages as spam, phishing, or legitimate using TF-IDF + Logistic Regression, extracts security indicators (suspicious links, credential requests, urgency tactics), and explains each verdict in plain English via an LLM layer with a fully offline fallback — with a Streamlit demo UI and a 26-test pytest suite.

## Resume / portfolio description (paste-ready)

**ThreatLens — AI-Powered Email Threat Analysis API** (Python, FastAPI, scikit-learn, Streamlit)
Built an end-to-end threat-analysis API that classifies messages as spam/phishing/legitimate (TF-IDF + Logistic Regression, 95% held-out accuracy on a 210-example labelled dataset), extracts rule-based security indicators such as lookalike domains and credential requests, and generates plain-English explanations and recommended actions through an OpenAI-compatible LLM layer with a deterministic offline fallback. Shipped with a Streamlit UI, Docker support, and a 26-test pytest suite.

## Tech stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic
- **ML:** scikit-learn (TF-IDF vectorizer + Logistic Regression), pandas, joblib
- **LLM layer:** httpx calls to any OpenAI-compatible chat API (env-configured), template-based fallback explainer
- **Frontend:** Streamlit
- **Quality/ops:** pytest (26 tests), Docker, Git

## Features

- `POST /analyze` — classification with confidence + per-class probabilities, indicators, explanation, recommended action
- `GET /health` and `GET /model-info` — liveness, model metrics, explanation mode
- Indicator extraction: URLs, lookalike/suspicious domains, pressure phrases, credential & payment requests, urgency score, money mentions
- LLM explanations with structured JSON prompting; automatic fallback when no key is configured or the call fails
- Model trains on API startup if missing; `train.py` CLI for retraining with metrics
- Streamlit UI with one-click sample messages (phishing / spam / legit)

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py                                  # optional; API auto-trains
uvicorn threatlens.api:app --port 8000           # API + docs at /docs
streamlit run app.py                             # demo UI (second terminal)
python -m pytest tests/ -q                       # test suite
```

Optional LLM explanations: set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`) — see `.env.example`. Without a key, the offline fallback explainer is used.

## Background

Extends the email spam-classification work from my AI/ML & Data Analytics internship at ACS Foundation (TF-IDF with Naive Bayes / Logistic Regression / SVM comparison), adding an explanation layer aimed at non-technical users. The bundled dataset is a small, self-authored teaching dataset (210 balanced examples); metrics are reported honestly as pipeline sanity checks, not production benchmarks.

**Author:** Varun Tej Kallaganti — B.Tech CSE, ICFAI Tech Hyderabad (2027) · github.com/varunn-tech447
