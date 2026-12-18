FROM python:3.12-slim

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY threatlens/ ./threatlens/
COPY data/ ./data/
COPY train.py .

# Train the model at build time so the container starts instantly.
RUN python train.py

EXPOSE 8000

# LLM_API_KEY etc. can be passed at runtime: docker run -e LLM_API_KEY=...
CMD ["uvicorn", "threatlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
