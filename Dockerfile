FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY firespread ./firespread
COPY scripts ./scripts

ENV PYTHONUNBUFFERED=1
# Weight submission is opt-in. Pass --submit explicitly from a validator host that holds the wallet.
CMD ["python", "scripts/run_live_cycle.py"]
