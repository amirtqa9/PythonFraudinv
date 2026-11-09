# PythonFraudinv

A FastAPI service that scores transactions using account relationships and graph based fraud signals.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API. Use `POST /api/v1/transactions` to add and score a transaction, or `GET /api/v1/graph/stats` for graph metrics.

Run the startup and scoring regression test with `python3 -m unittest discover -s tests -v`.
