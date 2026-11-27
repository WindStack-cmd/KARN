# Deployment and Local Setup

## Backend

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn ml.main:app --host 127.0.0.1 --port 8001
```

## Frontend

In a second terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

`frontend/.env` defaults `VITE_API_URL=http://127.0.0.1:8001` (matching the default in `frontend/src/lib/api.js`), so the frontend connects to port `8001` automatically with zero manual environment tweaks.

Open `http://127.0.0.1:5173`.

For a production bundle:

```powershell
cd frontend
npm.cmd run build
```

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The API does not require credentials for local use unless `API_KEY` is
configured. Do not commit real credentials; use `.env.example` and
`frontend/.env.example` as configuration references.

## Troubleshooting

- If the dashboard says API unavailable, confirm the backend is running on
  `http://127.0.0.1:8001` (matching `VITE_API_URL`) and click Retry / refresh.
- If the forecast model is unavailable, verify
  `models/forecast/ridge_model.pkl` exists.
- Scikit-learn version alignment is documented in `requirements.txt` and
  `CHANGELOG_FIXES.md`.
