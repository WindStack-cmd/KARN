# KARN Frontend Dashboard

React + Vite research dashboard for KARN solar flare monitoring.

- Connects to the FastAPI backend at `http://127.0.0.1:8001/api` (configured in `frontend/.env` via `VITE_API_URL=http://127.0.0.1:8001` and normalized in `src/lib/api.js`).
- Displays real processed Aditya-L1 telemetry, Phase A/B causal nowcasting catalogues and Historical Replay, exploratory classifier status, Ridge 120s forecasting, and data/model provenance.

## Commands

```powershell
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1 --port 5173
npm.cmd run lint
npm.cmd run build
```

See the root [README.md](../README.md) and [DEPLOYMENT.md](../DEPLOYMENT.md) for full setup and scientific notes.
