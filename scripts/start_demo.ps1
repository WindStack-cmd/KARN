# Launch KARN backend (port 8001) and frontend (port 5173) in two windows
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Frontend = Join-Path $Root "frontend"

Write-Host "Starting KARN FastAPI backend on http://127.0.0.1:8001 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root'; & '$Python' -m uvicorn ml.main:app --host 127.0.0.1 --port 8001"

Write-Host "Starting KARN React/Vite frontend on http://127.0.0.1:5173 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Frontend'; npm.cmd run dev -- --host 127.0.0.1 --port 5173"

Write-Host "Demo windows launched. Open http://127.0.0.1:5173 in your browser."
