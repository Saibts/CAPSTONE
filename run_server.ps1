# Runs the AUV Battery Digital Twin FastAPI server (close this window to stop).
$Host.UI.RawUI.WindowTitle = "AUV Battery Digital Twin Server (Close to Stop)"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectDir
& (Join-Path $ProjectDir ".venv\Scripts\python.exe") -m uvicorn src.web_app:app --host 127.0.0.1 --port 8000
