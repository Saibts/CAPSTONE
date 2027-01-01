# One-click launcher for the AUV Battery Digital Twin web dashboard.
$ErrorActionPreference = "SilentlyContinue"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$ServerScript = Join-Path $ProjectDir "run_server.ps1"
$Url = "http://127.0.0.1:8000"
$HealthUrl = "$Url/api/health"

function Test-DashboardReady {
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

# If already running, just open the browser right away.
if (Test-DashboardReady) {
    Start-Process $Url
    exit 0
}

if (-not (Test-Path $VenvPython)) {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show(
        "Python virtual environment not found at:`n$VenvPython",
        "AUV Battery Digital Twin",
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Error
    ) | Out-Null
    exit 1
}

# Start the FastAPI server in a minimized console window so it stays easy to stop from the taskbar.
Start-Process -FilePath "powershell.exe" `
    -ArgumentList "-NoProfile -NoExit -ExecutionPolicy Bypass -File `"$ServerScript`"" `
    -WorkingDirectory $ProjectDir `
    -WindowStyle Minimized

# Wait up to 25 seconds for the server to become ready before opening the browser.
$Deadline = (Get-Date).AddSeconds(25)
while ((Get-Date) -lt $Deadline) {
    if (Test-DashboardReady) {
        Start-Process $Url
        exit 0
    }
    Start-Sleep -Milliseconds 300
}

# Fallback: open URL anyway if it took longer to warm up ONNX/PyTorch.
Start-Process $Url
exit 0
