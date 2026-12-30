# VectorLineLab 1-Click Launcher (Windows PowerShell)
$ErrorActionPreference = "Stop"
$ProjectDir = "C:\Users\rock9\.gemini\antigravity\scratch\vector-line-lab"
$Url = "http://127.0.0.1:8765"

function Test-ServerReady {
    try {
        $resp = Invoke-WebRequest -Uri "$Url/api/health" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

Write-Host "=== VectorLineLab Launcher ===" -ForegroundColor Cyan

if (Test-ServerReady) {
    Write-Host "VectorLineLab server is already running at $Url" -ForegroundColor Green
    Start-Process $Url
    exit 0
}

Write-Host "Starting local FastAPI GPU server in $ProjectDir ..." -ForegroundColor Yellow
Set-Location $ProjectDir
$env:PYTHONPATH = "src"

# Open browser automatically in background once server binds port 8765
Start-Job -ScriptBlock {
    param($targetUrl)
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $r = Invoke-WebRequest -Uri "$targetUrl/api/health" -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) {
                Start-Process $targetUrl
                break
            }
        } catch {}
    }
} -ArgumentList $Url | Out-Null

Write-Host "Keep this window open while using VectorLineLab. Press Ctrl+C to stop." -ForegroundColor Gray
uv run python -m vector_line_lab.server
