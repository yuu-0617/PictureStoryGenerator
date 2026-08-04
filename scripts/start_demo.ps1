param(
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$engineScript = Join-Path $PSScriptRoot "start_aivisspeech.ps1"
& powershell -ExecutionPolicy Bypass -File $engineScript

$apiRunning = $true
try {
    Invoke-RestMethod -TimeoutSec 2 "http://127.0.0.1:8000/api/v1/health" | Out-Null
}
catch {
    $apiRunning = $false
}

if (-not $apiRunning) {
    $stdout = Join-Path $projectRoot ".local\logs\web.stdout.log"
    $stderr = Join-Path $projectRoot ".local\logs\web.stderr.log"
    $arguments = @(
        "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    )
    Start-Process -WindowStyle Hidden -FilePath "python" -ArgumentList $arguments -WorkingDirectory $projectRoot -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    Start-Sleep -Seconds 4
}

try {
    $health = Invoke-RestMethod -TimeoutSec 10 "http://127.0.0.1:8000/api/v1/health"
    Write-Host "Web API is ready: $($health.status)"
}
catch {
    throw "Web API failed to start. Check .local\logs\web.stderr.log."
}

$demoUrl = "http://127.0.0.1:8000/static/demo.html"
Write-Host "Demo URL: $demoUrl"
if (-not $NoOpen) {
    Start-Process $demoUrl
}
