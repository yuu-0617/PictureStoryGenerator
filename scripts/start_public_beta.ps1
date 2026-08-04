param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $projectRoot ".local\logs"
$webStdout = Join-Path $logs "public-beta.stdout.log"
$webStderr = Join-Path $logs "public-beta.stderr.log"
$tunnelLog = Join-Path $logs "cloudflared.log"
$cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"

New-Item -ItemType Directory -Force -Path $logs | Out-Null
Set-Location $projectRoot

& powershell -ExecutionPolicy Bypass -File (
    Join-Path $PSScriptRoot "start_aivisspeech.ps1"
)

$localUrl = "http://127.0.0.1:$Port"
$apiReady = $false
try {
    $health = Invoke-RestMethod -TimeoutSec 3 "$localUrl/api/v1/health"
    $apiReady = $health.status -in @("ready", "demo_ready")
} catch {
    $apiReady = $false
}

if (-not $apiReady) {
    Start-Process `
        -WindowStyle Hidden `
        -FilePath "python" `
        -ArgumentList @(
            "-m", "uvicorn", "app.main:app",
            "--host", "127.0.0.1",
            "--port", "$Port",
            "--proxy-headers",
            "--forwarded-allow-ips", "127.0.0.1"
        ) `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $webStdout `
        -RedirectStandardError $webStderr

    for ($attempt = 1; $attempt -le 20; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $health = Invoke-RestMethod -TimeoutSec 3 "$localUrl/api/v1/health"
            $apiReady = $true
            break
        } catch {
            # Keep waiting for the web process.
        }
    }
}

if (-not $apiReady) {
    throw "Web API did not start. Check $webStderr"
}
if ($health.status -ne "ready") {
    throw "AI or TTS is not ready: $($health | ConvertTo-Json -Compress)"
}
if (-not (Test-Path -LiteralPath $cloudflared)) {
    throw "cloudflared is not installed: $cloudflared"
}

Remove-Item -LiteralPath $tunnelLog -Force -ErrorAction SilentlyContinue
Start-Process `
    -WindowStyle Hidden `
    -FilePath $cloudflared `
    -ArgumentList @(
        "tunnel", "--no-autoupdate",
        "--url", $localUrl,
        "--logfile", $tunnelLog,
        "--loglevel", "info"
    ) `
    -WorkingDirectory $projectRoot

$publicUrl = $null
for ($attempt = 1; $attempt -le 30; $attempt++) {
    Start-Sleep -Seconds 1
    if (Test-Path -LiteralPath $tunnelLog) {
        $match = Select-String -Path $tunnelLog `
            -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" |
            Select-Object -First 1
        if ($match) {
            $publicUrl = $match.Matches[0].Value
            break
        }
    }
}

if (-not $publicUrl) {
    throw "Public URL was not created. Check $tunnelLog"
}

Write-Host ""
Write-Host "Private beta is online:"
Write-Host "$publicUrl/static/demo.html"
Write-Host ""
Write-Host "Keep this PC, AivisSpeech, the API, and cloudflared running."
Write-Host "Quick Tunnel URLs are temporary and intended for beta testing only."
