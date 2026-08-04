$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$engine = Join-Path $projectRoot ".local\aivisspeech-engine-1.2.0\Windows-x64\run.exe"
$stdout = Join-Path $projectRoot ".local\logs\aivisspeech.stdout.log"
$stderr = Join-Path $projectRoot ".local\logs\aivisspeech.stderr.log"

if (-not (Test-Path -LiteralPath $engine)) {
    throw "AivisSpeech Engine was not found: $engine"
}

try {
    $version = Invoke-RestMethod -TimeoutSec 2 "http://127.0.0.1:10101/version"
    Write-Host "AivisSpeech Engine is already running: $version"
    exit 0
} catch {
    # Not running yet.
}

Start-Process `
    -WindowStyle Hidden `
    -FilePath $engine `
    -ArgumentList "--host", "127.0.0.1", "--port", "10101", "--load_all_models" `
    -WorkingDirectory (Split-Path $engine) `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr

Write-Host "AivisSpeech Engine started. Loading models..."
for ($attempt = 1; $attempt -le 30; $attempt++) {
    Start-Sleep -Seconds 2
    try {
        $version = Invoke-RestMethod -TimeoutSec 2 "http://127.0.0.1:10101/version"
        Write-Host "AivisSpeech Engine is ready: $version"
        exit 0
    } catch {
        # Keep waiting for a maximum of 60 seconds.
    }
}

throw "AivisSpeech Engine did not respond within 60 seconds. Check: $stderr"
