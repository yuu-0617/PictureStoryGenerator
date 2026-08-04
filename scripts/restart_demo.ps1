$ErrorActionPreference = "Stop"

$connection = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -First 1

if ($connection) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($connection.OwningProcess)"
    if ($process.CommandLine -match "uvicorn.+app\.main:app") {
        Stop-Process -Id $connection.OwningProcess -Force
        Start-Sleep -Seconds 1
    }
    else {
        throw "Port 8000 is used by another application: $($process.CommandLine)"
    }
}

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "start_demo.ps1")
