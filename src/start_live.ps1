$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
& ./src/start_phase4.ps1
if (!(Get-NetTCPConnection -LocalPort 8783 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process python.exe -ArgumentList 'src/live_service.py' -WindowStyle Hidden -RedirectStandardOutput reports/phase6/live3.log -RedirectStandardError reports/phase6/live3.err
}
