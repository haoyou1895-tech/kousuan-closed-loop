$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
if (!(Test-Path data/phase5/predictions.json)) {throw 'Predictions are not ready.'}
if (!(Get-NetTCPConnection -LocalPort 8766 -State Listen -ErrorAction SilentlyContinue)) {
    Start-Process python.exe -ArgumentList 'src/phase5_items.py' -WindowStyle Hidden -RedirectStandardError data/phase5/items.err -RedirectStandardOutput data/phase5/items.log
}
