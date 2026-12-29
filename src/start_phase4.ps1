$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
$env:LABEL_STUDIO_DISABLE_SENTRY='1'
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED='true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=(Resolve-Path data/phase4/images).Path
if (!(Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue)){
Start-Process .venv-ls/Scripts/python.exe -ArgumentList '-m label_studio.server start --internal-host 127.0.0.1 --port 8080 --no-browser --data-dir ./ls_data' -WindowStyle Hidden -RedirectStandardError data/phase4/server.err -RedirectStandardOutput data/phase4/server.log
}
