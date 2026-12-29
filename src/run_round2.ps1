$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
$env:YOLO_OFFLINE='true'
& powershell.exe -NoProfile -File src/run_phase5_local.ps1 2
if ($LASTEXITCODE -ne 0) { throw 'Round 2 training stopped' }
& python src/round_analysis.py 2
if ($LASTEXITCODE -ne 0) { throw 'Round 2 analysis stopped' }
& .venv-det/Scripts/python.exe src/round_detector.py 2
if ($LASTEXITCODE -ne 0) { throw 'Round 2 timing stopped' }
Write-Output 'R2 complete'
