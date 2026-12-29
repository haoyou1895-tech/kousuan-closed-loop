$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
while (!(Select-String -Path data/phase5/run2.log -SimpleMatch 'R2 complete' -Quiet)) {
    if ((Get-Item data/phase5/run2.err).Length -gt 0) {throw 'Check R2 stderr'}
    Start-Sleep -Seconds 45
}
& powershell.exe -NoProfile -File src/run_phase5_local.ps1 3
if ($LASTEXITCODE -ne 0) {throw 'R3 training stopped'}
& python src/round_analysis.py 3
if ($LASTEXITCODE -ne 0) {throw 'R3 analysis stopped'}
& .venv-det/Scripts/python.exe src/round_detector.py 3
if ($LASTEXITCODE -ne 0) {throw 'R3 timing stopped'}
Write-Output 'R3 complete'
