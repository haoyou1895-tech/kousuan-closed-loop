$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
$until=(Get-Date).AddHours(2)
while (!(Test-Path 'reports/submission/r3_matched_s44.ocr.json')) {
 if ((Get-Date) -gt $until) {throw 'Missing OCR output'}
 Start-Sleep -Seconds 30
}
Start-Sleep -Seconds 4
foreach ($file in 'locked_run','locked_score','group_contrast','submit_report','submit_pack') {
 python "src/$file.py" *> "reports/submission_$file.log"
 if($LASTEXITCODE -ne 0){Get-Content "reports/submission_$file.log" -Tail 6;throw $file}
}
& ./src/export_submit.ps1
python src/verify_submit.py *> reports/submission_verify.log
Get-Content reports/submission_verify.log -Tail 3
Get-Content reports/submission_submit_pack.log -Tail 1
if($LASTEXITCODE -ne 0){throw 'layout'}

