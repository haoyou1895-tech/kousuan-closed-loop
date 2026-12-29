param([ValidateRange(1,3)][int]$Round=1)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot/.."
& .venv-det/Scripts/python.exe -c "import numpy as np; assert all(np._core._multiarray_umath.__cpu_features__[k] for k in ('SSE3','AVX2'))"
if ($LASTEXITCODE -ne 0) {throw 'CPU check failed'}
$env:POLARS_SKIP_CPU_CHECK='1'
$env:YOLO_OFFLINE='true'
& python -u src/phase5_train.py $Round
exit $LASTEXITCODE
