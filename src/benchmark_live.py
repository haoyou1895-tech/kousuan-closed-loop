from pathlib import Path
import json,os
os.environ['HOMEWORK_RUNS']='reports/phase6/latency'
from live_service import predict
from fastapi import UploadFile
old=json.loads(Path('data/live/2045552856963247/prediction.json').read_text())
times=[]
for _ in range(3):
    with Path('models/r0_s42/dataset/images/val/102.jpg').open('rb') as stream:
        result=predict(UploadFile(stream))
    assert result['rows']==old['rows']
    times.append(result['seconds'])
    print(times,flush=True)
Path('reports/phase6/runtime.json').write_text(json.dumps(times))
