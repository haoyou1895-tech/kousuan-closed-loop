import json,shutil
from pathlib import Path
from live_bridge import publish
from phase5_items import normalize
src=Path('data/live/2045552856963247')
dst=Path('reports/phase6/bridge_test')
if not dst.exists():shutil.copytree(src,dst)
pred=json.loads((dst/'prediction.json').read_text())
i=max(range(len(pred['rows'])),key=lambda j:pred['rows'][j]['box'][1])
print(i,pred['rows'][i])
fb=normalize(pred,dict(id=pred['id'],ok=False,seconds=1,items=[dict(row=i,types=['多框'])]))
(dst/'feedback.json').write_text(json.dumps(fb))
a=publish(dst,'P6-QA-DEV')
b=publish(dst,'P6-QA-DEV')
assert a==b
print(a)
