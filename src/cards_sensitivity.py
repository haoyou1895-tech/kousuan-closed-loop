from pathlib import Path
import numpy as np,json
from scipy.optimize import linear_sum_assignment
p=Path('reports/phase6/cards')
pages=json.loads((p/'protocol.json').read_text())['pages']
rows=[]
for arm,results in json.loads((p/'detection.json').read_text()).items():
 for k,r in results.items():
  a=np.array(pages[k]['boxes'])[:,None,:];b=np.array(r['predictions'])[None,:,:]
  area=lambda x:np.prod(x[...,2:]-x[...,:2],axis=-1)
  x=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
  iou=x/(area(a)+area(b)-x)
  for threshold in [.4,.5,.6]:
   w=(iou>=threshold)*(100+iou)
   n=int((w[linear_sum_assignment(-w)]>0).sum())
   if threshold==.5:assert n==r['matched']
   rows.append(dict(model=arm,page=k,iou=threshold,matched=n,missed=len(a)-n,extra=b.shape[1]-n))
 print(arm,[sum(x['matched'] for x in rows if x['model']==arm and x['iou']==t) for t in [.4,.5,.6]])
(p/'sensitivity.json').write_text(json.dumps(rows,indent=2))
