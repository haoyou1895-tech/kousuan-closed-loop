from pathlib import Path
import json,hashlib
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
p=Path('reports/phase6/cards')
pages=json.loads((p/'protocol.json').read_text())['pages']
flags=[('1',n) for n in [3,12,24,25,30]]+[('4',13)]
def plot(file):
 fig,axes=plt.subplots(6,1,figsize=(9,8))
 for ax,(k,n) in zip(axes,flags):
  a,b,c,d=pages[k]['boxes'][n-1];x,y,r,t=a*610,b*814,c*610,d*814
  f=Path('data/external_candidates/'+k+'.jpg')
  assert hashlib.sha256(f.read_bytes()).hexdigest()==pages[k]['sha256']
  im=Image.open(f)
  ax.imshow(im,extent=(0,610,814,0));ax.set(xlim=(x-15,r+20),ylim=(t+10,y-10),aspect='auto')
  ax.add_patch(Rectangle((x,y),r-x,t-y,fill=False,color='red',lw=.9))
  ax.set_ylabel(str(n));print(n,x,y,r,t)
 fig.tight_layout(pad=.4);fig.savefig(p/file,dpi=110)
if __name__=='__main__':plot('before.png')
# Human review supplied IDs only. Top margins cover raised handwriting.
fix=[[74,169,237,204],[83,572,252,606],[349,444,504,477],[349,486,521,519],[349,704,509,742],[97,605,482,647]]
audit=[]
for (k,n),(a,b,c,d) in zip(flags,fix,strict=True):
 boxes=pages[k]['boxes']
 new=[a/610,b/814,c/610,d/814]
 audit.append(dict(page=k,index=n,old=boxes[n-1],new=new))
 boxes[n-1]=new
if __name__=='__main__':
 plot('after.png')
 sha=lambda file:hashlib.sha256((p/file).read_bytes()).hexdigest()
 (p/'review.json').write_text(json.dumps(dict(protocol=sha('protocol.json'),predictions=sha('detection.json'),human_flags_ai_adjustments=audit,pages=pages),indent=2))
 from phase2_metrics import score_page
 import numpy as np
 from scipy.optimize import linear_sum_assignment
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
    if threshold==.5:
     lab=lambda z:[dict(box=v,text='x') for v in z]
     assert n==score_page(lab(pages[k]['boxes']),lab(r['predictions']))['correct']
     print(arm,k,n,len(a)-n,b.shape[1]-n)
    rows.append(dict(model=arm,page=k,iou=threshold,matched=n,missed=len(a)-n,extra=b.shape[1]-n))
  print([sum(x['matched'] for x in rows if x['model']==arm and x['iou']==t) for t in [.4,.5,.6]])
 (p/'reviewed_scores.json').write_text(json.dumps(rows,indent=2))
