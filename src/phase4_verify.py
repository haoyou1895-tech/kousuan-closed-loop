"""Freeze reference geometry and show all unmatched boxes for adjudication."""
from phase4_report import *
from phase4_prepare import read
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
pages=json.loads((OUT/'timed_snapshot.json').read_text())
review=json.loads((D/'review.json').read_text())
snap=OUT/'review_snapshot.json'
if not snap.exists():
    c=client()
    refs={}
    for name,tid in review['ids'].items():
        status,a=collect(c,tid,review['pid'],False)
        assert status=='ok'
        refs[name]=dict(task=tid,annotation=a['id'],updated=a['updated_at'],boxes=convert(a['result']))
    with snap.open('x') as f: json.dump(refs,f,indent=2)
refs=json.loads(snap.read_text())
fig,axes=plt.subplots(1,3,figsize=(12,3),layout='constrained')
idx=0
for p,row in zip(pages,read(OUT/'pages.csv')):
    ref=refs[p['name']]
    assert ref['annotation']==int(row['reference']) and p['annotation']==int(row['annotation'])
    g=np.array([r['box'] for r in ref['boxes']])
    v=np.array([r['box'] for r in p['actual']])
    inter=np.maximum(0,np.minimum(g[:,None,2:],v[:,2:])-np.maximum(g[:,None,:2],v[:,:2])).prod(2)
    area=lambda x:(x[:,2:]-x[:,:2]).prod(1)
    iou=inter/(area(g)[:,None]+area(v)-inter)
    ii,jj=linear_sum_assignment((iou>=.5)*100+iou,maximize=True)
    missed=set(range(len(g)))-set(ii[iou[ii,jj]>=.5])
    assert len(missed)==int(row['missed'])
    for i in sorted(missed):
        a=axes[idx];idx+=1
        im=Image.open(D/'images'/p['name'])
        w,h=im.size
        a.imshow(im,extent=[0,w,h,0])
        for box in g:
            x,y,r,b=box*[w,h,w,h]
            a.add_patch(Rectangle((x,y),r-x,b-y,fill=False,edgecolor='#0086ff',lw=1))
        x,y,r,b=g[i]*[w,h,w,h]
        print(p['task'],i,g[i],iou[i].max())
        a.add_patch(Rectangle((x,y),r-x,b-y,fill=False,edgecolor='red',lw=2))
        a.set_xlim(max(0,x-.1*w),min(w,r+.1*w));a.set_ylim(min(h,b+.09*h),max(0,y-.09*h))
        a.set_title(f"Review {ref['task']}   #{i+1}   IoU {iou[i].max():.3f}");a.axis('off')
fig.savefig(OUT/'review_check.png',dpi=110)
