"""Diagnostic comparisons, not independent ground truth."""
from phase4_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
from scipy.optimize import linear_sum_assignment
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False})
fig,ax=plt.subplots(4,3,figsize=(12,7),layout='constrained')
for a in ax.flat: a.axis('off')
idx=0
checks=[]
for p,t in zip(pages,json.loads((D/'plan.json').read_text())):
    g=np.array([[float(r[k]) for k in ('x1','y1','x2','y2')] for r in labels if r['page']==Path(t['file']).stem])
    for key in ('actual','model'):
        if not p[key]: continue
        v=np.array([r['box'] for r in p[key]])
        lo=np.maximum(v[:,None,:2],g[:,:2])
        hi=np.minimum(v[:,None,2:],g[:,2:])
        inter=np.maximum(0,hi-lo).prod(2)
        area=lambda x:(x[:,2:]-x[:,:2]).prod(1)
        iou=inter/(area(v)[:,None]+area(g)-inter)
        vals={}
        for threshold in (.4,.5,.6,.75):
            ii,jj=linear_sum_assignment((iou>=threshold)*100+iou,maximize=True)
            vals[str(threshold)]=int((iou[ii,jj]>=threshold).sum())
        checks.append(dict(task=p['task'],arm=p['arm'],source=key,**vals))
        if (key=='actual')!=(p['arm']=='A'): continue
        ii,jj=linear_sum_assignment((iou>=.5)*100+iou,maximize=True)
        for i in sorted(set(range(len(v)))-set(ii[iou[ii,jj]>=.5])):
            a=ax.flat[idx]; idx+=1
            j=iou[i].argmax()
            im=Image.open(D/'images'/p['name'])
            w,h=im.size
            a.imshow(im,extent=[0,w,h,0])
            for box,color in [(g[j],'#0086ff'),(v[i],'#fc4c17')]:
                x,y,r,b=box*[w,h,w,h]
                a.add_patch(Rectangle((x,y),r-x,b-y,fill=False,edgecolor=color,lw=1.6))
            a.set_xlim(max(0,x-.18*w),min(w,r+.18*w))
            a.set_ylim(min(h,b+.055*h),max(0,y-.055*h))
            a.set_title(f"{p['task']}  "+('人工框' if key=='actual' else '删除框')+f"   IoU {iou[i,j]:.3f}",fontsize=10)
fig.suptitle('蓝框为重叠最大的旧标注，橙框为人工框或被删除的模型框')
fig.savefig(OUT/'diagnostic.png',dpi=105)
with (OUT/'threshold.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
for arm,key in [('A','actual'),('B','actual'),('B','model')]:
    print(arm,key,[sum(r[str(k)] for r in checks if r['source']==key and r['arm']==arm) for k in (.4,.5,.6,.75)])
fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
for a,k in zip(axes,'AB'):
    items=[r for r in rows if r['arm']==k]
    times=[r['seconds'] for r in items]
    print(k,sum(times))
    a.barh(range(7),times,color='#21567a' if k=='A' else '#008877',height=.58)
    a.set_yticks(range(7),[f"配对 {r['pair']}   " for r in items])
    a.invert_yaxis();a.set_xlim(0,98)
    a.set_title(('A   从零画框' if k=='A' else 'B   检查预标注')+f'    均值 {statistics.mean(times):.2f} 秒')
    for j,t in enumerate(times): a.text(t+1,j,f'{t:.2f}',va='center')
    a.set_xlabel('平台记录用时（秒）')
    a.spines[['top','right']].set_visible(False)
fig.suptitle('同一人先完成 B 组，再完成 A 组  ·  每对为不同图片',fontsize=14)
fig.savefig(OUT/'time.png',dpi=200)
fig.savefig(OUT/'time.pdf')
