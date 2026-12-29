import csv,json
from pathlib import Path
from collections import Counter
from statistics import mean
import numpy as np
from scipy.optimize import linear_sum_assignment
from phase2_metrics import boxes,normalize
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
plt.rcParams['axes.unicode_minus']=False
out=Path('reports/evidence')
out.mkdir(exist_ok=True)
def load(path):return json.loads(Path(path).read_text())
def read(path):
    with open(path,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
truth={(r['file'],int(r['index'])):normalize(r['reviewed']) for r in read('reports/r0_review/review.csv')}
val=[p for p in load('models/r0_s42/dataset/manifest.json') if p['split']=='val']
def align(p,rows):
    a,b=boxes(p['truth']),boxes(rows)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2)
    area=lambda x:(x[:,2:]-x[:,:2]).prod(1)
    iou=inter/(area(a)[:,None]+area(b)-inter)
    i,j=linear_sum_assignment(np.where(iou>=.5,len(a)+1+iou,0),maximize=True)
    return {int(x):normalize(rows[y]['text']) for x,y in zip(i,j) if iou[x,y]>=.5}
records=[];transitions=[];examples=[];changes=[]
for seed in (42,43,44):
    for arm in ('random','feedback'):
        previous=None
        for n in range(4):
            root=Path(f'models/phase5/r{n}_{arm}_s{seed}' if n else f'models/r0_s{seed}')
            pred=load(root/'recognized.json')
            mapping={}
            for p in val:
                name=p['file']
                matches=align(p,pred[name])
                for idx in range(len(p['truth'])):mapping[name,idx]=matches.get(idx)
            good={k for k in truth if truth[k]==mapping[k]}
            check=[r for r in read(f'reports/phase5/r{max(n,1)}/runs.csv') if r['policy']=='raw' and r['arm']==(arm if n else 'base') and int(r['seed'])==seed][0]
            assert len(good)==int(check['correct'])
            if previous is not None:
                transitions.append(dict(seed=seed,arm=arm,round=n,fixed=len(good-previous),regressed=len(previous-good)))
                for k in sorted(previous^good):
                    changes.append(dict(seed=seed,arm=arm,round=n,file=k[0],idx=k[1],expected=truth[k],before=last[k],after=mapping[k]))
            previous=good;last=mapping
            if n and arm=='feedback' and seed==44:
                hist=read(root/'det/results.csv')
                for r in hist:records.append(dict(round=n,epoch=int(r['epoch']),loss=float(r['train/box_loss']),map=float(r['metrics/mAP50(B)']),elapsed=r['time']))
                print(n,hist[-1]['time'],max(hist,key=lambda r:float(r['metrics/mAP50-95(B)']))['epoch'])
save('transitions.csv',transitions);save('changed_items.csv',changes)
for arm in ('random','feedback'):
 for n in (1,2,3):
    sub=[r for r in transitions if r['arm']==arm and r['round']==n]
    print(arm,n,sum(r['fixed'] for r in sub),sum(r['regressed'] for r in sub))
for n in [1,2,3]:
    batch=[load(f'data/phase5/items/{k}.json') for k in range(n*16-15,n*16+1)]
    print(n,sum(r['seconds'] for r in batch),Counter(t for r in batch for b in r['items'] for t in b['types']),sum(a['types']==['全对'] for a in batch))
fig,axes=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
for n,color in enumerate(['#8897a6','#2077ad','#008271'],1):
    rows=[r for r in records if r['round']==n]
    for ax,key,title in zip(axes,['loss','map'],['训练集定位损失','验证集 mAP@0.5']):
        ax.plot([r[key] for r in rows],color=color,label=f'R{n}',lw=1.6)
        ax.set_xlabel('训练轮次');ax.set_title(title);ax.spines[['top','right']].set_visible(False)
        ax.legend(frameon=False)
fig.savefig('报告/figs/learning.png',dpi=165)
diff=[]
for n in (1,2,3):
    pairs=read(f'reports/phase5/r{n}/pages.csv')
    def values(arm):
        return Counter({f:sum(int(a['edits']) for a in pairs if a['file']==f and a['arm']==arm and a['policy']=='raw') for f in set(a['file'] for a in pairs)})
    a,b=values('random'),values('feedback')
    diff.append({k:a[k]-b[k] for k in a})
names=sorted(diff[2],key=diff[2].get)
print('diff',[(k,diff[2][k]) for k in names])
fig,ax=plt.subplots(figsize=(11,3.6),layout='constrained')
v=np.array([[r[k] for k in names] for r in diff])
ax.imshow(v,cmap='RdBu',aspect='auto',vmin=-abs(v).max(),vmax=abs(v).max())
for i,j in np.ndindex(v.shape):ax.text(j,i,str(v[i,j]),ha='center',va='center',fontsize=9,color='white' if abs(v[i,j])>abs(v).max()*.6 else '#172633')
ax.set_xticks(range(24),[k.split('.')[0] for k in names],rotation=60)
ax.set_yticks(range(3),['R1','R2','R3'])
ax.set_title('随机组减反馈组的修改次数（三个种子合计） · 蓝色表示反馈组修改更少')
fig.savefig('报告/figs/page_delta.png',dpi=165)
