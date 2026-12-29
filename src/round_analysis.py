"""Offline development analysis. Never read test labels or modify training outputs."""
import csv,json,hashlib,sys,math
from pathlib import Path
from statistics import mean,stdev
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from phase2_metrics import score_page,boxes
from r0_compare import compare
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=int(sys.argv[1]) if len(sys.argv)>1 else 1
out=Path(f'reports/phase5/r{R}');out.mkdir(exist_ok=True,parents=True)
base=Path('models/r0_s42/dataset')
def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unmatched(truth,pred):
    a,b=boxes(truth),boxes(pred)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2)
    area=lambda x:(x[:,2:]-x[:,:2]).prod(1)
    iou=inter/(area(a)[:,None]+area(b)-inter)
    i,j=linear_sum_assignment(np.where(iou>=.5,len(a)+1+iou,0),maximize=True)
    return sorted(set(range(len(b)))-set(j[iou[i,j]>=.5]))
val=[p for p in load(base/'manifest.json') if p['split']=='val']
with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
    review={(r['file'],int(r['index'])):r['reviewed'] for r in csv.DictReader(f)}
def retain(row,policy):
    if policy=='raw' or '=' in row['text']:return True
    if policy=='equals':return False
    x,y,u,v=row['box']
    footer=(v+y)/2>.90 and .30<(x+u)/2<.70 and u-x<.25 and row['text'].isdigit()
    edge=(x<.015 or u>.985) and u-x<.12
    return not (footer or edge)
runs=[];extras=[];details=[];selection=[]
labels={}
for seed in (42,43,44):
    for arm in ('base','random','feedback'):
        run=Path(f'models/r0_s{seed}' if arm=='base' else f'models/phase5/r{R}_{arm}_s{seed}')
        pages=load(run/'dataset/manifest.json')
        assert [p for p in pages if p['split']=='val']==val
        assert len(pages)==len({p['source']['group'] for p in pages})
        for p in pages:
            assert labels.setdefault(p['file'],p['truth'])==p['truth']
        train=[p for p in pages if p['split']=='train']
        if arm!='base':
            for file in ['snapshot.json','output_hashes.json']:
                for k,h in load(run/file).items():
                    src=run/k if (run/k).exists() else Path(k)
                    assert sha(src)==h,src
            assert len(train)==24+8*R
            assert len((run/'det/results.csv').read_text().splitlines())==81
            assert compare(seed,run)==load(run/'reviewed.json')
            pool={p['id']:p for p in load(Path('data/phase5/predictions.json'))}
            ids=[]
            for n in range(1,R+1):
                config=load(Path(f'data/phase5/r{n}_s{seed}.json'))
                assert all(sha(Path(f'data/phase5/items/{k}.json'))==v for k,v in config['responses'].items())
                ids+=config[arm]
            assert [p['file'] for p in train[24:]]==[pool[i]['file'] for i in ids]
            selection.append(dict(seed=seed,arm=arm,ids=' '.join(map(str,ids)),added_questions=sum(len(p['truth']) for p in train[24:])))
        baseline={r['file']:r for r in compare(seed,run) if r['version']=='reviewed'}
        preds=load(run/'recognized.json')
        size=sum((run/k).stat().st_size for k in ['det/weights/best.pt','rec/best.pdparams'])/2**20
        for policy in ['raw','equals','targeted']:
            counts=Counter()
            for page in val:
                name=page['file']
                truth=[dict(r,text=review[name,i]) for i,r in enumerate(page['truth'])]
                pred=[r for r in preds[name] if retain(r,policy)]
                s=score_page(truth,pred)
                if policy=='raw':
                    assert all(s[k]==baseline[name][k] for k in s)
                    missing=unmatched(truth,pred)
                    assert len(missing)==s['extra']
                    for j in missing:
                        extras.append(dict(seed=seed,arm=arm,file=name,**pred[j]))
                counts.update(s)
                details.append(dict(seed=seed,arm=arm,policy=policy,file=name,**s))
            assert counts['total']==957
            runs.append(dict(seed=seed,arm=arm,policy=policy,**counts,accuracy=counts['correct']/957,edits_page=counts['edits']/24,MiB=size))
            if policy=='raw':print(seed,arm,*(counts[k] for k in ['missed','extra','wrong_text','correct','edits','full_pass']))
save('runs.csv',runs);save('pages.csv',details);save('selection.csv',selection)
groups=[]
for r in extras:
    x,y,u,v=r['box']
    match=next((g for g in groups if g['file']==r['file'] and abs(g['x']-(x+u)/2)<.04 and abs(g['y']-(y+v)/2)<.016),None)
    if not match:
        match=dict(file=r['file'],x=(x+u)/2,y=(y+v)/2,id=len(groups),box=r['box'])
        groups.append(match)
    r['region']=match['id']
save('extra.csv',extras);save('regions.csv',groups)
print(len(groups),'regions')
fig,axes=plt.subplots(math.ceil(len(groups)/6),6,figsize=(13,math.ceil(len(groups)/6)*1.05))
for ax in axes.flat:ax.axis('off')
for ax,g in zip(axes.flat,groups):
    with Image.open(base/'images/val'/g['file']) as im:
        x,y,u,v=g['box']
        ax.imshow(im.crop((int(x*im.width)-5,int(y*im.height)-4,int(u*im.width)+5,int(v*im.height)+4)))
        ax.set_title(f"{g['id']} / {g['file']}",fontsize=8)
fig.tight_layout();fig.savefig(out/'regions.png',dpi=95);plt.close(fig)
