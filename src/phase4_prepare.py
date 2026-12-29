"""Run with .venv-det. Freeze allocation before inference."""
import csv, hashlib, itertools, json, math, random
from pathlib import Path
from PIL import Image, ImageOps

D=Path('data/phase4')
def read(f):
    with open(f,encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def plan():
    alloc=read('reports/phase2/repair_v1/allocation.csv')
    pages={p['image_file']:p for p in read('reports/audit_text/pages.csv')}
    roles={p['group']:p['role'] for p in alloc if p['role']!='sibling'}
    rng=random.Random(20261208)
    rng.shuffle(alloc)
    selected={}
    for p in alloc:
        page=pages.get(p['file'],{})
        role=roles.get(p['group'])
        if (p['role']=='sibling' and role in ('seed_train','seed_val','extra_val')
            and p['source']=='unused' and page.get('status')=='ok' and not page['flags']
            and page['legacy_boxes'] in ('30','45')):
            selected.setdefault(p['group'],dict(p,n=int(page['legacy_boxes']),parent=role))
    def distance(pair):
        x,y=pair
        return ((float(x['brightness'])-float(y['brightness']))/30)**2+math.log((1+float(x['sharpness']))/(1+float(y['sharpness'])))**2
    pairs=[]
    for train,n in itertools.product([False,True],[30,45]):
        pool=[p for p in selected.values() if (p['parent']=='seed_train')==train and p['n']==n]
        while len(pool)>=2:
            pair=min(itertools.combinations(pool,2),key=distance)
            pairs.append(rng.sample(pair,2))
            for p in pair: pool.remove(p)
    rng.shuffle(pairs)
    order=['AB','BA']*(len(pairs)//2)+['AB']*(len(pairs)%2)
    rng.shuffle(order)
    return [dict(pair=i,arm=k,**pair['AB'.index(k)]) for i,(pair,seq) in enumerate(zip(pairs,order),1) for k in seq]

if __name__=='__main__':
    tasks=plan()
    print([(p['arm'],p['parent'],p['n']) for p in tasks],flush=True)
    if not tasks or (D/'plan.json').exists(): raise SystemExit()
    from ultralytics import YOLO
    weights='models/r0_s42/det/weights/best.pt'
    model=YOLO(weights)
    for i,t in enumerate(tasks,1):
        assert sha(t['path'])==t['sha256']
        im=ImageOps.exif_transpose(Image.open(t['path'])).convert('RGB')
        t.update(name=f'p{i:02}.png',width=im.width,height=im.height,model=sha(weights))
        im.save(D/'images'/t['name'])
        t['png']=sha(D/'images'/t['name'])
        if t['arm']=='B':
            pred=model(im,imgsz=1280,conf=.35,iou=.7,device=0,verbose=False)[0].boxes
            t.update(boxes=pred.xyxyn.tolist(),scores=pred.conf.tolist())
            print(i,len(pred))
    (D/'plan.json').write_text(json.dumps(tasks,indent=2))
