from pathlib import Path
import json,csv,joblib
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from phase2_metrics import score_page
from phase5_pool import D
out=Path('reports/phase5/hard_negatives')
out.mkdir(exist_ok=True,parents=True)
def features(row):
    x,y,u,v=row['box']
    t=row['text']
    return [x,y,u,v,u-x,v-y,row['confidence'],len(t),int('=' in t),sum(c in '+-*/' for c in t),int(t.isdigit())]
def fit(pages):
    X=[];Y=[]
    for p in pages:
        a=json.loads((D/'items'/f"{p['id']}.json").read_text())
        flags={e['row']:e['types'] for e in a['items']}
        if a['general']:continue
        for i,r in enumerate(p['rows']):
            if '看不清' in flags.get(i,[]):continue
            X.append(features(r));Y.append(int('多框' in flags.get(i,[])))
    model=RandomForestClassifier(n_estimators=160,min_samples_leaf=3,random_state=42)
    model.fit(X,Y)
    print('training',Counter(Y))
    return model
def reject(model,rows):
    return model.predict_proba([features(r) for r in rows])[:,1]>=.8
pages=json.loads((D/'predictions.json').read_text())
model=fit(pages)
joblib.dump(model,out/'filter.joblib')
base=Path('models/r0_s42/dataset')
val=[p for p in json.loads((base/'manifest.json').read_text()) if p['split']=='val']
assert not {p['group'] for p in pages}&{p['source']['group'] for p in val}
with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        next(p for p in val if p['file']==r['file'])['truth'][int(r['index'])]['text']=r['reviewed']
scores=[]
for seed in (42,43,44):
    for arm in ['base','random','feedback']:
        run=Path(f'models/r0_s{seed}' if arm=='base' else f'models/phase5/r1_{arm}_s{seed}')
        pred=json.loads((run/'recognized.json').read_text())
        before=Counter();after=Counter();dropped=[]
        for p in val:
            rows=pred[p['file']]
            mask=reject(model,rows)
            kept=[r for r,b in zip(rows,mask) if not b]
            before.update(score_page(p['truth'],rows))
            after.update(score_page(p['truth'],kept))
            dropped.extend((p['file'],j) for j,b in enumerate(mask) if b)
        with open('reports/phase5/r1/classified.csv',encoding='utf-8-sig') as f:
            errors=[r for r in csv.DictReader(f) if r['arm']==arm and int(r['seed'])==seed]
        cats=Counter(r['category'] for r in errors if any(name==r['file'] and pred[name][j]['box']==json.loads(r['box']) for name,j in dropped))
        scores.append(dict(seed=seed,arm=arm,extra=before['extra'],remaining=after['extra'],miss_delta=after['missed']-before['missed'],correct_delta=after['correct']-before['correct'],footer_removed=cats['footer'],neighbor_removed=cats['neighbor'],edits=after['edits']))
        print(seed,arm,*list(scores[-1].values())[2:])
with (out/'results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=scores[0]);w.writeheader();w.writerows(scores)
holdout=fit([p for p in pages if p['id']!=40])
print('held out page 40',reject(holdout,pages[39]['rows'])[45:47])
