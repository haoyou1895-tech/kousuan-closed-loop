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
model=joblib.load(out/'filter.joblib')
base=Path('models/r0_s42/dataset')
val=[p for p in json.loads((base/'manifest.json').read_text()) if p['split']=='val']
assert not {p['group'] for p in pages}&{p['source']['group'] for p in val}
with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        next(p for p in val if p['file']==r['file'])['truth'][int(r['index'])]['text']=r['reviewed']
scores=[]
for n in (2,3):
    for arm in ('random','feedback'):
        for seed in (42,43,44):
            run=Path(f'models/phase5/r{n}_{arm}_s{seed}')
            pred=json.loads((run/'recognized.json').read_text())
            totals=[]
            for filtered in (False,True):
                counts=Counter()
                for p in val:
                    rows=pred[p['file']]
                    if filtered and rows:
                        rows=[r for r,b in zip(rows,reject(model,rows)) if not b]
                    counts.update(score_page(p['truth'],rows))
                totals.append(counts)
                scores.append(dict(round=n,arm=arm,seed=seed,filtered=filtered,**counts))
            print(n,arm,seed,[(s['extra'],s['missed'],s['correct'],s['edits']) for s in totals])
with (out/'later_rounds.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=scores[0])
    writer.writeheader()
    writer.writerows(scores)
