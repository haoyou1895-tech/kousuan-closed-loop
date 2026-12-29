"""Summarize provenance and dataset isolation for every archived model."""
from locked_run import *
from collections import Counter
import re
allocation=list(csv.DictReader(open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig')))
groups={r['group'] for r in allocation if r['legacy']=='test'}
digests={r['sha256'] for r in allocation if r['legacy']=='test'}
rows=[]
for p in sorted(Path('models').glob('**/dataset/manifest.json')):
 run=p.parent.parent
 if not re.fullmatch(r'(r0|r[1-3]_(feedback|random|matched))_s4[234]',run.name):continue
 pages=load(p)
 ids=[r['source']['group'] for r in pages]
 assert not groups.intersection(ids) and len(ids)==len(set(ids))
 assert not digests.intersection(x['source']['sha256'] for x in pages)
 t=[x for x in pages if x['split']=='train']
 v=[x for x in pages if x['split']=='val']
 src=Counter(x['source']['source'] for x in t)
 assert len(v)==24 and sum(len(x['truth']) for x in v)==957
 assert len(t)==24+8*int(run.name[1])
 # Historical folder names cannot establish acquisition rights or identify student provenance.
 rows.append(dict(model=run.name,train=len(t),train_questions=sum(len(x['truth']) for x in t),val=len(v),historical_pool=len(t),initial=24,added=len(t)-24,new_web=0,new_live=0,locked_overlap=0,**{n:src[n] for n in ('coldstart','timing','active','b100','unused')},dataset_sha256=sha(p),snapshot_sha256=sha(run/'snapshot.json'),config_sha256=sha(run/'det/args.yaml'),det=sha(run/weights[0]),rec=sha(run/weights[1])))
assert len(rows)==24
with (out/'model_ledger.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(groups),len(digests),len(rows))

