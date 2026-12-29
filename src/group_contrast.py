"""Paired percentile intervals over original-page groups, conditional on seed 44."""
import json,csv
import numpy as np
from pathlib import Path
base=Path('reports/submission')
scores=json.loads((base/'scores.json').read_text(encoding='utf8'))
groups={r['file']:r['group'] for r in csv.DictReader(open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig')) if r['legacy']=='test'}
keys=sorted(set(groups.values()))
assert len(keys)==33 and len(groups)==58
def counts(k):
 a=np.zeros((33,2),dtype=int)
 for file,n,hits,*_ in scores[k]['pages']:
  a[keys.index(groups[file])]+=[n,hits]
 return a
def stat(i,j):
 a,b=counts(i),counts(j)
 assert (a[:,0]==b[:,0]).all() and a[:,0].sum()==1879
 rng=np.random.default_rng(44)
 ids=rng.integers(0,33,(10000,33))
 delta=a[:,1]-b[:,1]
 denom=a[:,0][ids].sum(1)
 boot=100*delta[ids].sum(1)/denom
 return dict(arm=scores[i]['name'],reference=scores[j]['name'],pp=100*delta.sum()/1879,interval95=np.percentile(boot,[2.5,97.5]).tolist(),groups_won=int((delta>0).sum()),groups_lost=int((delta<0).sum()),groups_tied=int((delta==0).sum()))
results=[stat(i,j) for i,j in [(2,1),(4,3),(6,5),(6,7),(6,0)] if i<len(scores) and j<len(scores)]
print(results)
(base/'paired_groups.json').write_text(json.dumps(results,indent=2))

