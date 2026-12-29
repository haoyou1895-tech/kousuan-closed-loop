"""Read-only rescoring from fixed R3 predictions. Run from the extracted package root."""
from pathlib import Path
import csv,json,hashlib
from phase2_metrics import score_page
r=Path('models/phase5/r3_feedback_s44')
load=lambda p: json.loads(p.read_text(encoding='utf8'))
snapshot=load(r/'snapshot.json')
checked=0
for name,digest in snapshot.items():
 f=r/name.replace('\\','/')
 if not f.exists():f=Path(name.replace(chr(92),"/"))
 if f.exists():
  assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,f
  checked+=1
print('available snapshot files verified',checked,'/',len(snapshot))
for k,h in load(r/"output_hashes.json").items():
 if (r/k).exists():assert hashlib.sha256((r/k).read_bytes()).hexdigest()==h,k
pred=load(r/'recognized.json')
with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
 review={(row['file'],int(row['index'])):row['reviewed'] for row in csv.DictReader(f)}
rows=[]
for page in load(r/'dataset/manifest.json'):
 if page['split']!='val':continue
 name=page['file']
 truth=[dict(x,text=review[name,i]) for i,x in enumerate(page['truth'])]
 rows.append(score_page(truth,pred[name]))
totals=[sum(row[key] for row in rows) for key in ['total','correct','missed','extra','wrong_text','edits']]
print('pages, questions, correct, missed, extra, wrong, edits:',len(rows),*totals)
assert len(rows)==24 and totals[0]==957 and totals[-1]==137


