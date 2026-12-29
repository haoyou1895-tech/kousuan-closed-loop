"""Freeze de-identified task geometry and timestamps via the public API."""
from phase4_report import *
from phase4_prepare import read
import sys
snapshot=OUT/'timed_snapshot.json'
def freeze():
    c=client()
    pages=[]
    for t,l in zip(*[json.loads((D/f'{k}.json').read_text()) for k in ('plan','links')]):
        status,a=collect(c,l['tid'],l['pid'],True)
        assert status=='ok'
        pages.append(dict(name=t['name'],pair=t['pair'],parent=t['parent'],arm=t['arm'],task=l['tid'],
            annotation=a['id'],created=a['created_at'],updated=a['updated_at'],seconds=a['lead_time'],
            actual=convert(a['result']),model=[dict(box=b,text='row') for b in t.get('boxes',[])]))
    assert len(pages)==14
    with snapshot.open('x') as f: json.dump(pages,f,indent=2)
if not snapshot.exists(): freeze()
pages=json.loads(snapshot.read_text())
labels=read('reports/audit_text/label_records.csv')
rows=[]
for p,t in zip(pages,json.loads((D/'plan.json').read_text())):
    assert p['name']==t['name']
    ref=[dict(text='row',box=[float(r[k]) for k in ('x1','y1','x2','y2')]) for r in labels if r['page']==Path(t['file']).stem]
    assert len(ref)==t['n']
    row={k:v for k,v in p.items() if k not in ('model','actual')}
    for key in ('actual','model'):
        if not p[key]: continue
        s=score_page(ref,p[key])
        for k in ('total','missed','extra'):
            row[('' if key=='actual' else 'model_')+k]=s[k]
    if p['model']:
        same=sum(any(max(abs(x-y) for x,y in zip(a['box'],b['box']))<1e-6 for b in p['model']) for a in p['actual'])
        row.update(unchanged=same,submitted=len(p['actual']),predicted=len(p['model']))
    rows.append(row)
    print(p['task'],s['total'],row['missed'],row['extra'],row.get('model_missed'),row.get('model_extra'),row.get('unchanged'))
with (OUT/'legacy_comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
(OUT/'legacy_summary.json').write_text(json.dumps(summary(rows),indent=2))
