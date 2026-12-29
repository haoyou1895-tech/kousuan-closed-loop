"""Replay reviewed scores offline, preserving the original LS submissions."""
from phase4_report import OUT,json,csv,summary,score_page
pages=json.loads((OUT/'timed_snapshot.json').read_text())
refs=json.loads((OUT/'review_snapshot.json').read_text())
assert len(pages)==len(refs)==14
def compute(clean):
    rows=[]
    for p in pages:
        ref=refs[p['name']]
        boxes=list(ref['boxes'])
        if clean and ref['task']==255:
            # Visually verified empty fragment under the answer 1700, not a formula.
            assert len(boxes)==31 and [round(v,5) for v in boxes[30]['box']]==[.80423,.57738,.82407,.58929]
            boxes.pop(30)
        s=score_page(boxes,p['actual'])
        rows.append(dict(task=p['task'],review_task=ref['task'],pair=p['pair'],arm=p['arm'],
            seconds=p['seconds'],submitted=len(p['actual']),total=s['total'],missed=s['missed'],extra=s['extra']))
    result=summary(rows)
    for arm in 'AB':
        a=result[arm]
        a['submitted']=sum(r['submitted'] for r in rows if r['arm']==arm)
        a['extra_rate']=a['extra']/a['submitted']
        a['matched']=a['total']-a['missed']
    return rows,result
raw,original=compute(False)
rows,final=compute(True)
assert original['A']['total']==241 and final['A']['total']==240
assert original['B']==final['B']
with (OUT/'final_pages.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/'final_summary.json').write_text(json.dumps(dict(raw=original,cleaned=final),indent=2))
print(final['A'],final['B'])
