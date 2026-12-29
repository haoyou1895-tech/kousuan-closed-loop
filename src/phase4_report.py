"""Collect real submissions only. No paired conclusions until complete."""
import csv,json,statistics,math
from pathlib import Path
from phase4_ls import D,client
from phase2_metrics import score_page
OUT=Path('reports/phase4')
def convert(results):
    rows=[]
    for r in results:
        v=r['value']
        if r.get('image_rotation',0) or v.get('rectanglelabels')!=['formula_row']:
            raise ValueError('Unexpected label or rotation')
        x,y,w,h=[v[k]/100 for k in ('x','y','width','height')]
        # Label Studio rotates clockwise about the top left in pixel space.
        if v.get('rotation',0):
            ratio=r['original_width']/r['original_height']
            rad=math.radians(v['rotation'])
            co,si=math.cos(rad),math.sin(rad)
            corners=[(x+a*co-b*si/ratio,y+a*si*ratio+b*co) for a in (0,w) for b in (0,h)]
            xs,ys=zip(*corners)
            x,y=min(xs),min(ys)
            w,h=max(xs)-x,max(ys)-y
        if x<-.00001 or y<-.00001 or x+w>1.00001 or y+h>1.00001:
            raise ValueError('Bounds')
        rows.append(dict(text='row',box=[max(x,0),max(y,0),min(x+w,1),min(y+h,1)]))
    return rows
def collect(c,tid,pid,timed):
    task=c.request('GET',f'/api/tasks/{tid}/')
    assert task['project']==pid
    a=task['annotations']
    if not a: return 'pending',None
    if len(a)!=1 or a[0].get('was_cancelled'): return 'check submissions',None
    a=a[0]
    if timed and (not a.get('lead_time') or not math.isfinite(a['lead_time']) or a['lead_time']<=0):
        return 'check timing',None
    if not a['result']: return 'check empty',None
    return 'ok',a
def summary(rows):
    result={}
    for k in 'AB':
        items=[r for r in rows if r['arm']==k]
        times=[r['seconds'] for r in items]
        result[k]=dict(pages=len(items),mean=statistics.mean(times),median=statistics.median(times),
            missed=sum(r['missed'] for r in items),total=sum(r['total'] for r in items),
            extra=sum(r['extra'] for r in items))
        result[k]['miss_rate']=result[k]['missed']/result[k]['total']
    delta=[sum(r['seconds']*(1 if r['arm']=='A' else -1) for r in rows if r['pair']==p) for p in sorted({r['pair'] for r in rows})]
    result.update(paired_seconds_saved=delta,mean_seconds_saved=statistics.mean(delta),
                  saving_fraction=1-result['B']['mean']/result['A']['mean'],
                  miss_rate_change=result['B']['miss_rate']-result['A']['miss_rate'])
    return result
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    tasks,links,review=[json.loads((D/f'{key}.json').read_text()) for key in ('plan','links','review')]
    c=client()
    rows=[]
    assert len(tasks)==len(links)==len(review['ids'])==14
    for i,(t,l) in enumerate(zip(tasks,links),1):
        assert l['index']==i
        status,a=collect(c,l['tid'],l['pid'],True)
        ref,b=collect(c,review['ids'][t['name']],review['pid'],False)
        row=dict(index=i,pair=t['pair'],arm=t['arm'],parent=t['parent'],task=l['tid'],status=status,review=ref,
                 seconds=a['lead_time'] if a else None,total=None,missed=None,extra=None,annotation=None,reference=None)
        if a and b:
            scores=score_page(convert(b['result']),convert(a['result']))
            row.update(annotation=a['id'],reference=b['id'],**{k:scores[k] for k in ('total','missed','extra')})
        rows.append(row)
    with (OUT/'pages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    data=dict(timed=sum(r['status']=='ok' for r in rows),reviewed=sum(r['review']=='ok' for r in rows))
    if data['timed']==data['reviewed']==14:
        data.update(all_pages=summary(rows),validation_family=summary([r for r in rows if r['parent']!='seed_train']),
                    training_family=summary([r for r in rows if r['parent']=='seed_train']))
    (OUT/'summary.json').write_text(json.dumps(data,indent=2))
    print(data)
if __name__=='__main__': run()
