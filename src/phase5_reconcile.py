"""Reconcile only after selection. A verified replacement is shared by both arms."""
from phase5_items import D,F,Path,json,freeze,load,read,check,dump,sha
import unicodedata,sys
def norm(t):
    return ''.join(unicodedata.normalize('NFKC',t).split()).translate(str.maketrans('×÷−','*/-'))
def overlap(a,b):
    area=lambda t:(t[2]-t[0])*(t[3]-t[1])
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(area(a)+area(b)-inter)
def conflicts(a,truth):
    out=[]
    for j,e in enumerate(a['items']):
        pairs=sorted(((overlap(e['box'],r['box']),i) for i,r in enumerate(truth)),reverse=True)
        best,i=pairs[0]
        text=truth[i]['text']
        ts=e['types']
        if ts==['多框']:
            clear=best<.1
        else:
            clear=(best>=.5 and sum(s>=.5 for s,_ in pairs)==1 and '看不清' not in ts and '框偏' not in ts
                   and (not e['correction'] or norm(e['correction'])==norm(text))
                   and ('错读' not in ts or norm(e['prediction']['text'])!=norm(text)))
        if not clear:
            out.append(dict(key=f"{a['request']}-{j}",types=ts,reference_index=i,iou=best,reference_text=text,
                proposed=e['correction'],box=e['box']))
    if a['general']:out.append(dict(types=a['general'],scope='page'))
    return out
def resolve(p,truth):
    a=read(p)
    issues=conflicts(a,truth)
    if not issues:return truth
    folder=F/'review';folder.mkdir(exist_ok=True)
    name=str(p['id'])
    report=folder/(name+'.json')
    dump(report,dict(request=a['request'],image=p['file'],issues=issues,original=truth))
    decision=folder/(name+'.approved.json')
    if not decision.exists():return None
    data=json.loads(decision.read_text(encoding='utf8'))
    check(data['report_hash']==sha(report) and bool(data['reviewer'].strip()) and bool(data['reason'].strip()))
    rows=data['truth']
    check(type(rows)==list and len(rows)>0)
    for r in rows:
        x,y,u,v=r['box']
        check(0<=x<u<=1 and 0<=y<v<=1 and r['text'] and set(r['text'])<=set('0123456789+-*/=.,()'))
    return [dict(box=r['box'],text=r['text'],origin='review:'+sha(decision)) for r in rows]
def audit(n):
    freeze(n)
    selected=set()
    for seed in [42,43,44]:
        data=json.loads((D/f'r{n}_s{seed}.json').read_text())
        selected.update(data['feedback']+data['random'])
    from phase3_prepare import read as table
    refs=table('reference_only.csv')
    pending=[]
    for p in load():
        if p['id'] not in selected:continue
        rows=[dict(box=[float(r[k]) for k in ('x1','y1','x2','y2')],text=r['text'],origin=r['origin'])
              for r in refs if r['page']==Path(p['file']).stem]
        check(bool(rows))
        if resolve(p,rows) is None:pending.append(p['id'])
    print('selected union',len(selected),'pending review',pending)
    if pending:raise ValueError('Inspect items/review before training')
if __name__=='__main__':audit(int(sys.argv[1]))
