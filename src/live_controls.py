"""Local deployment gate and feedback delivery."""
import json,os
from datetime import datetime,timezone
from fastapi import HTTPException
from phase5_items import sha,Path
from live_bridge import publish

def gate(root):
    root=Path(root)
    manifest=root/'output_hashes.json'
    if not manifest.exists():manifest=root/'snapshot.json'
    hashes=json.loads(manifest.read_text(encoding='utf8'))
    for name in ['det/weights/best.pt','rec/best.pdparams','scores.json']:
        candidates=[h for k,h in hashes.items() if k.replace(chr(92),'/').endswith(name)]
        if sha(root/name) not in candidates:raise HTTPException(409,'Weight or score mismatch')
    metrics=json.loads((root/'scores.json').read_text())['totals']
    if metrics['total']!=957 or metrics['pages']!=24 or metrics['edits_per_page']>10:
        raise HTTPException(409,'Development quality gate failed')
    return metrics['edits_per_page']

def install(app,store,versions,lock,save):
    state=store/'deployment.json'
    def current():
        return json.loads(state.read_text()) if state.exists() else dict(active='R3',previous=None,events=[])
    @app.get('/deployment')
    def deployment():
        return current()
    @app.post('/deploy/{name}')
    def deploy(name:str):
        with lock:
            d=current()
            target=d['previous'] if name=='rollback' else name
            if target not in versions:raise HTTPException(409,'No eligible target')
            score=gate(versions[target])
            if d['active']!=target:
                d['events'].append(dict(at=datetime.now(timezone.utc).isoformat(),action=name,source=d['active'],target=target,edits=score))
                d.update(previous=d['active'],active=target)
                save(state,d)
            return d
    def sync(p):
        try:
            result=publish(p,os.getenv('LIVE_PROJECT','P6-Live'))
        except Exception as error:
            result=dict(error=type(error).__name__)
        save(p/'delivery.json',result)
        return result
    @app.post('/retry/{i}')
    def retry(i:int):
        with lock:
            p=store/str(i)
            if not (p/'feedback.json').exists() or json.loads((p/'feedback.json').read_text())['ok']:
                raise HTTPException(404)
            return sync(p)
    @app.get('/deliveries')
    def deliveries():
        result={}
        for path in store.glob('*/feedback.json'):
            if json.loads(path.read_text())['ok']:continue
            receipt=path.parent/'delivery.json'
            result[path.parent.name]=json.loads(receipt.read_text()) if receipt.exists() else {}
        return result
    return current,sync
