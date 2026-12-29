"""Separate shuffled reference review. No timed annotations or model outputs displayed."""
import random, json, hashlib, requests
from phase4_ls import D,CONFIG,client,regions
from phase4_prepare import read
def publish():
    c=client()
    title='P4-Reference'
    tasks=json.loads((D/'plan.json').read_text())
    labels=read('reports/audit_text/label_records.csv')
    order=list(range(len(tasks)))
    random.Random(719).shuffle(order)
    projects=[p for p in c.list_projects() if p['title']==title]
    pid=(projects[0] if projects else c.create_project(title,CONFIG))['id']
    version='legacy-review'
    ids={}
    for j,i in enumerate(order,1):
        t=tasks[i]
        t['boxes']=[[float(r[k]) for k in ('x1','y1','x2','y2')] for r in labels if r['page']==t['file'].split('.')[0]]
        assert len(t['boxes'])==t['n']
        name=f'review{j:02}.png'
        def find():
            return [r for r in c.request('GET',f'/api/tasks/?project={pid}&page_size=100')['tasks'] if r['data']['image'].endswith('-'+name)]
        if not find():
            with requests.Session() as session:
                session.trust_env=False
                session.post(f'{c.host}/api/projects/{pid}/import',headers={'Authorization':'Bearer '+c.access_token()},
                    files={'file':(name,(D/'images'/t['name']).read_bytes(),'image/png')},timeout=180).raise_for_status()
        row,=find()
        assert hashlib.sha256(c.request('GET',row['data']['image'],raw=True)).hexdigest()==t['png']
        tid=row['id']
        path=f'/api/tasks/{tid}/'
        task=c.request('GET',path)
        if not task['predictions']:
            assert not task['annotations']
            c.request('POST','/api/predictions/',dict(task=tid,model_version=version,result=list(regions(t))))
        pred,=c.request('GET',path)['predictions']
        assert pred['model_version']==version and [r['value'] for r in pred['result']]==[r['value'] for r in regions(t)]
        ids[t['name']]=tid
    c.request('PATCH',f'/api/projects/{pid}/',dict(show_collab_predictions=True,model_version=version,show_skip_button=False))
    (D/'review.json').write_text(json.dumps(dict(pid=pid,ids=ids),indent=2))
    print(pid,len(ids))
if __name__=='__main__': publish()
