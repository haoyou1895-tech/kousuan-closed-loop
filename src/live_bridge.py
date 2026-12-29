"""Publish feedback via Label Studio public APIs, with repeat-safe upload names."""
import hashlib,json,requests
from PIL import Image
from phase4_ls import client,regions,CONFIG

CONFIG_REVIEW=CONFIG.replace('<View>', '<View><Header value="$notes"/>').replace(
    '</View>', '<TextArea name="transcript" toName="image" perRegion="true" editable="true" required="false"/></View>')
VERSION='review-v1'

def project(c,title):
    matches=[p for p in c.list_projects() if p['title']==title]
    if len(matches)>1:
        raise ValueError('Ambiguous project')
    p=matches[0] if matches else c.create_project(title,CONFIG_REVIEW)
    return p['id']

def lookup(c,pid,name):
    page=1
    while True:
        rows=c.request('GET',f'/api/tasks/?project={pid}&page_size=100&page={page}')['tasks']
        for row in rows:
            if row['data']['image'].endswith('-'+name):
                return c.request('GET',f"/api/tasks/{row['id']}/")
        if len(rows)<100:return None
        page+=1

def publish(folder,title):
    pred=json.loads((folder/'prediction.json').read_text())
    fb=json.loads((folder/'feedback.json').read_text())
    path=folder/'images/page.png'
    key=pred['snapshot']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=key:raise ValueError('Image changed')
    c=client()
    pid=project(c,title)
    name=key+'.png'
    task=lookup(c,pid,name)
    if task is None:
        with requests.Session() as s:
            s.trust_env=False
            res=s.post(f'{c.host}/api/projects/{pid}/import',headers={'Authorization':'Bearer '+c.access_token()},
                files={'file':(name,path.read_bytes(),'image/png')},timeout=60)
            if not res.ok:raise ValueError(res.text[:450])
        task=lookup(c,pid,name)
    tid=task['id']
    endpoint=f'/api/tasks/{tid}/'
    if hashlib.sha256(c.request('GET',task['data']['image'],raw=True)).hexdigest()!=key:
        raise ValueError('Uploaded content mismatch')
    data=task['data']
    reports=data.setdefault('reports',{})
    reports[str(pred['id'])]=dict(model=pred['version'],types=fb['types'],items=fb['items'],original=pred['original'])
    notes=[]
    for rid,report in reports.items():
        notes.append(f"{rid} {report['model']} "+'、'.join(report['types']))
        for item in report['items']:
            tag='新增' if item['row'] is None else '#'+str(item['row']+1)
            notes.append(tag+' '+'、'.join(item['types'])+' '+item['correction'])
    data['notes']=' | '.join(notes)
    c.request('PATCH',endpoint,dict(data=data))
    if not task['predictions'] and not task['annotations']:
        rows=list(pred['rows'])
        for item in fb['items']:
            if item['row'] is None:rows.append(dict(box=item['box'],text=item['correction']))
        with Image.open(path) as im:
            boxes=list(regions(dict(width=im.width,height=im.height,boxes=[r['box'] for r in rows])))
        result=[]
        for box,row in zip(boxes,rows):
            result.append(box)
            if row['text']:
                result.append(dict(box,type='textarea',from_name='transcript',value={'text':[row['text']]}))
        if result:c.request('POST','/api/predictions/',dict(task=tid,model_version=VERSION,result=result))
    check=c.request('GET',endpoint)
    if str(pred['id']) not in check['data']['reports'] or (pred['rows'] and not (check['predictions'] or check['annotations'])):
        raise ValueError('Incomplete readback')
    if check['predictions']:
        c.request('PATCH',f'/api/projects/{pid}/',dict(show_collab_predictions=True,model_version=VERSION))
    return dict(project=pid,task=tid,url=f'http://localhost:8080/projects/{pid}/data?task={tid}',reports=len(reports))



