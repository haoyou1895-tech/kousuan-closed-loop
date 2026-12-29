"""Publish frozen tasks through public endpoints only. Safe to resume."""
import json, hashlib
from pathlib import Path
from ls_client import LSClient
D=Path('data/phase4')
V='R0-s42-035'
CONFIG='<View><Image name="image" value="$image" zoom="true" zoomControl="true"/><RectangleLabels name="bbox" toName="image"><Label value="formula_row" background="#FFA39E"/></RectangleLabels></View>'
def client():
    c=LSClient.from_env()
    assert c.host in ('http://localhost:8080','http://127.0.0.1:8080')
    c.host='http://127.0.0.1:8080'
    return c
def regions(t):
    for j,(x,y,r,b) in enumerate(t['boxes']):
        yield dict(id=f"row{j}",from_name='bbox',to_name='image',type='rectanglelabels',
            original_width=t['width'],original_height=t['height'],image_rotation=0,
            value=dict(x=x*100,y=y*100,width=(r-x)*100,height=(b-y)*100,rotation=0,rectanglelabels=['formula_row']))
def publish():
    tasks=json.loads((D/'plan.json').read_text())
    c=client()
    projects=c.list_projects()
    links=[]
    for arm in 'AB':
        title='P4-R0-'+arm
        matches=[p for p in projects if p['title']==title]
        assert len(matches)<=1
        pid=(matches[0] if matches else c.create_project(title,CONFIG))['id']
        current=c.request('GET',f'/api/tasks/?project={pid}&page_size=100')['tasks']
        for i,t in enumerate(tasks,1):
            if t['arm']!=arm: continue
            def lookup():
                rows=c.request('GET',f'/api/tasks/?project={pid}&page_size=100')['tasks']
                return [v for v in rows if v['data']['image'].endswith('-'+t['name'])]
            existing=lookup()
            if not existing:
                import requests
                with requests.Session() as session:
                    session.trust_env=False
                    res=session.post(f'{c.host}/api/projects/{pid}/import',headers={'Authorization':'Bearer '+c.access_token()},
                        files={'file':(t['name'],(D/'images'/t['name']).read_bytes(),'image/png')},timeout=180)
                    res.raise_for_status()
                existing=lookup()
            row,=existing
            tid=row['id']
            url=row['data']['image']
            assert hashlib.sha256(c.request('GET',url,raw=True)).hexdigest()==t['png']
            path=f'/api/tasks/{tid}/'
            task=c.request('GET',path)
            assert task['project']==pid and task['data']['image']==url
            if arm=='B':
                if not task['predictions']:
                    assert not task['annotations']
                    c.request('POST','/api/predictions/',dict(task=tid,model_version=V,result=list(regions(t)),score=sum(t['scores'])/len(t['scores'])))
                pred,=c.request('GET',path)['predictions']
                assert pred['model_version']==V and [r['value'] for r in pred['result']]==[r['value'] for r in regions(t)]
            else: assert not task['predictions']
            links.append(dict(index=i,pid=pid,tid=tid,url=f'http://localhost:8080/projects/{pid}/data?task={tid}'))
        p=c.request('PATCH',f'/api/projects/{pid}/',dict(show_collab_predictions=arm=='B',model_version=V if arm=='B' else '',show_skip_button=False))
        assert p['show_collab_predictions']==(arm=='B')
        print(arm,pid,p['model_version'])
    links.sort(key=lambda x:x['index'])
    (D/'links.json').write_text(json.dumps(links,indent=2))
    lines=['# 第四阶段计时入口','每次只打开一页，提交后关闭标注页。按顺序继续。B 页没有预画框时请停止。','']
    for l,t in zip(links,tasks):
        lines.append(f"- [{l['index']:02} · {t['arm']} · 任务 {l['tid']}]({l['url']})")
    Path('docs/第四阶段入口.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__': publish()
