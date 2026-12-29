import os,shutil,json,threading,time
from pathlib import Path
import requests,uvicorn
test=Path('reports/phase6/acceptance')
test.mkdir(exist_ok=True)
os.environ['HOMEWORK_RUNS']=str(test)
os.environ['LIVE_PROJECT']='P6-QA-DEV'
from live_service import app
server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=8782,log_level='error'))
threading.Thread(target=server.run,daemon=True).start()
for _ in range(100):
    if server.started:break
    time.sleep(.05)
assert server.started
s=requests.Session()
s.trust_env=False
base='http://127.0.0.1:8782'
def post(route,**kw):
    return s.post(base+route,timeout=120,**kw)
assert post('/deploy/R2').json()['active']=='R2'
assert post('/deploy/rollback').json()['active']=='R3'
assert post('/deploy/unknown').status_code==409
r=post('/predict',files={'file':('dev.jpg',Path('models/r0_s42/dataset/images/val/102.jpg').read_bytes())})
r.raise_for_status()
a=r.json()
assert a['version']=='R3'
i=max(range(len(a['rows'])),key=lambda i:a['rows'][i]['box'][1])
payload=dict(id=a['id'],snapshot=a['snapshot'],items=[dict(row=i,types=['多框'])],ok=False,seconds=1,general=[])
r=post('/submit',json=payload)
print(r.status_code,r.text[:300])
assert r.json()['delivery']['task']==259
assert post('/submit',json=payload).status_code==409
assert post('/retry/'+str(a['id'])).json()['task']==259
print('PASS',a['seconds'],len(a['rows']))
server.should_exit=True
