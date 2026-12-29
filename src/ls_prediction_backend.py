"""Local Label Studio ML backend for bbox + optional per-region transcription.
Start the recognition API first, then run this module on localhost:8784.
The batch imports use the public predictions API; this adapter also supports pull requests.
"""
from fastapi import FastAPI, HTTPException
from PIL import Image
from io import BytesIO
from urllib.parse import urlsplit
import requests
from phase4_ls import client,regions
BASE='http://127.0.0.1:8783'
app=FastAPI()
@app.get('/health')
def health():
    return {'status':'UP'}
def version():
    r=requests.get(BASE+'/deployment',timeout=10)
    r.raise_for_status()
    return r.json()['active']
@app.post('/setup')
def setup(data:dict):
    return {'model_version':version()}
def convert(pred,width,height,with_text):
    result=[]
    rows=pred['rows']
    for region,row in zip(regions(dict(width=width,height=height,boxes=[a['box'] for a in rows])),rows):
        result.append(region)
        if with_text and row.get('text'):
            result.append(dict(region,type='textarea',from_name='transcript',value={'text':[row['text']]}))
    return dict(result=result,model_version=pred['version'],
                score=sum(a['confidence'] for a in rows)/max(1,len(rows)))
def recognize(raw,model):
    r=requests.post(BASE+'/predict',params={'version':model},files={'file':('task.png',raw,'image/png')},timeout=240)
    r.raise_for_status()
    return r.json()
@app.post('/predict')
def predict(data:dict):
    service=client()
    model=version()
    result=[]
    config=data.get('label_config') or ''
    for task in data['tasks']:
        # Never fetch an arbitrary URL supplied in a task.
        source=task['data']['image']
        u=urlsplit(source)
        if u.netloc or u.scheme or not u.path.startswith('/data/upload/') or '..' in source or '%' in source or chr(92) in source:
            raise HTTPException(400,'Only local Label Studio uploads accepted')
        raw=service.request('GET',source,raw=True)
        with Image.open(BytesIO(raw)) as im:
            w,h=im.size
            if im.getexif().get(274,1)!=1:raise HTTPException(400,'Normalize orientation first')
        result.append(convert(recognize(raw,model),w,h,'transcript' in config))
    return {'results':result}
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8784)

