"""Local deployment for paired detector and recognizer weights."""
import io,json,os,subprocess,time,uuid,threading
from pathlib import Path
os.environ['YOLO_OFFLINE']='true'
from live_controls import install,gate
from pending_tasks import pending_tasks
from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.responses import FileResponse
from PIL import Image,ImageOps
from live_runtime import detector,worker
from phase5_items import normalize,sha
from datetime import datetime,timezone
app=FastAPI()
store=Path(os.environ.get('HOMEWORK_RUNS','data/live'))
store.mkdir(exist_ok=True,parents=True)
versions={'R3':'models/phase5/r3_feedback_s44','R2':'models/phase5/r2_feedback_s44','R0':'models/r0_s44'}
lock=threading.Lock()
def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)
current,sync=install(app,store,versions,lock,save)
def folder(i):
    if not 0<i<2**52:raise HTTPException(404)
    p=store/str(i)
    if not (p/'prediction.json').exists():raise HTTPException(404)
    return p
@app.get('/')
def home():
    return FileResponse('src/live_v2.html')
@app.get('/ink')
def ink():
    return FileResponse('src/ink.html')
@app.get('/img/{i}')
def image(i:int):
    return FileResponse(folder(i)/'images/page.png')
@app.get('/history/{i}')
def history(i:int):
    return json.loads((folder(i)/'prediction.json').read_text())
@app.get('/queue')
def queue():
    return [row['id'] for row in pending_tasks(store)]
@app.get('/pending')
def pending():
    with lock:
        return pending_tasks(store)
@app.post('/predict')
def predict(file:UploadFile,version:str='active',half:bool=False):
    if version=="active":version=current()["active"]
    if version not in versions:raise HTTPException(400)
    raw=file.file.read(25_000_001)
    if len(raw)>25_000_000:raise HTTPException(413)
    try:
        with Image.open(io.BytesIO(raw)) as original:
            if original.width*original.height>32000000:raise HTTPException(413)
            im=ImageOps.exif_transpose(original).convert('RGB')
    except (ValueError,OSError,Image.DecompressionBombError):raise HTTPException(400)
    with lock:
        start=time.perf_counter()
        i=uuid.uuid4().int%(2**52-1)+1
        directory=store/str(i)
        (directory/'images').mkdir(parents=True)
        path=directory/'images/page.png'
        im.save(path)
        (directory/'original.bin').write_bytes(raw)
        root=Path(versions[version])
        gate(root)
        det=root/'det/weights/best.pt'
        model=detector(det,sha(det),half)
        result=model.predict(im,imgsz=1280,conf=.35,iou=.7,device=0,quantize=16 if half else 32,verbose=False)[0]
        rows=[dict(box=b,confidence=s) for b,s in zip(result.boxes.xyxyn.float().tolist(),result.boxes.conf.float().tolist())]
        save(directory/'job.json',dict(root=str(root),rows=rows,digest=sha(root/'rec/best.pdparams')))
        rows=worker.run(directory)
        result=dict(id=i,rows=rows,old=[],version=version,half=half,
            snapshot=sha(path),original=sha(directory/'original.bin'),det=sha(det),rec=sha(root/'rec/best.pdparams'),
            created=datetime.now(timezone.utc).isoformat(),seconds=round(time.perf_counter()-start,2))
        result['input_source']='browser_ink_v1' if file.filename=='browser_ink_v1.png' else 'upload'
        save(directory/'prediction.json',result)
        return result
@app.post('/submit')
def submit(data:dict):
    if type(data.get('id'))!=int:raise HTTPException(400)
    with lock:
        p=folder(data['id'])
        pred=history(data['id'])
        if data.get('snapshot')!=pred['snapshot'] or (p/'feedback.json').exists():raise HTTPException(409)
        try:result=normalize(pred,data)
        except (TypeError,ValueError):raise HTTPException(400)
        save(p/'feedback.json',dict(**result,ok=data['ok'],created=datetime.now(timezone.utc).isoformat(),prediction=sha(p/'prediction.json')))
        receipt={} if data['ok'] else sync(p)
        return dict(saved=data['id'],pending=len(queue()),delivery=receipt)
def export_receipt():
    # Read only the frozen version referenced by the last successful export.
    report=Path('reports/phase6/export.json')
    if not report.exists():return None
    result=json.loads(report.read_text(encoding='utf8'))
    result['time']=datetime.fromtimestamp(report.stat().st_mtime,timezone.utc).isoformat()
    result['pages']=[]
    if result['ready']:
        manifest=Path(result['dataset'])/'manifest.json'
        pages=json.loads(manifest.read_text(encoding='utf8'))[-result['ready']:]
        result['pages']=[dict(task=p['source']['task'],count=len(p['truth'])) for p in pages]
    return result

@app.get('/export/latest')
def latest():
    with lock:return export_receipt()

@app.post('/export')
def export_reviewed():
    from live_export import collect,build
    with lock:
        accepted,pending=collect(store)
        status=dict(ready=len(accepted),pending=pending)
        if accepted:status['dataset']=str(build(accepted))
        # Only an accepted, exported page can be removed from the local queue.
        stamp=datetime.now(timezone.utc).isoformat()
        save(store/'review_state.json',{p['source']['sha256']:stamp for p in accepted})
        Path('reports/phase6').mkdir(parents=True,exist_ok=True)
        save(Path('reports/phase6/export.json'),status)
        return export_receipt()

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8783)
