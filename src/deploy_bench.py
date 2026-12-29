"""Matched FP32 and FP16 GPU comparison on the fixed development split."""
import os
os.environ['YOLO_OFFLINE']='true'
import json,time,hashlib
from pathlib import Path
import torch,numpy as np,cv2
from ultralytics import YOLO
from phase2_metrics import score_page
root=Path('models/phase5/r3_feedback_s44')
out=Path('reports/phase6')
out.mkdir(exist_ok=True,parents=True)
weights=root/'det/weights/best.pt'
pages=[p for p in json.loads((root/'dataset/manifest.json').read_text()) if p['split']=='val']
images=[cv2.imdecode(np.fromfile(root/'dataset/images/val'/p['file'],np.uint8),1) for p in pages]
assert len(images)==24
def bench(half):
    model=YOLO(weights)
    def predict(img):
        return model.predict(img,device=0,imgsz=1280,conf=.35,iou=.7,quantize=16 if half else 32,verbose=False)[0]
    for img in images[:6]:predict(img)
    params=list(model.predictor.model.backend.model.parameters())
    assert params[0].dtype==(torch.float16 if half else torch.float32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    results=[]
    for i,img in enumerate(images*3):
        start=time.perf_counter()
        result=predict(img)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
        if i<len(images):
            pred=[dict(box=box,text='x') for box in result.boxes.xyxyn.float().tolist()]
            truth=[dict(box=r['box'],text='x') for r in pages[i]['truth']]
            results.append(dict(file=pages[i]['file'],**score_page(truth,pred)))
        del result
    return dict(half=half,gpu=torch.cuda.get_device_name(0),sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
        parameters_mib=sum(p.numel()*p.element_size() for p in params)/2**20,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,missed=sum(r['missed'] for r in results),
        extra=sum(r['extra'] for r in results),pages=results,ms=times)
if __name__=='__main__':
    import gc
    rows=[]
    for half in (False,True,True,False):
        gc.collect()
        torch.cuda.empty_cache()
        rows.append(bench(half))
        print(list(rows[-1].values())[3:9],flush=True)
    (out/'gpu.json').write_text(json.dumps(rows,indent=2))


