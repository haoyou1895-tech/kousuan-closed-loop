"""Warm detector latency on decoded validation images, single GPU batch 1."""
import os,sys,csv,json,time,statistics as st
from pathlib import Path
os.environ['YOLO_OFFLINE']='true'
import torch,cv2,numpy as np
from ultralytics import YOLO
n=int(sys.argv[1])
data=Path('models/r0_s42/dataset')
images=[cv2.imdecode(np.fromfile(data/'images/val'/p['file'],dtype=np.uint8),1) for p in json.loads((data/'manifest.json').read_text()) if p['split']=='val']
assert len(images)==24
rows=[]
for seed in [42,43,44]:
    for arm in ['base','random','feedback']:
        run=Path(f'models/r0_s{seed}' if arm=='base' else f'models/phase5/r{n}_{arm}_s{seed}')
        model=YOLO(run/'det/weights/best.pt')
        metrics=model.ckpt['train_metrics']
        ms=[]
        for i,img in enumerate(images[:4]+images*3):
            torch.cuda.synchronize()
            start=time.perf_counter()
            model.predict(img,imgsz=1280,device=0,conf=.35,iou=.7,verbose=False)
            torch.cuda.synchronize()
            if i>=4:ms.append(1000*(time.perf_counter()-start))
        rows.append(dict(seed=seed,arm=arm,map50=metrics['metrics/mAP50(B)'],map5095=metrics['metrics/mAP50-95(B)'],
                         gpu=torch.cuda.get_device_name(0),median_ms=st.median(ms),p95_ms=np.percentile(ms,95),raw_ms=json.dumps(ms)))
with open(f'reports/phase5/r{n}/detector.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
