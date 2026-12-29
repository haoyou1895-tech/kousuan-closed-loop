"""Read-only historical detection evaluation and external layout probe."""
import os,json,hashlib
os.environ['YOLO_OFFLINE']='true'
from pathlib import Path
from PIL import Image,ImageOps
from ultralytics import YOLO
from phase2_metrics import score_page
from blind_intake import fingerprint,existing
from collections import Counter
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
root=Path('data/test_locked')
entries=json.loads((root/'hash_manifest.json').read_text(encoding='utf8'))['entries']
def hashes():return {p.as_posix():sha(p) for p in root.rglob('*') if p.is_file()}
before=hashes()
data=[]
for a in entries:
    file=root/'images'/a['file']
    assert sha(file)==a['sha256']
    im=ImageOps.exif_transpose(Image.open(file)).convert('RGB')
    truth=[]
    for line in (root/'labels'/(file.stem+'.txt')).read_text().splitlines():
        _,x,y,w,h=map(float,line.split())
        truth.append(dict(box=[max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)],text='x'))
    assert len(truth)==a['n_boxes']
    data.append((im,truth))
assert len(data)==58 and sum(len(t) for _,t in data)==1942
report={}
known=existing()
for name in ['r0_s44','phase5/r3_random_s44','phase5/r3_feedback_s44']:
    run=Path('models')/name
    model=YOLO(run/'det/weights/best.pt')
    def detect(im):
        res=model.predict(im,device=0,imgsz=1280,conf=.35,iou=.7,verbose=False)[0]
        return [dict(box=b,text='x') for b in res.boxes.xyxyn.tolist()]
    totals=Counter()
    for im,truth in data:totals.update(score_page(truth,detect(im)))
    probes=[]
    for p in sorted(Path('data/external_automark').glob('*.jpg')):
        digest,ph=fingerprint(p)
        probes.append(dict(file=p.name,sha=digest,distance=min((ph^h).bit_count() for _,_,h in known),count=len(detect(Image.open(p).convert('RGB')))))
    report[name]=dict(totals=totals,external=probes)
    print(name,totals['missed'],totals['extra'],[a['count'] for a in probes],flush=True)
assert before==hashes()
Path('reports/phase6/external_eval.json').write_text(json.dumps(report,indent=2))
