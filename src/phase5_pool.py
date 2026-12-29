"""R0 fixed feedback exposure. No ground truth used."""
import os,sys,csv,json,hashlib,random
from pathlib import Path
D=Path('data/phase5')
M=Path('models/r0_s42')
DET=M/'det/weights/best.pt'
REC=M/'rec/best.pdparams'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    s=json.dumps(x,indent=2)
    if p.exists(): assert p.read_text()==s, p
    else: p.write_text(s)
def detect():
    os.environ['YOLO_OFFLINE']='true'
    from ultralytics import YOLO
    from PIL import Image,ImageOps
    model=YOLO(DET)
    with open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    active=[r for r in rows if r['role'] in ('seed_train','seed_val','extra_val','pool1','pool2','pool3')]
    assert len(active)==len({r['group'] for r in active})==len({r['sha256'] for r in active})==96
    locked={r['sha256'] for r in json.loads(Path('data/test_locked/hash_manifest.json').read_text(encoding='utf8'))['entries']}
    assert all(r['legacy']!='test' and r['sha256'] not in locked for r in active)
    out=[]
    for n in range(1,4):
        pool=[r for r in active if r['role']==f'pool{n}']
        assert len(pool)==16
        random.Random(3100+n).shuffle(pool)
        dest=D/'images'/f'pool{n}'
        dest.mkdir(parents=True,exist_ok=True)
        for r in pool:
            src=Path(r['path'])
            assert sha(src)==r['sha256']
            img=dest/(src.stem+'.jpg')
            if not img.exists():
                ImageOps.exif_transpose(Image.open(src)).convert('RGB').save(img,quality=96)
            result=model(str(img),imgsz=1280,conf=.35,iou=.7,device=0,verbose=False)[0].boxes
            boxes=[dict(box=b,confidence=c) for b,c in zip(result.xyxyn.tolist(),result.conf.tolist())]
            out.append(dict(id=len(out)+1,file=img.name,split=r['role'],group=r['group'],source_hash=r['sha256'],image_hash=sha(img),rows=boxes))
    dump(D/'config.json',dict(det=sha(DET),rec=sha(REC),imgsz=1280,conf=.35,iou=.7,low=.65,seeds=[42,43,44],budget=8))
    dump(D/'boxes.json',out)
    print(len(out),sum(len(p['rows']) for p in out))
def recognize():
    import r0_rec as r
    from phase3_rec_probe import Recognizer
    r.DATA=D
    model=Recognizer()
    model.set_state_dict(r.paddle.load(str(REC)))
    model.eval()
    pages=json.loads((D/'boxes.json').read_text())
    features=r.pretrained()
    worker=int(sys.argv[2]) if len(sys.argv)>2 else 0
    for p in (pages if not worker else pages[worker-1::3][::-1]):
        dest=D/('ocr%02d.json'%p['id'])
        if worker and (D/("ocr%02d.json"%max(1,p["id"]-4))).exists(): break
        if not dest.exists():
            if p['rows']:
                x=r.feature_page(features,p,p['rows'])
                for row,text in zip(p['rows'],r.decode(model.head.ctc_head,x),strict=True):
                    row['text']=text
            dump(dest,p)
        print(p['id'],flush=True)
    if worker: return
    dump(D/'predictions.json',[json.loads((D/('ocr%02d.json'%p['id'])).read_text()) for p in pages])
if __name__=='__main__': {'det':detect,'rec':recognize}[sys.argv[1]]()
