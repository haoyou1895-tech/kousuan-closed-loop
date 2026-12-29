"""Read-only held-out replay. Freeze models before inference, never train or select here."""
import os,sys,time,json,hashlib,csv
from pathlib import Path
os.environ['YOLO_OFFLINE']='true'
root=Path('data/test_locked')
out=Path('reports/submission');out.mkdir(parents=True,exist_ok=True)
load=lambda f:json.loads(f.read_text(encoding='utf8'))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def hashes():return {f.as_posix():sha(f) for f in root.rglob('*') if f.is_file()}
entries=load(root/'hash_manifest.json')['entries']
runs=['r0_s44']+[f'phase5/r{i}_{arm}_s44' for i in (1,2,3) for arm in ('random','feedback')]+['phase5/r3_matched_s44']
weights=['det/weights/best.pt','rec/best.pdparams']
def freeze():
 alloc=list(csv.DictReader(open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig')))
 test={e['sha256'] for e in entries}
 groups={r['group'] for r in alloc if r['sha256'] in test}
 assert len(test)==58 and all(sha(root/'images'/e['file'])==e['sha256'] for e in entries)
 registry={}
 for name in runs:
  r=Path('models')/name
  manifest=load(r/'dataset/manifest.json')
  for page in manifest:
   assert page['source']['sha256'] not in test and page['source']['group'] not in groups,page['file']
  registry[name]={k:sha(r/k) for k in weights+['dataset/manifest.json','det/args.yaml','snapshot.json']}
 spec=dict(test=hashes(),runs=registry,size=1280,conf=.35,ap_conf=.001,nms=.7)
 f=out/'freeze.json'
 if f.exists():assert load(f)==spec
 else:save(f,spec)
def detect():
 from ultralytics import YOLO
 from PIL import Image,ImageOps
 for name in runs:
  f=out/(Path(name).name+'.det.json')
  if f.exists():continue
  m=YOLO(Path('models')/name/weights[0])
  result={}
  for e in entries:
   im=ImageOps.exif_transpose(Image.open(root/'images'/e['file'])).convert('RGB')
   v=m.predict(im,device=0,imgsz=1280,conf=.001,iou=.7,verbose=False)[0]
   result[e['file']]=dict(ms=v.speed['inference'],rows=[dict(box=b,confidence=c) for b,c in zip(v.boxes.xyxyn.tolist(),v.boxes.conf.tolist())])
  save(f,result);print(name,flush=True)
if __name__=='__main__':
 freeze();detect();freeze()
