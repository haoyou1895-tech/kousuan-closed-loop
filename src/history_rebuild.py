"""Offline replay and optional retraining from the pinned R3 dataset and source snapshot."""
import os,json,sys,csv,hashlib,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
R=Path('models/phase5/r3_feedback_s44')
SRC=(R/'source').resolve()
sys.path.insert(0,str(SRC))
sys.path.insert(0,str(ROOT/'vendor/PaddleOCR'))
os.environ.update(YOLO_OFFLINE='true',PHASE5_RUN='r3_feedback_s44',R0_SEED='44')
OUT=ROOT/'replay_output'
OUT.mkdir(exist_ok=True)
load=lambda f:json.loads(f.read_text(encoding='utf8'))
save=lambda f,x:f.write_text(json.dumps(x,indent=1),encoding='utf8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 # Resolve the two path conventions used by the original Windows snapshot.
 for f in ['snapshot.json','output_hashes.json']:
  refs=load(R/f)
  for k,h in refs.items():
   p=Path(k.replace(chr(92),'/'))
   if p.parts[0] not in ('reports','models','weights'):p=R/p
   if sha(p)!=h:raise ValueError(p)
  print(f,len(refs),'OK')
def detector():
 from ultralytics import YOLO
 model=YOLO(R/'det/weights/best.pt')
 result={}
 for p in load(R/'dataset/manifest.json'):
  if p['split']!='val':continue
  name=p['file']
  v=model.predict(str(R/'dataset/images/val'/name),imgsz=1280,conf=.35,iou=.7,device=0,verbose=False)[0]
  result[name]=[dict(box=b,confidence=c) for b,c in zip(v.boxes.xyxyn.tolist(),v.boxes.conf.tolist())]
 save(OUT/'boxes.json',result)
 print('detected',len(result))
def rec_setup():
 import phase3_rec_probe as probe
 probe.OCR=ROOT/'vendor/PaddleOCR'
 probe.EXP=ROOT/'vendor'
 import r0_rec as rec
 rec.DATA=R/'dataset'
 return rec,probe
def recognize():
 rec,probe=rec_setup()
 model=probe.Recognizer()
 model.set_state_dict(rec.paddle.load(str(R/'rec/best.pdparams')))
 model.eval()
 result=load(OUT/'boxes.json')
 for name,rows in result.items():
  if rows:
   feats=rec.feature_page(model,dict(file=name,split='val'),rows)
   for row,t in zip(rows,rec.decode(model.head.ctc_head,feats),strict=True):row['text']=t
  print(name,len(rows),flush=True)
 save(OUT/'recognized.json',result)
def score():
 from phase2_metrics import score_page
 pred=load(OUT/'recognized.json')
 with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
  review={(r['file'],int(r['index'])):r['reviewed'] for r in csv.DictReader(f)}
 rows=[]
 for page in load(R/'dataset/manifest.json'):
  if page['split']!='val':continue
  name=page['file']
  truth=[dict(x,text=review[name,i]) for i,x in enumerate(page['truth'])]
  rows.append(dict(file=name,**score_page(truth,pred[name])))
 totals={key:sum(r[key] for r in rows) for key in ['total','correct','missed','extra','wrong_text','edits']}
 totals['pages']=len(rows)
 totals['same_text_pages']=sum([r['text'] for r in pred[n]]==[r['text'] for r in a] for n,a in load(R/'recognized.json').items())
 save(OUT/'result.json',dict(totals=totals,details=rows));print(totals)
 if totals['edits']!=137 or totals['correct']!=852:raise ValueError('Replay differs. Inspect result.json')
def train_det():
 # Keep the archived detector intact. Only replace the machine-specific dataset path.
 import phase5_train as t,yaml
 work=OUT/'train_det'
 work.mkdir(exist_ok=False)
 shutil.copytree(R/'dataset',work/'dataset')
 f=work/'dataset/data.yaml'
 data=yaml.safe_load(f.read_text(encoding='utf8'));data['path']=(work/'dataset').as_posix()
 f.write_text(yaml.safe_dump(data),encoding='utf8')
 t.ROOT=ROOT;t.train_detector(work,44)
def train_rec():
 rec,_=rec_setup()
 rec.OUT=OUT/'train_rec'
 if rec.OUT.exists():raise FileExistsError(rec.OUT)
 rec.main()
if __name__=='__main__':
 check()
 {'check':lambda:None,'det':detector,'rec':recognize,'score':score,'train-det':train_det,'train-rec':train_rec}[sys.argv[1]]()
