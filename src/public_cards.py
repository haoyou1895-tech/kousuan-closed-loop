"""Two fixed external probes. No source photos distributed or used for training."""
import os,json,hashlib
os.environ['YOLO_OFFLINE']='true'
from pathlib import Path
from blind_intake import existing,fingerprint
from phase2_metrics import score_page
from PIL import Image
from ultralytics import YOLO
out=Path('reports/phase6/cards');out.mkdir(exist_ok=True)
base=Path('data/external_candidates')
known=existing()
pages={}
for k in [1,4]:
 path=base/f'{k}.jpg'
 sha,ph=fingerprint(path)
 distance=min((ph^h).bit_count() for _,_,h in known)
 assert distance>6 and all(sha!=s for _,s,_ in known)
 boxes=[]
 def add(x,y,w,t,b):boxes.append([x/610,(y-t)/814,w/610,(y+b)/814])
 if k==1:
  for i,(y,end) in enumerate(zip([96,142,190,237,284,329,375,419,463,505,548,592,636,682,728],[215,227,237,239,250,241,226,226,232,227,227,252,241,251,244])):add(72+i, y,end,15,14)
  for y,end in zip([96,142,190,237,284,329,375,419,463,505,548,592,636,682,728],[504,518,511,505,500,517,512,509,504,521,509,509,500,498,509]):add(349,y,end,15,14)
 else:
  for i,(y,end) in enumerate(zip([65,110,155,202,249,296,344,390,438,485,533,580,630,682,732],[420,461,461,473,489,422,431,475,438,422,479,493,453,471,427])):add(109-i,y,end,21,17)
 pages[k]=dict(sha256=sha,distance=distance,boxes=boxes,url='https://github.com/Nexdata-AI/17561-Images-of-Primary-School-Mathematics-Papers/blob/HEAD/'+str(k+1)+'.jpg')
lock=out/'protocol.json'
protocol=json.dumps(dict(pages=pages,confidence=.35,nms=.7,size=1280,match=.5,seed=44),indent=2)
if lock.exists():assert lock.read_text()==protocol
else:lock.write_text(protocol)
results={}
for name in ['r0_s44','phase5/r3_random_s44','phase5/r3_feedback_s44']:
 weight=Path('models')/name/'det/weights/best.pt'
 model=YOLO(weight)
 results[name]={}
 for k,p in pages.items():
  im=Image.open(base/f'{k}.jpg').convert('RGB')
  det=model.predict(im,device=0,imgsz=1280,conf=.35,iou=.7,verbose=False)[0].boxes.xyxyn.tolist()
  def labels(a):return [dict(box=b,text='x') for b in a]
  m=score_page(labels(p['boxes']),labels(det))
  results[name][k]=dict(matched=m['correct'],missed=m['missed'],extra=m['extra'],predictions=det,sha256=hashlib.sha256(weight.read_bytes()).hexdigest())
  print(name,k,m['correct'],m['missed'],m['extra'])
(out/'detection.json').write_text(json.dumps(results,indent=2))
