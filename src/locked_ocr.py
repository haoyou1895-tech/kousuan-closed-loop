"""Parallel CPU inference with fixed checkpoints, retaining per-page times and raw text."""
from locked_run import *
import concurrent.futures as cf
models={}
def page(job):
 import r0_rec as rec
 from phase3_rec_probe import Recognizer
 name,file,rows=job
 if name not in models:
  m=Recognizer()
  m.set_state_dict(rec.paddle.load(str(Path('models')/name/weights[1])))
  m.eval();models[name]=m
 m=models[name];rec.DATA=root
 started=time.perf_counter()
 if rows:
  feats=rec.feature_page(m,dict(file=file,split=''),rows)
  for row,text in zip(rows,rec.decode(m.head.ctc_head,feats),strict=True):row['text']=text
 return dict(file=file,ms=1000*(time.perf_counter()-started),rows=rows)
if __name__=='__main__':
 freeze()
 with cf.ProcessPoolExecutor(max_workers=6) as ex:
  for name in runs:
   stem=Path(name).name
   f=out/(stem+'.ocr.json')
   if f.exists():continue
   det=load(out/(stem+'.det.json'))
   part=out/stem;part.mkdir(exist_ok=True)
   jobs=[(name,file,[x for x in v['rows'] if x['confidence']>=.35]) for file,v in det.items() if not (part/(file+'.json')).exists()]
   for v in ex.map(page,jobs):
    save(part/(v['file']+'.json'),v)
    print(stem,v['file'],round(v['ms']),flush=True)
   save(f,{file:load(part/(file+'.json')) for file in det})
 freeze()
