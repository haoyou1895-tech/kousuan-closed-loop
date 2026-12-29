"""Compute one-class AP50 and strict end-to-end exact match without changing weights."""
from locked_truth import *
import statistics
def evaluate(name):
 stem=Path(name).name
 det=load(out/(stem+'.det.json'))
 ocr=load(out/(stem+'.ocr.json'))
 truth=load(out/'truth.json')['pages']
 tp=[];count=valid=correct=missing=extra=errors=0
 times=[];details=[]
 for file,labels in truth.items():
  b=np.array([x['box'] for x in labels]);count+=len(b)
  # AP uses confidence order and a single assignment per reference at IoU >= .5.
  used=set()
  for x in sorted(det[file]['rows'],key=lambda r:-r['confidence']):
   a=np.array(x['box'])
   area=lambda c:np.prod(c[...,2:]-c[...,:2],axis=-1)
   inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(-1)
   iou=inter/(area(a)+area(b)-inter)
   if used:iou[list(used)]=-1
   j=int(iou.argmax());ok=bool(iou[j]>=.5)
   if ok:used.add(j)
   tp.append((x['confidence'],ok))
  rows=ocr[file]['rows']
  matches=dict(match(b,[x['box'] for x in rows],.5))
  missing+=len(b)-len(matches);extra+=len(rows)-len(matches)
  n=sum(bool(v['text']) for v in labels);valid+=n
  hits=sum(bool(labels[i]['text']) and labels[i]['text']==rows[j]['text'] for i,j in matches.items())
  wrong=sum(bool(labels[i]['text']) and labels[i]['text']!=rows[j]['text'] for i,j in matches.items())
  correct+=hits;errors+=wrong
  details.append([file,n,hits,len(b)-len(matches),len(rows)-len(matches),wrong])
  times.append(ocr[file]['ms'])
 hits=np.cumsum([x[1] for x in sorted(tp,key=lambda x:-x[0])])
 precision=hits/np.arange(1,len(hits)+1)
 ap=float(np.mean([np.max(precision[hits/count>=t],initial=0.) for t in np.linspace(0,1,101)]))
 assert count==1942 and valid==1879 and len(details)==58
 return dict(name=stem,ap50=ap,correct=correct,total=valid,accuracy=correct/valid,missed=missing,extra=extra,wrong=errors,edits=missing+extra+errors,det_ms=statistics.median(x['ms'] for x in det.values()),ocr_ms=statistics.median(times),MiB=sum((Path('models')/name/k).stat().st_size for k in weights)/2**20,pages=details)
if __name__=='__main__':
 results=[]
 for name in runs:
  if (out/(Path(name).name+'.ocr.json')).exists():
   r=evaluate(name);results.append(r);print(*(round(x,4) if isinstance(x,float) else x for x in list(r.values())[:-1]))
 save(out/'scores.json',results)
