"""Join only archived human annotations to frozen boxes, never infer missing answers."""
from locked_run import *
import numpy as np
from scipy.optimize import linear_sum_assignment
def match(a,b,t):
 if not len(b):return []
 a=np.array(a)[:,None,:];b=np.array(b)[None,:,:]
 area=lambda x:np.prod(x[...,2:]-x[...,:2],axis=-1)
 x=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
 iou=x/(area(a)+area(b)-x)
 w=(iou>=t)*(len(a)+1+iou)
 return [(int(i),int(j)) for i,j in zip(*linear_sum_assignment(-w)) if w[i,j]]
if __name__=='__main__':
 freeze()
 src=Path('../实验3/实验3/origin/Label.json')
 ann={p['data']['image'].split('/')[-1]:p for p in load(src)}
 truth={};missing=[]
 for e in entries:
  file=e['file'];boxes=[]
  for line in (root/'labels'/(Path(file).stem+'.txt')).read_text().splitlines():
   _,x,y,w,h=map(float,line.split());boxes.append([x-w/2,y-h/2,x+w/2,y+h/2])
  rows=[r for r in ann[file]['annotations'] if not r.get('was_cancelled')][-1]['result']
  xy=[];text=[]
  for r in rows:
   v=r['value'];x,y=v['x']/100,v['y']/100
   xy.append([x,y,x+v['width']/100,y+v['height']/100])
   text.append(''.join(''.join(r.get('meta',{}).get('text',[])).split()).replace('÷','/').replace('×','*'))
  ref=[dict(box=b,text='') for b in boxes]
  for i,j in match(boxes,xy,.5):ref[i]['text']=text[j]
  missing.extend([(file,i) for i,v in enumerate(ref) if not v['text']])
  truth[file]=ref
 print(len(missing),missing[:10])
 save(out/'truth.json',dict(source_hash=sha(src),missing=missing,pages=truth))

