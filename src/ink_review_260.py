"""Task-specific AI visual review after user flagged five regions; not a human annotation."""
from pathlib import Path
from PIL import Image
from phase4_ls import regions,client
from live_export import parse
import sys,hashlib,json,numpy as np
folder=Path('data/live/2273019675242610')
out=Path('reports/strategy_v1')
im=Image.open(folder/'images/page.png').convert('RGB')
assert im.size==(1440,864)
# Transcribed visually from the uploaded handwriting; never derive answers by evaluating expressions.
texts=['135+42=177','700+20=720','36/4=9','52-18=34','3.5+2=5.5','14*5=70','84/7=12','8.6-2=6.6','19+28=47','24*3=72','50-17=33','65+35=100']
pixels=np.asarray(im).min(axis=2)<170
rect=[]
for i in range(12):
 x=720*(i%2);y=15+130*(i//2)
 b,a=np.where(pixels[y:y+130,x:x+720])
 assert min(b)>4 and max(b)<126 and min(a)>4 and max(a)<716
 rect.append([(x+int(min(a))-5)/1440,(y+int(min(b))-5)/864,(x+int(max(a))+6)/1440,(y+int(max(b))+6)/864])
items=[]
for r,t in zip(regions(dict(width=1440,height=864,boxes=rect)),texts):
 r['id']='ai260_'+r['id']
 items+=[r,dict(r,type='textarea',from_name='transcript',value=dict(text=[t]))]
assert len(parse(items))==12
audit=dict(task=260,reviewer='AI assisted visual review; user submitted error flags only',sha256=hashlib.sha256((folder/'images/page.png').read_bytes()).hexdigest(),result=items)
(out/'ink_review.json').write_text(json.dumps(audit,indent=2))
if '--save' in sys.argv:
 c=client()
 task=c.request('GET','/api/tasks/260/')
 assert task['project']==10 and hashlib.sha256(c.request('GET',task['data']['image'],raw=True)).hexdigest()==audit['sha256']
 if task['annotations'] or task.get('drafts'):print('Existing annotation or draft; left untouched')
 else:
  body=dict(result=items,lead_time=0,meta={'reviewer':'AI-assisted visual transcript; user provided ink and error flags'})
  response=c.request('POST','/api/tasks/260/annotations/',body)
  print('saved',response['id'])
