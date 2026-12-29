"""Test review priority and lifecycle against disposable files; no platform writes."""
from pathlib import Path
import tempfile,json,sys
from pending_tasks import pending_tasks
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 def write(p,x):p.write_text(json.dumps(x))
 def add(i,key,task,error):
  d=root/str(i);d.mkdir()
  write(d/'feedback.json',dict(ok=False,created=str(i),general=[],items=[dict(types=[error])]))
  write(d/'prediction.json',dict(snapshot=key))
  if task:write(d/'delivery.json',dict(task=task))
 def ids():return [x['id'] for x in pending_tasks(root)]
 add(1,'a',17,'错读');add(2,'b',18,'多框');add(3,'b',18,'错读');add(4,'c',None,'漏题')
 assert ids()==[4,2,1]
 write(root/'review_state.json',{'b':'4'})
 assert ids()==[4,1]
 add(5,'b',18,'错读')
 assert ids()==[4,2,1]
 print('PASS: duplicate, priority, accepted, reopened, delivery pending')

