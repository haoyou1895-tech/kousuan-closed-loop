"""Question-level local feedback. V1 remains read-only input for reminders."""
from phase5_feedback import select,load,sha,json,D,Path,dump,datetime,timezone,Lock,uuid,math,BaseHTTPRequestHandler,ThreadingHTTPServer
import sys
from PIL import Image
HOST='127.0.0.1:8766'
F=D/'items'
LOCK=Lock()
TYPES=['漏题','多框','框偏','错读','看不清']
def check(ok):
    if not ok:raise ValueError('invalid feedback')
def labels(ts):
    check(type(ts)==list and len(ts)<=5 and all(t in TYPES for t in ts) and len(set(ts))==len(ts))
    return ts
def normalize(p,a):
    check(type(a)==dict and type(a.get('id'))==int and a['id']==p['id'])
    sec=a.get('seconds')
    check(type(sec) in (float,int) and 0<sec<86400)
    general=labels(a.get('general',[]))
    items=a.get('items')
    check(type(items)==list and len(items)<=len(p['rows'])+100)
    result=[];seen=set()
    for entry in items:
        check(type(entry)==dict)
        ts=labels(entry.get('types'))
        check(ts)
        rid=entry.get('row')
        text=entry.get('correction','')
        check(type(text)==str and len(text)<=120 and text.isprintable())
        text=text.strip()
        if rid is None:
            check(ts==['漏题'])
            b=entry.get('box')
            check(type(b)==list and len(b)==4 and all(type(x) in (int,float) and 0<=x<=1 for x in b))
            check(b[2]-b[0]>=.005 and b[3]-b[1]>=.003 and tuple(b) not in seen)
            seen.add(tuple(b))
            pred=None
        else:
            check(type(rid)==int and 0<=rid<len(p['rows']) and rid not in seen)
            seen.add(rid)
            check('漏题' not in ts and ('多框' not in ts or ts==['多框']))
            pred=p['rows'][rid];b=pred['box']
            check(not text or ('错读' in ts and text!=pred['text']))
        result.append(dict(row=rid,types=ts,box=b,prediction=pred,correction=text))
    alltypes=set(general).union(*(r['types'] for r in result))
    check(type(a.get('ok'))==bool and a['ok']==(not alltypes))
    return dict(id=p['id'],seconds=sec,general=general,items=result,types=[t for t in TYPES if t in alltypes] or ['全对'])
def record(p,a):
    data=normalize(p,a)
    return dict(**data,version=2,model='R0_s42',request=str(uuid.uuid4()),timestamp=datetime.now(timezone.utc).isoformat(),
        snapshot=sha(D/'predictions.json'),config=sha(D/'config.json'),file=p['file'],image_hash=p['image_hash'],
        round=(p['id']-1)//16+1,counts={t:sum(t in e['types'] for e in data['items']) for t in TYPES})
def read(p):
    path=F/f"{p['id']}.json"
    if not path.exists():raise ValueError(f"Missing response {p['id']}")
    a=json.loads(path.read_text())
    check(a['id']==p['id'] and a['snapshot']==sha(D/'predictions.json') and a['config']==sha(D/'config.json') and a['image_hash']==p['image_hash'])
    for k,v in normalize(p,dict(a,ok=a['types']==['全对'])).items():check(a[k]==v)
    return a
def export(pages):
    queue=[]
    for p in pages:
        if not (F/f"{p['id']}.json").exists():continue
        a=read(p)
        for j,item in enumerate(a['items']+([dict(types=a['general'],box=None)] if a['general'] else [])):
            crop=None
            if item['box'] is not None:
                crop=f"{a['request']}-{j}.png"
                dest=F/'crops'/crop
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    with Image.open(D/'images'/p['split']/p['file']) as im:
                        x,y,u,v=item['box']
                        coords=(int(x*im.width),int(y*im.height),math.ceil(u*im.width),math.ceil(v*im.height))
                        im.crop(coords).save(dest)
            queue.append(dict(crop=crop,page=a['id'],file=a['file'],request=a['request'],key=f"{a['request']}-{j}",
                status='pending',model=a['model'],snapshot=a['snapshot'],image_hash=a['image_hash'],**item))
    tmp=F/'queue.tmp'
    tmp.write_text(json.dumps(queue,indent=2))
    tmp.replace(F/'queue.json')
    return len(queue)
def freeze(n):
    check(n in (1,2,3))
    pool=[p for p in load() if p['split']==f'pool{n}']
    answers={p['id']:read(p) for p in pool}
    for seed in (42,43,44):
        run=select(pool,answers,seed,n)
        run['responses']={str(i):sha(F/f'{i}.json') for i in answers}
        run['version']=2
        dump(D/f'r{n}_s{seed}.json',run)
def nextpage():
    return next((p for p in pages if not (F/f"{p['id']}.json").exists()),None)
class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json'):
        if not isinstance(data,bytes):data=json.dumps(data).encode()
        self.send_response(200)
        for k,v in [('Content-Type',mime),('Content-Length',str(len(data))),('X-Frame-Options','DENY'),('Cache-Control','no-store')]:
            self.send_header(k,v)
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=HOST:return self.send_error(403)
        if self.path=='/':return self.reply(Path('src/phase5_items.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/favicon.ico':return self.reply(b'','image/x-icon')
        if self.path=='/next':
            with LOCK:
                p=nextpage()
                if not p:return self.reply({})
                old=D/'feedback'/f"{p['id']}.json"
                return self.reply(dict(id=p['id'],rows=p['rows'],snapshot=snapshot,old=json.loads(old.read_text())['types'] if old.exists() else []))
        for p in pages:
            if self.path==f"/img/{p['id']}":
                return self.reply((D/'images'/p['split']/p['file']).read_bytes(),'image/jpeg')
        self.send_error(404)
    def do_POST(self):
        if self.headers.get('Host')!=HOST or self.headers.get('Origin')!='http://'+HOST or self.path!='/submit':return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            check(0<n<=100000)
            a=json.loads(self.rfile.read(n))
            check(type(a)==dict and a.get('snapshot')==snapshot)
            with LOCK:
                p=nextpage()
                if not p or a.get('id')!=p['id']:return self.send_error(409)
                data=record(p,a)
                check(data['snapshot']==snapshot)
                tmp=F/'submit.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(F/f"{p['id']}.json")
                count=export(pages)
            self.reply(dict(saved=p['id'],pending=count))
        except (TypeError,ValueError,OverflowError,RecursionError):self.send_error(400)
def init():
    global pages,snapshot
    pages=load();snapshot=sha(D/'predictions.json')
    assert [p['id'] for p in pages]==list(range(1,49))
    for p in pages:check(sha(D/'images'/p['split']/p['file'])==p['image_hash'])
    F.mkdir(exist_ok=True)
    export(pages)
if __name__=='__main__':
    if len(sys.argv)>1:freeze(int(sys.argv[1]))
    else:
        init()
        ThreadingHTTPServer(('127.0.0.1',8766),Handler).serve_forever()
