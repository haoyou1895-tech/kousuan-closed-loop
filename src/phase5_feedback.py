"""Loopback-only single-user feedback collector. No answer keys."""
from phase5_pool import D,sha,json,random,Path,dump
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from datetime import datetime,timezone
from threading import Lock
import uuid,math
HOST='127.0.0.1:8765'
F=D/'feedback'
TYPES=['漏题','多框','框偏','错读','看不清','全对']
def load():
    return json.loads((D/'predictions.json').read_text())
def select(pool,feedback,seed,n):
    assert len(pool)==len(feedback)==16 and set(feedback)=={p['id'] for p in pool}
    rng=random.Random(seed*100+n)
    order=rng.sample(list(feedback),16)
    rank=[]
    for p in pool:
        i=p['id']
        labels=feedback[i]['types']
        err=any(t in TYPES[:4] for t in labels)
        rows=p['rows']
        low=sum(b['confidence']<.65 for b in rows)/len(rows) if rows else 1.
        rank.append(dict(id=i,error=err,low=low,empty=not rows,tie=rng.random()))
    rank.sort(key=lambda x:(not x['error'],not x['empty'],-x['low'],x['tie']))
    return dict(seed=seed,round=n,random=order[:8],feedback=[r['id'] for r in rank[:8]],ranking=rank)
def freeze(n):
    pool=[p for p in load() if p['split']==f'pool{n}']
    feedback={}
    for p in pool:
        f=F/f"{p['id']}.json"
        if not f.exists():raise ValueError(f"Missing response {p['id']}")
        a=json.loads(f.read_text())
        assert a['id']==p['id'] and a['snapshot']==sha(D/'predictions.json') and a['config']==sha(D/'config.json')
        feedback[p['id']]=a
    for seed in [42,43,44]:
        run=select(pool,feedback,seed,n)
        run['responses']={str(i):sha(F/f'{i}.json') for i in feedback}
        dump(D/f'r{n}_s{seed}.json',run)
def valid(a):
    ts=a.get('types')
    return (type(ts)==list and bool(ts) and all(t in TYPES for t in ts)
            and len(set(ts))==len(ts) and ('全对' not in ts or len(ts)==1)
            and type(a.get('seconds')) in (int,float) and 0<a['seconds']<86400)
lock=Lock()
class Handler(BaseHTTPRequestHandler):
    def reply(self,data,mime='application/json',status=200):
        if not isinstance(data,bytes):data=json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=HOST:return self.send_error(403)
        if self.path=='/':return self.reply(Path('src/phase5.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/next':
            with lock:
                p=next((p for p in pages if not (F/f"{p['id']}.json").exists()),None)
                return self.reply(dict(id=p['id'],rows=p['rows'],types=TYPES) if p else {})
        for p in pages:
            if self.path==f"/img/{p['id']}":
                return self.reply((D/'images'/p['split']/p['file']).read_bytes(),'image/jpeg')
        self.send_error(404)
    def do_POST(self):
        if self.headers.get('Host')!=HOST or self.headers.get('Origin')!='http://'+HOST or self.path!='/submit':return self.send_error(403)
        try:
            length=int(self.headers['Content-Length'])
            if not 0<length<2048:raise ValueError()
            a=json.loads(self.rfile.read(length))
            if not isinstance(a,dict) or not valid(a) or type(a.get('id'))!=int or not 1<=a['id']<=48:raise ValueError()
        except (TypeError,ValueError):return self.send_error(400)
        with lock:
            i=a['id']
            if (F/f'{i}.json').exists() or any(not (F/f'{j}.json').exists() for j in range(1,i)):return self.send_error(409)
            data=dict(id=i,types=a['types'],seconds=a['seconds'],model='R0_s42',request=str(uuid.uuid4()),
                timestamp=datetime.now(timezone.utc).isoformat(),snapshot=sha(D/'predictions.json'),config=sha(D/'config.json'))
            tmp=F/f'{i}.tmp'
            tmp.write_text(json.dumps(data,indent=2))
            tmp.replace(F/f'{i}.json')
        self.reply(dict(saved=i))
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        freeze(int(sys.argv[1]))
    else:
        pages=load()
        assert [p['id'] for p in pages]==list(range(1,49))
        for p in pages:
            assert sha(D/'images'/p['split']/p['file'])==p['image_hash']
        F.mkdir(exist_ok=True)
        ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
