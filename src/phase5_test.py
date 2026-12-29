"""Offline smoke tests. Only temporary directories receive synthetic submissions."""
import phase5_feedback as f
from pathlib import Path
import json,tempfile,threading,urllib.request,urllib.error
def test():
    pages=json.loads((f.D/'boxes.json').read_text())
    for n in range(1,4):
        pool=pages[(n-1)*16:n*16]
        mock={p['id']:dict(types=['错读'] if j<4 else ['全对']) for j,p in enumerate(pool)}
        for seed in [42,43,44]:
            x=f.select(pool,mock,seed,n)
            assert x==f.select(pool,mock,seed,n)
            assert all(len(set(x[k]))==8 for k in ['random','feedback'])
            assert set(x['feedback'][:4])==set(list(mock)[:4])
            assert set(x['random']+x['feedback'])<=set(mock)
    assert not f.valid(dict(types=['全对','错读'],seconds=5))
    assert not f.valid(dict(types=[],seconds=5))
    assert not f.valid(dict(types=['全对'],seconds=-1))
    with tempfile.TemporaryDirectory(dir=f.D) as temp:
        f.D=Path(temp)
        f.F=f.D/'feedback'
        f.F.mkdir()
        f.pages=pages
        for k in ['config','predictions']:(f.D/(k+'.json')).write_text('{}')
        server=f.ThreadingHTTPServer(('127.0.0.1',0),f.Handler)
        f.HOST='127.0.0.1:'+str(server.server_port)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base='http://'+f.HOST
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def post(i):
            req=urllib.request.Request(base+'/submit',json.dumps(dict(id=i,types=['全对'],seconds=1)).encode(),{'Origin':base})
            try:return op.open(req).status
            except urllib.error.HTTPError as e:return e.code
        assert post(2)==409 and post(1)==200 and post(1)==409
        assert json.load(op.open(base+'/next'))['id']==2
        server.shutdown();server.server_close()
    print('selection 9/9, validation, ordering, duplicate prevention and resume PASS')
if __name__=='__main__':test()
