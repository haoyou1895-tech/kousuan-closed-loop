"""Real Edge browser against a throwaway review queue, never the production service."""
import tempfile,threading,time,subprocess,urllib.request,json,websocket
from pathlib import Path
import phase5_items as f
def run(tmp):
    f.F=tmp/'responses'
    f.init()
    srv=f.ThreadingHTTPServer(('127.0.0.1',0),f.Handler)
    f.HOST='127.0.0.1:'+str(srv.server_port)
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    profile=tmp/'edge'
    proc=subprocess.Popen([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],creationflags=subprocess.CREATE_NO_WINDOW,stderr=subprocess.DEVNULL)
    ws=None
    try:
        port=profile/'DevToolsActivePort'
        for _ in range(100):
            if port.exists():break
            time.sleep(.1)
        addr='http://127.0.0.1:'+port.read_text().splitlines()[0]
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        target=next(t for t in json.load(op.open(addr+'/json/list')) if t['type']=='page')
        ws=websocket.create_connection(target['webSocketDebuggerUrl'],suppress_origin=True,timeout=5)
        def js(expr):
            ws.send(json.dumps(dict(id=1,method='Runtime.evaluate',params=dict(expression=expr,returnByValue=True))))
            while True:
                r=json.loads(ws.recv())
                if r.get('id')==1:
                    if 'exceptionDetails' in r['result']:raise RuntimeError(str(r)[:400])
                    return r['result']['result'].get('value')
        def wait(i):
            for _ in range(100):
                if js(f"typeof ready!=='undefined' && ready && task.id=={i}"):return
                time.sleep(.06)
            raise RuntimeError(js('document.body.innerText.slice(0,300)'))
        js(f"location.href='http://{f.HOST}/'")
        wait(1)
        assert js("document.querySelectorAll('article').length")==len(f.pages[0]['rows'])
        js("""document.querySelector('#r0 input').value='12+1=13'
document.querySelector('#r0 input').dispatchEvent(new Event('input'))
document.querySelector('#r1 [data-type="多框"]').click()
$('draw').click()
pic.setPointerCapture=()=>{}
const rectTest=pic.getBoundingClientRect()
for(const [name,k] of [['pointerdown',.1],['pointermove',.2],['pointerup',.25]])pic.dispatchEvent(new PointerEvent(name,{clientX:rectTest.left+k*rectTest.width,clientY:rectTest.top+k*rectTest.height}))
""")
        assert js("state.rows.filter(marked).length")==3
        js("location.reload()");time.sleep(.5);wait(1)
        assert js("state.rows.filter(marked).length")==3
        js("$('save').click()");wait(2)
        a=f.read(f.pages[0]);assert set(a['types'])=={'错读','多框','漏题'}
        assert next(e for e in a['items'] if e['row']==0)['correction']=='12+1=13'
        assert len(list((f.F/'crops').glob('*.png')))==3
        js("$('ok').click();$('save').click()");wait(3)
        assert f.read(f.pages[1])['types']==['全对']
        for item in [dict(types=['漏题'],box=[1,0,0,1]),dict(types=['错读'],row=10000),dict(types=['多框','错读'],row=1)]:
            try:f.normalize(f.pages[0],dict(id=1,seconds=1,ok=False,items=[item]))
            except ValueError:pass
            else:raise AssertionError(item)
        from phase5_reconcile import conflicts
        issue=next(e for e in a['items'] if e['row']==0)
        chk=dict(items=[issue],general=[],request='test')
        assert not conflicts(chk,[dict(box=issue['box'],text='12+1=13')])
        assert conflicts(chk,[dict(box=issue['box'],text='12+1=12')])
        js("$('general').querySelector('input').click();$('save').click()");wait(4)
        assert f.read(f.pages[2])['general']==['漏题']
        for i in range(4,17):
            js("$('ok').click();$('save').click()")
            if i!=16:wait(i+1)
        time.sleep(.45)
        assert js("document.querySelector('main').innerText.includes('本轮 16 张已保存')")
        assert f.nextpage()['id']==17
        print('PASS conflict triage, page-level, round pause')
        print('PASS browser edits, draft reload, boxes, crops, all correct, validation')
    finally:
        if ws:
            ws.send(json.dumps(dict(id=2,method='Browser.close')));ws.close()
        try:proc.wait(timeout=4)
        except subprocess.TimeoutExpired:proc.terminate()
        srv.shutdown();srv.server_close()
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=f.D,ignore_cleanup_errors=True) as t:run(Path(t).resolve())
