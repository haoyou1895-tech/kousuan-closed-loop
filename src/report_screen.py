from pathlib import Path
import base64,json,subprocess,tempfile,time,urllib.request,websocket
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
    proc=subprocess.Popen([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+profile,'--window-size=1450,950','http://127.0.0.1:8783/'],creationflags=subprocess.CREATE_NO_WINDOW,stderr=subprocess.DEVNULL)
    try:
        port=Path(profile)/'DevToolsActivePort'
        for _ in range(80):
            if port.exists():break
            time.sleep(.1)
        url='http://127.0.0.1:'+port.read_text().splitlines()[0]
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        target=next(t for t in json.load(op.open(url+'/json/list')) if t['type']=='page')
        ws=websocket.create_connection(target['webSocketDebuggerUrl'],suppress_origin=True,timeout=10)
        def call(method,**params):
            ws.send(json.dumps(dict(id=1,method=method,params=params)))
            while True:
                r=json.loads(ws.recv())
                if r.get('id')==1:return r['result']
        time.sleep(1)
        print(call('Runtime.evaluate',expression="fetch('/history/2045552856963247').then(r=>r.json()).then(p=>{document.querySelector('main').hidden=false;document.querySelector('footer').style.display='flex';return load(p)})",awaitPromise=True))
        call('Runtime.evaluate',expression="document.querySelector('#r45 [data-type=\"多框\"]').click();focusRow(state.rows.find(r=>r.row===45),false);document.querySelector('#r45').scrollIntoView()")
        time.sleep(.5)
        Path('报告/figs/live_capture.png').write_bytes(base64.b64decode(call('Page.captureScreenshot',format='png')['data']))
        ws.send(json.dumps(dict(id=2,method='Browser.close')))
    finally:
        try:proc.wait(timeout=3)
        except subprocess.TimeoutExpired:proc.terminate()
