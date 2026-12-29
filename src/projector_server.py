"""Classroom launcher: localhost-only; real inference is explicit, feedback is never auto-submitted."""
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import json,base64,webbrowser,sys,requests,threading,os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
folder=root/'课堂演示_投影版'
page=folder/'02_离线系统.html'
img=Path('data/live/2273019675242610/images/page.png')
url='http://127.0.0.1:8792/'
guard=threading.Lock()
def ok(port,path):
 try:return requests.get(f'http://127.0.0.1:{port}/'+path,timeout=1).ok
 except requests.RequestException:return False
class Handler(BaseHTTPRequestHandler):
 def send(self,data,status=200):
  html=isinstance(data,bytes)
  b=data if html else json.dumps(data).encode()
  self.send_response(status);self.send_header('Content-Type',('text/html' if html else 'application/json')+'; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_GET(self):
  if self.path=='/':return self.send(page.read_bytes())
  if self.path=='/status':return self.send(dict(api=ok(8783,'deployment'),ls=ok(8080,'health')))
  self.send({},404)
 def do_POST(self):
  if self.path!='/run' or self.headers.get('X-Class')!='1' or self.headers.get('Host')!='127.0.0.1:8792':return self.send({},403)
  if not guard.acquire(False):return self.send({},409)
  try:
   r=requests.post('http://127.0.0.1:8783/predict',params={'version':'R3'},files={'file':('classroom.png',img.read_bytes(),'image/png')},timeout=90)
   r.raise_for_status();self.send(r.json())
  except requests.RequestException:self.send({},503)
  finally:guard.release()
if __name__=='__main__':

 if ok(8792,'status'):
  if '--silent' not in sys.argv:webbrowser.open(url)
 else:
  srv=ThreadingHTTPServer(('127.0.0.1',8792),Handler)
  if '--silent' not in sys.argv:webbrowser.open(url)
  srv.serve_forever()
