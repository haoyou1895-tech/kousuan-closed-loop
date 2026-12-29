"""Classroom launcher: localhost-only; real inference is explicit, feedback is never auto-submitted."""
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import json,base64,webbrowser,sys,requests,threading,os
root=Path(__file__).resolve().parents[1]
os.chdir(root)
folder=root/'课堂演示'
page=folder/'02_离线演示.html'
img=Path('data/live/2273019675242610/images/page.png')
url='http://127.0.0.1:8791/'
guard=threading.Lock()
def build():
 flow=json.loads(Path('reports/strategy_v1/flow.json').read_text())
 data={k:flow[k] for k in ('version','regions','prediction')}
 html=Path('src/classroom.html').read_text(encoding='utf-8-sig').replace('__FLOW__',json.dumps(data)).replace('__PIC__',base64.b64encode(img.read_bytes()).decode())
 page.write_text(html,encoding='utf8')
 steps=json.loads('['+html.split('const steps=[')[1].split('let n=0')[0].strip()[:-1].replace("'",'"')+']')
 txt='口算识别 | 课堂提词卡　约 4 分钟\n\n双击 01 启动；打不开就双击 02 离线回放。按右箭头翻页。镜像投影时按 P，自己用手机看本稿。\n'
 for i,s in enumerate(steps,1):txt+=f'\n{i}　{s[0]}　{s[-1]}\n【动作】{s[4]}\n【照读】{s[5]}\n'
 txt+="""
临场备用
如果实时识别等待超过 20 秒，就说“这次推理还在运行，我先用同一张图片的历史快照讲解”，然后按右箭头。
如果实时检测框数有变化，就说“刚才是本次运行，接下来回放首次上报时的结果”。历史 18 个框不能当作实时数字。
要实际生成新任务，在第 8 页点新手写作业。写完 12 道，送去识别，按真实错误勾选，点保存并继续，再打开新任务。全部正确就选整页全对，展示已存在的 260 号任务。不要提交虚假错误。
如果老师问为什么没上线：正确题数下降 12 道，漏题增加 1 道，多框增加 18 个，错读增加 11 次，合计多改 30 处。
如果问为什么不自动把错题改正确：系统要记录原笔迹，不能把学生真正算错的题抹掉。
如果问如何证明数据策略有效：每组同样增加 972 题，开发集少改 55 处，但锁定集没有全面领先，说明收益有适用范围。
如果问有没有 AI 帮忙：用户完成真实笔迹及反馈，AI 辅助复核、编程和实验整理。
回滚演示：当前为 R3 时才选择 R2，点上线所选版本，确认显示 R2 后点回滚，确认恢复 R3。
"""
 (folder/'03_手机提词卡.txt').write_text(txt,encoding='utf-8-sig')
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
  if self.path!='/run' or self.headers.get('X-Class')!='1' or self.headers.get('Host')!='127.0.0.1:8791':return self.send({},403)
  if not guard.acquire(False):return self.send({},409)
  try:
   r=requests.post('http://127.0.0.1:8783/predict',params={'version':'R3'},files={'file':('classroom.png',img.read_bytes(),'image/png')},timeout=90)
   r.raise_for_status();self.send(r.json())
  except requests.RequestException:self.send({},503)
  finally:guard.release()
if __name__=='__main__':
 if '--build' in sys.argv:build();sys.exit()
 if ok(8791,'status'):
  if '--silent' not in sys.argv:webbrowser.open(url)
 else:
  srv=ThreadingHTTPServer(('127.0.0.1',8791),Handler)
  if '--silent' not in sys.argv:webbrowser.open(url)
  srv.serve_forever()
