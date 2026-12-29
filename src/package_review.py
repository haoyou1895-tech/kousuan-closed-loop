from pathlib import Path
import hashlib,zipfile,json,datetime
p=Path('reports/phase6/cards')
pages=json.loads((p/'protocol.json').read_text())['pages']
html="""<!doctype html><meta charset=utf-8><title>参考框核对</title>
<style>body{margin:24px auto;max-width:950px;font:17px/1.65 Microsoft YaHei;color:#123e54}div{position:relative}img{width:100%;display:block}i{position:absolute;outline:2px solid #00f8be;cursor:pointer}i:hover,i.bad{outline:3px solid #ff5741;background:#ff574122}b{position:absolute;right:101%;background:#123e54;color:white;font:13px Arial;padding:2px}header{background:white;position:sticky;top:0;z-index:2;padding:8px}button{font-size:16px}</style>
<h2>横式题卡参考框核对</h2>只检查题干到手写答案是否完整，题号、上下行和上方草算应留在框外。点有问题的框标红，再点取消。若原题写法有疑问，无须猜答案。<header><button onclick="document.querySelectorAll('i').forEach(el=>el.hidden=!el.hidden)">隐藏或显示参考框</button> <span id="note">尚未标出问题</span></header>"""
for k,page in pages.items():
 assert hashlib.sha256(Path('data/external_candidates/'+k+'.jpg').read_bytes()).hexdigest()==page['sha256']
 name='估算' if k=='1' else '换算'
 html+=f'<h3>{name}</h3><div><img src="../data/external_candidates/{k}.jpg">'
 for i,(x,y,r,b) in enumerate(page['boxes'],1):
  html+=f'<i data-id="{name}{i}" style="left:{100*x}%;top:{100*y}%;width:{100*(r-x)}%;height:{100*(b-y)}%"><b>{i}</b></i>'
 html+='</div>'
html+="""<script>document.querySelectorAll('i').forEach(e=>e.onclick=()=>{e.classList.toggle('bad');document.getElementById('note').textContent='需复查 '+Array.from(document.querySelectorAll('.bad')).map(x=>x.dataset.id).join('、')})</script>"""
Path('报告/参考框核对.html').write_text(html,encoding='utf8')
row=str(datetime.date.today())+',外部样本与报告修订,AI 筛查公开样本估计参考框并重放三个检测器,核对文件摘要和匹配阈值并检查20页PDF，参考框待独立复核,待本人确认'
a=Path('docs/AI协作清单.csv')
if row not in a.read_text(encoding='utf-8-sig'):
 with a.open('a',encoding='utf8') as f:f.write('\n'+row+'\n')
out='报告/口算闭环_外部评估材料.zip'
with zipfile.ZipFile('报告/口算闭环_详版与实验材料.zip') as z,zipfile.ZipFile(out,'w',8) as b:
 sums={}
 def put(k,v):
  assert k not in sums
  b.writestr(k,v);sums[k]=hashlib.sha256(v).hexdigest()
 for k in z.namelist():
  if k.endswith(('.pdf','.doc','.docx','SHA256.json','阅读说明.txt')):continue
  v=z.read(k)
  if k==a.as_posix():v+=('\n'+row+'\n').encode()
  put(k,v)
 for f in [*Path('报告').glob('口算闭环_外部评估版.*'),*p.glob('*.json'),Path('报告/figs/evolution_review.png'),*[Path('src/'+s+'.py') for s in ['report_final','public_cards','cards_sensitivity']]]:
  put(f.as_posix(),f.read_bytes())
 put('阅读说明.txt','报告目录内三种格式内容一致。外部评估见第19页，明细见 reports/phase6/cards。原图不随包再分发。公开来源见参考文献[7]，原仓库2.jpg、5.jpg分别对应本地data/external_candidates/1.jpg、4.jpg。按protocol.json核对摘要。外部近似框未经人工确认。审阅包不含完整训练集，报告重建依赖原工作区。'.encode())
 b.writestr('SHA256.json',json.dumps(sums,ensure_ascii=False,indent=2))
with zipfile.ZipFile(out) as b:
 assert b.testzip()==None
 assert all(hashlib.sha256(b.read(k)).hexdigest()==v for k,v in sums.items())
 print(len(sums))
