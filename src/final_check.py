from pathlib import Path
from docx import Document
import zipfile,hashlib,json,tempfile,sys,subprocess,shutil,ast,re
old=Path('提交文件_闭环实测')
root=Path('最终交付')
a=root/'01_电子报告及评分首页'
b=root/'02_源码模型与AI清单'
c=root/'03_留存备份与核验'
for p in [a,b,c]:p.mkdir(parents=True,exist_ok=True)
d=Document(next(old.glob('*.docx')))
refs=[
'Redmon J, Divvala S, Girshick R, Farhadi A. You Only Look Once: Unified, Real-Time Object Detection. CVPR, 2016, 779–788. DOI 10.1109/CVPR.2016.91.',
'Shi B, Bai X, Yao C. An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition. IEEE TPAMI, 2017, 39(11), 2298–2304. DOI 10.1109/TPAMI.2016.2646371.',
'Ren P, Xiao Y, Chang X, et al. A Survey of Deep Active Learning. ACM Computing Surveys, 2022, 54(9), Article 180, 1–40. DOI 10.1145/3472291.',
'Sambasivan N, Kapania S, Highfill H, et al. “Everyone wants to do the model work, not the data work”: Data Cascades in High-Stakes AI. CHI, 2021. DOI 10.1145/3411764.3445518.',
'Du Y, Li C, Guo R, et al. PP-OCR: A Practical Ultra Lightweight OCR System. arXiv:2009.09941, 2020.',
'Aghdam H H, Gonzalez-Garcia A, van de Weijer J, Lopez A M. Active Learning for Deep Detection Neural Networks. ICCV, 2019, 3671–3679. DOI 10.1109/ICCV.2019.00377.',
'Nexdata. Primary School Mathematics Papers Collection Dataset [DB/OL]. https://github.com/Nexdata-AI/17561-Images-of-Primary-School-Mathematics-Papers (2.jpg, 5.jpg).',
'Levin A. AutoMark [CP/OL]. 2018. https://github.com/adamzev/AutoMark/tree/54b87a664b398f9746704d549ae9efdeb76c99c8/examples']
body=''.join(p.text for p in d.paragraphs[:168])
for i,t in enumerate(refs,1):
 p=d.paragraphs[167+i]
 assert p.text.startswith(f'[{i}]') and f'[{i}]' in body
 p.runs[0].text=f'[{i}] {t}'
 for r in p.runs[1:]:r.text=''
 p.alignment=0
d.save(c/'口算作业识别_完整报告.docx')
links=['https://doi.org/'+t.split('DOI ')[1].rstrip('.') if 'DOI ' in t else 'https://arxiv.org/abs/2009.09941' if i==5 else 'https://'+t.split('https://')[1].split(' ')[0] for i,t in enumerate(refs,1)]
(c/'参考文献核验.md').write_text('# 文献与数据来源核验\n\n'+'\n\n'.join(f'{i}. [{t}]({l})' for i,(t,l) in enumerate(zip(refs,links),1))+'\n\n第 3 篇在线发表于 2021 年，按卷期著录为 2022 年。第 7、8 项为样例来源。第 8 项版本与本地归档提交号一致。\n',encoding='utf8')
name='2024156016_黄桀豪_'
zout=b/(name+'源码模型与实验记录.zip')
shutil.copyfile(old/'AI协作清单.csv',b/(name+'AI协作清单.csv'))
def sha(x):return hashlib.sha256(x).hexdigest()
with zipfile.ZipFile(next(old.glob('*.zip'))) as z,zipfile.ZipFile(zout,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as o:
 sums=json.loads(z.read('SHA256.json'))
 for k,h in sums.items():
  data=z.read(k);assert sha(data)==h
  if k=='src/locked_score.py':
   code=data.decode('utf-8-sig').replace('def evaluate(name):',"""def weight_bytes(name,k):
 # Archived scores can be replayed from saved predictions without distributing every checkpoint.
 f=Path('models')/name/k
 item=load(out/'weight_sizes.json')[name][k]
 assert item['sha256']==load(out/'freeze.json')['runs'][name][k]
 if f.exists():assert sha(f)==item['sha256'] and f.stat().st_size==item['bytes']
 return item['bytes']
def evaluate(name):""").replace("sum((Path('models')/name/k).stat().st_size for k in weights)","sum(weight_bytes(name,k) for k in weights)")
   data=code.encode();sums[k]=sha(data)
  o.writestr(k,data)
 sizes={}
 for model,files in json.loads(z.read('reports/submission/freeze.json'))['runs'].items():
  sizes[model]={}
  for fn in ['det/weights/best.pt','rec/best.pdparams']:
   path=Path('models')/model/fn
   assert sha(path.read_bytes())==files[fn]
   sizes[model][fn]=dict(sha256=files[fn],bytes=path.stat().st_size)
 v=json.dumps(sizes,indent=1).encode();k='reports/submission/weight_sizes.json'
 sums[k]=sha(v);o.writestr(k,v)
 k='src/phase4_report.py';v=Path(k).read_bytes()
 assert k not in sums
 sums[k]=sha(v);o.writestr(k,v)
 o.writestr('SHA256.json',json.dumps(sums,indent=1,ensure_ascii=False))
with zipfile.ZipFile(zout) as z,tempfile.TemporaryDirectory() as temp:
 assert z.read('AI协作清单.csv')==(old/'AI协作清单.csv').read_bytes()
 assert all(sha(z.read(k))==h for k,h in sums.items())
 assert all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in z.namelist())
 z.extractall(temp)
 tests=[['src/history_rebuild.py','check'],['src/replay_submission.py'],['src/check_submission_queue.py'],['-c',"import sys;sys.path.insert(0,'src');import live_export,live_service; print('API imports OK')"],['src/locked_score.py']]
 log=[]
 for args in tests:
  rr=subprocess.run([sys.executable,*args],cwd=temp,capture_output=True,text=True)
  if rr.returncode:print(rr.stderr[-650:]);sys.exit(1)
  log.append(rr.stdout)
 assert json.loads((Path(temp)/'reports/submission/scores.json').read_text())==json.loads(z.read('reports/submission/scores.json'))
 (c/'解压核验.txt').write_text(str(len(sums))+' files checked\n'+'\n'.join(log),encoding='utf8')
 print('passed',len(sums))

