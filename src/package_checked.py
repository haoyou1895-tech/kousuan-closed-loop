from pathlib import Path
import hashlib,zipfile,json,datetime,subprocess,tempfile,sys
row=str(datetime.date.today())+',外部框复核与历史计分,用户标记6题后AI据原图调整边界,冻结原预测并重算三阈值及历史评分，检查报告与材料包,待本人确认'
a=Path('docs/AI协作清单.csv')
if row not in a.read_text(encoding='utf-8-sig'):
 with a.open('a',encoding='utf8') as f:f.write('\n'+row+'\n')
r=Path('models/phase5/r3_feedback_s44')
files=[*Path('报告').glob('口算闭环_复核版.*'),*Path('reports/phase6/cards').glob('review*.json'),Path('reports/r0_review/review.csv'),r/'reviewed.json',r/'recognized.json',r/'dataset/data.yaml',*[Path('src')/f for f in ['cards_review.py','review_doc.py','replay_submission.py']]]
out='报告/口算闭环_复核材料.zip'
with zipfile.ZipFile('报告/口算闭环_外部评估材料.zip') as z,zipfile.ZipFile(out,'w',8) as b:
 sums={}
 def put(k,v):
  assert k not in sums
  b.writestr(k,v);sums[k]=hashlib.sha256(v).hexdigest()
 for k in z.namelist():
  if k.endswith(('.pdf','.doc','.docx','SHA256.json','阅读说明.txt')) or Path(k) in files:continue
  v=z.read(k)
  if k==a.as_posix():v+=('\n'+row+'\n').encode()
  put(k,v)
 for f in files:put(f.as_posix(),f.read_bytes())
 put('阅读说明.txt','复核版第19页见表18。reports/phase6/cards 中 protocol、detection 为原始记录，review、reviewed_scores 为用户标记六题后 AI 调框的记录。公开来源见文献[7]，原仓库2.jpg、5.jpg对应本地data/external_candidates/1.jpg、4.jpg，原图不随包分发。解压后在根目录用安装了 numpy、scipy 的 Python 运行 python src/replay_submission.py，复算第三轮反馈模型种子44的开发集存档预测。预期24页957题，852题正确，137处修改。这是计分重放。模型重新推理和训练需原工作区数据、预训练权重与环境。源代码快照及数据清单见 models/phase5/r3_feedback_s44，报告生成依赖原模板与工作区。'.encode())
 b.writestr('SHA256.json',json.dumps(sums,ensure_ascii=False,indent=2))
with zipfile.ZipFile(out) as b,tempfile.TemporaryDirectory() as tmp:
 assert b.testzip()==None
 assert all(hashlib.sha256(b.read(k)).hexdigest()==v for k,v in sums.items())
 print(len(sums))
 b.extractall(tmp)
 subprocess.run([sys.executable,'src/replay_submission.py'],cwd=tmp,check=True)
