"""Keep the prior hand-in files intact. Verify the actual live receipt and measured trial."""
import json,zipfile,hashlib,csv,io
from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from live_decide import decide,load,digest
from pending_tasks import pending_tasks
key='1396061e07d51df4'
base=Path('提交文件')
dest=Path('提交文件_闭环实测');dest.mkdir(exist_ok=True)
folder=Path('reports/strategy_v1')
request=Path('data/live/2273019675242610')
run=Path('models/live')/f'live_{key}_s44'
pred=load(request/'prediction.json')
feedback=load(request/'feedback.json')
receipt=load(request/'delivery.json')
assert len(pred['rows'])==18 and len(feedback['items'])==5 and pred['input_source']=='browser_ink_v1'
assert receipt['task']==260 and feedback['prediction']==digest(request/'prediction.json')
assert pred['snapshot']==digest(request/'images/page.png')==load(folder/'ink_review.json')['sha256']
assert not any(r['task']==260 for r in pending_tasks(Path('data/live')))
trial=load(run/'decision.json')
assert trial['feedback'][0]['task']==260 and trial['feedback'][0]['annotation']==259
new=load(run/'dataset/manifest.json')[-1]
assert new['source']['sha256']==pred['snapshot'] and len(new['truth'])==12
from live_export import parse
assert parse(load(folder/'ink_review.json')['result'])==new['truth']
evidence=dict(version=key,prediction=pred,feedback=feedback,receipt=receipt,review_method='AI visual review of user handwriting after user feedback',annotation=259,regions=new['truth'],eligible=trial['eligible'],deployed=False)
(folder/'flow.json').write_text(json.dumps(evidence,indent=2))
cur=trial['actual']
assert trial['baseline']==dict(correct=852,missed=4,extra=32,wrong_text=101,edits=137)
assert cur['edits']==cur['missed']+cur['extra']+cur['wrong_text']
with (folder/'results.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==9 and [sum(int(r['edits']) for r in rows if r['arm']==a) for a in ('feedback','matched','balanced')]==[419,474,450]
d=Document(base/'口算作业识别_完整报告.docx')
ps=d.paragraphs
def put(i,text):
 p=ps[i];p.runs[0].text=text
 for r in p.runs[1:]:r.text=''
put(38,'初始与三轮累计训练分别含 24、32、40、48 页，均来自课程历史库，各轮新增公开下载和正式回流均为 0。历史原库无法区分自采与公开来源，保留原目录和摘要供追溯。主对照完成后再纳入 1 页浏览器手写回流，单列为 49 页候选版本，未混入三轮对照。')
put(112,'多框不对应任何参考题。反馈组正确 2546/2871 题次，比等题随机少 3 题次，却减少 55 处操作。删框和补题的工作量不同，修改次数不能直接换算成节约的时间。')
put(113,'4.8.2　补充实验：增加题型覆盖能否进一步减少修改')
put(114,'控制各轮页数与题量分布，保持同一批候选和三组种子。新策略按错误类别累计反馈，单页每类计数截断至 5，重复遇到的类别逐步降权。同时加入框的平均不确定度，以及预测文本相邻字符对与已选页面的最小 Jaccard 距离，鼓励选择内容差异较大的页面。')
put(115,'新策略在三个种子下需修改 146、142、162 处，合计 450 处，比等题量随机少 24 处，但比原反馈多 31 处。相较原反馈，少漏 4 题，却多出 18 个框及 17 次错读。三次配对均未超过原反馈策略，故不替换。该探索在主实验后进行，仅使用开发集，未对新策略进行锁定集评估。')
put(139,'5.1　从真实上报到新模型验收')
put(140,'在开发图 102.jpg 上验证 R2 切换及 R3 回滚，模拟页脚上报生成任务 259。随后用户在浏览器生成的 12 道横式题面上手写答案，R3 输出 18 框，用户标出 5 处多框、框偏或错读。系统保留原图与当时预测，通过公开 API 创建任务 260。AI 对照原图复核 12 个题框和完整算式，导出 YOLO 标签及 OCR 样本。该页为真实手写输入，未模拟手机拍摄条件。')
result='达到准入要求，保留候选供后续独立验证。' if trial['eligible'] else '未达到准入要求，拒绝替换 R3。'
put(141,f"版本 {key} 增至 49 页、1941 题，固定原 24 页验证集与种子 44，重新微调检测和识别模型。准入要求修改量低于 137 处、漏题不超过 4 道、整题正确不少于 852 道。实测正确 {cur['correct']} 道，漏题 {cur['missed']}、多框 {cur['extra']}、错读 {cur['wrong_text']}，共 {cur['edits']} 处。{result}一次回流不能据以判断同类笔迹的普遍效果。")
put(177,'AI 辅助编程、实验核验、文稿与图表整理。使用者参与计时、三轮反馈、外部框核查与手写上报。任务 260 的整页标注由 AI 对照原图复核。详见 AI 协作清单。')
assert sum(len(p['truth']) for p in load(run/'dataset/manifest.json') if p['split']=='train')==1941

d.save(dest/'口算作业识别_完整报告.docx')
s=io.StringIO();w=csv.writer(s)
for row in csv.reader((base/'AI协作清单.csv').read_text(encoding='utf-8-sig').splitlines()):
 if row:w.writerow(row)
w.writerow(['多样性对照','AI 设计与实现，复用用户三轮反馈','核查新增题量、三个种子和固定开发集，保留未超过原反馈组的结果'])
w.writerow(['真实手写回流','程序生成题面，用户书写并标出问题，AI 核对整页','核对任务260、标注259及实际导出版本，执行种子44双模型训练与准入比较'])
(dest/'AI协作清单.csv').write_text(s.getvalue(),encoding='utf-8-sig')
source='口算作业识别_源码模型与实验记录.zip'
extra=[folder/k for k in ['results.csv','policy.json','flow.json','ink_review.json']]
extra+=[Path('src')/k for k in ['phase5_balanced.py','phase5_paths.py','strategy_eval.py','live_service.py','live_export.py','live_v2.html','ink.html','live_train_checked.py','live_decide.py','ink_review_260.py']]
for model in [run,*[Path(f'models/phase5/r3_balanced_s{i}') for i in (42,43,44)]]:
 for k in ['det/args.yaml','det/results.csv','rec/history.json','scores.json','reviewed.json','snapshot.json','output_hashes.json']:
  extra.append(model/k)
extra.extend([run/'decision.json',run/'det/weights/best.pt',run/'rec/best.pdparams'])
with zipfile.ZipFile(base/source) as old,zipfile.ZipFile(dest/source,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as newzip:
 sums={}
 def add(n,b):
  assert n not in sums
  sums[n]=hashlib.sha256(b).hexdigest();newzip.writestr(n,b)
 for n in old.namelist():
  if n in ('SHA256.json','AI协作清单.csv') or n in {f.as_posix() for f in extra}:continue
  b=old.read(n)
  if n=='README.md':
   b+=('''\n## 后续实测\n
主实验的 24 项清单保持不变。新增的三个多样性对照及一项真实回流另附训练日志与指标。reports/strategy_v1/results.csv 列出配对结果，policy.json 记录固定选样规则的摘要与顺序。未将开发实验重新送入锁定集。\n
通过 /ink 输入浏览器手写页。flow.json 为真实请求、反馈、任务和标注记录，原图不随包分发。任务 260 的标注编号为 259，不能与此前任务 259 混淆。新候选仅作验收，线上仍为 R3。候选 decision.json 包含实际准入结论。以后对已复核版本运行 python src/live_train_checked.py 版本号 即可训练并比较。\n''').encode()
  add(n,b)
 for f in extra:add(f.as_posix(),f.read_bytes())
 add('AI协作清单.csv',(dest/'AI协作清单.csv').read_bytes())
 newzip.writestr('SHA256.json',json.dumps(sums,ensure_ascii=False,indent=1))
with zipfile.ZipFile(dest/source) as z:
 assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in sums.items())
print(len(sums),cur,result)

