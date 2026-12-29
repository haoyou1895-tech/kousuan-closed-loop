"""Allow-list the course submission, check every archived digest, reject secret-bearing paths."""
from pathlib import Path
import json,hashlib,csv,zipfile,sys,io,datetime,ast
from collections import Counter
base=Path('提交文件');base.mkdir(exist_ok=True)
out=base/'口算作业识别_源码模型与实验记录.zip'
history=Path('reports/isolated_replay')
r=Path('models/phase5/r3_feedback_s44')
s=Path('reports/submission')
files={}
def include(path,arc=None):
 p=Path(path)
 name=arc or p.as_posix()
 assert p.is_file(),path
 assert name not in files,name
 assert not set(Path(name).parts).intersection(['.env','.git','ls_data','__pycache__','raw','live'])
 files[name]=p
def data_of(k):
 v=files[k]
 if isinstance(v,bytes):return v
 return v.read_bytes()
# A complete historical run, all input and output digests, and upstream license.
for p in history.rglob('*'):
 if not p.is_file() or p.suffix=='.pyc' or '__pycache__' in p.parts:continue
 k=p.relative_to(history).as_posix()
 if k.startswith('replay_output/') and not k.endswith('result.json'):continue
 include(p,k)
assert 'replay_output/result.json' in files
for row in ['r0_s44','phase5/r2_feedback_s44']:
 p=Path('models')/row
 for k in ['det/weights/best.pt','rec/best.pdparams','snapshot.json','scores.json','output_hashes.json']:
  if (p/k).exists():include(p/k)
for k in ['reports/r0_review/review.csv','reports/phase2/repair_v1/allocation.csv','reports/phase4/final_pages.csv','reports/phase4/final_summary.json','reports/phase4/time.png','reports/phase5/evolution.csv','reports/phase5/matched/results.json','reports/phase5/hard_negatives/weighted.json','reports/phase6/gpu.json','reports/phase6/runtime.json','reports/phase6/external_eval.json','reports/phase6/acceptance/deployment.json','data/test_locked/hash_manifest.json','docs/第四阶段计时协议.md']:
 if k not in files:include(k)
for k in ['reports/phase5/r[123]/*.csv','reports/phase5/hard_negatives/*.csv','reports/phase6/cards/*.json','reports/evidence/*.csv','reports/submission/*.json','reports/submission/*.csv','reports/submission/*.txt','reports/phase6/acceptance/*/delivery.json','reports/phase6/acceptance/*/feedback.json','reports/phase6/acceptance/*/prediction.json']:
 for p in Path('.').glob(k):include(p)
include('docs/课程提交说明.md','README.md')
include('报告/figs/trade_submit.png')
include('报告/figs/closed_loop_v2.png')
# The packaged service uses the local OCR vendor code. Keep model source snapshot untouched.
with zipfile.ZipFile('报告/口算闭环_复核材料.zip') as old:
 names=[k for k in old.namelist() if k.startswith('src/') and k.endswith(('.html','.py')) and not any(x in k for x in ('report','md2docx','review_doc','live.html','run_round'))]
names+=['src/'+n+'.py' for n in ('locked_run','locked_ocr','locked_truth','locked_score','group_contrast','submit_audit','pending_tasks','check_submission_queue','ls_prediction_backend','verify_backend')]
for k in sorted(set(names)):
 if k in files:continue
 if k.endswith('.py'):ast.parse(Path(k).read_text(encoding='utf-8-sig'))
 include(k)
code=data_of('src/phase3_rec_probe.py').decode('utf-8-sig')
files['src/phase3_rec_probe.py']=code.replace("EXP=ROOT.parent/'实验3/exp3_ocr_yolo'","EXP=ROOT/'vendor'").replace("OCR=EXP/'third_party/PaddleOCR'","OCR=EXP/'PaddleOCR'").encode()
# Summarize AI scope accurately without implying any personal signoff.
sheet=io.StringIO()
w=csv.writer(sheet)
w.writerow(['模块','生成方式','核验方式'])
for row in [
 ['数据审计与分组','AI 编写文件摘要、相似页聚类与分配脚本，使用者复核争议题','核验 24 份模型清单，比较训练、开发验证与历史锁定内容组'],
 ['预标注','AI 实现公开 API 导入与预测，使用者计时并复核 14 张','按配对保存计时和漏框明细，核查最终标注'],
 ['反馈选样','AI 实现界面、选样与训练脚本，使用者完成三轮反馈','冻结反馈清单，复算等页数及等题量数据量和修改次数'],
 ['专项实验','AI 生成错误分组、加权及过滤代码','对比三类错误，保留加权未改善与过滤额外监督成本'],
 ['服务与回流','AI 编写部署、任务去重与回流代码','核对任务 259 和切换记录，隔离测试重试、缺字拒收、导出与队列优先级'],
 ['按请求预标注','AI 补充可选的 Label Studio 预测后端','以历史请求检查 46 框与 46 条转录，未进行新增项目挂载测试'],
 ['外部样例','AI 搜索并估计参考框，使用者标出六处问题，AI 调整','保留原始框、调整记录和同预测重算结果'],
 ['锁定集评估','AI 编写只读推理、转录关联与 AP 计分脚本','检查前后摘要与分母，逐模型留存检测和文字预测'],
 ['复现交付','AI 整理历史模型和隔离重放入口','复核 170 项输入和 6 项输出，独立目录重新推理并重算开发集'],
 ['课程报告','AI 汇总、起草、生成图表与排版，用户提供实验反馈','从实验记录复算表格、检查学校模板及评分首页，报告需作者本人审阅']
]:w.writerow(row)
files['AI协作清单.csv']=sheet.getvalue().encode('utf-8-sig')
(base/'AI协作清单.csv').write_bytes(files['AI协作清单.csv'])
assert len(json.loads(data_of('reports/submission/scores.json')))==8
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 sums={}
 for k in sorted(files):
  v=data_of(k)
  z.writestr(k,v);sums[k]=hashlib.sha256(v).hexdigest()
 z.writestr('SHA256.json',json.dumps(sums,indent=1,ensure_ascii=False))
with zipfile.ZipFile(out) as z:
 for k,v in sums.items():assert hashlib.sha256(z.read(k)).hexdigest()==v
 print('verified',len(sums),'files',out.stat().st_size)


