"""Produce the academic report on the school's original answer sheet."""
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path
from copy import deepcopy
import json,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('提交文件');base.mkdir(exist_ok=True)
d=Document('报告/口算闭环_复核版.docx')
P=d.paragraphs
def put(i,t):
 p=P[i];p.runs[0].text=t
 for r in p.runs[1:]:r.text=''
def remove(i):
 el=P[i]._p;el.getparent().remove(el)
student=d.tables[0].cell(1,1).paragraphs[0]
assert student.text.strip()=='2024156016'
student.alignment=1
d.tables[0].cell(10,2).vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
for run in student.runs:run.font.name='Times New Roman';run.font.size=Pt(9)
put(24,'线上流程由上传请求启动，标注平台作为外部服务。系统仅通过公开 API 读取和写入任务。待处理队列按规范图摘要去重，先查漏题，再按报告次数和单次最大错误数降序排列，同级优先处理等待更久的请求。按提交时间排序更简单，但容易让重复出现的漏题长时间无人核查。')
put(32,'本次把历史数据、配置、源码与权重复制到独立目录。校验 170 项快照和 6 项输出后，重新对 24 页原图运行 YOLO 与 PaddleOCR，逐页核查预测文本与修订版参考答案。重训入口另设输出目录，防止覆盖历史权重。')
put(34,'581 张原图经文件摘要、感知哈希和题干交集归为 135 个内容组。历史锁定集含 58 张图片，涉及 33 个组，全部与开发数据隔离。从其余组中选取 96 张不同原页。逐一核验 24 个模型的数据清单，训练及开发验证均与锁定集无同组交叉。')
d.tables[2].rows[-1].cells[2].paragraphs[0].runs[0].text='只读综合评估'
put(36,'3.1　划分依据与来源审计')
put(38,'初始训练与三轮累计训练分别含 24、32、40、48 页，均来自课程历史库，三轮各纳入 8 页人工反馈选样或对照页。各版本新增公开下载与正式在线回流均为 0 页。原库不能可靠区分自采与公开来源，故保留原目录、文件摘要及分组，逐模型列入 model_ledger.csv。')
put(141,'待处理数按未完成的原页统计。隔离测试验证了重复上报合并、漏题优先、导出后移出队列和新上报重新入队。系统通过请求号回查当时的整页、框坐标和文本，模型切换后也能定位被标记的问题。上述案例只用于流程验收，未计入三轮训练。')
put(147,'半精度使参数内存下降约 50%，峰值显存下降约 45%，检测中位耗时仅降低 0.20 毫秒，多框增加 1 个。保留全精度为默认版本，显存受限时再启用半精度。')
put(149,'同页两次热请求平均 14.37 秒。检测时间远短于整页等待时间，应继续分段测量裁图和识别过程。该单页测试不代表并发服务性能。')
remove(150);remove(151)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10})
rows=list(csv.DictReader(open('reports/phase5/evolution.csv',encoding='utf-8-sig')))
fig,axes=plt.subplots(1,2,figsize=(11,2.9),layout='constrained')
for arm,color,label,marker in [('random','#a84a21','随机','s'),('feedback','#02646a','反馈','o')]:
 rr=sorted([r for r in rows if r['arm']==arm],key=lambda r:r['round'])
 for r in rr:
  x=float(r['median_ms']);y=float(r['accuracy'])*100
  axes[0].scatter(x,y,color=color,s=46,marker=marker)
  dx,dy=(5,7) if arm=='feedback' else (5,-11)
  axes[0].annotate(label+r['round'],(x,y),xytext=(dx,dy),textcoords='offset points',color=color)
a=axes[0];a.scatter(11.43,85.16,c='#33465e');a.text(11.48,85.14,'初始')
a.set(xlabel='检测耗时（毫秒）',ylabel='整题准确率（%）',xlim=(10.35,12.18),ylim=(84.9,89.2))
rr=[rows[0]]+[r for r in rows if r['arm']=='feedback']
a=axes[1];left=[0]*4
for col,label,c in [('wrong_text','错读','#24617c'),('extra','多框','#d67e45'),('missed','漏题','#97b9b5')]:
 vals=[float(r[col]) for r in rr]
 a.barh(range(4),vals,left=left,color=c,label=label,height=.62);left=[x+y for x,y in zip(left,vals)]
a.set(yticks=range(4),yticklabels=['初始','反馈1','反馈2','反馈3'],xlabel='每 24 页平均修改次数',xlim=(0,210));a.invert_yaxis();a.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=3,frameon=False)
for a in axes:a.spines[['top','right']].set_visible(False)
fig.savefig('报告/figs/trade_submit.png',dpi=220);plt.close(fig)
def insert_before(i):return P[i].insert_paragraph_before()
p=insert_before(152);p.alignment=1;p.paragraph_format.space_after=Pt(1)
p.add_run().add_picture('报告/figs/trade_submit.png',width=Cm(14))
p=insert_before(152);p.alignment=1;p.paragraph_format.line_spacing=Pt(14)
run=p.add_run('图 11　开发集三种子均值。左图比较精度与检测耗时，右图分解反馈组的修改次数。')
run.font.size=Pt(9)
run.font.name='Times New Roman';run._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
put(152,'5.3　锁定集重放与外部版式')
put(153,'固定种子 44，核验权重和锁定集摘要后，逐一重放 8 个既有版本。58 页共 1942 框用于检测。原始转录按 IoU ≥ 0.50 一对一关联，63 框缺少可用文本，其余 1879 题按整题精确匹配计分，漏检计错。该集早期曾用于评估，本轮未用于训练、调参或选模。')
put(154,'表 17　历史锁定集。AP、整题准确率与相邻轮次增量分别按百分比、百分比和百分点计')
t=d.tables[17]
labels=['初始','随机1','反馈1','随机2','反馈2','随机3','反馈3','等题随机']
def make_table(data):
 hdr=deepcopy(t.rows[0]._tr);a=deepcopy(t.rows[1]._tr);b=deepcopy(t.rows[2]._tr)
 for row in list(t.rows):t._tbl.remove(row._tr)
 widths=[2.0,1.65,1.75,1.45,1.25,1.3,1.4,2.05,1.75]
 while len(t.columns)<len(widths):t.add_column(Cm(1.5))
 for col,w in zip(t.columns,widths):col.width=Cm(w)
 for i,row in enumerate(data):
  el=deepcopy(hdr if i==0 else a if i%2 else b)
  while len(el.tc_lst)<len(widths):el.append(deepcopy(el.tc_lst[-1]))
  t._tbl.append(el)
  for cell,w,value in zip(t.rows[-1].cells,widths,row,strict=True):
   cell.width=Cm(w);p=cell.paragraphs[0];p.alignment=1
   f=p.paragraph_format;f.line_spacing=Pt(12);f.space_before=Pt(1);f.space_after=Pt(1)
   p.runs[0].text=str(value);p.runs[0].font.size=Pt(9)
results=json.loads(Path('reports/submission/scores.json').read_text())
assert len(results)==8
data=[['模型','AP50','整题','增量','漏','多','错读','检测 ms','MiB']]
for i,r in enumerate(results):
 prior=[0,0,0,1,2,3,4,0][i]
 delta=100*(r['accuracy']-results[prior]['accuracy'])
 data.append([labels[i],f"{100*r['ap50']:.2f}",f"{100*r['accuracy']:.2f}",'—' if i in (0,7) else f'{delta:+.2f}',r['missed'],r['extra'],r['wrong'],f"{r['det_ms']:.2f}",f"{r['MiB']:.2f}"])
make_table(data)
put(155,'单类 AP50 按置信度排序并在 101 个召回点插值，候选下限 0.001。其余计数按 0.35 截断。检测耗时取 GPU 前向中位数，体积含两份权重。漏、多按全量框计，错读只计可核对的匹配框。')
analysis=insert_before(156)
analysis._p.insert(0,deepcopy(P[155]._p.pPr))
analysis._p.append(deepcopy(P[155].runs[0]._r))
net=[results[k]['correct']-results[j]['correct'] for j,k in [(0,2),(2,4),(4,6)]]
paired=json.loads(Path('reports/submission/paired_groups.json').read_text())[3]
lo,hi=paired['interval95']
analysis.runs[0].text=f"反馈组各轮正确题数变化为 {net[0]:+d}、{net[1]:+d}、{net[2]:+d}。按 33 个原页组配对有放回抽样 1 万次，第三轮反馈减等题随机的准确率差为 {paired['pp']:+.2f} 个百分点，95% 百分位区间为 [{lo:+.2f}, {hi:+.2f}]。区间只反映原页抽样波动，未包含训练种子的影响。"
put(156,'5.3.1　外部题卡')
put(157,'Nexdata 公开样图[7]中两页横式题卡与本地库最近感知哈希距离为 18、16，超过阈值 6。约等号与中文单位超出字典，故只测定位。')
put(158,'AI 初标后由人工指出 6 处疑点并据图修框。复用原预测，以 IoU ≥ 0.50 配对。')
put(160,'修框前依次命中 13、5、24 题。修框后反馈组召回率 55.6%，精确率 47.2%。两页同源，不能当成 45 次独立重复。')
put(161,'AutoMark 的两张竖式照片[8]疑似同页，三个版本均未检出题框，表明跨版式应用仍受限。')
f=results[6];m=results[7];r=results[5]
def diff(x,y):return f"{100*(x['accuracy']-y['accuracy']):+.2f}"
put(163,f"开发集等题量下，反馈组比随机组少改 11.60%，主要减少多框。历史锁定集上，第三轮反馈组正确 {f['correct']} 题，较初始、同页随机和等题随机分别变化 {diff(f,results[0])}、{diff(f,r)} 和 {diff(f,m)} 个百分点。与同页随机相比，反馈组少漏 {r['missed']-f['missed']} 题，却多出 {f['extra']-r['extra']} 个误框。开发集上的多框优势未能稳定迁移，不足以断言反馈选样在所有场景下都更好。")
put(5,P[5].text.replace('实验数据来自离线开发集，独立新场景泛化仍需验证。',f"历史锁定集第三轮反馈组整题准确率为 {100*f['accuracy']:.2f}%，误框多于同页随机组。"))
put(165,'历史测试页存在同一原页的重复拍摄，转录也可能有歧义。应以不同书写者和练习册为单位独立采样与复核。含 7 样本加权未见优势，暂不纳入默认训练流程。')
d.save(base/'口算作业识别_完整报告.docx')

