from docx import Document
from pathlib import Path
import json
d=Document('报告/口算闭环_外部评估版.docx')
scores=json.loads(Path('reports/phase6/cards/reviewed_scores.json').read_text())
def change(p,t):
 p.runs[0].text=t
 for run in p.runs[1:]:run.text=''
change(d.paragraphs[158],'推理前由 AI 初标 45 框，人工核对后指出 6 处异常，AI 据图修框。矩形框为保留上扬的答案会带入部分草算。复用原预测（种子 44，输入 1280，置信度 0.35，非极大值抑制阈值 0.70），按 IoU ≥ 0.50 一对一匹配。字典缺少约等号和中文单位，仅评价定位。')
for row,model in zip(d.tables[-1].rows[1:],dict.fromkeys(x['model'] for x in scores),strict=True):
 def sel(t,key='matched'):return [r[key] for r in scores if r['model']==model and r['iou']==t]
 for cell,num in zip(row.cells[1:],[*sel(.5),sum(sel(.5,'missed')),sum(sel(.5,'extra')),f"{sum(sel(.4))} / {sum(sel(.6))}"],strict=True):change(cell.paragraphs[0],str(num))
change(d.paragraphs[160],'修框前依次命中 13、5、24 题，修框后为 13、6、25 题。反馈组召回率 25/45 = 55.6%，精确率 25/53 = 47.2%。增量来自参考框变化。三个阈值下排序一致，但框错位可同时计为漏框和多框。两页同源，45 题不等于 45 次独立重复。')
change(d.paragraphs[176],d.paragraphs[176].text.replace('外部题卡框由 AI 估计，结果仅供探索。','外部题卡经人工指出异常、AI 修框，结果仅供探索。'))
d.save('报告/口算闭环_复核版.docx')
