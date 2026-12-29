"""Build the reviewed report from the archived source without altering earlier versions."""
from pathlib import Path
import matplotlib.pyplot as plt,csv
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':11})
rows=list(csv.DictReader(open('reports/phase5/evolution.csv',encoding='utf-8-sig')))
fig,axes=plt.subplots(1,2,figsize=(11,3.65),layout='constrained')
for ax,key,title in zip(axes,['edits_page','accuracy'],['每页修改数（次）↓','整题准确率（%）↑']):
 for arm,c,marker,label in [('random','#A94A20','s','随机'),('feedback','#006776','o','反馈')]:
  a=[rows[0]]+[r for r in rows[1:] if r['arm']==arm]
  y=[float(r[key])*(100 if key=='accuracy' else 1) for r in a]
  ax.plot(range(4),y,marker=marker,color=c,label=label,lw=2.2,ls='--' if arm=='random' else '-')
  ax.text(3.08,y[-1],label+' %.2f'%y[-1],va='center',color=c,fontweight='bold',fontsize=10)
  if arm=='random':ax.annotate('%.2f'%y[0],(0,y[0]),xytext=(12,0),textcoords='offset points')
 ax.set(xticks=range(4),xticklabels=['冷启动','第一轮','第二轮','第三轮'],xlim=(-.14,4.05))
 ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_title(title,loc='left',color='#173A54',fontweight='bold')
fig.savefig('报告/figs/evolution_review.png',dpi=240)
plt.close(fig)
s=Path('src/full_report.py').read_text(encoding='utf-8-sig').replace('口算闭环_实验详版','口算闭环_外部评估版')
s=s.replace('reports/phase5/evolution.png','报告/figs/evolution_review.png').replace('固定开发验证集的页均修改量和整题准确率','同一批验证页上的三种子均值。虚线为随机组，实线为反馈组。')
s=s.replace('line(12);line(13)',"""line(12);line(13)
line('PP-OCR 分别优化检测和识别等环节[5]。本文保留分阶段评价，同时考察整页修改量，以识别由裁框偏移带来的连锁错误。Aghdam 等研究了目标检测中的主动选样[6]。在口算场景，框置信度只描述定位环节，清晰的框内仍可能出现难辨笔迹。因此本文把用户逐题反馈与模型置信度结合，并单列文字错读。')""")
s=s.replace('h(\'5.3.1　公开练习纸上的失败案例\')','').split('line(54)')[0]+"""h('5.3.1　外部横式题卡的定位表现')
line('从 Nexdata 公开目录的五张样图中选取有手写答案的两张横式题卡[7]。2.jpg 为两列估算题，5.jpg 为单位换算题。与本地 581 张原图无完全重复，最近感知哈希距离分别为 18、16，均高于筛查阈值 6。无法据此排除同册或同一书写者。')
line('推理前由 AI 根据缩略图逐行估计 45 个参考框，排除题号及上方草算，尚未经第二人复核。固定种子 44、输入尺寸 1280、置信度 0.35、非极大值抑制阈值 0.70。按 IoU ≥ 0.50 一对一匹配。识别字典缺少约等号和中文单位，故只评估定位。')
table('表 18　外部参考框匹配数及错误构成，末列为事后敏感性检查','''版本|估算 / 30|换算 / 15|漏框|多框|IoU 0.4 / 0.6 命中
冷启动|11|2|32|36|21 / 10
第三轮随机|4|1|40|31|12 / 0
第三轮反馈|15|9|21|29|34 / 15''',[1.6,1.3,1.3,1,1,2.3])
line('反馈组匹配 24/45，召回率 53.3%，精确率 24/53 = 45.3%。改变匹配阈值后，三个版本排序一致，命中数却变化明显。预测框与参考框错位可同时产生一次漏框和一次多框。两页来自同一来源，不能把 45 题视作 45 次独立重复。')
line('作为版式对照，AutoMark 两张疑似同页的竖式照片[8]在三个版本中均未检出题框。上述样例均未用于训练或选模，仍缺少同题型、独立转录的端到端测试。')
"""+s[s.index("section('6　讨论"):]
s=s.replace('for i in range(58,63):line(i)',"""refs=old[58:62]+['[5] Du Y, Li C, Guo R, et al. PP-OCR: A Practical Ultra Lightweight OCR System. arXiv:2009.09941, 2020.','[6] Aghdam H H, Gonzalez-Garcia A, van de Weijer J, Lopez A M. Active Learning for Deep Detection Neural Networks. ICCV, 2019.','[7] Nexdata. Primary School Mathematics Papers Collection Dataset [DB/OL]. https://github.com/Nexdata-AI/17561-Images-of-Primary-School-Mathematics-Papers (2.jpg, 5.jpg).',old[62].replace('[5]','[8]')]
for ref in refs:
    p=doc.add_paragraph()
    f=p.paragraph_format;f.space_after=Pt(3);f.line_spacing=Pt(14);f.left_indent=Pt(18);f.first_line_indent=Pt(-18)
    run(p,ref,10)""")
s=s.replace('line(64)',"line(old[64]+' 外部题卡框由 AI 估计，结果仅供探索。')")
exec(compile(s,'full_report.py','exec'))
