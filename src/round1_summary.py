"""Review-based grouping of R1 diagnostic regions. IDs only apply to the frozen R1 gallery."""
from pathlib import Path
import csv,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=Path('reports/phase5/r1')
def table(name):
    with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (d/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
raw=table('runs.csv')
det=table('detector.csv')
extra=table('extra.csv')
assert len(table('regions.csv'))==121
footer={0,1,3,17,19,20,22,23,26,30,32}
neighbor={28,33,34,35,36,37,39,40,41,42,43,44,45,52,53,54,83}
arms=['base','random','feedback']
names=['冷启动','随机组','反馈组']
for r in extra:
    i=int(r['region'])
    r['category']='footer' if i in footer else 'neighbor' if i in neighbor else 'other'
save('classified.csv',extra)
summary=[]
for arm in arms:
    for policy in ['raw','targeted','equals']:
        rows=[r for r in raw if r['arm']==arm and r['policy']==policy]
        a=dict(arm=arm,policy=policy)
        for k in ['missed','extra','wrong_text','accuracy','edits_page','full_pass','MiB','map50','map5095','median_ms','p95_ms']:
            vals=[float(r[k]) for r in (rows if k in rows[0] else det) if r['arm']==arm]
            a[k]=round(st.mean(vals),5)
            if k in ['accuracy','edits_page']:a[k+'_sd']=round(st.stdev(vals),5)
        for cat in ['footer','neighbor']:
            targets=[r for r in extra if r['category']==cat and r['arm']==arm]
            a[cat]=len(targets) if policy=='raw' else ''
            a[cat+'_pages']=len(set((r['seed'],r['file']) for r in targets)) if policy=='raw' else ''
        summary.append(a)
        if policy=='raw':print(a)
save('summary.csv',summary)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for seed,color in zip(['42','43','44'],['#13776c','#285592','#b75c20']):
    vals=[float(r['edits_page']) for r in raw if r['policy']=='raw' and r['seed']==seed]
    ax.plot(names,vals,marker='o',color=color,label='种子 '+seed,lw=1.6)
ax.set_ylabel('每页修改数（越低越好）');ax.legend(frameon=False,loc='lower left')
ax.set_title('同种子配对结果');ax.set_ylim(5,9)
for j,(policy,label,color) in enumerate(zip(['raw','targeted','equals'],['原始','定向过滤','删除无等号框'],['#285592','#13776c','#b75c20'])):
    bars=bx.bar([i+.25*(j-1) for i in range(3)],[r['extra'] for r in summary if r['policy']==policy],width=.23,color=color,label=label)
    bx.bar_label(bars,fmt='%.1f',fontsize=9)
bx.set_ylim(0,64);bx.set_xticks(range(3),names);bx.set_ylabel('24 页平均多框总数');bx.legend(frameon=False,ncol=3,fontsize=9)
bx.set_title('过滤实验（删除无等号框会增加漏题）')
for a in [ax,bx]:a.spines[['top','right']].set_visible(False)
fig.suptitle('第一轮开发集结果   /   24 页 · 957 题 · 三个种子',fontsize=15)
for ext in ['png','pdf']:fig.savefig(d/('comparison.'+ext),dpi=180)
