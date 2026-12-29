from pathlib import Path
import csv,statistics as st
import matplotlib.pyplot as plt
root=Path('reports/phase5')
def read(n,name):
    with (root/f'r{n}/{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
allrows=[]
for n in range(4):
    r=max(n,1)
    for arm in (['base'] if not n else ['random','feedback']):
        def group(name):
            return sorted([a for a in read(r,name) if a['arm']==arm and a.get('policy','raw')=='raw'],key=lambda a:a['seed'])
        rows=group('runs')
        assert [a['seed'] for a in rows]==['42','43','44']
        a=dict(round=n,arm=arm,pages=24+n*8)
        for name,keys in [('runs','edits_page accuracy missed extra wrong_text full_pass MiB'),('detector','map50 median_ms p95_ms')]:
            for k in keys.split():
                a[k]=st.mean(float(b[k]) for b in group(name))
        a['sd']=st.stdev(float(b['edits_page']) for b in rows)
        a['added_questions']=st.mean(int(b['added_questions']) for b in group('selection')) if n else 0
        allrows.append(a)
        print(n,arm,*[round(a[k],4) for k in ('edits_page','accuracy','missed','extra','wrong_text','map50','median_ms','sd')])
with (root/'evolution.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=allrows[0]);w.writeheader();w.writerows(allrows)
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
for ax,k,title in zip(axes,['edits_page','accuracy'],['每页修改数（越低越好）','算式整题准确率（%）']):
    for arm,label,color in [('random','随机选样','#2b5488'),('feedback','反馈选样','#007866')]:
        seq=[a for a in allrows if a['arm'] in ('base',arm)]
        y=[a[k]*(100 if k=='accuracy' else 1) for a in seq]
        ax.plot(range(4),y,'o-',lw=2.4,color=color,label=label)
        for i,v in enumerate(y):
            if i==0 and arm=='feedback':continue
            ax.annotate(f'{v:.2f}',(i,v),xytext=(0,9 if (arm=='random') != (i==3 and k=='accuracy') else -17),textcoords='offset points',ha='center',color=color)
    ax.margins(x=.1,y=.2);ax.set_title(title);ax.set_xticks(range(4),['R0 · 24 页','R1 · 32 页','R2 · 40 页','R3 · 48 页'])
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
axes[0].legend(frameon=False)
fig.suptitle('固定开发验证集  ·  24 页 957 题  ·  三个种子均值')
for ext in ['pdf','png']:fig.savefig(root/f'evolution.{ext}',dpi=160)

