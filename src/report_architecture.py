import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
fig,ax=plt.subplots(figsize=(11,5.6))
ax.set(xlim=(0,12),ylim=(0,6))
ax.axis('off')
cells=[(2,4.55,'① 数据与划分','原页分组 · 指纹去重\n24 训练页 + 6 验证页'),
 (6,4.55,'② 标注与复核','Label Studio 公开 API\n题框 ID 关联转录'),
 (10,4.55,'③ 版本快照','清单 · 摘要 · 来源\nYOLO 标签与 OCR 裁图'),
 (10,1.45,'④ 模型训练','检测器 + 识别头\n固定验证集 · 三种子'),
 (6,1.45,'⑤ 上线与回滚','权重校验 · 指标准入\n当前版本 / 上一版本'),
 (2,1.45,'⑥ 识别与反馈','原图 · 预测 · 纠错\n请求号 · 版本 · 时间')]
for x,y,title,sub in cells:
    ax.add_patch(FancyBboxPatch((x-1.68,y-.88),3.36,1.76,boxstyle='round,pad=0.03,rounding_size=.12',fc='#eff7f8',ec='#246275',lw=1.5))
    ax.text(x,y+.42,title,ha='center',va='center',fontsize=15,color='#123c55',weight='bold')
    ax.text(x,y-.28,sub,ha='center',va='center',fontsize=12,linespacing=1.55)
for a,b in [((3.7,4.55),(4.3,4.55)),((7.7,4.55),(8.3,4.55)),((10,3.64),(10,2.36)),((8.3,1.45),(7.7,1.45)),((4.3,1.45),(3.7,1.45)),((2,2.36),(2,3)),((2,3),(6,3)),((6,3),(6,3.64))]:
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-' if b in [(2,3),(6,3)] else '->',lw=2,color='#007b6d',shrinkA=0,shrinkB=0))
ax.text(4,3.14,'异常图片去重后重新标注',ha='center',fontsize=12,color='#007b6d')
fig.savefig('报告/figs/closed_loop_v2.png',dpi=180,bbox_inches='tight')
