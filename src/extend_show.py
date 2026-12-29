from pathlib import Path
import json,csv,base64
folder=Path('课堂演示_投影版')
s=Path('src/projector.html').read_text(encoding='utf-8-sig')
d=json.loads(Path('reports/strategy_v1/flow.json').read_text())
a={k:d[k] for k in ('version','regions','prediction')}
times=list(csv.DictReader(open('reports/phase4/final_pages.csv',encoding='utf-8-sig')))
a['times']=[[round(next(float(x['seconds']) for x in times if int(x['pair'])==k and x['arm']==arm),1) for arm in 'AB'] for k in range(1,8)]
pool=json.loads(Path('data/phase5/items/queue.json').read_text(encoding='utf8'))
def crop(p):
 f=Path('data/phase5/items/crops')/p['crop']
 return 'data:image/'+f.suffix[1:]+';base64,'+base64.b64encode(f.read_bytes()).decode()
bad=[p for p in pool if '多框' in p['types']]
a['bad']=[crop(bad[k]) for k in [0,11,28]]
a['amb']=crop(next(p for p in pool if p['prediction']['text']=='700+20=220'))
s=s.replace('</style>','''nav button{font-size:clamp(13px,1.14vw,19px)}.choices{display:flex;gap:6px;flex-wrap:wrap}.choices button{padding:7px 11px}.film{display:flex;align-items:center;gap:10px;margin:22px 0}.film div{flex:1;text-align:center}.film img{height:72px;object-fit:contain}.pair{display:grid;grid-template-columns:75px 1fr 99px;gap:10px;align-items:center;margin:1.4vh 0}.meter{background:#58809a;height:9px;margin:3px;min-width:3px}.green{background:#00776a}.legend{margin:10px 0;color:#58809a}.hand{background:#f3f5f6;padding:15px;margin:30px 0}.hand img{max-height:180px;object-fit:contain}.chart{margin:25px 0}.kpis b{font-size:clamp(18px,1.95vw,30px)}@media(max-height:780px){.film{margin:10px 0}.pair{margin:5px 0}.chart{margin:8px 0}.chart svg{max-height:235px}.track{margin-bottom:14px}} </style>''')
s=s.replace('function entries(a)',Path('src/spotlight.js').read_text(encoding='utf-8-sig')+"""
labels.splice(4,1,'预标注','三轮进化','误框治理','策略对照','笔迹歧义')
titles.splice(4,1,'预标注效率 · 人工配对计时','模型进化账本','页码与邻页残题 · 过滤实验','等题量选样 · 配对分析','识别与批改的边界')
next.splice(3,2,'查看标注效率','查看三轮进化','查看误框治理','查看策略对照','查看笔迹案例','查看上线验收')
function entries(a)""")
s=s.replace("n=i;q('nav')","n=i;let tab=i;q('nav')").replace("+(k+1)+'　'+x","+String(k+1).padStart(2,'0')+' '+x")
s=s.replace(" q('#badge').textContent=", " if(tab>=4&&tab<=8){q('#badge').className='tag';q('#badge').textContent='实测记录';q('#meta').textContent=['仅计画框 · 不含转录','24 页开发集 · 三种子均值','专项消融 · 额外监督','同预算 · 三个配对','真实作业裁图 · 保留原笔迹'][tab-4];demo(tab+1);return} if(i===9)i=5; q('#badge').textContent=")
s=s.replace('(n+1)%6','(n+1)%10').replace('Math.max(0,n-1)','Math.max(0,n-1)').replace('n===7','n===9')
s=s.replace('__FLOW__',json.dumps(a)).replace('__PIC__',base64.b64encode(Path('data/live/2273019675242610/images/page.png').read_bytes()).decode())
(folder/'02_离线系统.html').write_text(s,encoding='utf8')

