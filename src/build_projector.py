from pathlib import Path
import json,base64,html
folder=Path('课堂演示_投影版')
d=json.loads(Path('reports/strategy_v1/flow.json').read_text())
image=Path('data/live/2273019675242610/images/page.png').read_bytes()
(folder/'02_离线系统.html').write_text(Path('src/projector.html').read_text(encoding='utf-8-sig').replace('__FLOW__',json.dumps({k:d[k] for k in ('version','prediction','regions')})).replace('__PIC__',base64.b64encode(image).decode()),encoding='utf8')
s=Path('src/classroom.py').read_text(encoding='utf-8-sig')
s=s[:s.index('def build():')]+s[s.index('def ok('):]
s=s.replace('课堂演示','课堂演示_投影版').replace('02_离线演示','02_离线系统').replace('8791','8792').replace(" if '--build' in sys.argv:build();sys.exit()","")
Path('src/projector_server.py').write_text(s,encoding='utf8')
(folder/'01_启动系统.cmd').write_text(Path('课堂演示/01_一键启动.cmd').read_text().replace('classroom.py','projector_server.py'),encoding='ascii')
parts=[
('开场与作业识别','课前 10 分钟双击 01_启动系统.cmd。页面打开后按 F。看到服务在线，指左边第二行，点右侧“实时识别”。','老师好，我做的是一个能利用用户反馈持续改进的口算作业识别系统。左边这十二道题是程序出的，答案是我亲手写的。现在我用 R3 模型现场识别一次。YOLO 先找到题目在哪，PaddleOCR 再读取里面的文字。','等出现“本次耗时”后说：接下来我调出这页作业首次上报时的记录，看看一个具体错误。按 →。'),
('逐题反馈','第 13 框默认选中。先点右侧 #11，再点 #13，最后点“标记错读”。','请看第二行左边，纸面上写的是三十六除以四等于九。第十一个框读对了，但模型又画了一个更大的框，把除号读成了加号。用户可以直接指出出错的框。系统会留住原图和当时的预测，之后换了模型也能追查。','这一页是本地复核演练，不会重复写入旧任务。按 →。'),
('标注回流','指 18、5、12 三个数字。可点“打开任务 #260”，展示后 Ctrl+W 返回。若要求现场新建任务，看第二页。','第一次使用时，我实际标了五处问题。系统通过公开接口生成了二六零号任务，保存了整张图片和预测框。AI 又对照原图复核了整页，把十八个预测框整理成了十二道完整的算式。这里的五是用户标记次数，和最终删了几个框不是一个概念。','指绿色框；无需修改或再次提交任务 260。按 →。'),
('数据版本','指左侧第一、二行，再指右侧两个模型。','这十二条标注分成两种训练材料。题框坐标给 YOLO，裁出来的小图和文字给 PaddleOCR。训练集从四十八页增加到四十九页，验证集仍然是同一批九百五十七道题。这样新旧模型才有可比性。','说：在看这次更新的结果前，我先解释系统怎么选数据。按 →。'),
('训练对照','指 474、419，接着指右下角的两个准确率。','这里是另外做的三轮对照实验。每种方法都增加九百七十二题，重复训练三次。开发集上，随机组一共要改四百七十四处，反馈组只要改四百一十九处，减少了百分之十一点六，主要是多余的框变少了。但在历史锁定集上，反馈组的整题准确率略低。所以我只说这次减少了复核工作量，不能说它在任何场景都更准。','说：现在回到刚才那一张手写作业。多学了一页，模型就一定会变好吗？停一秒，按 →。'),
('上线验收与收尾','指最后一行 137 和 167，停在“拒绝上线”。','这是已经实际训练完成的结果。加了那一页以后，新模型反而多了三十处要改的地方。三个上线条件都没通过，所以系统保留了 R3。一次实验不能说明退步一定是这张图造成的，但足以让我们暂时不换模型。我的闭环能追踪错误、重新训练，还能在模型退步时拦住更新。谢谢老师。','讲完停在这一页。不要按下一步，除非想重新开始。')]
extra=[
('现场生成新任务｜老师要求实际操作时做','在第 3 步点顶部“手写作业”。若保留上次笔迹，确认不再需要后清空，再写 12 题。点“送去识别”，核对一处真实错误，选“错读”或“多框”，点“保存并继续”。打开新任务编号，展示原图和预测，Ctrl+W 返回。','这次是新的上报，系统会把用户标记送到标注平台。只有整页复核、导出并通过数据检查后，才会进入训练。','全对就按“整页全对”。重复图片可能复用任务。不要把历史 260 说成刚生成的任务。'),
('临场备用｜只在需要时用','服务未启动或等了 20 秒，双击 02_离线系统.html，按右箭头继续。实时检出数量不同就以现场为准。','我先用同一页作业保存的原始预测，展示当时的完整回流记录。','若要展示回滚：打开“在线工作台”，先确认当前是 R3；选择 R2 → 上线所选版本 → 当前 R2 → 回滚 → 确认恢复 R3。拒绝上线和上线后回滚是两个不同动作。')]
text='口算作业识别 · 行动演说稿　约 4 分钟\n请在手机上打开，不要投屏。→ 前进，← 返回，F 全屏。\n'
out='<meta charset=utf-8><style>@page{size:A4;margin:14mm 16mm}body{font:10.5pt/1.52 "Microsoft YaHei";color:#153247}h1{font-size:18pt;margin:0 0 8px}h2{font-size:13pt;margin:12px 0 4px;color:#006b64}p{margin:5px 0}.act{background:#edf4f6;padding:6px 10px}.end{color:#82511d;font-size:10pt}section{break-inside:avoid}</style>'
for i,(title,act,say,end) in enumerate(parts+extra):
 if i in (0,4):out+='<h1 style="'+('break-before:page' if i else '')+'">口算识别　/　'+('行动演说稿　01 — 04' if i==0 else '训练、验收与现场备用')+'</h1>'
 title=(str(i+1)+'　' if i<6 else '')+title
 text+=f'\n{title}\n【做】{act}\n【说】{say}\n【接】{end}\n'
 out+=f'<section><h2>{title}</h2><p class="act">操作　{act}</p><p><b>照读　</b>{say}</p><p class="end">{end}</p></section>'
(folder/'04_手机行动演说稿.txt').write_text(text,encoding='utf-8-sig')
Path('reports/projector_script.html').write_text(out,encoding='utf8')

