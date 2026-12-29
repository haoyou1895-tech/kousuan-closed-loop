let filterMode=0,budgetMode=0,epoch=3,hideContext=true,slow=1
function tools(options,current,fn){return '<div class="choices">'+options.map((v,k)=>'<button class="'+(current===k?'go':'')+'" onclick="'+fn+'('+k+')">'+v+'</button>').join('')+'</div>'}
function filterChoice(k){filterMode=k;show(6)}
function budgetChoice(k){budgetMode=k;show(7)}
function epochChoice(k){epoch=k;show(5)}
function contextChoice(k){hideContext=!k;show(8)}
function demo(i){
 const left=q('article'),right=q('aside')
 if(i===5){
 left.innerHTML='<h2>逐页画框用时 · 秒</h2><div class="legend">■ 纯人工　　 <span style="color:#00776a">■ 模型预标注后校正</span></div>'+D.times.map((r,k)=>'<div class="pair"><b>第 '+(k+1)+' 对</b><div><div class=meter style="width:'+r[0]+'%"></div><div class="meter green" style="width:'+r[1]+'%"></div></div><span>'+r[0].toFixed(1)+' / '+r[1].toFixed(1)+'</span></div>').join('')+'<small>7 对不同照片 · 每对题量相同 · 每组 240 个参考框</small>'
 right.innerHTML='<h2>预标注节省多少画框时间？</h2><div class=large>65.76 → 4.14 秒</div>'+entries([['本次平均用时降幅','93.71%'],['人工组漏标','2 / 240'],['预标注组漏标','0 / 240']])+'<p>同一标注者的小样本计时，范围只含定位与校框，不含整页文字转录。</p>'
 }
 if(i===6){
 let edit=[8.01,6.92,6.64,5.82],acc=[85.16,86.28,87.67,88.68],a=epoch
 left.innerHTML=tools(['冷启动','第 1 轮','第 2 轮','第 3 轮'],a,'epochChoice')+'<div class=chart><svg viewBox="0 0 560 215">'+[6,7,8].map(y=>'<path stroke="#d8e3e7" d="M40 '+(40+(8-y)*55)+' H535"/><text x="12" y="'+(46+(8-y)*55)+'">'+y+'</text>').join('')+[[8.01,6.82,6.57,6.26],edit].map((r,k)=>'<polyline points="'+r.map((v,j)=>(63+148*j)+','+(40+(8-v)*55)).join(' ')+'" fill="none" stroke="'+(k?'#00796b':'#cf6e31')+'" stroke-width="4" stroke-dasharray="'+(k?'0':'9 6')+'"/>').join('')+edit.map((v,j)=>'<circle cx="'+(63+148*j)+'" cy="'+(40+(8-v)*55)+'" r="'+(j===a?10:5)+'" fill="#00796b"/><text x="'+(42+148*j)+'" y="203">R'+j+'</text>').join('')+'</svg></div><small>每页修改量　<span style="color:#00796b">━━ 反馈选样</span>　<span style="color:#b34c18">┄┄ 随机补样</span>　同页数对照</small>'
 right.innerHTML='<h2>反馈分支 · R'+a+'</h2>'+metrics([['训练页',24+a*8],['每页修改',edit[a]],['正确率',acc[a]+'%']])+entries([['累计新增题数',[0,297,642,972][a]],['相对初始少改',((1-edit[a]/8.01)*100).toFixed(1)+'%'],['本轮主要变化',['预训练权重微调','多框减少','错读与漏题下降','错读与多框下降'][a]]])+'<p>第三轮有 109 个题次从错变对，也有 80 个从对变错。净增 29 个正确题次。</p>'
 }
 if(i===7){
 let r=[[18,94,307,419],[18,37,307,362],[25,9,300,334],[18,10,307,335]][filterMode]
 left.innerHTML='<h2>来自真实作业的误检</h2><div class=film>'+D.bad.map((x,k)=>'<div><img src="'+x+'"><small>'+['页码','邻页残题','邻页残题'][k]+'</small></div>').join('')+'</div>'+tools(['原始输出','几何规则','无等号即删','随机森林'],filterMode,'filterChoice')+table([['漏题','多框','错读','总修改'],r])+'<small>同一批预测离线重放 · 统计为 3 个种子合计，示例裁图来自首轮反馈。</small>'
 right.innerHTML='<h2>误框过滤 · '+['未过滤','几何规则','无等号即删','随机森林'][filterMode]+'</h2><div class=large>多框 94 → '+r[1]+'</div>'+entries([['多框减少',((94-r[1])*100/94).toFixed(1)+'%'],['新增漏题',r[0]-18],['每页修改',(r[3]/72).toFixed(2)]])+'<p>'+['页码也是数字。检测器容易把它当成一道题。','联合使用等号和框的位置、形状，仍有 37 个多框。','总修改量最少，却额外漏掉 7 道真题。','利用位置、尺寸、置信度与字符特征，少了 84 个多框，漏题数不变。'][filterMode]+'</p><small>专项实验额外使用候选反馈，不并入主对照。</small>'
 }
 if(i===8){
 const b=budgetMode,arr=[[474,450,419],[150,146,143],[186,142,139],[138,162,137]][b]
 left.innerHTML=tools(['三个种子合计','种子 42','种子 43','种子 44'],b,'budgetChoice')+'<div id=bars>'+arr.map((v,k)=>'<div class=row><b>'+['等题量随机','多样性选样','原反馈选样'][k]+'</b><b>'+v+' 处</b></div><div class=track><div class="'+(k===2?'best':'')+'" style="width:'+v/(b?2:5)+'%"></div></div>').join('')+'</div><small>开发验证集 · 新增 24 页、972 题 · 修改量越低越好</small>'
 right.innerHTML='<h2>反馈选样节约的修改量</h2><div class=large>'+((1-arr[2]/arr[0])*100).toFixed(2)+'%</div>'+entries([['少改',arr[0]-arr[2]+' 处'],['增加的题量差','0 题']])+'<p>55 处净改善中，47 处来自种子 43。三个种子都少改，但改善幅度取决于抽样。</p><small>历史锁定集整题正确率 · 种子 44<br>反馈 77.97%　等题随机 79.56%</small>'
 }
 if(i===9){
 left.innerHTML='<h2>字形歧义 · 用户标记「看不清」</h2><div class=hand><img src="'+D.amb+'" style="clip-path:inset(0 0 0 '+(hideContext?67:0)+'%)"></div>'+tools(['只看手写答案','显示完整算式'],hideContext?0:1,'contextChoice')+'<p class=muted>原始输出保留不变，算术关系只作为人工复核线索。</p>'
 right.innerHTML='<h2>识别结果</h2><div class=large>'+(hideContext?'220':'700 + 20 = 220')+'</div><p>'+(hideContext?'首位手写数字存在 7 和 2 的歧义。':'正确答案是 720，但不能据此断定学生写的是 720。自动改成标准答案可能掩盖真实错答。')+'</p>'+entries([['均匀抽样','822 / 957'],['含 7 样本四倍抽样','819 / 957']])+'<small>参考框识别微调 · 第三轮。两种方案均未解决该例。</small>'
 }
}


