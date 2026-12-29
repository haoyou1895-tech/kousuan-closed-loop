import json,csv
from pathlib import Path
import r0_rec as r
from phase5_pool import D,M
from phase3_rec_probe import Recognizer
np,paddle=r.np,r.paddle
p=json.loads((D/'predictions.json').read_text())[43]
r.DATA=D
x=r.feature_page(r.pretrained(),p,[p['rows'][15]])
pages=json.loads((M/'dataset/manifest.json').read_text())
with open('reports/r0_review/review.csv',encoding='utf-8-sig') as f:
    revised={(a['file'],int(a['index'])):a['reviewed'] for a in csv.DictReader(f)}
def data(split):
    ps=[a for a in pages if a['split']==split]
    features=np.concatenate([np.load(M/'rec'/(a['file']+'.npy')) for a in ps])
    texts=[b['text'] if split=='train' else revised[a['file'],i] for a in ps for i,b in enumerate(a['truth'])]
    return features,texts
train,labels=data('train')
val,truth=data('val')
out=Path('reports/phase5/hard_negatives')
results=[]
for factor in (1,4):
    model=Recognizer()
    model.set_state_dict(paddle.load(str(M/'rec/best.pdparams')))
    head=model.head.ctc_head
    opt=paddle.optimizer.Adam(learning_rate=.0001,parameters=head.parameters())
    rng=np.random.default_rng(42)
    weights=np.array([factor if '7' in s.split('=')[-1] else 1 for s in labels],float)
    for epoch in range(4):
        if epoch:
            head.train()
            order=rng.choice(len(labels),len(labels),p=weights/weights.sum())
            for start in range(0,len(order),32):
                ix=order[start:start+32]
                texts=[labels[i] for i in ix]
                target=np.zeros((len(ix),max(map(len,texts))),dtype='int32')
                for j,s in enumerate(texts):target[j,:len(s)]=[r.VOCAB.index(c)+1 for c in s]
                logits=head(paddle.to_tensor(train[ix]))
                loss=paddle.nn.functional.ctc_loss(logits.transpose([1,0,2]),paddle.to_tensor(target),paddle.full([len(ix)],logits.shape[1],dtype='int64'),paddle.to_tensor(list(map(len,texts)),dtype='int64'))
                loss.backward()
                opt.step()
                opt.clear_grad()
        pred=r.decode(head,val)
        def count(c):
            return sum(a==b for a,b in zip(truth,pred) if c in a.split('=')[-1])
        row=dict(factor=factor,epoch=epoch,correct=count(''),with7=count('7'),with2=count('2'),sample=r.decode(head,x)[0])
        print(row,flush=True)
        results.append(row)
    paddle.save(model.state_dict(),str(out/f'ocr_x{factor}.pdparams'))
(out/'weighted.json').write_text(json.dumps(results,indent=2))
