from pathlib import Path
import os,sys,json,time
os.environ.setdefault('FLAGS_use_mkldnn','0')
os.environ.setdefault('OMP_NUM_THREADS','1')
import paddle
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent/'实验3/exp3_ocr_yolo'
OCR=EXP/'third_party/PaddleOCR'
sys.path.insert(0,str(OCR))
from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
from ppocr.modeling.necks.rnn import SequenceEncoder
from ppocr.modeling.heads.rec_ctc_head import CTCHead

DATA=ROOT/'data/phase3_probe'
VOCAB='0123456789+-*/=.,()'
OUT=ROOT/'models/phase3_rec_probe'


class Recognizer(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.backbone=PPLCNetV3(scale=0.95)
        self.head=paddle.nn.Layer()
        self.head.ctc_encoder=SequenceEncoder(
            in_channels=self.backbone.out_channels,encoder_type='svtr',dims=120,
            depth=2,hidden_dims=120,kernel_size=[1,3],use_guide=True)
        self.head.ctc_head=CTCHead(in_channels=120,out_channels=len(VOCAB)+1)

    def forward(self,images):
        with paddle.no_grad():
            features=self.head.ctc_encoder(self.backbone(images))
        return self.head.ctc_head(features)


def samples(split,count):
    images=[]
    texts=[]
    for line in (DATA/f'{split}.txt').read_text(encoding='utf8').splitlines()[:count]:
        name,text=line.split('\t')
        with Image.open(DATA/name) as im:
            width=min(320,round(48*im.width/im.height))
            image=np.array(im.resize((width,48)),dtype='float32')[:,:,::-1]/127.5-1
        padded=np.zeros((48,320,3),dtype='float32')
        padded[:,:width]=image
        images.append(padded.transpose(2,0,1))
        texts.append(text)
    return paddle.to_tensor(np.stack(images)),texts


def pretrained():
    paddle.set_device('cpu')
    paddle.seed(42)
    model=Recognizer()
    dictionary=(OCR/'ppocr/utils/dict/ppocrv5_dict.txt').read_text(encoding='utf8').splitlines()
    # Labels store ASCII operators, but the workbook prints multiplication and division signs.
    printed = VOCAB.replace('*', '×').replace('/', '÷')
    indices = paddle.to_tensor([0] + [dictionary.index(c) + 1 for c in printed])
    weights=paddle.load(str(EXP/'pretrain_models/PP-OCRv5_mobile_rec_pretrained.pdparams'))
    state={}
    for name,value in model.state_dict().items():
        tensor=weights[name]
        if name.startswith('head.ctc_head.fc'):
            tensor=paddle.index_select(tensor,indices,axis=len(tensor.shape)-1)
        assert tensor.shape==value.shape,name
        state[name]=tensor
    model.set_state_dict(state)
    model.eval()
    return model


def main():
    model=pretrained()
    head=model.head.ctc_head
    head.train()
    optimizer=paddle.optimizer.Adam(learning_rate=0.0003,parameters=head.parameters())
    x,texts=samples('train',4)
    labels=np.zeros((len(texts),max(map(len,texts))),dtype='int32')
    for i,text in enumerate(texts):
        labels[i,:len(text)]=[VOCAB.index(c)+1 for c in text]
    initial=head.fc.weight.numpy().copy()
    started=time.perf_counter()
    losses=[]
    for step in range(2):
        logits=model(x)
        loss=paddle.nn.functional.ctc_loss(
            logits.transpose([1,0,2]),paddle.to_tensor(labels),
            paddle.to_tensor([logits.shape[1]]*len(texts),dtype='int64'),
            paddle.to_tensor(list(map(len,texts)),dtype='int64'))
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        losses.append(float(loss.item()))
        print('step',step,losses[-1],flush=True)
    elapsed=time.perf_counter()-started
    delta=float(np.max(np.abs(head.fc.weight.numpy()-initial)))
    assert delta>0 and np.isfinite(losses).all()
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/'probe.pdparams'
    paddle.save(model.state_dict(),str(path))
    restored=Recognizer()
    restored.set_state_dict(paddle.load(str(path)))
    restored.eval()
    model.eval()
    val,truth=samples('val',4)
    with paddle.no_grad():
        scores=restored(val).numpy()
        np.testing.assert_allclose(scores,model(val).numpy(),atol=1e-6)
    predictions=[]
    for row in scores.argmax(axis=2):
        predictions.append(''.join(VOCAB[k-1] for i,k in enumerate(row) if k and (i==0 or k!=row[i-1])))
    report=dict(vocab=VOCAB,losses=losses,seconds=elapsed,max_weight_change=delta,
                predictions=predictions,truth=truth,reload_ok=True)
    (OUT/'probe.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)


if __name__=='__main__':
    main()
