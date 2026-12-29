"""Cache frozen PP-OCRv5 features and fine-tune its math CTC classifier."""
import json
import os
from phase5_paths import run_path
import time
from pathlib import Path

os.environ["FLAGS_use_mkldnn"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"
from phase3_rec_probe import paddle, np, Image, VOCAB, pretrained, ROOT

RUN = run_path(ROOT)
DATA = RUN / "dataset"
OUT = RUN / "rec"
BATCH = 16


def feature_page(model, page, rows):
    path = DATA / "images" / page["split"] / page["file"]
    with Image.open(path) as image:
        w, h = image.size
        inputs = np.zeros((len(rows), 3, 48, 320), dtype="float32")
        for i, row in enumerate(rows):
            x, y, u, v = row["box"]
            crop = image.crop((round(w*x), round(h*y), round(w*u), round(h*v)))
            width = min(320, max(1, round(48*crop.width/crop.height)))
            pixels = np.asarray(crop.resize((width, 48)), dtype="float32")
            inputs[i, :, :, :width] = (pixels[:, :, ::-1]/127.5-1).transpose(2,0,1)
    features = []
    with paddle.no_grad():
        for start in range(0, len(inputs), BATCH):
            batch = paddle.to_tensor(inputs[start:start+BATCH])
            features.append(model.head.ctc_encoder(model.backbone(batch)).numpy())
    return np.concatenate(features)


def decode(head, features):
    head.eval()
    with paddle.no_grad():
        scores = head(paddle.to_tensor(features)).numpy()
    assert np.isfinite(scores).all()
    return ["".join(VOCAB[k-1] for i,k in enumerate(ids) if k and (not i or ids[i-1]!=k))
            for ids in scores.argmax(axis=2)]


def main():
    OUT.mkdir(exist_ok=True)
    model = pretrained()
    pages = json.loads((DATA / "manifest.json").read_text())
    features = {}
    texts = {}
    started = time.perf_counter()
    for split in ("train", "val"):
        labels, tensors = [], []
        for page in pages:
            if page["split"] != split:
                continue
            cache = OUT / (page["file"] + ".npy")
            if not cache.exists():
                values = feature_page(model, page, page["truth"])
                with cache.with_suffix(".tmp").open("wb") as f:
                    np.save(f, values)
                cache.with_suffix(".tmp").replace(cache)
            tensors.append(np.load(cache))
            labels.extend(r["text"] for r in page["truth"])
            print(split, page["file"], len(labels), round(time.perf_counter()-started, 1))
        features[split] = np.concatenate(tensors)
        texts[split] = labels
    head = model.head.ctc_head
    optimizer = paddle.optimizer.Adam(learning_rate=0.0003, parameters=head.parameters())
    history = []
    best = -1
    rng = np.random.default_rng(int(os.environ.get("R0_SEED", "42")))
    for epoch in range(11):
        losses = []
        if epoch:
            order = rng.permutation(len(texts["train"]))
            head.train()
            for start in range(0, len(order), 32):
                idx = order[start:start+32]
                targets = [texts["train"][i] for i in idx]
                labels = np.zeros((len(idx), max(map(len,targets))), dtype="int32")
                for i, text in enumerate(targets):
                    labels[i,:len(text)] = [VOCAB.index(c)+1 for c in text]
                logits = head(paddle.to_tensor(features["train"][idx]))
                loss = paddle.nn.functional.ctc_loss(
                    logits.transpose([1,0,2]), paddle.to_tensor(labels),
                    paddle.full([len(idx)], logits.shape[1], dtype="int64"),
                    paddle.to_tensor(list(map(len,targets)), dtype="int64"))
                assert np.isfinite(loss.item())
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
                losses.append(loss.item())
        preds = decode(head, features["val"])
        correct = sum(a == b for a,b in zip(preds,texts["val"], strict=True))
        history.append(dict(epoch=epoch, correct=correct, total=len(preds),
                            loss=float(np.mean(losses)) if losses else None))
        print(history[-1])
        if correct > best:
            best = correct
            paddle.save(model.state_dict(), str(OUT / "best.pdparams"))
            best_preds = preds
        (OUT / "history.json").write_text(json.dumps(history,indent=2))
    model.set_state_dict(paddle.load(str(OUT / "best.pdparams")))
    assert decode(head, features["val"]) == best_preds
    (OUT / "predictions.json").write_text(json.dumps(best_preds))


if __name__ == "__main__":
    main()
