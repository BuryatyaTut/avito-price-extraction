"""Listwise extractive training. Marginalize occurrences of the same original string."""

import bisect
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

from src.paths import RUBERT, WORK, require_hosted

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


def tokenize(tok, r, limit):
    part, i, fold, c, y, text, opts = r
    if not opts:
        return r, None, []
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False, verbose=False)
    ids = enc["input_ids"]
    starts, ends = zip(*enc["offset_mapping"])
    # Truncate long threads around the densest set of buyer spans. Preserve category.
    pts = []
    for j, (a, b, p, f) in enumerate(opts):
        left = bisect.bisect_right(ends, a)
        right = bisect.bisect_left(starts, b) - 1
        if left <= right and left < len(ids):
            pts.append((left, right, j, f))
    w = limit - 5
    offset = 0
    if len(ids) > w and pts:
        candidates = {0, len(ids) - w} | {min(len(ids) - w, max(0, a - 22)) for a, *_ in pts}
        offset = max(
            sorted(candidates), key=lambda x: sum(x <= a and b < x + w for a, b, *_ in pts)
        )
    seq = (
        [tok.cls_token_id]
        + ids[:2]
        + [tok.sep_token_id]
        + ids[offset : offset + w]
        + [tok.sep_token_id]
    )
    return (
        r,
        seq,
        [
            (a + 4 - offset, b + 4 - offset, j, f)
            for a, b, j, f in pts
            if a >= offset and b < offset + w
        ],
    )


class Reader(nn.Module):
    def __init__(self, name, rev, freeze):
        super().__init__()
        self.enc = AutoModel.from_pretrained(
            name, revision=rev, trust_remote_code=False, use_safetensors=True
        )
        self.enc.embeddings.requires_grad_(False)
        for layer in self.enc.encoder.layer[:freeze]:
            layer.requires_grad_(False)
        h = self.enc.config.hidden_size
        self.span = nn.Sequential(
            nn.Dropout(0.12),
            nn.Linear(h * 3 + 12, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 1),
        )
        self.none = nn.Linear(h, 1)

    def forward(self, ids, mask, idx, feats):
        x = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        cls = x[:, 0]
        row = torch.arange(len(ids), device=ids.device)[:, None]
        z = torch.cat(
            (
                x[row, idx[:, :, 0]],
                x[row, idx[:, :, 1]],
                cls[:, None].expand(-1, idx.size(1), -1),
                feats,
            ),
            -1,
        )
        return torch.cat(
            [self.none(cls), self.span(z).squeeze(-1).masked_fill(idx[:, :, 0] == 0, -1e4)], 1
        ).float()


def batches(data, batch, pad, device, seed=None):
    rows = sorted((x for x in data if x[2]), key=lambda x: len(x[1]))
    rng = random.Random(seed)
    if seed is not None:
        for i in range(0, len(rows), batch * 8):
            part = rows[i : i + batch * 8]
            rng.shuffle(part)
            rows[i : i + batch * 8] = part
    chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    if seed is not None:
        rng.shuffle(chunks)
    for sub in chunks:
        n = len(sub)
        m = max(len(x[2]) for x in sub)
        t = (max(len(x[1]) for x in sub) + 7) // 8 * 8
        ids = np.full((n, t), pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        idx = np.zeros((n, m, 2), dtype=np.int64)
        f = np.zeros((n, m, 12), dtype=np.float32)
        positive = np.zeros((n, m + 1), dtype=bool)
        for k, (r, seq, points) in enumerate(sub):
            ids[k, : len(seq)] = seq
            mask[k, : len(seq)] = 1
            for v, (a, b, j, feat) in enumerate(points):
                idx[k, v] = a, b
                f[k, v] = feat
                positive[k, v + 1] = r[6][j][2] == r[4]
            positive[k, 0] = r[4] == "NONE"
        yield sub, [torch.from_numpy(a).to(device) for a in (ids, mask, idx, f, positive)]


def report(data, res):
    scores = []
    for c in ("Goods", "Realty", "Services", "Transport"):
        pairs = [(r[4], res.get((r[0], r[1]), ("NONE",))[0]) for r, _, _ in data if r[3] == c]
        tp = sum(y == p != "NONE" for y, p in pairs)
        scores.append(
            round(2 * tp / max(1, sum(int(y != "NONE") + int(p != "NONE") for y, p in pairs)), 6)
        )
    return scores + [round(sum(scores) / 4, 6)]


def run(
    path,
    out,
    name,
    rev,
    device="cpu",
    seed=808,
    epochs=4,
    batch=32,
    limit=160,
    lr=8e-5,
    freeze=0,
    fold=-1,
    small=False,
    reload=False,
):
    start = time.monotonic()
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    gpu = device.startswith("cuda")
    tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=False, use_fast=True)
    assert tok.is_fast
    net = Reader(name, rev, freeze).to(device)
    print(
        torch.__version__,
        transformers.__version__,
        name,
        rev,
        device,
        "params",
        sum(p.numel() for p in net.parameters()),
        "trainable",
        sum(p.numel() for p in net.parameters() if p.requires_grad),
        flush=True,
    )
    train, dev, other = [], [], []
    for line in open(path):
        r = json.loads(line)
        dest = (
            (train if r[2] != fold else other) if r[0] == "fit" else dev if r[0] == "val" else other
        )
        if small and len(dest) >= 128:
            continue
        item = tokenize(tok, r, limit)
        if dest is train and (
            not item[2]
            or (r[4] != "NONE" and not any(r[6][j][2] == r[4] for _, _, j, _ in item[2]))
        ):
            continue
        dest.append(item)
    print(
        "rows",
        len(train),
        len(dev),
        len(other),
        "setup",
        round(time.monotonic() - start, 1),
        flush=True,
    )

    def iterator(d, training=None):
        return batches(
            d, batch if training is not None else batch * 2, tok.pad_token_id, device, training
        )

    def predict(d):
        net.eval()
        res = {}
        with torch.no_grad(), torch.autocast("cuda", enabled=gpu):
            for sub, arr in iterator(d):
                probs = net(*arr[:4]).softmax(1).cpu().numpy()
                for (r, _, points), pred in zip(sub, probs):
                    vals = defaultdict(float)
                    for (_, _, j, _), p in zip(points, pred[1:]):
                        vals[r[6][j][2]] += float(p)
                    best = max(vals, key=vals.get)
                    res[r[0], r[1]] = (
                        best if vals[best] >= 0.40 else "NONE",
                        vals[best],
                        best,
                        float(pred[0]),
                    )
        return res

    ckpt = out / "reader.safetensors"
    if reload:
        trainable = {k for k, p in net.named_parameters() if p.requires_grad}
        state = load_file(str(ckpt))
        assert set(state) == trainable
        net.load_state_dict(state, strict=False)
    else:
        opt = torch.optim.AdamW(
            [
                {"params": [p for p in net.enc.parameters() if p.requires_grad], "lr": lr},
                {"params": list(net.span.parameters()) + list(net.none.parameters()), "lr": 0.001},
            ],
            weight_decay=0.01,
        )
        steps = math.ceil(len(train) / batch) * epochs
        schedule = get_cosine_schedule_with_warmup(opt, int(0.08 * steps), steps)
        scaler = torch.cuda.amp.GradScaler(enabled=gpu)
        for epoch in range(epochs):
            net.train()
            losses = []
            for sub, arr in iterator(train, seed + epoch):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=gpu):
                    logits = net(*arr[:4])
                    positive = arr[-1]
                    lp = logits.log_softmax(1)
                    loss = -lp.masked_fill(~positive, -1e4).logsumexp(1).mean()
                    # Auxiliary binary offer detection, independent of exact occurrence.
                    binary = logits[:, 1:].logsumexp(1) - logits[:, 0]
                    loss = loss + 0.20 * nn.functional.binary_cross_entropy_with_logits(
                        binary, (~positive[:, 0]).float()
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                schedule.step()
                losses.append(loss.item())
            print(
                "epoch",
                epoch + 1,
                round(np.mean(losses), 5),
                report(dev, predict(dev)),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            save_file(
                {k: p.detach().contiguous() for k, p in net.named_parameters() if p.requires_grad},
                str(ckpt),
            )
    results = predict(dev + other)
    with (out / ("replay.csv" if reload else "pred.csv")).open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["source", "row", "pred", "score", "best", "p_none"])
        for r, _, _ in dev + other:
            w.writerow(
                [
                    "train" if r[0] in ("fit", "audit") else r[0],
                    r[1],
                    *results.get((r[0], r[1]), ("NONE", 0, "NONE", 1)),
                ]
            )
    print(
        "final",
        report(dev, results),
        "seconds",
        round(time.monotonic() - start, 1),
        "peak gpu GB",
        round(torch.cuda.max_memory_allocated() / 1e9, 3) if gpu else 0,
        flush=True,
    )


if __name__ == "__main__":
    require_hosted()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=808)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(
        WORK / "models/dialogues.jsonl",
        WORK / "models" / ("smoke" if args.small else f"tiny{args.seed}_{args.fold}"),
        str(RUBERT),
        None,
        **vars(args),
    )
