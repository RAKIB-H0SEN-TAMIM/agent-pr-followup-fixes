"""Frozen UniXcoder embeddings for the agent PRs (about 16,600 chunks; slow on a CPU).

The package ships agent_unixcoder.npz, so this step is optional.
Usage: python 02_embed_unixcoder.py [--limit N] [--out FILE]
"""
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from common import DATA, UNIXCODER_REVISION


def embed(texts, batch=16):
    """Mean over tokens, then over chunks: one 768-dimensional vector per text."""
    name = "microsoft/unixcoder-base"
    tok = AutoTokenizer.from_pretrained(name, revision=UNIXCODER_REVISION)
    model = AutoModel.from_pretrained(name, revision=UNIXCODER_REVISION).float().eval()
    head = [tok.cls_token_id, tok.convert_tokens_to_ids("<encoder-only>"), tok.sep_token_id]
    chunks, owner = [], []
    for i, s in enumerate(texts):
        ids = tok.convert_tokens_to_ids(tok.tokenize(s[:20000]))       # character limit
        for j in range(0, min(max(len(ids), 1), 4000), 500):           # at most 8 chunks
            chunks.append(head + ids[j:j + 500] + [tok.sep_token_id])
            owner.append(i)
    print("chunks:", len(chunks), flush=True)
    total, count = np.zeros((len(texts), 768)), np.zeros(len(texts))
    order = np.argsort([len(c) for c in chunks])
    for b in range(0, len(order), batch):
        ix = order[b:b + batch]
        width = max(len(chunks[k]) for k in ix)
        ids = torch.tensor([chunks[k] + [tok.pad_token_id] * (width - len(chunks[k])) for k in ix])
        mask = torch.tensor([[1] * len(chunks[k]) + [0] * (width - len(chunks[k])) for k in ix])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        vectors = ((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).numpy()
        for k, v in zip(ix, vectors):
            total[owner[k]] += v
            count[owner[k]] += 1
    return total / count[:, None]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(DATA / "agent_unixcoder.npz"))
    args = ap.parse_args()
    d = pd.read_parquet(DATA / "agent_code_text.parquet").head(args.limit or 10**9)
    np.savez_compressed(args.out, id=d["id"].values, emb=embed(list(d["text"])).astype("float32"))
