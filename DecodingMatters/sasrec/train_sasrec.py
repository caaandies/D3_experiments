"""SASRec as the text-free assistant for D3 (Decoding Matters).

Trains on the train/valid/test csv rows built by code/process.py and exports the logits of the test rows
for `evaluate.py --logits_file` (row i of the .npy == row i of the test csv, column j == item_id j).

The model is adapted from https://github.com/pmixer/SASRec.pytorch (Apache-2.0): same blocks and initialisation,
but batched tensor ops instead of numpy and tied-embedding scores over ALL items.

Sample definition = the D3/BIGRec one: one csv row = (<=10 previous items -> next item), the loss sits on the last
position only (full-softmax cross-entropy), exactly the prefix -> target samples the LLM is fine-tuned on.
Model selection uses valid NDCG@10 (full ranking over all items, history items are not masked).

Usage (from DecodingMatters/):  python sasrec/train_sasrec.py --category Sports_and_Outdoors
"""
import argparse
import ast
import copy
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

MAXLEN = 10  # history length used by process.py and by the paper


# ----------------------------------------------------------------------------- data
def load_split(path, maxlen=MAXLEN):
    df = pd.read_csv(path, usecols=['history_item_id', 'item_id'])
    x = np.zeros((len(df), maxlen), dtype=np.int64)
    for i, hist in enumerate(df['history_item_id'].map(ast.literal_eval)):
        hist = hist[-maxlen:]
        x[i, maxlen - len(hist):] = np.asarray(hist) + 1  # 0 is padding (left), so item ids are shifted by +1
    y = df['item_id'].to_numpy(dtype=np.int64)  # 0-based: logits column j == item_id j of the info file
    return torch.from_numpy(x), torch.from_numpy(y)


# ----------------------------------------------------------------------------- model
class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        return outputs.transpose(-1, -2)  # Conv1d wants (N, C, L)


class SASRec(nn.Module):
    def __init__(self, n_items, hidden, maxlen, blocks, heads, dropout, norm_first):
        super().__init__()
        self.norm_first = norm_first
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(maxlen + 1, hidden, padding_idx=0)
        self.emb_dropout = nn.Dropout(p=dropout)
        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        self.last_layernorm = nn.LayerNorm(hidden, eps=1e-8)
        for _ in range(blocks):
            self.attention_layernorms.append(nn.LayerNorm(hidden, eps=1e-8))
            self.attention_layers.append(nn.MultiheadAttention(hidden, heads, dropout))
            self.forward_layernorms.append(nn.LayerNorm(hidden, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(hidden, dropout))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
            self.pos_emb.weight[0].zero_()

    def log2feats(self, seqs):  # seqs: [B, L] item ids + 1, 0 = left padding
        x = self.item_emb(seqs) * self.item_emb.embedding_dim ** 0.5
        pos = torch.arange(1, seqs.shape[1] + 1, device=seqs.device)[None, :] * (seqs != 0)
        x = self.emb_dropout(x + self.pos_emb(pos))
        L = seqs.shape[1]
        attention_mask = ~torch.tril(torch.ones((L, L), dtype=torch.bool, device=seqs.device))
        for i in range(len(self.attention_layers)):
            x = torch.transpose(x, 0, 1)
            if self.norm_first:
                q = self.attention_layernorms[i](x)
                mha, _ = self.attention_layers[i](q, q, q, attn_mask=attention_mask)
                x = torch.transpose(x + mha, 0, 1)
                x = x + self.forward_layers[i](self.forward_layernorms[i](x))
            else:
                mha, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
                x = torch.transpose(self.attention_layernorms[i](x + mha), 0, 1)
                x = self.forward_layernorms[i](x + self.forward_layers[i](x))
        return self.last_layernorm(x)

    def item_logits(self, seqs):  # [B, n_items], column j == item_id j
        last = self.log2feats(seqs)[:, -1, :]
        return last @ self.item_emb.weight[1:].T


# ----------------------------------------------------------------------------- eval / export
@torch.no_grad()
def evaluate(model, x, y, device, bs=2048):
    """Full-ranking HR/NDCG@{5,10,20} (same NDCG as calc.py: 1/log2(rank+2)) and mean cross-entropy."""
    model.eval()
    ks = (5, 10, 20)
    hr = dict.fromkeys(ks, 0.0)
    ndcg = dict.fromkeys(ks, 0.0)
    nll = 0.0
    for i in range(0, len(x), bs):
        logits = model.item_logits(x[i:i + bs].to(device))
        tgt = y[i:i + bs].to(device)
        rank = (logits > logits.gather(1, tgt[:, None])).sum(1)  # 0-based rank of the target
        nll += F.cross_entropy(logits, tgt, reduction='sum').item()
        for k in ks:
            hit = (rank < k).float()
            hr[k] += hit.sum().item()
            ndcg[k] += (hit / torch.log2(rank + 2.0)).sum().item()
    n = len(x)
    out = {f'HR@{k}': hr[k] / n for k in ks}
    out.update({f'NDCG@{k}': ndcg[k] / n for k in ks})
    out['NLL'] = nll / n
    return out


@torch.no_grad()
def export_logits(model, x, device, bs=2048):
    model.eval()
    return np.concatenate([model.item_logits(x[i:i + bs].to(device)).float().cpu().numpy()
                           for i in range(0, len(x), bs)])


def verify_file(path, y, n_items):
    """Re-read the exported .npy and recompute HR/NDCG@10 from the file alone (checks shape, row order, columns)."""
    logits = np.load(path, mmap_mode='r')
    assert logits.shape == (len(y), n_items), (logits.shape, (len(y), n_items))
    hit = ndcg = 0.0
    for i in range(0, len(y), 2048):
        block = np.asarray(logits[i:i + 2048])
        tgt = y[i:i + 2048]
        rank = (block > block[np.arange(len(tgt)), tgt][:, None]).sum(1)
        hit += (rank < 10).sum()
        ndcg += ((rank < 10) / np.log2(rank + 2.0)).sum()
    return {'HR@10': hit / len(y), 'NDCG@10': ndcg / len(y)}


# ----------------------------------------------------------------------------- training
def fit(args, lr, dropout, n_items, data, device):
    xt, yt, xv, yv = data
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = SASRec(n_items, args.hidden, MAXLEN, args.blocks, args.heads, dropout, args.norm_first).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98))
    best_ndcg, best_state, best_epoch, best_val = -1.0, None, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for i in range(0, len(xt), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = F.cross_entropy(model.item_logits(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(model, xv, yv, device)
        if val['NDCG@10'] > best_ndcg:
            best_ndcg, best_val, best_epoch = val['NDCG@10'], val, epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f'  lr={lr:g} do={dropout:g} ep{epoch:3d} train_ce={total / len(xt):.4f} val_ce={val["NLL"]:.4f} '
              f'val_HR@10={val["HR@10"]:.4f} val_NDCG@10={val["NDCG@10"]:.4f} (best ep{best_epoch})', flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, best_val, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--category', required=True)
    ap.add_argument('--data_dir', default='data/Amazon')
    ap.add_argument('--out', default=None, help='default: sasrec_logits/<category>.npy')
    ap.add_argument('--runs_dir', default='sasrec/runs')
    ap.add_argument('--lrs', type=float, nargs='+', default=[1e-2, 1e-3, 1e-4])  # the paper's search range
    ap.add_argument('--dropouts', type=float, nargs='+', default=[0.2, 0.5])
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--blocks', type=int, default=2)
    ap.add_argument('--heads', type=int, default=2)
    ap.add_argument('--norm_first', action='store_true')
    ap.add_argument('--batch_size', type=int, default=512)
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    device = torch.device(args.device)
    out = args.out or f'sasrec_logits/{args.category}.npy'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(args.runs_dir, exist_ok=True)

    def find(split, pattern):
        return glob.glob(f'{args.data_dir}/{split}/{args.category}{pattern}')[0]

    n_items = sum(1 for _ in open(find('info', '*.txt')))
    xt, yt = load_split(find('train', '*11.csv'))
    xv, yv = load_split(find('valid', '*11.csv'))
    xs, ys = load_split(find('test', '*11.csv'))
    seen = set(yt.tolist()) | set((xt[xt > 0] - 1).tolist())
    print(f'items={n_items} train={len(xt)} valid={len(xv)} test={len(xs)}; '
          f'test targets never seen in train: {np.mean([t not in seen for t in ys.tolist()]):.3f}', flush=True)
    data = (xt.to(device), yt.to(device), xv.to(device), yv.to(device))

    results, best = [], None
    for lr in args.lrs:
        for dropout in args.dropouts:
            t0 = time.time()
            model, val, epoch = fit(args, lr, dropout, n_items, data, device)
            test = evaluate(model, xs, ys, device)
            results.append({'lr': lr, 'dropout': dropout, 'best_epoch': epoch, 'valid': val, 'test': test,
                            'seconds': round(time.time() - t0)})
            print(f'== lr={lr:g} dropout={dropout:g} best_ep={epoch} valid NDCG@10={val["NDCG@10"]:.4f} '
                  f'test HR@10={test["HR@10"]:.4f} NDCG@10={test["NDCG@10"]:.4f}', flush=True)
            if best is None or val['NDCG@10'] > best[0]:
                best = (val['NDCG@10'], copy.deepcopy(model.state_dict()), results[-1])

    # the winner is picked on VALID only; test numbers above are for reporting
    model = SASRec(n_items, args.hidden, MAXLEN, args.blocks, args.heads, best[2]['dropout'], args.norm_first).to(device)
    model.load_state_dict(best[1])
    np.save(out, export_logits(model, xs, device))
    check = verify_file(out, ys.numpy(), n_items)
    assert abs(check['NDCG@10'] - best[2]['test']['NDCG@10']) < 1e-4, (check, best[2]['test'])
    torch.save(best[1], f'{args.runs_dir}/{args.category}_best.pt')
    with open(f'{args.runs_dir}/{args.category}_grid.json', 'w') as f:
        json.dump({'args': vars(args), 'selected': best[2], 'file_check': check, 'grid': results}, f, indent=2)
    print(f'selected lr={best[2]["lr"]:g} dropout={best[2]["dropout"]:g}; wrote {out} {np.load(out, mmap_mode="r").shape}; '
          f'file check {check}', flush=True)


if __name__ == '__main__':
    main()
