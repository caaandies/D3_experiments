"""SASRec as the text-free assistant for D3 (Decoding Matters).

Trains on the train/valid/test csv rows built by code/process.py and exports the logits of the valid and test rows
for `evaluate.py --logits_file` (row i of the .npy == row i of the csv, column j == item_id j).

The model is adapted from https://github.com/pmixer/SASRec.pytorch (Apache-2.0): same blocks and initialisation,
but batched tensor ops instead of numpy and tied-embedding scores over ALL items.

One csv row = (<=10 previous items -> next item). Two losses:
  ce  : full-softmax cross-entropy on the last position only.
  bce : the paper's loss (Sec. 6.1.4) = SASRec's original one: sigmoid BCE of the true next item vs ONE uniformly
        sampled item (collisions with the positive are ignored, p ~ 1/n_items), summed over positions. With
        --positions all (default for bce) every position of the row predicts its next item (positions with shorter
        context included), as in the original many-to-many training; --positions last supervises the target only.
Model selection is on valid NDCG@10 (full ranking over all items, history items are not masked).

Two steps, so that grid points can run in parallel and be resumed:
  python sasrec/train_sasrec.py --mode train  --category C --tag bce --loss bce --lrs 1e-3 --device cuda:0
  python sasrec/train_sasrec.py --mode select --category C --tag bce     # picks the best on valid, exports logits
"""
import argparse
import ast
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
WD_GRID = [0.0, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  # 0 is added to the paper's {1e-2 ... 1e-6} as a reference


# ----------------------------------------------------------------------------- data
def load_split(path, maxlen=MAXLEN):
    df = pd.read_csv(path, usecols=['history_item_id', 'item_id'])
    x = np.zeros((len(df), maxlen), dtype=np.int64)
    for i, hist in enumerate(df['history_item_id'].map(ast.literal_eval)):
        hist = hist[-maxlen:]
        x[i, maxlen - len(hist):] = np.asarray(hist) + 1  # 0 is padding (left), so item ids are shifted by +1
    y = df['item_id'].to_numpy(dtype=np.int64)  # 0-based: logits column j == item_id j of the info file
    return torch.from_numpy(x), torch.from_numpy(y.copy())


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

    def log2feats(self, seqs):  # seqs: [B, L] item ids + 1, 0 = left padding -> [B, L, H]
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


def make_model(args, n_items, dropout):
    return SASRec(n_items, args.hidden, MAXLEN, args.blocks, args.heads, dropout, args.norm_first)


def train_loss(model, xb, yb, loss, positions, n_items):
    """xb: [B, MAXLEN] history ids (+1, left padded); yb: [B] target item ids (0-based)."""
    if loss == 'ce':
        return F.cross_entropy(model.item_logits(xb), yb)
    feats = model.log2feats(xb)  # [B, L, H]
    target = (yb + 1)[:, None]
    if positions == 'last':
        feats, labels = feats[:, -1:, :], target
        mask = torch.ones_like(labels, dtype=torch.bool)
    else:  # every position predicts the next item of the row; the last one predicts the target
        labels = torch.cat([xb[:, 1:], target], dim=1)
        mask = xb != 0
    neg = torch.randint(1, n_items + 1, labels.shape, device=labels.device)
    pos_logit = (feats * model.item_emb(labels)).sum(-1)[mask]
    neg_logit = (feats * model.item_emb(neg)).sum(-1)[mask]
    return (F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit)) +
            F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit)))


# ----------------------------------------------------------------------------- eval / export
@torch.no_grad()
def evaluate(model, x, y, device, bs=2048):
    """Full-ranking HR/NDCG@{5,10,20} (same NDCG as calc.py: 1/log2(rank+2)) and mean softmax cross-entropy."""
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
    return {'HR@10': float(hit / len(y)), 'NDCG@10': float(ndcg / len(y))}


# ----------------------------------------------------------------------------- train one grid point
def fit(args, lr, wd, dropout, n_items, data, device):
    xt, yt, xv, yv = data
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = make_model(args, n_items, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=wd)
    best_ndcg, best_state, best_epoch, best_val = -1.0, None, 0, None
    stopped_by = 'max_epochs'
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for i in range(0, len(xt), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = train_loss(model, xt[idx], yt[idx], args.loss, args.positions, n_items)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(model, xv, yv, device)
        if val['NDCG@10'] > best_ndcg:
            best_ndcg, best_val, best_epoch = val['NDCG@10'], val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f'  lr={lr:g} wd={wd:g} do={dropout:g} ep{epoch:3d} train_loss={total / len(xt):.4f} '
              f'val_ce={val["NLL"]:.4f} val_HR@10={val["HR@10"]:.4f} val_NDCG@10={val["NDCG@10"]:.4f} '
              f'(best ep{best_epoch})', flush=True)
        if epoch - best_epoch >= args.patience:
            stopped_by = 'patience'
            break
    model.load_state_dict(best_state)
    return model, best_val, best_epoch, stopped_by


def cfg_name(lr, wd, dropout):
    return f'lr{lr:g}_wd{wd:g}_do{dropout:g}'


def run_train(args, n_items, data, test, device, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    for lr in args.lrs:
        for wd in args.wds:
            for dropout in args.dropouts:
                name = cfg_name(lr, wd, dropout)
                if os.path.exists(f'{run_dir}/{name}.json'):
                    print(f'skip {name} (done)', flush=True)
                    continue
                t0 = time.time()
                model, val, epoch, stopped_by = fit(args, lr, wd, dropout, n_items, data, device)
                res = {'name': name, 'lr': lr, 'wd': wd, 'dropout': dropout, 'best_epoch': epoch,
                       'stopped_by': stopped_by, 'valid': val, 'test': evaluate(model, *test, device),
                       'seconds': round(time.time() - t0),
                       'args': {k: getattr(args, k) for k in ('loss', 'positions', 'hidden', 'blocks', 'heads',
                                                              'norm_first', 'batch_size', 'epochs', 'patience', 'seed')}}
                torch.save(model.state_dict(), f'{run_dir}/{name}.pt')
                with open(f'{run_dir}/{name}.json', 'w') as f:
                    json.dump(res, f, indent=2)
                print(f'== {name} best_ep={epoch} ({stopped_by}) valid NDCG@10={val["NDCG@10"]:.4f} '
                      f'test HR@10={res["test"]["HR@10"]:.4f} NDCG@10={res["test"]["NDCG@10"]:.4f}', flush=True)


def run_select(args, n_items, valid, test, device, run_dir, out_dir):
    results = [json.load(open(p)) for p in sorted(glob.glob(f'{run_dir}/*.json'))]
    assert results, f'no finished runs in {run_dir}'
    best = max(results, key=lambda r: r['valid']['NDCG@10'])  # the winner is picked on VALID only
    saved = argparse.Namespace(**best['args'])
    model = make_model(saved, n_items, best['dropout']).to(device)
    model.load_state_dict(torch.load(f"{run_dir}/{best['name']}.pt", map_location=device, weights_only=True))
    os.makedirs(out_dir, exist_ok=True)
    check = {}
    for split, (x, y) in (('valid', valid), ('test', test)):
        path = f'{out_dir}/{args.category}_{split}.npy'
        np.save(path, export_logits(model, x, device))
        check[split] = verify_file(path, y.numpy(), n_items)
        assert abs(check[split]['NDCG@10'] - best[split]['NDCG@10']) < 1e-4, (split, check[split], best[split])
    summary = {'tag': args.tag, 'selected': best['name'], 'file_check': check,
               'grid': sorted(results, key=lambda r: (r['lr'], r['wd'], r['dropout']))}
    with open(f'{os.path.dirname(run_dir)}/{args.category}_{args.tag}_grid.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'{"config":28s} {"ep":>4s} {"stop":>8s} {"val NDCG@10":>11s} {"val CE":>7s} {"test HR@10":>10s} {"test NDCG@10":>12s}')
    for r in summary['grid']:
        mark = ' <- selected on valid' if r['name'] == best['name'] else ''
        print(f'{r["name"]:28s} {r["best_epoch"]:4d} {r["stopped_by"]:>8s} {r["valid"]["NDCG@10"]:11.4f} '
              f'{r["valid"]["NLL"]:7.3f} {r["test"]["HR@10"]:10.4f} {r["test"]["NDCG@10"]:12.4f}{mark}')
    print(f'wrote {out_dir}/{args.category}_{{valid,test}}.npy; file check {check}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'select'], required=True)
    ap.add_argument('--category', required=True)
    ap.add_argument('--tag', default=None, help='run name, default = --loss')
    ap.add_argument('--loss', choices=['ce', 'bce'], default='ce')
    ap.add_argument('--positions', choices=['last', 'all'], default=None, help='default: last for ce, all for bce')
    ap.add_argument('--data_dir', default='data/Amazon')
    ap.add_argument('--runs_dir', default='sasrec/runs')
    ap.add_argument('--out_dir', default=None, help='default: sasrec_logits/<tag>')
    ap.add_argument('--lrs', type=float, nargs='+', default=[1e-2, 1e-3, 1e-4])  # the paper's search range
    ap.add_argument('--wds', type=float, nargs='+', default=WD_GRID)
    ap.add_argument('--dropouts', type=float, nargs='+', default=[0.5])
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
    args.tag = args.tag or args.loss
    args.positions = args.positions or ('last' if args.loss == 'ce' else 'all')
    assert not (args.loss == 'ce' and args.positions == 'all'), 'ce is implemented for the last position only'
    device = torch.device(args.device)
    run_dir = f'{args.runs_dir}/{args.category}_{args.tag}'
    out_dir = args.out_dir or f'sasrec_logits/{args.tag}'

    def find(split, pattern):
        return glob.glob(f'{args.data_dir}/{split}/{args.category}{pattern}')[0]

    n_items = sum(1 for _ in open(find('info', '*.txt')))
    xt, yt = load_split(find('train', '*11.csv'))
    valid = load_split(find('valid', '*11.csv'))
    test = load_split(find('test', '*11.csv'))
    print(f'items={n_items} train={len(xt)} valid={len(valid[0])} test={len(test[0])}', flush=True)
    if args.mode == 'train':
        data = (xt.to(device), yt.to(device), valid[0].to(device), valid[1].to(device))
        run_train(args, n_items, data, test, device, run_dir)
    else:
        run_select(args, n_items, valid, test, device, run_dir, out_dir)


if __name__ == '__main__':
    main()
