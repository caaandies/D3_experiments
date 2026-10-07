"""Memorisation / leak probe: teacher-forced loss of the fine-tuned LLM on csv rows (prompt -> target title).

If the LLM memorised its training rows, the loss on train rows is clearly lower than on valid/test rows. The
boundary-day probe: timestamps have day resolution, so the rows of the day on which the train|valid cut falls are
ordered by the raw file order; some of them may have been in the authors' train set. Their loss is compared with
rows of the neighbouring days that are train (resp. valid) for everyone.

Usage (from DecodingMatters/): python code/row_loss.py --base_model output_dir/Sports_and_Outdoors
"""
import glob
import os

import fire
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset import D3Dataset

CATEGORY_TEXT = {"Books": "books", "CDs_and_Vinyl": "musics", "Toys_and_Games": "toys and games",
                 "Video_Games": "video games", "Sports_and_Outdoors": "sports and outdoors"}
DAY = 86400


@torch.no_grad()
def row_losses(model, tok, df, category_text, device, tmp_csv, bs=32):
    """Per-row (mean token loss, summed loss = NLL of the whole target title incl. eos) of the target given the prompt."""
    df.to_csv(tmp_csv, index=False)
    ds = D3Dataset(train_file=tmp_csv, tokenizer=tok, max_len=512, category=category_text, K=0)
    mean_tok, total = np.zeros(len(ds)), np.zeros(len(ds))
    for i in range(0, len(ds), bs):
        batch = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        L = max(len(b['input_ids']) for b in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id)
        labels = torch.full((len(batch), L), -100)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for k, b in enumerate(batch):
            n = len(b['input_ids'])
            ids[k, :n], labels[k, :n], att[k, :n] = (torch.tensor(b['input_ids']), torch.tensor(b['labels']), 1)
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
        target = labels[:, 1:].to(device)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), target.reshape(-1),
                               ignore_index=-100, reduction='none').view(len(batch), L - 1)
        mask = target != -100
        total[i:i + len(batch)] = (loss * mask).sum(1).cpu().numpy()
        mean_tok[i:i + len(batch)] = ((loss * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return mean_tok, total


def main(base_model, data_dir='data/Amazon', category='Sports_and_Outdoors', n=3000, seed=0, device='cuda',
         boundary_ts=None, tmp_dir='temp/row_loss'):
    os.makedirs(tmp_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16).to(device).eval()
    df = {s: pd.read_csv(glob.glob(f'{data_dir}/{s}/{category}*11.csv')[0]) for s in ('train', 'valid', 'test')}
    if boundary_ts is None:  # the day on which the train|valid cut falls
        boundary_ts = int(df['train']['timestamp'].iloc[-1])
    tr, va = df['train'], df['valid']
    groups = {f'train: {n} random rows': tr.sample(n, random_state=seed),
              f'valid: {n} random rows': va.sample(n, random_state=seed),
              f'test : {n} random rows': df['test'].sample(n, random_state=seed),
              'train: 3 days before boundary': tr[(tr.timestamp < boundary_ts) & (tr.timestamp >= boundary_ts - 3 * DAY)],
              'train: boundary day': tr[tr.timestamp == boundary_ts],
              'valid: boundary day (ambiguous)': va[va.timestamp == boundary_ts],
              'valid: 3 days after boundary': va[(va.timestamp > boundary_ts) & (va.timestamp <= boundary_ts + 3 * DAY)]}
    print(f'boundary timestamp {boundary_ts}')
    print(f'{"group":34s} {"rows":>6s} {"loss/token":>16s} {"loss/title (nats)":>20s}')
    for name, g in groups.items():
        mean_tok, total = row_losses(model, tok, g, CATEGORY_TEXT[category], device, f'{tmp_dir}/g.csv')
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
        print(f'{name:34s} {len(g):6d} {mean_tok.mean():9.4f} ±{se(mean_tok):.4f} {total.mean():12.3f} ±{se(total):.3f}', flush=True)


if __name__ == '__main__':
    fire.Fire(main)
