# Decoding Matters (D3) project

Upstream SAI990323/DecodingMatters (EMNLP 2024, arXiv 2406.14900), vendored (first commit `62eacb0` is the unmodified
copy) plus our changes (`git log`). Run everything from this directory; `README.md` has the commands.

## Terminology (keep consistent)
- **Qwen** = base LM. **BIGRec** = the recipe and the fine-tuned LLM recommender: our "LLM" / "baseline". Checkpoint
  `USTCbaokq/BIGRec_<category>_0.5B` is Qwen2-0.5B; the paper's main model is Qwen1.5-1.8B.
- **D3** = decoding applied on top of BIGRec: **RLN** (no length normalization, `--length_penalty 0.0`) + the assistant.
- **SASRec** = the text-free assistant, trained by us (`sasrec/train_sasrec.py`).
- **alpha** = `--guidance_scale` of `evaluate.py` = weight of the LLM in `S = alpha*S_LLM + (1-alpha)*S_TF` (Eq. 6 in the
  EMNLP PDF). alpha=1 switches the assistant off. The paper also calls the length penalty "alpha" (Eq. 3): different thing.

## Layout
- `data` -> `../data` (symlink): raw Amazon-2018 files and `data/Amazon/{train,valid,test,info}`. The original
  datarepo.eng.ucsd.edu links are 404; `prepare_data.sh` uses the mcauleylab.ucsd.edu mirror and runs `process.py` from
  `data/Amazon` with an absolute path (the symlink breaks relative ones).
- `output_dir/<category>/`: released LLM checkpoint and raw per-row results
  `final_result_<split>[_n<rows>]_<tag>.json` (~256 MB per full Sports test).
- `sasrec/`: `train_sasrec.py` (`--mode train` per grid point, `--mode select` picks the best on valid and exports
  logits), `runs/*_grid.json` (committed summaries), `sasrec_logits/<tag>/<category>_{valid,test}.npy` (row i == row i of that
  split's csv, column j == `item_id` j).
- Scripts: `prepare_data.sh`, `evaluate.sh` (no assistant), `evaluate2.sh` (D3), `sweep_alpha.sh` (alpha on a valid
  subset), `eval_common.sh` (`run_eval`, `SPLIT`, `MAX_ROWS`, `GPUS`), `code/summarize.py`, `code/row_loss.py` (leak probe).
- Compute: `evaluate.py` is CPU-bound (batch 1, 10 beams, ~1.5 s/row): use several shards per GPU, e.g.
  `GPUS="0 0 0 1 1 1 2 2 2 3 3 3"`. A full Sports test pass (22,685 rows) takes ~66 min. Fine-tuning Qwen2-0.5B on Sports
  is ~2.5 h per config on 4 GPUs (`train.py` was only smoke-tested, from the released checkpoint).

## Data facts (Sports_and_Outdoors, the only prepared category so far)
16,003 items; train/valid/test = 181,476 / 22,684 / 22,685 (paper Table 5: 181,477 / 22,685 / 22,686). The window starts
2016-10 (`process.py` extends it back until there are >=10k items). Split = global temporal 80/10/10 over
(<=10-item history -> next item) rows. Timestamps have **day** resolution (~310 rows/day), so the order inside a boundary
day is the raw file order (train|valid cut 2018-02-04: 259 rows; valid|test cut 2018-04-14: 279 rows). Cut positions are
fixed by counts: at most ~37 of our valid rows can be in the authors' train, their train cannot overlap our test.

## Paper reference (checked against the EMNLP PDF text)
- Sec. 6.1.4: traditional models (SASRec too) use BCE, Adam, lr {1e-2,1e-3,1e-4}, batch 1024, weight decay
  {1e-2,...,1e-6}; LLM: Qwen1.5-1.8B, AdamW, lr {1e-3,1e-4,5e-5}, cosine, 3 epochs, early-stop patience 1; temperature in
  {1.0,1.5,2.0}. Eval: HR/NDCG@5,10, all-ranking. The assistant is "simply SASRec"; no value or range of alpha found.
- Table 1 / ablation HR@10, Sports: BIGRec 0.1171, +Temp 0.1125, +D3 0.1215, RLN only 0.1192, assistant only 0.1200,
  SASRec 0.0866 (NDCG@10: 0.0975 / 0.0918 / 0.1013 / - / - / 0.0725). Games: 0.0610 baseline, 0.0732 RLN only,
  0.0659 assistant only, 0.0767 D3. (CDs: Table 1 gives D3 0.1090, the ablation table 0.1190.)
- Homogeneity in the paper = similarity inside one user's top-10 (BLEU of titles, entropy of the first 5 tokens,
  repetition of history), not catalog coverage.

## Code gotchas
- `evaluate2.sh` with `GUIDANCE_SCALE=1.0` ignores the assistant (`evaluate.py` returns early): it equals "RLN only".
- `evaluate.py` assumes batch size 1 (reads `L` from the last encoding, indexes the logits per batch); `--temperature`
  applies to the LLM logits only; the SASRec softmax has T=1.
- A subsampled csv keeps the original row ids in `Unnamed: 0` (they index the logits file): never re-index it.
- `calc.py` prints @20 equal to @10 (only 10 beams are returned).
