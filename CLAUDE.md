# D3 experiments

Reproduce and probe **Decoding Matters** (D3, EMNLP 2024, arXiv 2406.14900; upstream code SAI990323/DecodingMatters,
vendored in `DecodingMatters/`). Research question: is D3's gain caused by more diverse / debiased decoding, or just by
mixing a second model (SASRec) into the LLM ("orchestration")? The user writes in Russian; answer in Russian.

## Terminology (keep consistent)
- **Qwen** = base LM. **BIGRec** = the recipe and the fine-tuned LLM recommender: our "LLM" / "baseline". Checkpoint
  `USTCbaokq/BIGRec_<category>_0.5B` is Qwen2-0.5B; the paper's main model is Qwen1.5-1.8B.
- **D3** = decoding applied on top of BIGRec: **RLN** (no length normalization, `--length_penalty 0.0`) + the assistant.
- **SASRec** = the text-free assistant, trained by us (`DecodingMatters/sasrec/train_sasrec.py`).
- **alpha** = `--guidance_scale` of `evaluate.py` = weight of the LLM in `S = alpha*S_LLM + (1-alpha)*S_TF` (paper Eq. 6 in
  the EMNLP PDF). alpha=1 switches the assistant off. The paper also uses "alpha" for the length penalty (Eq. 3): different thing.

## Environment
- Python 3.11 venv in `.venv` (`source .venv/bin/activate`). Pinned: torch 2.4.1, transformers 4.44.2 (the beam-search
  internals that `evaluate.py` relies on), huggingface_hub<1, datasets==2.21.0. Never run an unpinned `pip install`
  (`datasets` once pulled huggingface_hub 2.x and broke transformers).
- The default corporate pip index is unreachable; `.venv/pip.conf` points at pypi.org. An HTTP proxy is set.
  Downloads run at ~0.5-1 MB/s (2 GB ~ 1 h): run them in the background with `curl -C -`; the `huggingface_hub`
  downloader stalled on the xet CDN.
- 8x A100 80GB, **shared**: GPUs 4-7 belong to other people (66-70 GB, ~100% util). Use GPUs 0-3 only, check `nvidia-smi`.
  `evaluate.py` is CPU-bound (batch 1, 10 beams, ~1.5 s/row), so run 3 shards per GPU: `GPUS="0 0 0 1 1 1 2 2 2 3 3 3"`.
  A full Sports test pass (22,685 rows) takes ~66 min.
- Git author identity is set in the repo-local config (a GitHub noreply address). Never put e-mail addresses
  or account names into tracked files or commit metadata.
  Work is on branch `baseline-setup` (`main` has no commits). The user asked to commit changes as we go; do not push.
- No `pdftoppm`: read PDFs with `pypdf` (installed in the venv).

## Layout (all commands run from `DecodingMatters/`; the scripts `cd` there themselves)
- `DecodingMatters/`: upstream (first commit `a87aa91` is unmodified) plus our fixes, see `git log`. README has the commands.
- `DecodingMatters/data` -> `../data` (symlink, gitignored): raw Amazon-2018 files and `data/Amazon/{train,valid,test,info}`.
  The original datarepo.eng.ucsd.edu links are 404; `prepare_data.sh` uses the mcauleylab.ucsd.edu mirror and runs
  `process.py` from `data/Amazon` with an absolute path (the symlink breaks relative ones).
- `DecodingMatters/output_dir/<category>/`: released LLM checkpoint and raw per-row results
  `final_result_<split>[_n<rows>]_<tag>.json` (~256 MB per full test, gitignored).
- `DecodingMatters/sasrec/`: `train_sasrec.py` (`--mode train` per grid point, `--mode select` picks the best on valid and
  exports logits), `runs/*_grid.json` (committed summaries), `sasrec_logits/<tag>/<category>_{valid,test}.npy` (gitignored;
  row i == row i of that split's csv, column j == `item_id` j).
- `logs/`, `temp/`, `.venv/`, `*.npy`, `*.pt` are gitignored.

## Data facts (Sports_and_Outdoors, the only prepared category)
16,003 items; train/valid/test = 181,476 / 22,684 / 22,685 (paper Table 5: 181,477 / 22,685 / 22,686). The window starts
2016-10 (`process.py` extends it back until there are >=10k items). Split = global temporal 80/10/10 over
(<=10-item history -> next item) rows. Timestamps have **day** resolution (~310 rows/day), so the order inside a boundary
day is the raw file order (train|valid cut 2018-02-04: 259 rows; valid|test cut 2018-04-14: 279 rows). The cut positions are
fixed by counts, so at most ~37 of our valid rows can be in the authors' train; their train cannot overlap our test.

## Results so far (Sports, test; SASRec = full ranking, LLM = 10 beams)
| | HR@10 | NDCG@10 |
|---|---|---|
| LLM baseline (BIGRec 0.5B, our run) | 0.1167 | 0.0953 |
| paper BIGRec (1.8B) / README (0.5B) | 0.1171 / 0.120 | 0.0975 / 0.099 |
| SASRec, CE (lr 1e-4, wd 1e-4, dropout 0.5) | 0.1165 | 0.0903 |
| SASRec, BCE (lr 1e-3, wd 1e-6) | 0.0913 | 0.0557 |
| paper SASRec / paper BIGRec+D3 (target) | 0.0866 / 0.1215 | 0.0725 / 0.1013 |

Leak probe (`code/row_loss.py`): the LLM memorises its train rows (HR@10 0.270 on train rows, loss 6.3 vs 9.9 nats/title on
test), and test shows no sign of inflation. **D3 decoding has not been evaluated at scale yet** (only a 16-row smoke test).

## Rules and decisions
- Select hyperparameters (SASRec grid, alpha, temperature) on **valid only**; touch test once per final config. Tune alpha on
  a random valid subset: `sweep_alpha.sh` (`MAX_ROWS=3000`, seed 0). Each arm gets its own alpha tuned with the same budget.
- Compare every assistant variant to **B** (`length_penalty 0`, alpha=1), not to the plain baseline: RLN alone explains much of
  the paper's gain (Games HR@10 0.0610 -> 0.0732 of 0.0767).
- Paper facts (loss BCE, lr {1e-2,1e-3,1e-4}, weight decay {1e-2..1e-6}, batch 1024 for traditional models; LLM AdamW,
  lr {1e-3,1e-4,5e-5}, cosine, 3 epochs) were checked against the EMNLP PDF text, not summaries. Our SASRec differs: hidden 64,
  2 blocks, 2 heads, batch 512, dropout 0.5, CE as the stronger variant; the BCE variant does NOT reproduce the paper's SASRec.
- Sports is a low-power testbed (paper effect +0.0044 HR@10, paired SE ~0.002). Games (+26%) and CDs (+14%) are better for
  mechanism tests (Games: 0.57 GB data + 1.98 GB checkpoint). Not chosen yet.
- Training Qwen ourselves: ~2.5 h per config on 4 GPUs (60-70 rows/s); not needed. `train.py` was only smoke-tested
  (6000 rows, 4 GPUs, starting from the released checkpoint).

## Experiment plan (orchestration vs diversity)
Arms: **A** LLM baseline; **B** RLN only (alpha=1); **C** D3 + SASRec; **D** D3 + SASRec scores of *another* user (rows of
the logits file permuted: same marginals, no personalization); **E** D3 + popularity assistant; **H** SASRec alone (measured);
optional **G** item-level late fusion of LLM and SASRec scores. Metrics: HR/NDCG@5,10 with paired bootstrap over rows;
diversity as in the paper (within-list BLEU of titles, entropy of the first 5 tokens, repetition of history) plus
coverage/Gini; share of D3 hits that SASRec already ranks top-10 ("borrowed" hits).
Status: not started. Missing: D/E logits files, diversity/bootstrap scripts, the first B/C alpha sweep (which doubles as the
reproduction check of the paper's gain).

## Experiment logging (decided, not implemented yet)
One JSON line per run in `results.jsonl` (git commit, config, logits file hash, metrics) written by `run_eval`; a report script
builds the tables; `EXPERIMENTS.md` holds the narrative (hypotheses, decisions, conclusions) and never hand-copied numbers.
Raw per-row result jsons stay in `output_dir/` because bootstrap and diversity analyses need them.

## Gotchas
- `evaluate2.sh` with `GUIDANCE_SCALE=1.0` ignores the assistant (`evaluate.py` returns early), it equals B.
- `evaluate.py` assumes batch size 1 (reads `L` from the last encoding, indexes the logits per batch);
  `--temperature` applies to the LLM logits only; the SASRec softmax has T=1.
- A subsampled csv keeps the original row ids in `Unnamed: 0` (they index the logits file): never re-index it.
- `calc.py` prints @20 equal to @10 (only 10 beams are returned).
