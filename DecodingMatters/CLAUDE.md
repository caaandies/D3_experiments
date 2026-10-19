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
- **Decoding fusion (DF)** = the assistant mixed into every beam-search step, as in D3 (`evaluate2.sh`, `--logits_file`).
  **Late fusion (LF)** = the same mixed score applied to the finished titles of an LLM-only run, top 10 kept. Do not call LF
  "rerank" in docs; the csv/code labels `fuse10`/`fuse50` (and "rerank" in old figure legends) mean LF-10/LF-50.

## Layout
- `data` -> `../data` (symlink): raw Amazon-2018 files and `data/Amazon/{train,valid,test,info}`. The original
  datarepo.eng.ucsd.edu links are 404; `prepare_data.sh` uses the mcauleylab.ucsd.edu mirror and runs `process.py` from
  `data/Amazon` with an absolute path (the symlink breaks relative ones).
- `output_dir/<category>/`: released LLM checkpoint and raw per-row results
  `final_result_<split>[_n<rows>]_<tag>.json` (~256 MB per full Sports test).
- `sasrec/`: `train_sasrec.py` (`--mode train` per grid point, `--mode select` picks the best on valid and exports
  logits), `train_all.sh` (grids for several categories, both losses, then select), `runs/*_grid.json` (committed summaries), `sasrec_logits/<tag>/<category>_{valid,test}.npy` (row i == row i of that
  split's csv, column j == `item_id` j).
- Scripts: `prepare_data.sh`, `evaluate.sh` (no assistant), `evaluate2.sh` (D3), `sweep_alpha.sh` (alpha on a valid
  subset), `eval_common.sh` (`run_eval`, `SPLIT`, `MAX_ROWS`, `GPUS`), `code/summarize.py`, `code/row_loss.py` (leak probe).
- Compute: `evaluate.py` is CPU-bound (batch 1, 10 beams, ~1.5 s/row): use several shards per GPU, e.g.
  `GPUS="0 0 0 1 1 1 2 2 2 3 3 3"`. A full Sports test pass (22,685 rows) takes ~66 min. Fine-tuning Qwen2-0.5B on Sports
  is ~2.5 h per config on 4 GPUs (`train.py` was only smoke-tested, from the released checkpoint).

## Data facts
All six datasets of the paper are prepared (`prepare_data.sh <category>`). Paper name -> Amazon category (README
checkpoints list; confirmed by the item counts, which equal Table 5 exactly):

| Paper | Category | Items | Window start | train / valid / test (ours) |
|---|---|---|---|---|
| Instruments | Musical_Instruments | 9,239 | 1996-10 (all data) | 140,481 / 17,560 / 17,561 |
| CDs | CDs_and_Vinyl | 14,239 | 2014-10 | 148,684 / 18,585 / 18,586 |
| Games | Video_Games | 11,037 | 2012-10 | 201,612 / 25,201 / 25,202 |
| Toys | Toys_and_Games | 11,252 | 2016-10 | 112,754 / 14,094 / 14,095 |
| Sports | Sports_and_Outdoors | 16,003 | 2016-10 | 181,476 / 22,684 / 22,685 |
| Books | Books | 41,722 | 2017-10 | 682,997 / 85,375 / 85,375 |

Row counts are exactly Table 5 minus 1 in every split (the paper probably counts the csv header; not verified).
Books: `SINCE=1451606400 PARTS=8 bash prepare_data.sh Books` (11.7 GB; `process.py` would need >100 GB RAM on the
unfiltered file; the window ends up starting 2017-10, later than the filter bound, so the result is unchanged).
`process.py` extends the window back month by month until there are >=10k items. Split = global temporal 80/10/10 over
(<=10-item history -> next item) rows. Timestamps have **day** resolution (Sports ~310 rows/day), so the order inside a
boundary day is the raw file order (Sports: train|valid cut 2018-02-04: 259 rows; valid|test cut 2018-04-14: 279 rows).
Cut positions are fixed by counts: at most ~37 of our Sports valid rows can be in the authors' train, their train cannot
overlap our test (leak probe done for Sports only).
Released LLM checkpoints exist for CDs, Video_Games, Toys_and_Games, Sports_and_Outdoors, Books; none for Instruments.

## Paper reference (checked against the EMNLP PDF text)
- Sec. 6.1.4: traditional models (SASRec too) use BCE, Adam, lr {1e-2,1e-3,1e-4}, batch 1024, weight decay
  {1e-2,...,1e-6}; LLM: Qwen1.5-1.8B, AdamW, lr {1e-3,1e-4,5e-5}, cosine, 3 epochs, early-stop patience 1; temperature in
  {1.0,1.5,2.0}. Eval: HR/NDCG@5,10, all-ranking. The assistant is "simply SASRec"; no value or range of alpha found.
- Table 1 / ablation HR@10, Sports: BIGRec 0.1171, +Temp 0.1125, +D3 0.1215, RLN only 0.1192, assistant only 0.1200,
  SASRec 0.0866 (NDCG@10: 0.0975 / 0.0918 / 0.1013 / - / - / 0.0725). Games: 0.0610 baseline, 0.0732 RLN only,
  0.0659 assistant only, 0.0767 D3. (CDs: Table 1 gives D3 0.1090, the ablation table 0.1190.)
- Homogeneity in the paper (Sec. 4.2, Fig. 1/4): BLEU of the first 5 tokens inside one user's top-10, plus an "entropy" of
  categories and similarity/category repetition against the history. The entropy is not defined; the Fig. 4 caption calls it
  "the entropy of the overall recommendation categories" and the axes reach 6 (above ln 10 / log2 10), so it is probably over all
  recommendations at once, not within a list. Fig. 2 ("+TFA" vs BIGRec) uses this entropy only and has no RLN or D3 bars.

## Code gotchas
- The README results table of the released checkpoints is RLN decoding (`--length_penalty 0.0`, no assistant), **not**
  what `evaluate.sh` runs (length-normalised): on CDs/Games that baseline is 3-7 SE below the README (EXPERIMENTS.md S3).
  Compare an assistant with RLN only. Toys is the one row that matches neither (README NDCG/HR ratio looks off).
- `evaluate2.sh` with `GUIDANCE_SCALE=1.0` ignores the assistant (`evaluate.py` returns early): it equals "RLN only".
- `evaluate.py` loads the whole logits file with `np.load` in every shard: Books files are 14 GB each (x12 shards = 170 GB
  RAM) -> use `mmap_mode='r'` before running D3 on Books.
- `evaluate.py` options added here: `--num_beams`, `--num_beam_groups` + `--diversity_penalty` (diverse beam search; per-token
  `predict_seq_score` is not filled in that mode), logits are memory-mapped and only the shard's rows are read. 50 beams need ~15-20 GB
  per process (prompt x beams x 152k vocab at the first step): at most ~3 shards per GPU, otherwise CUDA OOM. `RESUME=1 RESUME_SPREAD=1`
  re-runs only the shards without a json (`eval_common.sh`). Measured on 5000 rows (24 shards on GPUs 0-3): plain 10 beams 9-10 min, D3 ~17 min
  (~1.9 s/row/shard vs ~1.5 plain), diverse beam search ~18 min, 50 beams ~45 min (plus the OOM episode: 11 of 24 shards died, re-run with RESUME);
  20 / 30 / 40 beams on 16 / 12 / 12 shards: LLM-only 15 / 25 / 27 min, DF 31 / 44 / 52 min (40 beams at 3 shards per GPU: 2 shards hit
  CUDA OOM on GPU 0, resumed);
  24 shards are only ~15% faster than 12, the GPUs are the limit.
  Plain RLN with 5 / 2 / 1 beams: 6 / 4 / 3 min; DBS on test 10-18 min (24 shards). `--num_beams 1` = greedy (score = sum of the
  processed per-token scores). transformers refuses group beam search with `--diversity_penalty 0`: use 1e-4 as the near-zero control.
- bf16 numerics depend on the batch shape: the same title gets a different sequence score when the model runs 10 rows (DBS) instead
  of 5 (plain 5-beam search), median |difference| 0.013-0.024 (H3 check), enough to reorder near ties and change the beam path in
  about a third of the rows. Runs that differ in the number of rows per forward pass are not bit-comparable.
- Analysis scripts keep the old experiment numbers in their names (`e6_*`, `e7_*`, `e8_*`; the old-to-new map is at the top of
  EXPERIMENTS.md). `code/analyze_e6.py` (S4, M1-M3, H2; reads the runs by file name, writes `reports/e6_*.csv`; ~12 min), `late_fusion.py`,
  `control_rerank.py` (`--out_csv`; its controls were dropped from the log), `diversity.py`, `check_identity.py` (C2), `plot_e6.py` (its
  figures are no longer in the log and were deleted; rerunning it recreates them; matplotlib 3.10.3 is in `.venv`). `e6_test.sh` = the test confirmation driver (RESUME retry loop; `e6_stage{1,2}.sh` take `SPLIT=test`). `e6_d3_b50.sh` = D3 with 50 beams (same retry pattern; ~1 h for 5000 rows on 12 shards, 3 per GPU). `s4_m2_queue.sh` = the
  2026-10-17 queue (DF-LN-10 on test, S4 with BCE-SASRec on valid and test, RLN-B / DF-B at B = 20, 30 on valid; `STAGES` selects). `code/analyze_e7_e8.py`, `code/plot_e7_e8.py` (H3 and S4/S5/H1 analysis and figures; the analysis takes ~10 min when the machine is busy;
  `--variant bce`, `--split test` work, the test LN-10 is tag `base`). `code/analyze_width.py` + `code/plot_m2_width.py` (M2 beam width; needs
  `late_fusion.py` npz for every pool). `h3_queue.sh` (H3: lambda ~ 0 controls, test), `code/check_dbs_lambda0.py`
  (H3 equivalence check), `code/mmr.py` (H4, CPU, ~2 min per split), `code/plot_h3_h4.py` (H4 figure). Never `pkill -f` a pattern that occurs in your own command line.
- `evaluate.py` assumes batch size 1 (reads `L` from the last encoding, indexes the logits per batch); `--temperature`
  applies to the LLM logits only; the SASRec softmax has T=1.
- A subsampled csv keeps the original row ids in `Unnamed: 0` (they index the logits file): never re-index it.
- `calc.py` prints @20 equal to @10 (only 10 beams are returned).
