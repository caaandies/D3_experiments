# Experiment log

Newest last. These entries were written by hand before the `results.jsonl` logging existed; each names its source files.
Metrics: HR/NDCG@K; LLM runs use 10 beams, SASRec is full ranking over all items. Sports = Sports_and_Outdoors.

## E1. Baseline reproduction, Sports (2026-10-07)
- Setup: data from `prepare_data.sh`; released checkpoint `BIGRec_Sports_and_Outdoors_0.5B`; `evaluate.sh` on the full test
  (22,685 rows, 12 shards on GPUs 0-3, ~66 min).
- Result: HR@5 0.1019, HR@10 0.1167, NDCG@5 0.0905, NDCG@10 0.0953.
- Reference: paper BIGRec (Qwen1.5-1.8B) HR@10 0.1171, NDCG@10 0.0975; README (0.5B) HR@10 0.120, NDCG@10 0.099.
- Conclusion: HR@10 is 1.6 SE below the README, NDCG@10 2.0 SE below (SE 0.0021 / 0.0018). Explained in E5: the README table reports RLN decoding, not this length-normalised baseline. Source: `output_dir/Sports_and_Outdoors/final_result_test_base.json`.

## E2. SASRec assistant, CE vs BCE (2026-10-07)
- Setup: same grid for both losses, lr {1e-2,1e-3,1e-4} x weight decay {0,1e-6,...,1e-2}, dropout 0.5, hidden 64, 2 blocks,
  2 heads, batch 512, early stopping on valid NDCG@10; one seed; the best config is chosen on valid only.
- Result (test): CE (lr 1e-4, wd 1e-4) HR@10 0.1165, NDCG@10 0.0903; BCE (lr 1e-3, wd 1e-6) HR@10 0.0913, NDCG@10 0.0557.
  Paper's SASRec: 0.0866 / 0.0725.
- Observations: wd >= 1e-3 hurts both; the selected BCE config has a valid softmax cross-entropy of 10.75, above ln(16003) = 9.68
  (3 of 18 BCE configs do, the others are 8.5-9.5): BCE scores are not calibrated for the softmax that `evaluate.py`
  applies; CE lr 1e-4 wd 1e-3 has a lower valid CE (7.77 vs 7.97) at about the
  same NDCG. Neither variant reproduces the paper's SASRec (our CE is stronger, our BCE has weaker top ranks).
- Source: `DecodingMatters/sasrec/runs/Sports_and_Outdoors_{ce,bce}_grid.json`.

## E3. Memorisation / leak probe of the released LLM (2026-10-07)
- Setup: teacher-forced loss of the target title (`code/row_loss.py`) and HR@10 by generation on random rows.
- Result: loss per title (nats) train 6.32, valid 8.49, test 9.92; HR@10 on 3000 train rows 0.270 vs 0.117 on test. Train rows
  3 days before the train|valid boundary 6.93 vs valid rows 3 days after 8.35 (1.4 nats at the same dates = memorisation).
- Conclusion: the LLM memorises its training rows, so a leak into test would be visible; test is the hardest split and
  shows no inflation. Residual risk: <= ~37 valid rows at the train|valid boundary day, none for test. Not checkable:
  Qwen pre-training contamination.

## E4. SASRec assistant on all six datasets (2026-10-08)
- Setup: the six datasets of the paper (Instruments, CDs, Games, Toys, Sports, Books), prepared with `prepare_data.sh`; item
  counts equal paper Table 5, rows are Table 5 minus 1 per split. Same grid as E2 for both losses (lr {1e-2,1e-3,1e-4} x wd
  {0,1e-6,...,1e-2}, dropout 0.5, hidden 64, 2 blocks, 2 heads, batch 512, patience 10), one seed, best config chosen on valid
  NDCG@10, logits exported for valid and test (`sasrec_logits/{ce,bce}/<category>_{valid,test}.npy`, verified from the files).
  All 216 configs stopped by patience, none by the 300-epoch limit.
- Result (test HR@10 / NDCG@10; paper = SASRec column of Table 1):

| Dataset | CE (ours) | BCE (ours) | Paper SASRec |
|---|---|---|---|
| Instruments | 0.1129 / 0.0845 | 0.0875 / 0.0543 | 0.0817 / 0.0676 |
| CDs | 0.1183 / 0.0713 | 0.0825 / 0.0412 | 0.0824 / 0.0535 |
| Games | 0.0823 / 0.0455 | 0.0526 / 0.0284 | 0.0502 / 0.0290 |
| Toys | 0.0958 / 0.0578 | 0.0709 / 0.0382 | 0.0745 / 0.0398 |
| Sports | 0.1165 / 0.0903 | 0.0913 / 0.0557 | 0.0866 / 0.0725 |
| Books | 0.0368 / 0.0203 | 0.0205 / 0.0097 | 0.0226 / 0.0123 |

- Observations: CE beats the paper's SASRec on all six datasets (HR@10 +29..+64%, NDCG@10 +24..+65%) and BCE on all six;
  BCE is at the paper's level in HR@10 (-9..+7%) but below it in NDCG@10 on all six (-2..-23%). The selected CE lr is the
  grid's lower edge (1e-4) in 5 of 6 datasets, so a smaller lr could be better (the paper's grid has the same edge).
  Paper numbers are single runs with unknown tuning, the comparison is indicative only.
- Source: `DecodingMatters/sasrec/runs/<category>_{ce,bce}_grid.json`.

## E5. Released LLM checkpoints vs the README, five datasets (2026-10-09)
- Setup: `USTCbaokq/BIGRec_<category>_0.5B` downloaded with `download_checkpoint.sh` (sha256 of the weights equals the hub's
  LFS hash for all five). The same random 5000 test rows per dataset (seed 0): baseline = length-normalised beam search, 10
  beams (`repro_baseline.sh`); RLN only = `--length_penalty 0.0`, no assistant; baseline on 3000 random train rows
  (`repro_diag.sh`). Sports: the 5000-row runs were made in addition to the full-test run of E1.
- Result (HR@10 / NDCG@10; SE of HR@10 ~0.004, Books 0.002, Sports 0.0046):

| Dataset | Baseline | RLN only | README | HR@10 of the baseline on train rows |
|---|---|---|---|---|
| CDs | 0.0816 / 0.0567 | 0.1066 / 0.0773 | 0.109 / 0.077 | 0.195 |
| Games | 0.0732 / 0.0445 | 0.0856 / 0.0532 | 0.085 / 0.052 | 0.224 |
| Toys | 0.0830 / 0.0541 | 0.0852 / 0.0595 | 0.096 / 0.053 | 0.204 |
| Sports | 0.1152 / 0.0957 | 0.1176 / 0.0989 | 0.120 / 0.099 | 0.270 (E3) |
| Books | 0.0262 / 0.0159 | 0.0274 / 0.0182 | 0.027 / 0.018 | 0.169 |

- Observations: RLN only matches the README on CDs, Games, Books and Sports (|z| <= 0.5 in HR@10 and NDCG@10); the baseline
  is 3-7 SE below it on CDs and Games. Toys matches neither: RLN HR@10 is 2.7 SE below, NDCG@10 2.2 SE above; the README's
  NDCG/HR ratio for Toys (0.55) is atypical (0.61-0.83 elsewhere), possibly a typo; unresolved, a full Toys test (14,095 rows)
  would tell. Paired gain RLN - baseline in HR@10: CDs +0.0250 (SE 0.0027), Games +0.0124 (0.0021), Toys +0.0022 (0.0015),
  Sports +0.0024 (0.0011), Books +0.0012 (0.0006). The baseline's HR@10 on train rows is 2.3-6.4x its test value on all
  five: the checkpoints memorised these rows, as expected if our train split overlaps the authors' (this does not prove
  the splits are identical).
- Conclusion: the README table reports RLN decoding of the released checkpoints. The assistant must be compared with RLN
  only (E6), not with the length-normalised baseline: on CDs and Games RLN alone gives most of the gain.
- Sources: `output_dir/<category>/final_result_test_n5000_{base,rln}.json`, `final_result_train_n3000_base.json`;
  table: `python code/compare_readme.py --max_rows 5000 [--tag rln]`.

## E6. Orchestration vs diversity: ranking vs search, accuracy and diversity as a function of alpha (in progress, started 2026-10-09)
- Question: is the assistant's gain over RLN-only just a second opinion on the order of the LLM's candidates (ensemble), or does mixing
  into the beam search find other candidates (decoding)? Alpha is never picked: curves over alpha are the result. Scope for now: Games
  (reproduces the README, E5; paper's D3 gain largest and consistent), CE-SASRec only, no controls, a fixed random 5000 rows of valid
  (nested seed-0 samples, can be extended), 10 beams in the main arms. Forced diversity (diverse beam search) is studied separately in E7. Design and rationale: the approved plan (kept in the session plan file),
  summarised here.
- Facts verified in the pilot (24-500 Games valid rows): the D3 score of a finished title equals alpha*(LLM-only score) + (1-alpha)*log p_SASRec(title)
  (max error 1.3e-6 over 152 pairs at alpha=0.5, 1.1e-6 over 5000 pairs at alpha=0 where it is exactly log p_SASRec); alpha=1 with a logits file
  equals RLN-only; D3 at alpha=0 recovers SASRec's own ranking (HR@10 0.090 vs 0.092 on 500 rows; the gap is the 10-beam approximation); the
  evaluate.py refactor (mmap + rows before softmax + num_beams) and the group-beam-search changes leave the regular outputs identical.
  Consequence: D3 and late fusion (rerank of the LLM-only pool) use the same score and differ only in which candidates survive beam pruning.
  Reordering the same 10 candidates cannot change HR@10, so a 50-beam LLM-only pool is needed for the HR@10 split.
- Speed (measured): plain 10-beam run on 5000 rows 8.5-10 min (24 or 12 shards; 24 shards are only ~15% faster, the GPUs are the limit);
  D3 alpha=0 ran at ~1.9 s/row/shard (8 shards) vs ~1.5 s for plain.
- Code: `code/{late_fusion,analyze_e6,diversity,check_identity,d3_utils}.py`, `e6_stage1.sh`, `e6_stage2.sh`. (The group-aware `LogitProcesser.py` and `e7_dbs.sh` belong to E7.)
- Runs (2026-10-09, GPUs 0-3): RLN-only 10 beams, RLN-only 50 beams (11 of 24 shards first died with CUDA OOM: 50 beams x ~300 prompt tokens x 152k
  vocab; finished with `RESUME=1 RESUME_SPREAD=1`, see `eval_common.sh`), D3 with CE-SASRec at alpha 0.9/0.7/0.5/0.3 (~17 min each). Late fusion = rerank of the LLM-only pool by the same mixed score (post hoc).

### E6 results (Games, valid, 5000 rows, CE-SASRec, one seed; paired bootstrap, B=2000, 95% CI; everything exploratory)
| Run | HR@10 | NDCG@10 | dHR@10 vs RLN-10 | dNDCG@10 vs RLN-10 |
|---|---|---|---|---|
| RLN-10 (reference) | 0.1024 | 0.0639 | | |
| RLN-50, its top-10 | 0.1054 | 0.0650 | +0.0030 [-0.0008; +0.0068] | +0.0011 [-0.0002; +0.0024] |
| D3 alpha=0.9 | 0.1058 | 0.0659 | +0.0034 [+0.0006; +0.0062] | +0.0020 [+0.0008; +0.0033] |
| D3 alpha=0.7 | 0.1096 | 0.0678 | +0.0072 [+0.0026; +0.0114] | +0.0039 [+0.0015; +0.0061] |
| D3 alpha=0.5 | 0.1112 | 0.0682 | +0.0088 [+0.0032; +0.0144] | +0.0043 [+0.0012; +0.0073] |
| D3 alpha=0.3 | 0.1100 | 0.0647 | +0.0076 [+0.0012; +0.0140] | +0.0008 [-0.0029; +0.0044] |
| rerank of 50 LLM beams, alpha=0.9 / 0.7 / 0.5 / 0.3 | 0.1114 / 0.1166 / 0.1138 / 0.1142 | 0.0675 / 0.0701 / 0.0695 / 0.0678 | +0.0090 / +0.0142 / +0.0114 / +0.0118 (all CIs > 0) | +0.0036 / +0.0062 / +0.0056 / +0.0039 |
| rerank of the same 10 beams (any alpha) | 0.1024 | 0.0645-0.0657 | exactly 0 (a hit stays a hit) | +0.0006 ... +0.0018 (CI includes 0 for alpha<=0.7) |

- Decomposition (HR@10): total D3 - RLN-10 is +0.0034 ... +0.0088, all CIs above 0, so the assistant does something on this sample. Reordering the
  same 10 candidates cannot change HR@10; a wider LLM-only pool alone gives +0.0030 (CI includes 0); reranking the 50 pool with SASRec gives up to
  +0.0142 (alpha=0.7). D3 minus rerank-50 ("search") is negative: -0.0056 [-0.0098; -0.0016] at 0.9, -0.0070 [-0.0116; -0.0026] at 0.7, -0.0026
  [-0.0074; +0.0018] at 0.5, -0.0042 [-0.0088; +0.0006] at 0.3 (NDCG@10 similar, significantly negative at 0.9, 0.7, 0.3). D3 - rerank-10 is positive
  (= the total), so steering the 10-beam search does find candidates that reordering 10 cannot, but reranking a 50-beam pool finds more.
  Not matched on beam width: D3 with 50 beams was not run, so "search at equal width" is untested.
- Where D3's new hits come from (vs RLN-10): alpha=0.7: 82 gained / 46 lost, 77 of the 82 are in the LLM's own 50-pool (94%), 60 are in SASRec's top-10, only
  5 outside the pool; alpha=0.5: 121 gained / 77 lost, 106 in the pool; alpha=0.3: 154 gained / 116 lost, 121 in the pool, 33 outside.
- Diversity (our metrics): D3 does NOT make lists more diverse: within-list BLEU 0.166 (RLN-10) vs 0.166 / 0.166 / 0.163 / 0.157, 5-token-prefix entropy
  2.07 vs 2.06-2.08, category entropy falls 0.77 -> 0.69-0.75, catalogue coverage falls 0.334 -> 0.30-0.32, repeats of history titles rise 0.103 -> 0.11-0.13,
  mean popularity slightly up. The wider LLM pool raises diversity a little (BLEU 0.141, 7.2 distinct first tokens) with +0.003 HR@10;
- Oracle: HR@10 of the union of the RLN-10 list and SASRec's own top-10 is 0.1398 (RLN-10 0.1024; SASRec alone, ranked over all titles, 0.1054); 340 rows
  hit by both, 172 by the LLM only, 187 by SASRec only, 4301 by neither; the two top-10 lists share 3.1 titles on average. D3 closes 9-24% of the gap
  between RLN-10 and the oracle, rerank-50 24-38%.
- Provisional reading (Games, valid, CE, one seed): the gain behaves like ensembling, not like diversification. Lists do not become more diverse (what forced
  diversity does to accuracy is the separate experiment E7), and the same mixed score applied post hoc to a wider LLM list does as well or better than D3's 10-beam steering.
  Not yet shown: anything on test (SASRec was selected on valid, valid
  HR@10 0.1012 vs test 0.0823), other datasets, BCE, D3 with 50 beams, the exact best-of-all-titles ceiling for the mixed score.
- Slices (descriptive, fixed variables, D3 alpha=0.7 / 0.5 and rerank-50 alpha=0.7; terciles are lowest / middle / highest): no gain where the target is a
  tail item (dHR@10 -0.0025 [-0.0057; +0.0006] at 0.7), +0.011 / +0.0125 in the middle / head terciles (rerank-50 +0.030 for head); the gain is not
  concentrated on homogeneous RLN lists: lists in the most homogeneous BLEU tercile gain +0.0012 [-0.0060; +0.0084] (rerank-50 +0.0060 [-0.0030; +0.0150])
  vs +0.0108 / +0.0096 in the two more diverse terciles; it is positive for every history-length tercile and largest where the LLM's top-1 sequence
  score is highest (confounded with title length). Rows where SASRec itself ranks the target in its top-10 (527 of 5000) gain +0.108 (0.7) / +0.165 (0.5)
  and the other 4473 lose -0.005 / -0.010: this slice conditions on an outcome, it only shows that gains and losses follow where SASRec is right.
- Reports (small csv, committed): `DecodingMatters/reports/e6_games_ce_{accuracy,decomposition,diversity,hits,oracle,slices}.csv`, `fusion_games_ce_pool{10,50}.{csv,npz}`.

#### E6 late fusion (rerank of the LLM-only pool by the mixed score) in detail
Same rows, same score alpha*(LLM sequence log-prob) + (1-alpha)*log p_SASRec(title); pool = the beams of an LLM-only (RLN) run, the top 10 are kept.
alpha=1 is the LLM order of the pool, alpha=0 is SASRec's order of the pool. The pool-50 run needs a 50-beam LLM decoding (~5x the width of RLN-10).

| alpha | pool 10: HR@5 | HR@10 | NDCG@5 | NDCG@10 | pool 50: HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.07820 | 0.10240 | 0.05535 | 0.06330 | 0.07380 | 0.11020 | 0.05166 | 0.06336 |
| 0.1 | 0.07840 | 0.10240 | 0.05598 | 0.06388 | 0.07560 | 0.11220 | 0.05314 | 0.06494 |
| 0.2 | 0.07800 | 0.10240 | 0.05611 | 0.06416 | 0.07700 | 0.11420 | 0.05430 | 0.06631 |
| 0.3 | 0.07860 | 0.10240 | 0.05665 | 0.06450 | 0.07700 | 0.11420 | 0.05561 | 0.06779 |
| 0.4 | 0.07820 | 0.10240 | 0.05735 | 0.06536 | 0.08080 | 0.11480 | 0.05770 | 0.06876 |
| 0.5 | 0.07860 | 0.10240 | 0.05782 | 0.06574 | 0.08280 | 0.11380 | 0.05940 | 0.06947 |
| 0.6 | 0.07920 | 0.10240 | 0.05796 | 0.06566 | 0.08220 | 0.11460 | 0.05905 | 0.06953 |
| 0.7 | 0.07900 | 0.10240 | 0.05758 | 0.06532 | 0.08040 | 0.11660 | 0.05833 | 0.07008 |
| 0.8 | 0.07940 | 0.10240 | 0.05785 | 0.06535 | 0.08060 | 0.11320 | 0.05848 | 0.06891 |
| 0.9 | 0.07840 | 0.10240 | 0.05698 | 0.06483 | 0.07900 | 0.11140 | 0.05718 | 0.06748 |
| 0.95 | 0.07780 | 0.10240 | 0.05679 | 0.06483 | 0.07780 | 0.10760 | 0.05652 | 0.06610 |
| 1.0 | 0.07620 | 0.10240 | 0.05538 | 0.06390 | 0.07600 | 0.10540 | 0.05551 | 0.06503 |

Against the RLN-10 reference (HR@10 0.1024, NDCG@10 0.0639), paired bootstrap 95% CI (B=2000):

| Variant | HR@5 | HR@10 | NDCG@10 | dHR@10 | dNDCG@10 |
|---|---|---|---|---|---|
| fuse10 a=0.9 | 0.0784 | 0.1024 | 0.0648 | +0.0000 [+0.0000; +0.0000] | +0.0009 [+0.0001; +0.0017] |
| fuse10 a=0.7 | 0.0790 | 0.1024 | 0.0653 | +0.0000 [+0.0000; +0.0000] | +0.0014 [-0.0001; +0.0030] |
| fuse10 a=0.5 | 0.0786 | 0.1024 | 0.0657 | +0.0000 [+0.0000; +0.0000] | +0.0018 [-0.0001; +0.0039] |
| fuse10 a=0.3 | 0.0786 | 0.1024 | 0.0645 | +0.0000 [+0.0000; +0.0000] | +0.0006 [-0.0017; +0.0029] |
| RLN-50 top10 | 0.0760 | 0.1054 | 0.0650 | +0.0030 [-0.0008; +0.0068] | +0.0011 [-0.0002; +0.0024] |
| fuse50 a=0.9 | 0.0790 | 0.1114 | 0.0675 | +0.0090 [+0.0050; +0.0130] | +0.0036 [+0.0020; +0.0051] |
| fuse50 a=0.7 | 0.0804 | 0.1166 | 0.0701 | +0.0142 [+0.0092; +0.0194] | +0.0062 [+0.0039; +0.0086] |
| fuse50 a=0.5 | 0.0828 | 0.1138 | 0.0695 | +0.0114 [+0.0060; +0.0168] | +0.0056 [+0.0025; +0.0086] |
| fuse50 a=0.3 | 0.0770 | 0.1142 | 0.0678 | +0.0118 [+0.0056; +0.0176] | +0.0039 [+0.0004; +0.0073] |

- Pool 10: only the order inside the same 10 titles changes, so HR@10 is exactly the same for every alpha; HR@5 rises from 0.0762 to 0.078-0.079 and
  NDCG@10 by at most +0.0018 (alpha=0.5, CI includes 0).
- Pool 50: the main part of the gain; SASRec can lift a title from the middle of the LLM list into the top 10. HR@10 stays at 0.114-0.117 for alpha in
  0.2-0.75 with the maximum 0.1166 at alpha=0.7; neighbouring alphas differ within noise (paired SE of the difference to the LLM order 0.002-0.003), read it as
  a plateau, not a sharp optimum. SASRec's order alone over the 50 LLM candidates (alpha=0) already gives HR@10 0.1102 vs 0.1054 for the LLM order.
- Source: `DecodingMatters/reports/fusion_games_ce_pool{10,50}.csv` (fine alpha grid, simple paired SE) and `e6_games_ce_accuracy.csv` (bootstrap CIs); code `code/late_fusion.py`.

#### E6 diversity measures in detail (`code/diversity.py`; our operationalisation, the paper gives no formulas)
- `bleu`: mean pairwise smoothed BLEU-4 (add-one smoothing for n>1, no brevity penalty) between the first 5 Qwen tokens of the 10 titles of a list, over ordered pairs;
  HIGHER = more similar titles = more homogeneous (the paper measures BLEU of the first 5 tokens too, Fig. 1).
- `prefix_entropy`: entropy (nats) of the distribution of the 5-token prefixes inside the list (max ln 10 = 2.30; lower = more homogeneous); `first_tokens`: distinct first tokens;
  `distinct`: distinct titles in the list; `cat_entropy`: entropy of the second-level Amazon category of the 10 items; `hist_repeat`: share of recommended titles already in the history.
- Catalogue level over all 5000 rows: `coverage` = distinct recommended items / catalogue, `gini` of the exposure, `mean_log_pop` = mean log(1 + train count) of the recommended items.

| run | HR@10 | bleu | prefix_entropy | first_tokens | distinct | cat_entropy | hist_repeat | coverage | gini | mean_log_pop |
|---|---|---|---|---|---|---|---|---|---|---|
| RLN-10 | 0.102 | 0.166 | 2.068 | 6.235 | 10.000 | 0.772 | 0.103 | 0.334 | 0.924 | 4.369 |
| RLN-50 top10 | 0.105 | 0.141 | 2.171 | 7.158 | 10.000 | 0.733 | 0.106 | 0.340 | 0.923 | 4.433 |
| D3 a=0.9 | 0.106 | 0.166 | 2.064 | 6.244 | 10.000 | 0.745 | 0.111 | 0.324 | 0.927 | 4.393 |
| D3 a=0.7 | 0.110 | 0.166 | 2.060 | 6.317 | 10.000 | 0.708 | 0.123 | 0.311 | 0.931 | 4.421 |
| D3 a=0.5 | 0.111 | 0.163 | 2.066 | 6.431 | 10.000 | 0.695 | 0.128 | 0.304 | 0.933 | 4.419 |
| D3 a=0.3 | 0.110 | 0.157 | 2.080 | 6.596 | 10.000 | 0.690 | 0.126 | 0.301 | 0.930 | 4.381 |
| fuse50 a=0.9 | 0.111 | 0.139 | 2.176 | 7.266 | 10.000 | 0.707 | 0.115 | 0.330 | 0.926 | 4.463 |
| fuse50 a=0.7 | 0.117 | 0.135 | 2.186 | 7.447 | 10.000 | 0.675 | 0.127 | 0.320 | 0.929 | 4.488 |
| fuse50 a=0.5 | 0.114 | 0.131 | 2.192 | 7.598 | 10.000 | 0.658 | 0.129 | 0.314 | 0.930 | 4.485 |
| fuse50 a=0.3 | 0.114 | 0.128 | 2.196 | 7.683 | 10.000 | 0.658 | 0.127 | 0.310 | 0.930 | 4.475 |

- (rerank of the same 10 beams is identical to RLN-10 in every column: same titles.)
- Side result (Games TEST, the 5000 E5 rows, no assistant anywhere): removing length normalisation ALONE changes the lists a lot: baseline (length-normalised) -> RLN-only:
  BLEU 0.250 -> 0.165, prefix entropy 1.72 -> 2.07, distinct first tokens 5.0 -> 6.15, category entropy 0.76 -> 0.78, history repeats 0.079 -> 0.097, coverage 0.330 -> 0.351.
  So a diversity "gain" measured against the default decoding can come from RLN, not from the assistant; against RLN-only the assistant adds none (table above).
  Open: the paper's Fig. 2 "+TFA" may mean the assistant without RLN (ablation naming); the assistant with length normalisation was not run here.

#### E6 post-hoc controls and BCE-SASRec (rerank of the 50-beam pool, no new LLM runs; added 2026-10-12)
Question: does the gain need the second signal to carry information about THIS user? Same mixed score and same 50 LLM candidates, but the second signal is replaced by
(a) the SASRec distribution of another user (rows of the sample shuffled, no row keeps its own: same sharpness and popularity profile, wrong user), (b) global popularity
(train counts + 1, summed over items sharing a title); `code/control_rerank.py`, output `reports/e6_games_ce_controls.txt`. Games, valid, 5000 rows, CE-SASRec for the real signal;
dHR@10 vs the LLM order of the same pool (HR@10 0.1054), paired bootstrap 95% CI. Context: the 10 globally most popular titles alone give HR@10 0.0194.

| second signal | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|
| SASRec of this user (CE) | +0.0060 [+0.0034; +0.0088] | +0.0112 [+0.0072; +0.0156] | +0.0084 [+0.0032; +0.0136] | +0.0088 [+0.0028; +0.0146] |
| SASRec of another user | +0.0006 [-0.0020; +0.0032] | -0.0076 [-0.0128; -0.0026] | -0.0220 [-0.0290; -0.0154] | -0.0392 [-0.0474; -0.0316] |
| popularity | -0.0004 [-0.0026; +0.0018] | -0.0024 [-0.0062; +0.0014] | -0.0140 [-0.0196; -0.0086] | -0.0312 [-0.0386; -0.0242] |

Reading: a signal that is not about this user adds nothing at a small weight and hurts as its weight grows; the gain needs the user-specific information of SASRec. This holds
for reranking a wide LLM pool; D3 steering with a control signal was not run. 4 of 250000 pool entries are unfinished hypotheses (64-token limit, not catalogue titles); they never rank first.

BCE-SASRec instead of CE (the paper's loss; same pools, `code/late_fusion.py`, `reports/fusion_games_bce_pool{10,50}.csv`): SASRec alone on Games valid HR@10 0.0689 (CE 0.1012), test 0.0526 (CE 0.0823).
Pool 50, dHR@10 vs the LLM order (simple paired SE): alpha=0.9 +0.0026 (0.0013), 0.7 +0.0038 (0.0022), 0.5 -0.0042 (0.0029), 0.3 -0.0124 (0.0034), 0.0 -0.0242 (0.0040); best HR@10 0.1092
(CE 0.1166). Pool 10: NDCG@10 never above the LLM order (0.0638 at alpha=0.9 vs 0.0639). The gain grows with the quality of the assistant (CE >> BCE).

## E7. Diverse beam search: what does forced diversity do to accuracy? (planned; two pilot configurations done, 2026-10-09)
- Question: E6 only MEASURES diversity (D3 does not change it). Forcing diversity inside the LLM's own decoding, without any assistant, is the causal
  check: does a more diverse top-10 cost or buy accuracy, and where does it sit next to D3 and the rerank of a wider LLM pool on the HR@10-vs-diversity plane?
  The paper cites diverse beam search (DBS, Vijayakumar et al. 2016) in related work but compares only temperature (which raises diversity and lowers accuracy).
- Method: HF group beam search on the RLN-decoded LLM (`--length_penalty 0.0`, no assistant), `num_beams=10` split into G groups. At each step the groups choose
  their tokens one after another; a token already chosen by an earlier group at this step gets `lambda` subtracted per earlier group (Hamming penalty), so groups
  are pushed to different tokens, first of all the first tokens. Each group keeps its own beam(s) to the end of the title (the title trie still applies), the
  10 returned titles are sorted by the penalised score. Same rows as E6: Games, valid, 5000 rows, seed 0. lambda=0 with 10 one-beam groups is degenerate
  (ten identical greedy paths); G=1 is plain RLN-10.
- Code: `LogitProcesser.py` counts decoding steps per group (calls // groups), uses the group size as the row block and does not re-normalise the already
  penalised scores; `evaluate.py --num_beam_groups --diversity_penalty` (per-token `predict_seq_score` is not filled in this mode: group beam search stores
  group-local beam indices); `e7_dbs.sh` (tag `dbs_g<groups>_l<lambda>`). Checked on 24 rows: 10 catalogue titles per row, regular path unchanged.
- Done (pilot, only the most extreme configuration, G=10 groups of ONE beam, which is almost greedy inside each group): HR@10 0.0846 / 0.0740
  (lambda=1 / 2) vs 0.1024 for RLN-10; dHR@10 -0.0178 [-0.0240; -0.0118] / -0.0284 [-0.0352; -0.0218]; dNDCG@10 -0.0261 [-0.0303; -0.0221] / -0.0239 [-0.0281; -0.0197].
  Hits vs RLN-10: lambda=1 gained 79 / lost 168; lambda=2 gained 80 / lost 222.

| config | HR@10 | bleu | prefix_entropy | first_tokens | distinct | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|---|---|
| RLN-10 (reference, no groups) | 0.102 | 0.166 | 2.068 | 6.235 | 10.000 | 0.772 | 0.103 | 0.334 |
| 10 groups x 1 beam, lambda=1 | 0.085 | 0.088 | 2.201 | 8.221 | 9.577 | 0.950 | 0.086 | 0.285 |
| 10 groups x 1 beam, lambda=2 | 0.074 | 0.055 | 2.287 | 9.644 | 9.938 | 1.069 | 0.063 | 0.282 |

  Diversity definitions: see "E6 diversity measures in detail". Both runs raise every diversity measure strongly and cost a lot of accuracy, but this is one corner
  of the DBS family, so it says little about the shape of the curve.
- Planned (not run): G in {2, 5} x lambda in {0.5, 1} and G=10 with lambda 0.5 (`e7_dbs.sh`, ~18 min each as measured for the two pilots, ~1.5 h in total) to trace the
  accuracy-vs-diversity curve; analysis: dHR@10 / dNDCG@10 vs RLN-10 with paired bootstrap CIs, diversity measures, and the HR@10-vs-BLEU / distinct-first-tokens plot with the
  E6 points (RLN-10, RLN-50 top-10, D3 at four alphas, rerank-50) as references. Reading: if no DBS configuration gains accuracy, diversity per se is not what helps; if a mild
  setting gains as much as D3 at similar diversity, diversity can substitute the assistant for the HR@10 gain.
- Caveats: duplicates in the list (9.6 of 10 distinct titles at lambda=1 in the pilot) waste slots; the order across groups is by penalised score; one dataset, valid only.
