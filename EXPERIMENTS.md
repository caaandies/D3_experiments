# Experiment log

Newest last. These entries were written by hand before the `results.jsonl` logging existed; each names its source files.
Metrics: HR/NDCG@K; LLM runs use 10 beams unless stated, SASRec is full ranking over all items. Sports = Sports_and_Outdoors.
Every result that a conclusion rests on is reported here (setup, numbers, reading, caveats, source), with a plot where it shows a dependence
(figures in `DecodingMatters/reports/figures/`, made by `code/plot_e6.py` from the committed csv). Compute facts (run times, memory) are not
results; they live in `DecodingMatters/CLAUDE.md`. Notation used throughout: `dHR@10` = paired difference of HR@10 to the named reference on the same
rows; `[lo; hi]` = 95% percentile bootstrap interval over rows (B=2000, fixed seed); terms of E6/E7 are defined in "E6 terms and notation".

## Status (2026-10-17)
| Entry | Question | Data | Status |
|---|---|---|---|
| E1 | baseline reproduction | Sports, full test | closed; explained by E5 |
| E2 | SASRec CE vs BCE | Sports | closed; superseded by E4 (same grid on six datasets) |
| E3 | memorisation / leak probe of the LLM | Sports | closed |
| E4 | SASRec on all six datasets | six datasets | closed |
| E5 | released LLM checkpoints vs the README | five datasets, 5000 test rows | closed; Toys unresolved |
| E6 | ensemble or diversity: ranking vs search | Games, valid + test | closed for Games; other datasets open |
| E7 | diverse beam search (forced diversity) | Games, valid | valid only; beam-width control not run |
| E8 | the assistant with length normalisation | Games, valid | stage 1 done on valid; test and stage 2 open |

## E1. Baseline reproduction, Sports (2026-10-07)
- Setup: data from `prepare_data.sh`; released checkpoint `BIGRec_Sports_and_Outdoors_0.5B`; `evaluate.sh` (length-normalised beam
  search, 10 beams, no assistant) on the full test (22,685 rows).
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
- Superseded by E4 (the same grid on all six datasets; its Sports row is this result); kept for the BCE calibration observation.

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

## E6. Orchestration vs diversity: ranking vs search, accuracy and diversity as a function of alpha (Games finished 2026-10-13; started 2026-10-09)
- Question: is the assistant's gain over RLN-only just a second opinion on the order of the LLM's candidates (ensemble), or does mixing
  into the beam search find other candidates (decoding)? Alpha is never picked: curves over alpha are the result. Scope for now: Games
  (reproduces the README, E5; paper's D3 gain largest and consistent), a fixed random 5000 rows of valid for exploration and the 5000 test rows of E5 for confirmation
  (nested seed-0 samples, can be extended), 10 beams in the main arms. Every D3 run uses CE-SASRec; BCE-SASRec and the controls (a second signal that is not about the
  user) exist only post hoc, as reranks of the 50-beam pool (last subsection). Forced diversity (diverse beam search) is studied separately in E7.
- Facts verified in the pilot (24-500 Games valid rows): the D3 score of a finished title equals alpha*(LLM-only score) + (1-alpha)*log p_SASRec(title)
  (max error 1.3e-6 over 152 pairs at alpha=0.5, 1.1e-6 over 5000 pairs at alpha=0 where it is exactly log p_SASRec); alpha=1 with a logits file
  equals RLN-only; D3 at alpha=0 recovers SASRec's own ranking (HR@10 0.090 vs 0.092 on 500 rows; the gap is the 10-beam approximation); the
  evaluate.py refactor (mmap + rows before softmax + num_beams) and the group-beam-search changes leave the regular outputs identical.
  Consequence: D3 and late fusion (rerank of the LLM-only pool) use the same score and differ only in which candidates survive beam pruning.
  Reordering the same 10 candidates cannot change HR@10, so a 50-beam LLM-only pool is needed for the HR@10 split.
- Code: `code/{late_fusion,control_rerank,analyze_e6,diversity,plot_e6,check_identity,d3_utils}.py`, `e6_stage1.sh`, `e6_stage2.sh`. (The group-aware `LogitProcesser.py` and `e7_dbs.sh` belong to E7.)
- Runs (2026-10-09; the D3 50-beam run 2026-10-12): RLN-only with 10 beams, RLN-only with 50 beams, D3 with CE-SASRec at alpha 0.9 / 0.7 / 0.5 / 0.3 (10 beams, `--length_penalty 0.0`, temperature 1.0) and at alpha 0.7 with 50 beams (valid only);
  rerank of the LLM-only pools by the same mixed score (post hoc, fine alpha grid 0 ... 1).

#### E6 terms and notation
- **RLN-10 / RLN-50**: LLM only, no length normalisation (`--length_penalty 0.0`), 10 / 50 beams; "RLN-50 top-10" = the first 10 of the 50 beams in the LLM's own order. RLN-10 is the
  reference arm (it differs from D3 in exactly one component, the assistant). The paper's baseline in E5 is the length-normalised decoding; it is not used here.
- **D3 a=x** (alpha = x): the assistant (SASRec) is mixed into every step of the beam search with weight 1-x; alpha=1 is the assistant off. The score of a finished title is
  alpha*log P_LLM(title) + (1-alpha)*log P_SASRec(title) (verified numerically below). SASRec has no notion of length: its probability of an item is spread over the title tokens by the title
  trie, and the cumulative mixed score of a finished title is what beam search ranks (and what length normalisation would divide by #tokens^penalty).
- **rerank / late fusion (fuse10, fuse50)**: take the beams of an LLM-only run (pool of 10 or 50), compute the SAME mixed score for each title, sort, keep the top 10. No new LLM run, and
  only the order or the cut changes, never the candidates. **search** effect = D3 minus rerank (the only difference: which candidates survive beam pruning). Decomposition used below:
  total = D3 - RLN-10; ranking = rerank - LLM order of the same pool; search = D3 - rerank. Reordering the same 10 candidates cannot change HR@10, hence the 50-beam pool.
- **CE / BCE**: loss of the SASRec assistant (E2, E4). Hit-matching is by title (3.5% of the Games items share a title; the trie sums their probabilities).
- **Hit decomposition** (D3 vs RLN-10 per row): hits kept / lost / gained; a gained hit is "in the pool" if the title is among the LLM's 50 beams, "borrowed" if it is in SASRec's own top-10.
- **Oracle** (RLN-10 list vs SASRec's own top-10 over all titles, same rows): HR@10 of the union (either list has the target), the 2x2 split both / LLM only / SASRec only / neither, and the
  share of the gap (union - RLN-10) that a method closes. It bounds what any combination of these two lists can win.
- **Slices** (descriptive, fixed in advance, no search for significance): terciles (lowest / middle / highest) of the history length, of the target's train popularity, of the LLM's
  top-1 sequence score and of the within-list BLEU of the RLN-10 list; binary: target already in the history; SASRec ranks the target in its top-10 or not (this one conditions on an outcome).
- **Diversity measures**: see "E6 diversity measures in detail" (ours, the paper gives no formulas).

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

![Gain over RLN-10 as a function of alpha: D3, rerank of 50 beams, rerank of 10 beams](DecodingMatters/reports/figures/e6_games_alpha_curves.png)

Figure 1. dHR@10 (left) and dNDCG@10 (right) against RLN-10 as a function of alpha (x axis reversed: the assistant's weight grows to the right). Games, valid, 5000 rows, CE-SASRec; bars =
paired-bootstrap 95% CI, thin blue line = rerank of the 50 beams on a fine alpha grid, dashed = RLN-50 top-10 without any assistant (shaded: its CI). D3 and the rerank of 50 beams are positive and similar in
shape for HR@10 (a broad plateau at alpha 0.3-0.7, no sharp optimum); the rerank of 50 beams is above D3, the rerank of 10 beams is exactly 0 in HR@10. D3's NDCG@10 gain disappears at alpha=0.3.

- Decomposition (HR@10): total D3 - RLN-10 is +0.0034 ... +0.0088, all CIs above 0, so the assistant does something on this sample. Reordering the
  same 10 candidates cannot change HR@10; a wider LLM-only pool alone gives +0.0030 (CI includes 0); reranking the 50 pool with SASRec gives up to
  +0.0142 (alpha=0.7). D3 minus rerank-50 ("search") is negative: -0.0056 [-0.0098; -0.0016] at 0.9, -0.0070 [-0.0116; -0.0026] at 0.7, -0.0026
  [-0.0074; +0.0018] at 0.5, -0.0042 [-0.0088; +0.0006] at 0.3 (NDCG@10 similar, significantly negative at 0.9, 0.7, 0.3). D3 - rerank-10 is positive
  (= the total), so steering the 10-beam search does find candidates that reordering 10 cannot, but reranking a 50-beam pool finds more.
  Not matched on beam width: D3 here has 10 beams, the rerank pool 50; the equal-width comparison (D3 with 50 beams, alpha=0.7) is in "E6 D3 with 50 beams" below.
- Where D3's new hits come from (vs RLN-10): alpha=0.7: 82 gained / 46 lost, 77 of the 82 are in the LLM's own 50-pool (94%), 60 are in SASRec's top-10, only
  5 outside the pool; alpha=0.5: 121 gained / 77 lost, 106 in the pool; alpha=0.3: 154 gained / 116 lost, 121 in the pool, 33 outside.
- Diversity (our metrics): D3 does NOT make lists more diverse: within-list BLEU 0.166 (RLN-10) vs 0.166 / 0.166 / 0.163 / 0.157, 5-token-prefix entropy
  2.07 vs 2.06-2.08, category entropy falls 0.77 -> 0.69-0.75, catalogue coverage falls 0.334 -> 0.30-0.32, repeats of history titles rise 0.103 -> 0.11-0.13,
  mean popularity slightly up. The wider LLM pool raises diversity a little (BLEU 0.141, 7.2 distinct first tokens) with +0.003 HR@10;
  the rerank of the 50 beams moves toward more diverse lists in BLEU (0.128-0.139) but not in category entropy (0.66-0.71, below RLN-10's 0.77), see Figure 2 and the table in "E6 diversity measures in detail".
- Oracle: HR@10 of the union of the RLN-10 list and SASRec's own top-10 is 0.1398 (RLN-10 0.1024; SASRec alone, ranked over all titles, 0.1054); 340 rows
  hit by both, 172 by the LLM only, 187 by SASRec only, 4301 by neither; the two top-10 lists share 3.1 titles on average. D3 closes 9-24% of the gap
  between RLN-10 and the oracle, rerank-50 24-38%.
- Reading on valid (exploration only; the test check is in "E6 test confirmation", the final statement and the open items in "E6 conclusion" at the end of E6): the gain behaves like ensembling of an
  informative signal, not like diversification. (i) Lists do not become more diverse (what forced diversity does to accuracy is the separate experiment E7). (ii) The same mixed score applied post hoc to a
  wider LLM list does as well or better than D3's 10-beam steering. (iii) A second signal that is not about this user (another user's SASRec, popularity) gives nothing at a small weight and hurts at a larger
  one, and a weaker SASRec (BCE) gives less than half of the gain at its best alpha (+0.0044 vs +0.0112 on the fine grid): the gain needs user-specific information and grows with the assistant's quality
  (post-hoc rerank only, see the controls subsection and Figure 3).
- Slices (descriptive, fixed variables, D3 alpha=0.7 / 0.5 and rerank-50 alpha=0.7; terciles are lowest / middle / highest): no gain where the target is a
  tail item (dHR@10 -0.0025 [-0.0057; +0.0006] at 0.7), +0.011 / +0.0125 in the middle / head terciles (rerank-50 +0.030 for head); the gain is not
  concentrated on homogeneous RLN lists: lists in the most homogeneous BLEU tercile gain +0.0012 [-0.0060; +0.0084] (rerank-50 +0.0060 [-0.0030; +0.0150])
  vs +0.0108 / +0.0096 in the two more diverse terciles; it is positive for every history-length tercile and largest where the LLM's top-1 sequence
  score is highest (confounded with title length). Rows where SASRec itself ranks the target in its top-10 (527 of 5000) gain +0.108 (0.7) / +0.165 (0.5)
  and the other 4473 lose -0.005 / -0.010: this slice conditions on an outcome, it only shows that gains and losses follow where SASRec is right.
- Reports (small csv, committed): `DecodingMatters/reports/e6_games_ce_{accuracy,decomposition,diversity,hits,oracle,slices,controls}.csv` (+ `e6_games_ce_controls.txt`), `fusion_games_{ce,bce}_pool{10,50}.{csv,npz}`;
  test confirmation: `reports/e6_games_test_ce_*.csv`, `fusion_games_test_{ce,bce}_pool{10,50}.{csv,npz}`, `e6_games_test_ce_controls.{csv,txt}`;
  figures `reports/figures/e6_games_{alpha_curves,hr_vs_diversity,controls_bce,valid_vs_test}.png` (`code/plot_e6.py`).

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

![HR@10 against list diversity for D3 and rerank of 50 beams](DecodingMatters/reports/figures/e6_games_hr_vs_diversity.png)

Figure 2. HR@10 against two diversity measures of the top-10 list (labels = alpha; the x axis of the left panel is reversed so that more diverse is to the right in both panels). Games, valid, 5000 rows,
CE-SASRec, no uncertainty bars (diversity values are means over rows; the HR@10 SE is ~0.004). D3 gains accuracy while BLEU barely moves (0.166 -> 0.157 at alpha=0.3) and category entropy
falls; the rerank of 50 beams moves right in BLEU and left in category entropy: accuracy rises without a consistent increase of diversity.
- Side result (Games TEST, the 5000 E5 rows, no assistant anywhere): removing length normalisation ALONE changes the lists a lot: baseline (length-normalised) -> RLN-only:
  BLEU 0.250 -> 0.165, prefix entropy 1.72 -> 2.07, distinct first tokens 5.0 -> 6.15, category entropy 0.76 -> 0.78, history repeats 0.079 -> 0.097, coverage 0.330 -> 0.351.
  So a diversity "gain" measured against the default decoding can come from RLN, not from the assistant; against RLN-only the assistant adds none (table above).
  The assistant WITH length normalisation (the paper's "-RLN" ablation cell; the paper's Fig. 2 "+TFA" may be this variant) is E8: on valid it does not diversify the length-normalised lists either,
  so the diversity change of the default-vs-D3 comparison comes from RLN, not from the assistant (E8, diversity paragraph).

#### E6 post-hoc controls and BCE-SASRec (rerank of the 50-beam pool, no new LLM runs; added 2026-10-12)
Question: is the assistant's gain a combination of the LLM with information about THIS user, or would any second distribution do? The alternative explanation: a second signal
of any kind (e.g. a global popularity prior that corrects the LLM's own bias towards certain titles) would change the order or the candidates and help without knowing the user,
which would be a decoding effect rather than an ensemble of two informative models. Test: same mixed score and same 50 LLM candidates, but the second signal is replaced by
(a) the SASRec distribution of another user (rows of the sample shuffled, no row keeps its own: same sharpness and popularity profile, wrong user), (b) global popularity
(train counts + 1, summed over items sharing a title); `code/control_rerank.py`, output `reports/e6_games_ce_controls.{txt,csv}`. Games, valid, 5000 rows, CE-SASRec for the real signal;
dHR@10 vs the LLM order of the same pool (HR@10 0.1054), paired bootstrap 95% CI. Context: the 10 globally most popular titles alone give HR@10 0.0194.

| second signal | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|
| SASRec of this user (CE) | +0.0060 [+0.0034; +0.0088] | +0.0112 [+0.0072; +0.0156] | +0.0084 [+0.0032; +0.0136] | +0.0088 [+0.0028; +0.0146] |
| SASRec of another user | +0.0006 [-0.0020; +0.0032] | -0.0076 [-0.0128; -0.0026] | -0.0220 [-0.0290; -0.0154] | -0.0392 [-0.0474; -0.0316] |
| popularity | -0.0004 [-0.0026; +0.0018] | -0.0024 [-0.0062; +0.0014] | -0.0140 [-0.0196; -0.0086] | -0.0312 [-0.0386; -0.0242] |

Reading: a signal that is not about this user adds nothing at a small weight and hurts as its weight grows; the gain needs the user-specific information of SASRec. This holds
for reranking a wide LLM pool; D3 steering with a control signal was not run. 4 of 250000 pool entries are unfinished hypotheses (64-token limit, not catalogue titles); they never rank first.

BCE-SASRec instead of CE (the paper's loss; same pools, `code/late_fusion.py`, `reports/fusion_games_bce_pool{10,50}.csv`): SASRec alone on Games valid HR@10 0.0689 (CE 0.1012), test 0.0526 (CE 0.0823).
Pool 50, dHR@10 vs the LLM order (simple paired SE): alpha=0.9 +0.0026 (0.0013), 0.7 +0.0038 (0.0022), 0.5 -0.0042 (0.0029), 0.3 -0.0124 (0.0034), 0.0 -0.0242 (0.0040); best HR@10 over these four alphas 0.1092
(CE 0.1166; fine grid: BCE 0.1098 at alpha 0.75). Pool 10: NDCG@10 never above the LLM order (0.0638 at alpha=0.9 vs 0.0639). The gain grows with the quality of the assistant (CE >> BCE).

![Controls and CE vs BCE](DecodingMatters/reports/figures/e6_games_controls_bce.png)

Figure 3. Rerank of the 50 LLM beams, dHR@10 against the LLM order of the same 50 beams. (a) The real SASRec of the user against a second signal that is not about this user (bars: paired-bootstrap
95% CI); (b) CE- against BCE-SASRec on a fine alpha grid (bands: +-1.96 paired SE of the difference). Games, valid, 5000 rows. Only the real, user-specific, good-quality signal gives a gain at every
weight; the others add nothing at alpha=0.9 and lose as their weight grows. BCE's best point on the fine grid (alpha 0.75, +0.0044, SE 0.0020) is 40% of CE's (alpha 0.7, +0.0112, SE 0.0022), and BCE loses below alpha 0.6.

#### E6 test confirmation (the pre-declared alpha grid on the 5000 test rows of E5; 2026-10-12)
Why: SASRec's configuration and early-stopping epoch were chosen on valid (its HR@10 is 0.1012 on valid and 0.0823 on test), so the valid effect can be optimistic. Setup: the same four alphas
(0.9 / 0.7 / 0.5 / 0.3), CE-SASRec, `--length_penalty 0.0`, 10 beams; RLN-10 on these rows is the E5 run; new runs: RLN-50 and D3 at four alphas; rerank (CE and BCE), controls, oracle, slices and
diversity as on valid. Test was used once for this grid; no alpha was selected and nothing was changed after seeing the numbers. Outputs: `reports/e6_games_test_ce_*.csv`,
`reports/fusion_games_test_{ce,bce}_pool{10,50}.{csv,npz}`, `reports/e6_games_test_ce_controls.{csv,txt}`; the same scripts with `--split test`. HR@10 of RLN-10 is 0.0856 (valid 0.1024), RLN-50
top-10 0.0878, SASRec alone ranked over all titles 0.0854 (valid 0.1054), oracle union of the RLN-10 list and SASRec's top-10 0.1184 (valid 0.1398).

dHR@10 vs RLN-10 (paired bootstrap 95% CI), valid and test:

| arm | split | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|---|
| D3 (10 beams) | valid | +0.0034 [+0.0006; +0.0062] | +0.0072 [+0.0026; +0.0114] | +0.0088 [+0.0032; +0.0144] | +0.0076 [+0.0012; +0.0140] |
| D3 (10 beams) | test | +0.0006 [-0.0018; +0.0032] | +0.0030 [-0.0012; +0.0072] | +0.0038 [-0.0014; +0.0090] | +0.0004 [-0.0058; +0.0064] |
| rerank of 50 beams | valid | +0.0090 [+0.0050; +0.0130] | +0.0142 [+0.0092; +0.0194] | +0.0114 [+0.0060; +0.0168] | +0.0118 [+0.0056; +0.0176] |
| rerank of 50 beams | test | +0.0074 [+0.0032; +0.0116] | +0.0110 [+0.0060; +0.0162] | +0.0096 [+0.0040; +0.0154] | +0.0084 [+0.0024; +0.0144] |
| search = D3 - rerank-50 | valid | -0.0056 [-0.0098; -0.0016] | -0.0070 [-0.0116; -0.0026] | -0.0026 [-0.0074; +0.0018] | -0.0042 [-0.0088; +0.0006] |
| search = D3 - rerank-50 | test | -0.0068 [-0.0110; -0.0024] | -0.0080 [-0.0124; -0.0032] | -0.0058 [-0.0106; -0.0014] | -0.0080 [-0.0126; -0.0034] |

RLN-50 top-10 minus RLN-10: valid +0.0030 [-0.0008; +0.0068], test +0.0022 [-0.0020; +0.0064]. Rerank of the same 10 beams: dHR@10 exactly 0 on both splits.
dNDCG@10 on test: D3 +0.0004 / +0.0010 / +0.0002 / -0.0032 (all CIs include 0; the last [-0.0064; +0.0000]); rerank-50 +0.0030 [+0.0013; +0.0047], +0.0040 [+0.0018; +0.0065], +0.0025 [-0.0003; +0.0054], +0.0003.

![dHR@10 as a function of alpha on valid and on test](DecodingMatters/reports/figures/e6_games_valid_vs_test.png)

Figure 4. dHR@10 vs RLN-10 as a function of alpha, valid (left, exploration) and test (right, confirmation): D3, rerank of 50 beams, rerank of 10 beams; dashed = RLN-50 top-10 without assistant
(shaded: its CI). Games, CE-SASRec, 5000 rows per split, paired-bootstrap 95% CI.

- Confirmed on test: the rerank of the 50 beams gains over RLN-10 at every alpha, with CIs above 0 (+0.0074 ... +0.0110, 71-84% of the valid size) and over the LLM order of the same pool
  (+0.0052 [+0.0024; +0.0080] at 0.9, +0.0088 [+0.0046; +0.0130] at 0.7, +0.0074 at 0.5, +0.0062 [+0.0004; +0.0120] at 0.3); the "search" term (D3 minus rerank-50) is negative at every alpha, now
  with all four CIs below 0. So the ensemble reading holds on test, and steering a 10-beam search with the mixed score is worse than reranking a 50-beam LLM pool at every alpha.
- NOT confirmed: D3's own gain over RLN-10. On test it is +0.0004 ... +0.0038 with every CI including 0 (valid: +0.0034 ... +0.0088, all above 0), about 40% of the valid size at alpha 0.7 / 0.5
  and nothing at 0.3 / 0.9 (paired SE ~0.002-0.003 per point on 5000 rows, so a true effect of +0.003 would not be detected). The valid D3 effect was probably partly optimistic (SASRec selected on valid)
  and the D3 gain over RLN-10 at 10 beams is, at best, small.
- Where the hits come from (D3 vs RLN-10, test): alpha=0.7: 65 gained / 50 lost, 58 of the 65 in the LLM's 50-pool (89%), 40 in SASRec's top-10, 7 outside the pool; alpha=0.5: 97 / 78, 84 in the pool,
  13 outside; alpha=0.3: 116 / 114, 89 in the pool, 27 outside (valid, alpha=0.7: 82 / 46, 77 in the pool).
- Diversity on test (same measures): D3 does not make lists more diverse: within-list BLEU 0.165 (RLN-10) vs 0.166 / 0.168 / 0.166 / 0.161, category entropy 0.783 -> 0.751 / 0.719 / 0.707 / 0.708,
  coverage 0.351 -> 0.338 / 0.320 / 0.315 / 0.312, history repeats 0.097 -> 0.105-0.120; rerank-50: BLEU 0.124-0.136 but category entropy 0.67-0.72, as on valid.
- Slices on test (alpha=0.7; terciles are lowest / middle / highest): head targets (highest train popularity) +0.0101 [+0.0006; +0.0196] (rerank-50 +0.0315 [+0.0190; +0.0440]), tail and middle
  -0.0006 / -0.0006 (valid: no gain for tail targets either); the most homogeneous RLN lists (highest BLEU tercile) +0.0006 [-0.0078; +0.0090], middle 0.0000, the most diverse lists
  +0.0084 [+0.0006; +0.0162]: the gain is not concentrated on homogeneous lists (valid: +0.0012 on the most homogeneous tercile). Rows where SASRec ranks the target in its top-10 (427 of 5000)
  gain +0.0913 [+0.0656; +0.1218] and the rest lose -0.0052 [-0.0090; -0.0015] (the same outcome-conditioned pattern as on valid).
- Oracle on test: 263 rows hit by both, 165 by the LLM only, 164 by SASRec only, 4408 by neither; the top-10 lists share 2.8 titles. Share of the gap (oracle - RLN-10) closed: D3 1.8% / 9.1% / 11.6% /
  1.2% (alpha 0.9 / 0.7 / 0.5 / 0.3), rerank-50 22.6% / 33.5% / 29.3% / 25.6%.
- Controls on test (rerank of the 50 beams, dHR@10 vs the LLM order of the pool, `e6_games_test_ce_controls.txt`): SASRec of this user +0.0052 / +0.0088 / +0.0074 / +0.0062 (all CIs above 0);
  SASRec of another user +0.0004 / -0.0100 / -0.0190 / -0.0340; popularity 0.0000 / -0.0012 / -0.0110 / -0.0248 (alpha 0.9 / 0.7 / 0.5 / 0.3). Same picture as on valid: a signal that is not about this user
  adds nothing at a small weight and hurts as its weight grows. BCE-SASRec on test (SASRec alone, full test, HR@10 0.0526 vs CE 0.0823, E4): rerank-50 dHR@10 vs the pool order +0.0010 / +0.0026 / -0.0002 / -0.0092
  (best on the fine grid +0.0028 at alpha 0.85, SE 0.0016, against +0.0088 for CE at 0.7): about a third of the CE gain, not distinguishable from 0.
- Reading: on test the ensemble effect (rerank of a wide LLM pool with the user-specific SASRec) is confirmed at roughly 70-85% of its valid size; D3's search inside a 10-beam beam is worse than reranking a
  50-beam pool (negative at every alpha; at 50 beams the difference vanishes on valid and test, see "E6 D3 with 50 beams"), and D3's own 10-beam gain over RLN-10 is not established (point estimates +0.003 to +0.004 at alpha 0.7 / 0.5,
  CIs include 0). Caveats: one dataset, one SASRec seed, 5000 test rows (not the full test), the grid is the only one run on test.

#### E6 D3 with 50 beams: search at equal width (alpha=0.7; valid 2026-10-12, test 2026-10-13)
Question left open above: D3 with 10 beams loses to the rerank of a 50-beam LLM pool ("search" < 0), but the two differ in beam width. Run: D3 with CE-SASRec, alpha=0.7, `--num_beams 50`, `--length_penalty 0.0`
(driver `e6_d3_b50.sh`, tag `d3_ce_a0.7_b50_t1.0`), Games, valid, the same 5000 rows; its first 10 of 50 (sorted by the mixed score) are compared with the top 10 of the rerank of the LLM's own 50 beams
(`fuse50`, same mixed score, same width) and with RLN-50 top-10. Analysis: `code/analyze_e6.py` (arm "D3-50"; decomposition columns "equal width"), outputs `reports/e6_games_ce_*.csv`.

| arm (valid, 5000 rows) | HR@10 | NDCG@10 | dHR@10 vs RLN-10 | dNDCG@10 vs RLN-10 |
|---|---|---|---|---|
| RLN-10 | 0.1024 | 0.0639 | | |
| RLN-50 top-10 | 0.1054 | 0.0650 | +0.0030 [-0.0008; +0.0068] | +0.0011 [-0.0002; +0.0024] |
| D3, 10 beams, alpha=0.7 | 0.1096 | 0.0678 | +0.0072 [+0.0026; +0.0114] | +0.0039 [+0.0015; +0.0061] |
| rerank of the LLM's 50 beams, alpha=0.7 | 0.1166 | 0.0701 | +0.0142 [+0.0092; +0.0194] | +0.0062 [+0.0039; +0.0086] |
| **D3, 50 beams, alpha=0.7** (top 10 of 50) | **0.1168** | **0.0702** | +0.0144 [+0.0094; +0.0196] | +0.0063 [+0.0039; +0.0087] |

Paired differences at equal width: D3-50 minus rerank-50: dHR@10 **+0.0002 [-0.0004; +0.0010]**, dNDCG@10 +0.0001 [-0.0002; +0.0004]; D3-50 minus RLN-50 top-10 (assistant effect at equal width): +0.0114 [+0.0072; +0.0158] /
+0.0051 [+0.0029; +0.0073]; D3-50 minus D3-10 (what the wider beam gives D3): +0.0072 [+0.0028; +0.0120].

- Top-10 lists: 98.5% of the titles in D3-50's top 10 are among the LLM's own 50 beams (D3-10: 96.4%); hits vs RLN-10: 121 gained / 49 lost, 119 of the 121 gained hits are in the LLM's 50-pool, only 2 outside
  (88 are in SASRec's own top-10); the oracle gap closed is 38.5% (rerank-50 38.0%); diversity of the D3-50 lists equals that of the rerank (BLEU 0.134 vs 0.135, category entropy 0.675 vs 0.675, coverage
  0.322 vs 0.320, history repeats 0.129 vs 0.127; RLN-10: 0.166 / 0.772 / 0.334 / 0.103).
- Deeper ranks (HR@k of the whole 50-list): HR@20 0.1548 vs 0.1438 (RLN-50), dHR +0.0110 [+0.0060; +0.0156]; HR@50 0.2300 vs 0.2146, dHR +0.0154 [+0.0098; +0.0210]; 79% of D3-50's 50 titles are among the LLM's
  50 beams, so the assistant does bring in new candidates, but they sit beyond the top 10 and do not change HR@10.
- Test (the 5000 E5 test rows, same run, same analysis; RLN-10 HR@10 0.0856, NDCG@10 0.0532): D3-50 HR@10 0.0960, NDCG@10 0.0570 (dHR@10 vs RLN-10 +0.0104 [+0.0054; +0.0156], dNDCG@10 +0.0038 [+0.0015; +0.0062]);
  rerank-50 0.0966 / 0.0572; RLN-50 top-10 0.0878 / 0.0543; D3-10 0.0886 / 0.0542. Equal width: D3-50 minus rerank-50 dHR@10 **-0.0006 [-0.0014; +0.0000]**, dNDCG@10 -0.0003 [-0.0005; -0.0000]; D3-50 minus RLN-50 top-10
  +0.0082 [+0.0038; +0.0126] / +0.0026 [+0.0006; +0.0046]; D3-50 minus D3-10 +0.0074 [+0.0028; +0.0118]. 98.1% of D3-50's top-10 titles are among the LLM's 50 beams; hits vs RLN-10: 108 gained / 56 lost, all 108
  gained hits are in the LLM's 50-pool (0 outside); oracle gap closed 31.7% (rerank-50 33.5%); diversity as the rerank (BLEU 0.132 vs 0.131, category entropy 0.690 vs 0.687, coverage 0.338 vs 0.335). Deeper ranks: HR@20 0.1352 vs 0.1252
  (RLN-50), +0.0100 [+0.0054; +0.0148]; HR@50 0.2016 vs 0.1900, +0.0116 [+0.0062; +0.0168]; 78% of D3-50's 50 titles are among the LLM's 50 beams.
- Reading (valid and test, alpha=0.7): at equal width, mixing the assistant into the beam search gives the same top-10 as reranking the LLM's wide pool with the same score (valid dHR@10 +0.0002 [-0.0004; +0.0010], test -0.0006
  [-0.0014; +0.0000]; NDCG@10 differences <= 0.0003), so the negative "search" effect of the 10-beam D3 is a beam-width effect: a wider beam recovers it (+0.0072 / +0.0074 over D3-10) and nothing beyond the ensemble remains in the
  top 10. The assistant steers the deeper ranks (HR@50 +0.015 valid, +0.012 test) but not the top 10.
  Caveats: one alpha (0.7, chosen because the rerank-50 maximum is there on both splits: the point with the most room for a difference), CE, one SASRec seed, 5000 rows per split; 50 beams are about five times as wide as the
  paper's 10 (the paper states no beam width).

- **E6 conclusion (Games, CE-SASRec, one seed; valid exploration, test confirmation).** The assistant's gain over RLN-only decoding is an ensemble effect: SASRec's user-specific signal reorders the LLM's wide candidate list
  (rerank of 50 beams: dHR@10 +0.0074 ... +0.0142 over RLN-10, CIs above 0 on valid and test). Mixing it into the beam search adds nothing at equal width (D3 with 50 beams = rerank of 50 beams, differences <= 0.0006), is worse at
  10 beams (the narrow beam prunes candidates the wide pool keeps; its own gain over RLN-10 is +0.0072 on valid and not significant, +0.0030, on test), does not make lists more diverse (BLEU, prefix and category entropy, coverage
  unchanged or worse), gets nothing from a non-personal signal in place of the real one (another user's SASRec and popularity give 0 or lose), and grows with SASRec quality (CE vs BCE). Open: other datasets; SASRec seeds;
  D3 with 50 beams at other alphas; D3 steering (not only rerank) with BCE-SASRec or with a control signal; the exact best-of-all-titles ceiling of the mixed score; the full test split. The assistant under length
  normalisation is E8.

## E7. Diverse beam search: what does forced diversity do to accuracy? (valid, seven configurations; two run 2026-10-09, five 2026-10-13)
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
- Runs: G in {2, 5, 10} groups x lambda (the two G=10 runs with lambda 1 and 2 are the pilots of 2026-10-09): `e7_dbs.sh` (tag `dbs_g<groups>_l<lambda>`), analysis `code/analyze_e7_e8.py`
  (`reports/e7_games_ce_{accuracy,diversity}.csv`), figure `code/plot_e7_e8.py`. dHR@10 / dNDCG@10 vs RLN-10 (paired bootstrap 95% CI) and the diversity measures of E6 ("E6 diversity measures in detail"; `distinct` < 10 means
  duplicate titles in the list):

| config (groups x beams per group) | HR@10 | NDCG@10 | dHR@10 vs RLN-10 | dNDCG@10 vs RLN-10 | bleu | prefix_entropy | first_tokens | distinct | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RLN-10 (reference, no groups) | 0.1024 | 0.0639 | | | 0.166 | 2.068 | 6.24 | 10.00 | 0.772 | 0.103 | 0.334 |
| G=2 (2x5), lambda=0.5 | 0.0878 | 0.0422 | -0.0146 [-0.0190; -0.0104] | -0.0217 [-0.0249; -0.0184] | 0.186 | 1.885 | 5.22 | 9.26 | 0.844 | 0.097 | 0.330 |
| G=2 (2x5), lambda=1.0 | 0.0886 | 0.0520 | -0.0138 [-0.0186; -0.0090] | -0.0119 [-0.0146; -0.0094] | 0.142 | 2.016 | 6.03 | 9.95 | 0.923 | 0.084 | 0.358 |
| G=5 (5x2), lambda=0.5 | 0.0816 | 0.0375 | -0.0208 [-0.0268; -0.0154] | -0.0264 [-0.0303; -0.0225] | 0.147 | 1.964 | 5.59 | 9.14 | 0.872 | 0.095 | 0.314 |
| G=5 (5x2), lambda=1.0 | 0.0772 | 0.0440 | -0.0252 [-0.0314; -0.0192] | -0.0199 [-0.0238; -0.0162] | 0.105 | 2.097 | 6.43 | 9.86 | 0.973 | 0.072 | 0.307 |
| G=10 (10x1), lambda=0.5 | 0.0838 | 0.0324 | -0.0186 [-0.0240; -0.0134] | -0.0315 [-0.0357; -0.0276] | 0.160 | 1.948 | 6.11 | 8.28 | 0.813 | 0.112 | 0.270 |
| G=10 (10x1), lambda=1.0 | 0.0846 | 0.0378 | -0.0178 [-0.0240; -0.0118] | -0.0261 [-0.0303; -0.0221] | 0.088 | 2.201 | 8.22 | 9.58 | 0.950 | 0.086 | 0.285 |
| G=10 (10x1), lambda=2.0 | 0.0740 | 0.0400 | -0.0284 [-0.0352; -0.0218] | -0.0239 [-0.0281; -0.0197] | 0.055 | 2.286 | 9.64 | 9.94 | 1.069 | 0.063 | 0.282 |

![HR@10 against list diversity: diverse beam search, D3 and rerank](DecodingMatters/reports/figures/e7_games_dbs_hr_vs_diversity.png)

Figure 5. HR@10 against two diversity measures for the seven diverse-beam-search configurations (purple; bars = paired-bootstrap 95% CI of the difference to RLN-10, drawn around RLN-10's HR@10 + difference), with the
E6 curves for D3 (10 beams) and the rerank of 50 beams (alpha 0.9 ... 0.3) and the two RLN references. Games, valid, 5000 rows; the left x axis is reversed so that to the right is more diverse in both panels.

- Result: **no configuration gains accuracy**: dHR@10 is -0.0138 ... -0.0284 and dNDCG@10 -0.0119 ... -0.0315, all CIs below 0. HR@5 falls much more than HR@10 (G=10, lambda=0.5: 0.0292 vs 0.0762) because the titles are
  ordered across groups by the penalised score, so the LLM's best title is no longer ranked first.
- Where the lists really become more diverse (G=2 lambda=1, G=5 lambda=1, G=10 lambda>=1: BLEU 0.142 / 0.105 / 0.088 / 0.055, category entropy 0.92 ... 1.07) accuracy falls by 0.014 ... 0.028. At the mild settings the measures do
  not improve consistently (G=2 lambda=0.5: BLEU 0.186 and prefix entropy 1.885 are WORSE than RLN-10's 0.166 / 2.068, 5.2 first tokens vs 6.2, 0.74 duplicate titles per list) yet accuracy still falls by 0.0146: that loss is not the price of
  diversity but of the group structure (each group searches with 5 beams instead of 10, duplicates waste slots, the penalised order). A pure beam-width control (G=2, lambda=0: two identical 5-beam groups) was not run, so how much of the loss at other
  settings is width and how much is diversity is not separated.
- Against the assistant (E6, Figure 5): D3 and the rerank raise HR@10 by +0.007 ... +0.014 without raising diversity (BLEU 0.157-0.166 / 0.128-0.139 vs 0.166; category entropy falls), diverse beam search raises diversity and lowers
  HR@10 by 0.014 ... 0.028; no DBS point reaches even RLN-10. Diversity per se is not what helps accuracy, and forced diversity does not substitute for the assistant here.
- Caveats: one dataset, valid only (no test run), RLN-decoded LLM without assistant; only the Hamming penalty of HF's group beam search (other diversity objectives, e.g. MMR over a wide pool, not tried); the cross-group order by penalised score
  hurts HR@5/NDCG more than HR@10.

## E8. Assistant with length normalisation: the missing cell of the 2x2 (stage 1 done on valid, 2026-10-13; stage 2 undecided)
- Question: E5/E6 showed that removing length normalisation (RLN) alone changes the lists and the accuracy a lot (Games test: BLEU 0.250 -> 0.165), and E6 measured the assistant only on top of RLN. The
  paper's ablation has the cell "assistant without RLN" ("assistant only", Games 0.0659 vs baseline 0.0610, RLN only 0.0732, D3 0.0767). Here we run our own SASRec in that cell: does the assistant change
  accuracy and diversity when the default (length-normalised) decoding is kept, and is its effect independent of RLN (interaction)?
- Mechanism: `--length_penalty 1.0` makes beam search rank a finished title by (cumulative mixed score)/(#tokens). SASRec itself has no length: its item probability is spread over the title tokens by the trie
  and the whole cumulative mixed sum is divided, so the assistant's part is diluted for long titles.
- Stage 1 (run 2026-10-13; valid, the same 5000 rows as E6, 10 beams, CE-SASRec, temperature 1.0): length-normalised baseline without assistant (tag `ln`) and D3 with length normalisation at alpha 0.9 / 0.7 / 0.5 / 0.3
  (tags `d3ln_ce_a<alpha>_t1.0`), `e8_ln.sh`. Analysis: the 2x2 table of HR/NDCG@10 with paired bootstrap CIs (assistant effect under LN vs under RLN, RLN effect with and without assistant), diversity
  measures per cell. Stage 2 (decided after stage 1): LN with 50 beams and D3-LN with 50 beams at alpha=0.7, to ask whether search differs from rerank when length normalisation is on (needs the rerank
  to divide the mixed score by the title length). Test only after valid.

Results of stage 1 (Games, valid, 5000 rows, CE-SASRec, 10 beams, one seed; paired bootstrap 95% CI). Code `code/analyze_e7_e8.py`, outputs `reports/e8_games_ce_{accuracy,effects,diversity}.csv`, figure `code/plot_e7_e8.py`.

The 2x2 (HR@10 / NDCG@10; D3 rows are the E6 runs):

| decoding | no assistant | assistant alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|---|
| length normalisation (default) | 0.0882 / 0.0542 | 0.0880 / 0.0548 | 0.0902 / 0.0550 | 0.0936 / 0.0561 | 0.0948 / 0.0550 |
| RLN (`--length_penalty 0.0`) | 0.1024 / 0.0639 | 0.1058 / 0.0659 | 0.1096 / 0.0678 | 0.1112 / 0.0682 | 0.1100 / 0.0647 |

Effects on HR@10 (NDCG@10 in the last row of each block where useful):

| effect | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|
| RLN without assistant (RLN-10 - LN-10) | +0.0142 [+0.0102; +0.0186] (NDCG@10 +0.0097 [+0.0067; +0.0128]) | same | same | same |
| assistant under length normalisation (D3-LN - LN-10) | -0.0002 [-0.0024; +0.0020] | +0.0020 [-0.0018; +0.0056] | +0.0054 [+0.0002; +0.0104] | +0.0066 [+0.0006; +0.0126] |
| assistant under RLN (D3 - RLN-10) | +0.0034 [+0.0006; +0.0062] | +0.0072 [+0.0026; +0.0114] | +0.0088 [+0.0032; +0.0144] | +0.0076 [+0.0012; +0.0140] |
| interaction (assistant effect under RLN minus under LN) | +0.0036 [+0.0010; +0.0060] | +0.0052 [+0.0016; +0.0090] | +0.0034 [-0.0012; +0.0076] | +0.0010 [-0.0038; +0.0054] |
| RLN with assistant (D3 - D3-LN) | +0.0178 [+0.0134; +0.0222] | +0.0194 [+0.0150; +0.0238] | +0.0176 [+0.0132; +0.0222] | +0.0152 [+0.0110; +0.0192] |

NDCG@10 of the assistant under length normalisation: +0.0006 / +0.0008 / +0.0019 / +0.0008 (all CIs include 0).

![The assistant under length normalisation and under RLN](DecodingMatters/reports/figures/e8_games_ln_vs_rln.png)

Figure 6. Left: effect of the assistant on HR@10 (assistant on minus off, same decoding) as a function of alpha under length normalisation and under RLN (bars = paired-bootstrap 95% CI). Right: list homogeneity (within-list BLEU)
against alpha in both regimes, dashed = no assistant. Games, valid, 5000 rows, CE-SASRec.

Diversity (same measures as E6): length-normalised lists are far more homogeneous than RLN lists, and the assistant does not change that. LN-10: BLEU 0.250, prefix entropy 1.720, first tokens 5.03, category entropy 0.741, history repeats 0.086,
coverage 0.317; D3-LN (alpha 0.9 / 0.7 / 0.5 / 0.3): BLEU 0.254 / 0.259 / 0.256 / 0.247, prefix entropy 1.704 / 1.689 / 1.697 / 1.726, first tokens 5.02 / 5.05 / 5.13 / 5.32, category entropy 0.714 / 0.678 / 0.666 / 0.669, coverage
0.304 / 0.288 / 0.283 / 0.279, history repeats 0.092 / 0.102 / 0.107 / 0.107. RLN-10 for comparison: 0.166 / 2.068 / 6.24 / 0.772 / 0.103 / 0.334.

- Reading (valid): removing length normalisation is the large effect (+0.0142 HR@10 alone, +0.015 ... +0.019 with the assistant); the assistant is the smaller one. Under length normalisation it helps only at a large weight (alpha 0.5, 0.3:
  +0.0054, +0.0066 with CIs just above 0; none in NDCG@10; nothing at alpha 0.9, 0.7), under RLN it helps at every alpha (+0.0034 ... +0.0088). The assistant's effect is larger under RLN at alpha 0.9 and 0.7 (interaction +0.0036, +0.0052, CIs above
  0) and indistinguishable at 0.5 and 0.3; the two effects are roughly additive (D3 at alpha 0.5 vs the length-normalised baseline +0.0230 [+0.0168; +0.0292] = RLN +0.0142 + assistant +0.0088). The same ordering and rough additivity appear in
  the paper's Games cells (baseline 0.0610, assistant only 0.0659, RLN only 0.0732, D3 0.0767; our SASRec is stronger and the paper's are test numbers, so the comparison is indicative only).
- The assistant does not diversify under length normalisation either (BLEU 0.250 -> 0.247 ... 0.259, prefix entropy 1.72 -> 1.69 ... 1.73, category entropy and coverage fall, history repeats rise). The large diversity change comes from RLN
  (BLEU 0.250 -> 0.166, prefix entropy 1.72 -> 2.07, first tokens 5.0 -> 6.2). So a diversity gain of D3 measured against the default decoding is attributable to RLN, not to the assistant (our SASRec on Games; the paper's diversity formulas are unknown).
- Caveats: valid only, one dataset, one SASRec seed, 10 beams; the ranking-vs-search decomposition under length normalisation (stage 2: LN with 50 beams, D3-LN with 50 beams, rerank dividing by the title length) was not run, so whether the beam
  search matters more when length normalisation prunes candidates is open; test not run.
