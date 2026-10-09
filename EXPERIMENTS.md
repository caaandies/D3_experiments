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
  (nested seed-0 samples, can be extended), 10 beams in the main arms. Design and rationale: the approved plan (kept in the session plan file),
  summarised here.
- Facts verified in the pilot (24-500 Games valid rows): the D3 score of a finished title equals alpha*(LLM-only score) + (1-alpha)*log p_SASRec(title)
  (max error 1.3e-6 over 152 pairs at alpha=0.5, 1.1e-6 over 5000 pairs at alpha=0 where it is exactly log p_SASRec); alpha=1 with a logits file
  equals RLN-only; D3 at alpha=0 recovers SASRec's own ranking (HR@10 0.090 vs 0.092 on 500 rows; the gap is the 10-beam approximation); the
  evaluate.py refactor (mmap + rows before softmax + num_beams) and the group-beam-search changes leave the regular outputs identical.
  Consequence: D3 and late fusion (rerank of the LLM-only pool) use the same score and differ only in which candidates survive beam pruning.
  Reordering the same 10 candidates cannot change HR@10, so a 50-beam LLM-only pool is needed for the HR@10 split.
- Speed (measured): plain 10-beam run on 5000 rows 8.5-10 min (24 or 12 shards; 24 shards are only ~15% faster, the GPUs are the limit);
  D3 alpha=0 ran at ~1.9 s/row/shard (8 shards) vs ~1.5 s for plain.
- Code: `code/{late_fusion,analyze_e6,diversity,check_identity,d3_utils}.py`, `e6_stage1.sh`, `e6_stage2.sh`; diverse beam search needs
  `LogitProcesser.py` to count steps per group (done, tested on 24 rows: 10 catalogue titles per row; with lambda=1 some lists contain
  duplicates, 6 of 24 rows).
- Results: stage 1 (RLN-only 10 / 50 beams) and the free late-fusion curve first, then D3 points and diverse beam search; see below once done.

