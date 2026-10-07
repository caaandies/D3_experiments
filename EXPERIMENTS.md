# Experiment log

Newest last. These entries were written by hand before the `results.jsonl` logging existed; each names its source files.
Metrics: HR/NDCG@K; LLM runs use 10 beams, SASRec is full ranking over all items. Sports = Sports_and_Outdoors.

## E1. Baseline reproduction, Sports (2026-10-07)
- Setup: data from `prepare_data.sh`; released checkpoint `BIGRec_Sports_and_Outdoors_0.5B`; `evaluate.sh` on the full test
  (22,685 rows, 12 shards on GPUs 0-3, ~66 min).
- Result: HR@5 0.1019, HR@10 0.1167, NDCG@5 0.0905, NDCG@10 0.0953.
- Reference: paper BIGRec (Qwen1.5-1.8B) HR@10 0.1171, NDCG@10 0.0975; README (0.5B) HR@10 0.120, NDCG@10 0.099.
- Conclusion: reproduces to within noise (HR@10 SE ~0.002). Source: `output_dir/Sports_and_Outdoors/final_result_test_base.json`.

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

## E4. Orchestration vs diversity (planned, not started)
- Question: is D3's gain from diverse/debiased decoding, or from mixing in a second model (SASRec)?
- Arms: A LLM baseline; B RLN only (`length_penalty 0`, alpha=1); C D3 + SASRec; D D3 + SASRec scores of another user (rows of the
  logits file permuted: same marginals, no personalization); E D3 + popularity assistant; H SASRec alone (= E2); optional G
  item-level late fusion of LLM and SASRec scores. Assistant effects are read against B, not A. Each arm gets its own alpha,
  tuned on a valid subset with the same budget.
- Metrics: HR/NDCG@5,10 with paired bootstrap over rows; the paper's within-list homogeneity measures plus coverage/Gini;
  share of D3 hits that SASRec already ranks top-10.
- Missing: D/E logits files, diversity and bootstrap scripts, `results.jsonl` logging, the first B/C alpha sweep (also the
  reproduction check of the paper's gain: Sports HR@10 0.1171 -> 0.1215).
- Open: category. Sports is low-powered (paper effect +0.0044 HR@10, paired SE ~0.002); Games (+26%) and CDs (+14%) are better
  (Games: 0.57 GB data + 1.98 GB checkpoint, ~half a day of preparation).
- Cost estimate on Sports: alpha sweep ~10 min per value on 3000 valid rows; a full test run ~66 min.
