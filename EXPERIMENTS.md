# Experiment log

Entries are grouped into four blocks. **S** reproduces the paper (EMNLP 2024, arXiv 2406.14900) and the authors' repository.
**C** checks our own pipeline; these checks are not in the paper. **M** (decoding fusion vs late fusion) and **H** (diversity
of decoding variants) are our own questions. Every entry asks one question and draws a conclusion about that question only.
Broader questions are listed, without verdicts, under "Open questions" at the end. The log before this restructure
(entries E1-E8) is in git commit `5bc4999`; the table below maps the old entries to the new ones.

Entry template: Question / Why / Comparison (each pair differs in exactly one component) / Setup / Result / Conclusion /
Caveats and not done / Source. Compute facts (run times, memory) live in `DecodingMatters/CLAUDE.md`, not here.

## Status (2026-10-17)
| Entry | Question | Data | Status |
|---|---|---|---|
| S1 | our data match the paper | six datasets | done |
| S2 | the paper's SASRec (BCE) | six datasets, test | done |
| S3 | released LLM checkpoints vs the README | five datasets, 5000 test rows; Sports full test | done; Toys unresolved |
| S4 | the paper's ablation (Table 2): RLN and the assistant | Games, valid; test without DF-LN | valid done; test incomplete |
| S5 | the paper's diversity claim for the assistant (Fig. 2) | Games, valid | valid only |
| C1 | memorisation / leak probe of the LLM | Sports (loss); five datasets (train rows) | done |
| C2 | our D3 implementation | Games, 24-500 valid rows | done |
| C3 | our assistant: CE-SASRec | six datasets, test | done |
| M1 | late fusion of the LLM's own list | Games, valid + test | done |
| M2 | decoding fusion vs late fusion at equal width | Games, valid + test | done; width 50 only at alpha 0.7 |
| M3 | how complementary the LLM's and SASRec's top-10 lists are | Games, valid + test | done |
| H1 | removing length normalisation and list diversity | Games, valid + test | done |
| H2 | the assistant and list diversity under RLN | Games, valid + test | done |
| H3 | diverse beam search | Games, valid | valid only; beam-width control not run |
| H4 | MMR over the LLM pool | - | not run |

| Old entry | New place |
|---|---|
| E1 baseline reproduction, Sports | S3 |
| E2 SASRec CE vs BCE, Sports | S2 (BCE), C3 (CE) |
| E3 memorisation / leak probe | C1 |
| E4 SASRec on six datasets | S2 (BCE column), C3 (CE column) |
| E5 released checkpoints vs README | S3; its train-row column -> C1 |
| E6 pilot facts | C2 |
| E6 terms and notation, diversity measures | Terms and notation |
| E6 test confirmation | split up: each entry carries its own test numbers (S4, M1-M3, H2) |
| E6 D3 alpha grid (accuracy) | S4 (D3 row), M2 |
| E6 late fusion, pools 10 and 50 | M1 |
| E6 D3 with 50 beams | M2 |
| E6 oracle | M3 (without "upper bound" and gap shares) |
| E6 diversity, homogeneity slice | H2 |
| E6 side result (LN vs RLN diversity, test) | H1 |
| E6 controls (another row's SASRec, popularity), BCE late fusion | removed |
| E6 other slices, ranking/search decomposition, fine alpha table, deeper ranks, readings, conclusion | removed |
| E7 diverse beam search | H3 |
| E8 stage 1 accuracy / diversity | S4 / S5, H1 |
| E8 stage 2 plan | removed |

## Terms and notation
- **Rows and samples.** A row is one (history of <= 10 items -> next item) pair. Valid sample = a fixed random 5000 rows of
  valid (seed 0); test sample = the 5000 test rows of S3 (seed 0). Hits are matched by title: 3.5% of the Games items share
  a title, and the title trie sums their probabilities. Sports = Sports_and_Outdoors, Games = Video_Games.
- **Metrics.** HR@K / NDCG@K; `dHR@10` = paired difference of HR@10 on the same rows; `[lo; hi]` = 95% percentile bootstrap
  interval over rows (B=2000, fixed seed).
- **LLM** = released BIGRec checkpoint (Qwen2-0.5B). **SASRec** = our assistant, CE loss unless stated (C3); BCE is the
  paper's loss (S2).
- **LLM-only decoding.** **LN-10** = the default beam search with length normalisation (`--length_penalty 1.0`), 10 beams.
  **RLN-10 / RLN-50** = no length normalisation (`--length_penalty 0.0`), 10 / 50 beams. **RLN-50 top-10** = the first 10 of
  the 50 beams in the LLM's own order.
- **Mixed score** of a finished title y: `F(y) = alpha * log P_LLM(y | history) + (1 - alpha) * log p_SASRec(y)`. alpha is
  `--guidance_scale`, the weight of the LLM; alpha = 1 switches the assistant off. Not the paper's length-penalty "alpha" (Eq. 3).
- **Decoding fusion, DF-B a=x**: the assistant is mixed into every step of a B-beam search with alpha = x, as in the
  paper's D3. Without length normalisation the final score of a title is exactly F (C2). D3 = RLN + decoding fusion.
  **DF-LN-B a=x** = decoding fusion with length normalisation.
- **Late fusion, LF-B a=x**: take the B finished titles of an RLN-B run, compute F for each, keep the 10 best. The search
  is not touched. In the csv and code the labels are `fuse10` / `fuse50` (earlier text called this "rerank").
- **Paper's names (S4, S5):** Baseline = LN-10, -TFA = RLN-10, -RLN = DF-LN-10, D3 = DF-10; "+TFA" in Fig. 2 = DF-LN-10
  (our reading).
- **DBS G x lambda**: HF group beam search, 10 beams in G groups, Hamming penalty lambda (H3).
- **Diversity measures** (`code/diversity.py`; our operationalisation, the paper gives no formulas). Values are means over rows,
  without CIs.
  - `bleu`: mean pairwise smoothed BLEU-4 (add-one smoothing for n>1, no brevity penalty) between the first 5 Qwen tokens of
    the 10 titles of a list, over ordered pairs; HIGHER = more homogeneous (the paper uses BLEU of the first 5 tokens, Fig. 1).
  - `prefix_entropy`: entropy (nats) of the 5-token prefixes inside the list (max ln 10 = 2.30; lower = more homogeneous).
  - `cat_entropy`: entropy of the second-level Amazon category of the 10 items.
  - `hist_repeat`: share of recommended titles already in the history.
  - `distinct`: distinct titles in the list (< 10 = duplicates).
  - `coverage`: distinct recommended items over all rows / catalogue size.

# S. Reproduction of the paper and the authors' repository

## S1. Our data match the paper (2026-10-08)
- Question: do our six prepared datasets match the paper's (Instruments, CDs, Games, Toys, Sports, Books)?
- Why: every comparison with the paper assumes the same data.
- Result: item counts equal Table 5 exactly; rows per split are Table 5 minus 1 (the paper probably counts the csv header; not
  verified). The table with the categories, windows and row counts is in `DecodingMatters/CLAUDE.md` ("Data facts").
- Source: `DecodingMatters/prepare_data.sh`, `data/Amazon/{train,valid,test,info}`.

## S2. The paper's SASRec (BCE) on six datasets (2026-10-07, 2026-10-08)
- Question: does SASRec trained as in the paper (BCE, Sec. 6.1.4) reproduce the SASRec column of Table 1?
- Why: the paper's assistant is "simply SASRec" with BCE; this fixes its quality.
- Setup: grid lr {1e-2,1e-3,1e-4} x weight decay {0,1e-6,...,1e-2}, dropout 0.5, hidden 64, 2 blocks, 2 heads, batch 512
  (paper: 1024), patience 10, best config chosen on valid NDCG@10, one seed; all configs stopped by patience, none by the
  300-epoch limit.
- Result (test HR@10 / NDCG@10):

| Dataset | BCE (ours) | Paper SASRec |
|---|---|---|
| Instruments | 0.0875 / 0.0543 | 0.0817 / 0.0676 |
| CDs | 0.0825 / 0.0412 | 0.0824 / 0.0535 |
| Games | 0.0526 / 0.0284 | 0.0502 / 0.0290 |
| Toys | 0.0709 / 0.0382 | 0.0745 / 0.0398 |
| Sports | 0.0913 / 0.0557 | 0.0866 / 0.0725 |
| Books | 0.0205 / 0.0097 | 0.0226 / 0.0123 |

- Conclusion: our BCE-SASRec is at the paper's level in HR@10 (-9..+7%) and below it in NDCG@10 on all six (-2..-23%).
- Caveats: the paper's numbers are single runs with unknown tuning. On Sports the selected BCE config has a valid softmax
  cross-entropy of 10.75, above ln(16003) = 9.68 (3 of 18 BCE configs do, the others are 8.5-9.5): BCE scores are not
  calibrated for the softmax that `evaluate.py` applies to the assistant.
- Source: `DecodingMatters/sasrec/runs/<category>_bce_grid.json`; logits `sasrec_logits/bce/<category>_{valid,test}.npy`.

## S3. Released LLM checkpoints vs the README (2026-10-07, 2026-10-09)
- Question: do the released BIGRec checkpoints reproduce the README table, and with which decoding?
- Why: it fixes the LLM reference for everything else. The README is the only published result for these Qwen2-0.5B
  checkpoints; the paper's tables use Qwen1.5-1.8B.
- Setup: `USTCbaokq/BIGRec_<category>_0.5B` (`download_checkpoint.sh`; sha256 of the weights equals the hub's LFS hash for
  all five); the same random 5000 test rows per dataset (seed 0); LN-10 (`repro_baseline.sh`) and RLN-10 (`--length_penalty 0.0`,
  `repro_diag.sh`). Sports also LN-10 on the full test (22,685 rows). No released checkpoint for Instruments.
- Result (HR@10 / NDCG@10; SE of HR@10 ~0.004, Books 0.002, Sports 0.0046):

| Dataset | LN-10 | RLN-10 | README |
|---|---|---|---|
| CDs | 0.0816 / 0.0567 | 0.1066 / 0.0773 | 0.109 / 0.077 |
| Games | 0.0732 / 0.0445 | 0.0856 / 0.0532 | 0.085 / 0.052 |
| Toys | 0.0830 / 0.0541 | 0.0852 / 0.0595 | 0.096 / 0.053 |
| Sports | 0.1152 / 0.0957 | 0.1176 / 0.0989 | 0.120 / 0.099 |
| Books | 0.0262 / 0.0159 | 0.0274 / 0.0182 | 0.027 / 0.018 |

  Sports, full test, LN-10: HR@5 0.1019, HR@10 0.1167, NDCG@5 0.0905, NDCG@10 0.0953 (1.6 SE below the README in HR@10, 2.0 SE
  below in NDCG@10; SE 0.0021 / 0.0018). Paper's BIGRec (Qwen1.5-1.8B), Sports: 0.1171 / 0.0975.
  Paired gain RLN-10 - LN-10 in HR@10: CDs +0.0250 (SE 0.0027), Games +0.0124 (0.0021), Toys +0.0022 (0.0015),
  Sports +0.0024 (0.0011), Books +0.0012 (0.0006).
- Conclusion: the README table reports RLN decoding. RLN-10 matches it on CDs, Games, Books and Sports (|z| <= 0.5 in HR@10
  and NDCG@10), while LN-10 is 3-7 SE below it on CDs and Games.
- Caveats: Toys matches neither: RLN HR@10 is 2.7 SE below, NDCG@10 2.2 SE above; the README's NDCG/HR ratio for Toys (0.55) is
  atypical (0.61-0.83 elsewhere), possibly a typo. Unresolved; a full Toys test (14,095 rows) would tell.
- Source: `output_dir/<category>/final_result_test_n5000_{base,rln}.json`, `output_dir/Sports_and_Outdoors/final_result_test_base.json`;
  table: `python code/compare_readme.py --max_rows 5000 [--tag rln]`.

## S4. The paper's ablation (Table 2) on Games: RLN and the assistant (valid 2026-10-09 and 2026-10-13; test 2026-10-09 and 2026-10-12)
- Question: on Games, how much do the two components of D3, removing length normalisation (RLN) and the assistant, each add to
  HR@10? These are the four rows of the paper's Table 2.
- Why: this is the paper's own decomposition of D3. We reproduce it before asking our own questions about either component.
- Comparison: Baseline = LN-10, -TFA (RLN only) = RLN-10, -RLN (assistant only) = DF-LN-10, D3 = DF-10. Effects: RLN
  (RLN-10 - LN-10), the assistant under LN (DF-LN-10 - LN-10), the assistant under RLN (DF-10 - RLN-10), their interaction, and RLN
  with the assistant (DF-10 - DF-LN-10).
- Setup: Games, the valid sample; CE-SASRec; 10 beams; temperature 1.0; alpha in {0.9, 0.7, 0.5, 0.3}, not tuned (the paper gives
  no value of alpha). Runs: `e6_stage1.sh` (RLN-10), `e6_stage2.sh` (DF-10), `e8_ln.sh` (LN-10, DF-LN-10); test: `repro_baseline.sh`
  (LN-10), `e6_test.sh` (DF-10). Analysis: `code/analyze_e7_e8.py`, `code/analyze_e6.py`.
- Result (valid, HR@10 / NDCG@10):

| decoding | no assistant | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|---|
| length normalisation (LN) | 0.0882 / 0.0542 | 0.0880 / 0.0548 | 0.0902 / 0.0550 | 0.0936 / 0.0561 | 0.0948 / 0.0550 |
| RLN | 0.1024 / 0.0639 | 0.1058 / 0.0659 | 0.1096 / 0.0678 | 0.1112 / 0.0682 | 0.1100 / 0.0647 |

  Paper, Games (HR@10; Qwen1.5-1.8B, BCE-SASRec, presumably the full test): Baseline 0.0610, -RLN 0.0659, -TFA 0.0732, D3 0.0767.

  Effects on HR@10 (valid):

| effect | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|
| RLN without the assistant (RLN-10 - LN-10) | +0.0142 [+0.0102; +0.0186] | same | same | same |
| assistant under LN (DF-LN-10 - LN-10) | -0.0002 [-0.0024; +0.0020] | +0.0020 [-0.0018; +0.0056] | +0.0054 [+0.0002; +0.0104] | +0.0066 [+0.0006; +0.0126] |
| assistant under RLN (DF-10 - RLN-10) | +0.0034 [+0.0006; +0.0062] | +0.0072 [+0.0026; +0.0114] | +0.0088 [+0.0032; +0.0144] | +0.0076 [+0.0012; +0.0140] |
| interaction (under RLN minus under LN) | +0.0036 [+0.0010; +0.0060] | +0.0052 [+0.0016; +0.0090] | +0.0034 [-0.0012; +0.0076] | +0.0010 [-0.0038; +0.0054] |
| RLN with the assistant (DF-10 - DF-LN-10) | +0.0178 [+0.0134; +0.0222] | +0.0194 [+0.0150; +0.0238] | +0.0176 [+0.0132; +0.0222] | +0.0152 [+0.0110; +0.0192] |

  dNDCG@10 of the assistant under LN: +0.0006 / +0.0008 / +0.0019 / +0.0008 (all CIs include 0); under RLN: +0.0020 / +0.0039 /
  +0.0043 / +0.0008.

  Test (the test sample; DF-LN-10 not run): LN-10 0.0732 / 0.0445; RLN-10 0.0856 / 0.0532; DF-10 0.0862 / 0.0536, 0.0886 / 0.0542,
  0.0894 / 0.0534, 0.0860 / 0.0500 (alpha 0.9 / 0.7 / 0.5 / 0.3). RLN without the assistant +0.0124 (paired SE 0.0021, S3); the
  assistant under RLN +0.0006 [-0.0018; +0.0032], +0.0030 [-0.0012; +0.0072], +0.0038 [-0.0014; +0.0090], +0.0004 [-0.0058; +0.0064].

![The assistant under length normalisation and under RLN](DecodingMatters/reports/figures/e8_games_ln_vs_rln.png)

Figure 1. Left: effect of the assistant on HR@10 against alpha, under length normalisation (DF-LN-10 - LN-10) and under RLN
(DF-10 - RLN-10); bars = paired-bootstrap 95% CI. Right: within-list BLEU against alpha in both regimes, dashed = no assistant
(used in S5, H1, H2). Games, valid, 5000 rows, CE-SASRec. In the legend "D3" = DF-10 and "D3-LN" = DF-LN-10.

- Conclusion (valid): RLN is the larger component (+0.0142 alone). The assistant helps at every alpha under RLN and only at
  alpha 0.5 and 0.3 under LN (CIs just above 0; nothing in NDCG@10). At alpha 0.7, 0.5 and 0.3 the four rows have the same order
  as in the paper's Games row (Baseline < -RLN < -TFA < D3). On test the assistant's effect under RLN is not significant at
  any alpha.
- Caveats: not a faithful reproduction. We use CE-SASRec (the paper: BCE, S2), the Qwen2-0.5B checkpoint (the paper:
  Qwen1.5-1.8B), a valid sample (the paper's numbers are presumably test), an alpha grid instead of a tuned alpha, and one
  SASRec seed. The faithful version (BCE-SASRec, test) was not run.
- Source: `DecodingMatters/reports/e8_games_ce_{accuracy,effects}.csv`, `e6_games_ce_accuracy.csv`,
  `e6_games_test_ce_{accuracy,decomposition}.csv` (column "total" = DF-10 - RLN-10); runs
  `output_dir/Video_Games/final_result_{valid,test}_n5000_{ln,base,rln,d3_ce_a<alpha>_t1.0,d3ln_ce_a<alpha>_t1.0}.json`.

## S5. The paper's diversity claim for the assistant (Fig. 2) on Games (2026-10-13)
- Question: does adding the assistant to BIGRec's default decoding make the top-10 lists less homogeneous, as the paper's
  Fig. 2 ("+TFA") reports?
- Why: the paper introduces the assistant to counter the homogeneity issue.
- Comparison: BIGRec = LN-10 vs "+TFA" = DF-LN-10. We read "+TFA" as the assistant on the default decoding; the paper does not
  say whether RLN is on in Fig. 2.
- Setup: as S4 (valid sample, CE-SASRec, 10 beams).
- Result (valid):

| run | HR@10 | bleu | prefix_entropy | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|
| LN-10 | 0.0882 | 0.250 | 1.720 | 0.741 | 0.086 | 0.317 |
| DF-LN-10 a=0.9 | 0.0880 | 0.254 | 1.704 | 0.714 | 0.092 | 0.304 |
| DF-LN-10 a=0.7 | 0.0902 | 0.259 | 1.689 | 0.678 | 0.102 | 0.288 |
| DF-LN-10 a=0.5 | 0.0936 | 0.256 | 1.697 | 0.666 | 0.107 | 0.283 |
| DF-LN-10 a=0.3 | 0.0948 | 0.247 | 1.726 | 0.669 | 0.107 | 0.279 |

- Conclusion: with our measures the assistant does not make the length-normalised lists less homogeneous. BLEU stays at
  0.247-0.259 against 0.250, prefix entropy at 1.689-1.726 against 1.720; category entropy and coverage fall and history
  repeats rise.
- Caveats: the measures differ from the paper's. Its Fig. 2 shows one measure, "entropy". The caption of its Fig. 4 calls it
  "the entropy of the overall recommendation categories", and the axis reaches 6, above the maximum of a within-list entropy of
  10 items (ln 10 = 2.30 nats, 3.32 bits). So it is probably computed over all recommendations at once; our measures are
  within-list, except coverage. Valid only: DF-LN-10 was not run on test.
- Source: `DecodingMatters/reports/e8_games_ce_diversity.csv`; analysis `code/analyze_e7_e8.py`.

## Not reproduced from the paper
- "+Temp" (temperature scaling of BIGRec's decoding): Table 1 and Fig. 2.
- Fig. 1 / Fig. 4: homogeneity of BIGRec's lists against SASRec's.
- Table 6: item token lengths before and after removing ghost tokens.
- Fig. 3: steering the share of a target category with the assistant (Sec. 7.3).
- Tables 3-4: Llama3.1-8B, CID, Steam (Sec. 7.4); TIGER and the other baselines of Table 1.
- Table 2 and Fig. 2 on the datasets other than Games.

# C. Checks of our pipeline (not in the paper)

## C1. Memorisation / leak probe of the released LLM (2026-10-07, 2026-10-09)
- Question: does the released checkpoint memorise its training rows, and could our test rows be in its training data?
- Why: test numbers are trustworthy only if test did not leak into fine-tuning.
- Setup: teacher-forced loss of the target title (`code/row_loss.py`) and HR@10 by generation (LN-10) on random rows.
- Result: loss per title (nats) train 6.32, valid 8.49, test 9.92 (Sports). Train rows 3 days before the train|valid boundary
  6.93 vs valid rows 3 days after 8.35: 1.4 nats at the same dates is memorisation. HR@10 of LN-10 on 3000 random train rows vs the
  5000 test rows: CDs 0.195, Games 0.224, Toys 0.204, Sports 0.270 (full test 0.117), Books 0.169; 2.3-6.4x the test value on all five.
- Conclusion: the checkpoints memorise their training rows, so a leak into test would be visible. Test is the hardest split and
  shows no inflation. The memorisation of our train rows is expected if our train split overlaps the authors' (this does not
  prove the splits are identical).
- Caveats: the loss probe is Sports only. Residual risk: <= ~37 valid rows at the train|valid boundary day, none for test. Qwen
  pre-training contamination cannot be checked.
- Source: `code/row_loss.py`; `output_dir/<category>/final_result_train_n3000_base.json` (`repro_diag.sh`).

## C2. Our D3 implementation (2026-10-09)
- Question: does our decoding fusion compute what the paper describes, and what exactly does it rank finished titles by?
- Why: M2 compares decoding fusion with late fusion; that comparison is only clean if both rank by the same function.
- Result (Games valid, 24-500 rows):
  - alpha = 1 with a logits file equals RLN-only (`evaluate.py` returns early).
  - The score of a finished title in a DF run equals F = alpha * (its RLN-only score) + (1 - alpha) * log p_SASRec(title): max
    error 1.3e-6 over 152 (row, title) pairs at alpha = 0.5, and 1.1e-6 over 5000 pairs at alpha = 0, where it is exactly
    log p_SASRec. Reason: the per-token SASRec shares are ratios of SASRec mass under consecutive prefixes and telescope to the
    title's probability, and the LLM's per-token log-probabilities sum to the sequence log-probability. This holds with
    `--length_penalty 0.0`, temperature 1.0 and no beam groups. With length normalisation the score is divided by the number of
    tokens.
  - alpha = 0 recovers SASRec's own ranking: HR@10 0.090 vs 0.092 on 500 rows (the gap is the 10-beam approximation).
  - The `evaluate.py` refactor (memory-mapped logits, rows read before the softmax, `--num_beams`) and the group-beam-search
    changes leave the regular outputs identical.
  - 4 of 250000 entries of the RLN-50 valid pool are unfinished hypotheses (64-token limit, not catalogue titles); they never
    rank first.
- Conclusion: DF and LF rank finished titles by the same function F. They differ only in which titles reach the final sort.
- Source: `code/check_identity.py`, `code/LogitProcesser.py`; `output_dir/Video_Games/final_result_valid_n500_d3_ce_a0.0_t1.0.json`.

## C3. Our assistant: CE-SASRec on six datasets (2026-10-07, 2026-10-08)
- Question: how good is SASRec trained with full-softmax cross-entropy (CE) instead of the paper's BCE?
- Why: CE-SASRec is the assistant in all our runs (S4, S5, M, H). It is a deviation from the paper.
- Setup: the grid of S2, the same selection on valid NDCG@10, one seed.
- Result (test HR@10 / NDCG@10):

| Dataset | CE (ours) | Paper SASRec |
|---|---|---|
| Instruments | 0.1129 / 0.0845 | 0.0817 / 0.0676 |
| CDs | 0.1183 / 0.0713 | 0.0824 / 0.0535 |
| Games | 0.0823 / 0.0455 | 0.0502 / 0.0290 |
| Toys | 0.0958 / 0.0578 | 0.0745 / 0.0398 |
| Sports | 0.1165 / 0.0903 | 0.0866 / 0.0725 |
| Books | 0.0368 / 0.0203 | 0.0226 / 0.0123 |

- Conclusion: CE beats the paper's SASRec on all six datasets (HR@10 +29..+64%, NDCG@10 +24..+65%) and our BCE-SASRec (S2) on all six.
- Caveats: the selected CE lr is the grid's lower edge (1e-4) on 5 of 6 datasets, so a smaller lr could be better (the paper's grid
  has the same edge). Weight decay >= 1e-3 hurts both losses. On Sports, CE lr 1e-4 wd 1e-3 has a lower valid CE (7.77 vs 7.97)
  than the selected config at about the same NDCG.
- Source: `DecodingMatters/sasrec/runs/<category>_ce_grid.json`; logits `sasrec_logits/ce/<category>_{valid,test}.npy`.

# M. Decoding fusion vs late fusion

Common setup for M1-M3: Games, the valid and test samples (5000 rows each), CE-SASRec, RLN, alpha in {0.9, 0.7, 0.5, 0.3}, one
seed. The arms form a grid of width {10, 50} x method {LLM order, late fusion, decoding fusion}; each comparison below changes one
of the two. Analysis: `code/analyze_e6.py`, `code/late_fusion.py`.

## M1. Late fusion of the LLM's own list (valid 2026-10-09, test 2026-10-12)
- Question: how much does late fusion change HR@10 and NDCG@10 without touching the search? Late fusion sorts the LLM's own
  finished titles by F and keeps 10.
- Why: it is the simplest way to combine the two models, and the reference for M2. The paper reports no such baseline.
- Comparison: (a) LF-10 - RLN-10: the same 10 titles, only the order changes, so HR@10 is identical by construction; (b) LF-50 -
  RLN-50 top-10: the same 50 candidates, F order vs the LLM's order; (c) width without the assistant: RLN-50 top-10 - RLN-10.
- Setup: LF is computed post hoc from the saved RLN-10 and RLN-50 outputs (`e6_stage1.sh`; test `e6_test.sh`).
- Result:

| comparison | split | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|---|
| (b) LF-50 - RLN-50 top-10, dHR@10 | valid | +0.0060 [+0.0036; +0.0088] | +0.0112 [+0.0072; +0.0156] | +0.0084 [+0.0034; +0.0138] | +0.0088 [+0.0028; +0.0146] |
| | test | +0.0052 [+0.0024; +0.0082] | +0.0088 [+0.0042; +0.0132] | +0.0074 [+0.0020; +0.0128] | +0.0062 [+0.0004; +0.0122] |
| (b) LF-50 - RLN-50 top-10, dNDCG@10 | valid | +0.0024 [+0.0014; +0.0035] | +0.0050 [+0.0029; +0.0072] | +0.0044 [+0.0014; +0.0075] | +0.0028 [-0.0007; +0.0062] |
| | test | +0.0019 [+0.0008; +0.0030] | +0.0029 [+0.0009; +0.0050] | +0.0013 [-0.0014; +0.0040] | -0.0008 [-0.0039; +0.0023] |
| (a) LF-10 - RLN-10, dNDCG@10 | valid | +0.0009 [+0.0001; +0.0017] | +0.0014 [-0.0001; +0.0030] | +0.0018 [-0.0001; +0.0039] | +0.0006 [-0.0017; +0.0029] |
| | test | +0.0002 [-0.0004; +0.0008] | +0.0001 [-0.0012; +0.0014] | -0.0006 [-0.0023; +0.0010] | -0.0015 [-0.0034; +0.0004] |

  (c) RLN-50 top-10 - RLN-10: dHR@10 valid +0.0030 [-0.0008; +0.0068], test +0.0022 [-0.0020; +0.0064]; dNDCG@10 valid +0.0011
  [-0.0002; +0.0024], test +0.0011 [-0.0003; +0.0026].
  HR@10: RLN-10 0.1024 (test 0.0856), RLN-50 top-10 0.1054 (0.0878), LF-50 0.1114 / 0.1166 / 0.1138 / 0.1142 (test 0.0930 /
  0.0966 / 0.0952 / 0.0940).
- Conclusion: reordering the LLM's 10 titles changes NDCG@10 by at most +0.0018 (CIs include 0 except at alpha 0.9 on valid).
  Late fusion of its 50 titles raises HR@10 at every alpha on both splits (all CIs above 0). Widening the beam without the assistant
  does not (CIs include 0).
- Caveats: one dataset, one SASRec seed. On a fine alpha grid (csv) LF-50's HR@10 on valid stays at 0.114-0.117 for alpha 0.2-0.75:
  a plateau, not a sharp optimum.
- Source: `DecodingMatters/reports/e6_games{,_test}_ce_{accuracy,decomposition}.csv` (labels `fuse10`, `fuse50`),
  `fusion_games{,_test}_ce_pool{10,50}.{csv,npz}` (fine alpha grid).

## M2. Decoding fusion vs late fusion at equal width (valid 2026-10-09 and 2026-10-12; test 2026-10-12 and 2026-10-13)
- Question: with the same number of beams, does mixing SASRec into the beam search (DF) give a better top-10 than late fusion of
  the LLM's own beams (LF)?
- Why: by C2 both rank finished titles by the same F, so the only difference is which titles the search keeps. This is the part
  of D3 that is specific to decoding.
- Comparison: DF-10 - LF-10 (four alphas); DF-50 - LF-50 (alpha 0.7). Context: the width effect within DF, DF-50 - DF-10 (alpha 0.7).
- Setup: DF-10 from `e6_stage2.sh` / `e6_test.sh`; DF-50 from `e6_d3_b50.sh` (tag `d3_ce_a0.7_b50_t1.0`, its first 10 of 50 by F).
  Alpha 0.7 was chosen for width 50 because the LF-50 maximum is there on both splits.
- Result:

| comparison | split | alpha=0.9 | alpha=0.7 | alpha=0.5 | alpha=0.3 |
|---|---|---|---|---|---|
| DF-10 - LF-10, dHR@10 | valid | +0.0034 [+0.0006; +0.0062] | +0.0072 [+0.0026; +0.0114] | +0.0088 [+0.0032; +0.0144] | +0.0076 [+0.0012; +0.0140] |
| | test | +0.0006 [-0.0018; +0.0032] | +0.0030 [-0.0012; +0.0072] | +0.0038 [-0.0014; +0.0090] | +0.0004 [-0.0058; +0.0064] |
| DF-10 - LF-10, dNDCG@10 | valid | +0.0011 [+0.0002; +0.0021] | +0.0025 [+0.0007; +0.0042] | +0.0025 [+0.0001; +0.0048] | +0.0002 [-0.0027; +0.0031] |
| | test | +0.0002 [-0.0006; +0.0012] | +0.0009 [-0.0006; +0.0027] | +0.0008 [-0.0013; +0.0030] | -0.0017 [-0.0042; +0.0010] |
| DF-50 - LF-50, dHR@10 | valid | | +0.0002 [-0.0004; +0.0010] | | |
| | test | | -0.0006 [-0.0014; +0.0000] | | |
| DF-50 - LF-50, dNDCG@10 | valid | | +0.0001 [-0.0002; +0.0004] | | |
| | test | | -0.0003 [-0.0005; -0.0000] | | |

  HR@10 / NDCG@10 at alpha 0.7: DF-50 0.1168 / 0.0702 vs LF-50 0.1166 / 0.0701 (test 0.0960 / 0.0570 vs 0.0966 / 0.0572).
  Width within DF: DF-50 - DF-10 +0.0072 [+0.0028; +0.0120] (valid), +0.0074 [+0.0028; +0.0118] (test).
  Where DF's titles come from: of the hits DF-10 gains over RLN-10, the share whose title is among the LLM's own 50 beams is 32 of 33,
  77 of 82, 106 of 121, 121 of 154 (valid; alpha 0.9 / 0.7 / 0.5 / 0.3) and 22 of 23, 58 of 65, 84 of 97, 89 of 116 (test); DF-50:
  119 of 121 (valid), 108 of 108 (test). 98.5% (valid) and 98.1% (test) of the titles in DF-50's top 10 are among the LLM's 50 beams
  (DF-10: 96.4%, valid).
- Conclusion: at width 10, DF beats LF in HR@10 on valid at every alpha (CIs above 0); on test the direction is the same but every
  CI includes 0. At width 50 (alpha 0.7) DF and LF give the same top-10 quality on both splits (differences +0.0002 and -0.0006).
  The titles DF adds at width 10 are mostly titles the LLM itself has within its 50 beams.
- Caveats: width 50 only at alpha 0.7; widths between 10 and 50 not run. LF-50 needs a 50-beam LLM run, DF-10 does not.
- Source: `DecodingMatters/reports/e6_games{,_test}_ce_{accuracy,decomposition,hits}.csv` (decomposition columns
  "search vs fuse10 (D3-fuse10)" and "equal width: D3-50 top10 - fuse50").

## M3. How complementary are the LLM's and SASRec's top-10 lists? (valid 2026-10-09, test 2026-10-12)
- Question: on how many rows does only one of the two models hit, and how much do their top-10 lists overlap?
- Why: a combination of the two models can gain only where they are right on different rows.
- Setup: the RLN-10 list vs SASRec's own top-10 over all titles (items sharing a title merged), same rows.
- Result:

| | valid | test |
|---|---|---|
| rows hit by both | 340 | 263 |
| hit by the LLM only | 172 | 165 |
| hit by SASRec only | 187 | 164 |
| hit by neither | 4301 | 4408 |
| HR@10 of the LLM (RLN-10) | 0.1024 | 0.0856 |
| HR@10 of SASRec alone | 0.1054 | 0.0854 |
| HR@10 of the union of the two lists (20 titles) | 0.1398 | 0.1184 |
| mean number of shared titles | 3.1 | 2.8 |

- Conclusion: on Games the two models have the same HR@10 but hit on different rows. The rows hit by only one model (172 + 187 on
  valid, 165 + 164 on test) outnumber the rows hit by both (340, 263), and the two lists share about 3 of 10 titles.
- Caveats: the union is a 20-title list. It bounds only a per-row choice between the two lists, not LF or DF, which also take titles
  beyond both top-10s. SASRec alone was not compared with LF and DF as a paired arm.
- Source: `DecodingMatters/reports/e6_games{,_test}_ce_oracle.csv`.

# H. Diversity of decoding variants

## H1. Removing length normalisation and list diversity (valid 2026-10-13, test 2026-10-09)
- Question: how does removing length normalisation alone (no assistant) change the homogeneity of the top-10 lists?
- Why: RLN is the larger of D3's two components in accuracy (S4). Any diversity comparison of D3 with the default decoding includes it.
- Comparison: RLN-10 vs LN-10.
- Result:

| run | split | HR@10 | bleu | prefix_entropy | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|---|
| LN-10 | valid | 0.0882 | 0.250 | 1.720 | 0.741 | 0.086 | 0.317 |
| RLN-10 | valid | 0.1024 | 0.166 | 2.068 | 0.772 | 0.103 | 0.334 |
| LN-10 | test | 0.0732 | 0.250 | 1.72 | 0.76 | 0.079 | 0.330 |
| RLN-10 | test | 0.0856 | 0.165 | 2.07 | 0.78 | 0.097 | 0.351 |

- Conclusion: removing length normalisation makes the lists much less homogeneous (BLEU 0.250 -> 0.166 / 0.165, prefix entropy
  1.720 -> 2.068 on valid). Category entropy, history repeats and coverage rise slightly.
- Caveats: our measures (Terms). The test numbers of LN-10 have no committed csv (computed with `code/diversity.py` on
  `final_result_test_n5000_base.json`).
- Source: `DecodingMatters/reports/e8_games_ce_diversity.csv` (valid), `e6_games_test_ce_diversity.csv` (RLN-10, test).

## H2. The assistant and list diversity under RLN (valid 2026-10-09 and 2026-10-12; test 2026-10-12 and 2026-10-13)
- Question: under RLN, do decoding fusion and late fusion make the top-10 less homogeneous? Is DF's accuracy gain concentrated
  on homogeneous lists?
- Why: the paper attributes the assistant's effect to countering homogeneity (Sec. 5). S5 checks this under length normalisation;
  here we check it under RLN, the setting of D3.
- Comparison: DF-10 vs RLN-10 (the assistant in a 10-beam search); LF-50 and DF-50 vs RLN-50 top-10 (the same 50 LLM candidates).
  Slice: DF-10 - RLN-10 in HR@10 by tercile of the within-list BLEU of the RLN-10 list (fixed in advance).
- Result (valid):

| run | HR@10 | bleu | prefix_entropy | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|
| RLN-10 | 0.1024 | 0.166 | 2.068 | 0.772 | 0.103 | 0.334 |
| DF-10 a=0.9 | 0.1058 | 0.166 | 2.064 | 0.745 | 0.111 | 0.324 |
| DF-10 a=0.7 | 0.1096 | 0.166 | 2.060 | 0.708 | 0.123 | 0.311 |
| DF-10 a=0.5 | 0.1112 | 0.163 | 2.066 | 0.695 | 0.128 | 0.304 |
| DF-10 a=0.3 | 0.1100 | 0.157 | 2.080 | 0.690 | 0.126 | 0.301 |
| RLN-50 top-10 | 0.1054 | 0.141 | 2.171 | 0.733 | 0.106 | 0.340 |
| LF-50 a=0.9 | 0.1114 | 0.139 | 2.176 | 0.707 | 0.115 | 0.330 |
| LF-50 a=0.7 | 0.1166 | 0.135 | 2.186 | 0.675 | 0.127 | 0.320 |
| LF-50 a=0.5 | 0.1138 | 0.131 | 2.192 | 0.658 | 0.129 | 0.314 |
| LF-50 a=0.3 | 0.1142 | 0.128 | 2.196 | 0.658 | 0.127 | 0.310 |
| DF-50 a=0.7 | 0.1168 | 0.134 | 2.186 | 0.675 | 0.129 | 0.322 |

  Test:

| run | HR@10 | bleu | prefix_entropy | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|
| RLN-10 | 0.0856 | 0.165 | 2.072 | 0.783 | 0.097 | 0.351 |
| DF-10 a=0.9 | 0.0862 | 0.167 | 2.065 | 0.751 | 0.105 | 0.338 |
| DF-10 a=0.7 | 0.0886 | 0.168 | 2.059 | 0.719 | 0.114 | 0.320 |
| DF-10 a=0.5 | 0.0894 | 0.166 | 2.059 | 0.707 | 0.120 | 0.315 |
| DF-10 a=0.3 | 0.0860 | 0.161 | 2.073 | 0.708 | 0.118 | 0.312 |
| RLN-50 top-10 | 0.0878 | 0.137 | 2.176 | 0.746 | 0.100 | 0.355 |
| LF-50 a=0.9 | 0.0930 | 0.136 | 2.181 | 0.718 | 0.108 | 0.348 |
| LF-50 a=0.7 | 0.0966 | 0.131 | 2.192 | 0.687 | 0.118 | 0.335 |
| LF-50 a=0.5 | 0.0952 | 0.127 | 2.198 | 0.672 | 0.120 | 0.328 |
| LF-50 a=0.3 | 0.0940 | 0.124 | 2.200 | 0.670 | 0.119 | 0.325 |
| DF-50 a=0.7 | 0.0960 | 0.132 | 2.192 | 0.690 | 0.121 | 0.338 |

  LF-10 has the same titles as RLN-10, so its diversity is identical in every column.
  DF-10 - RLN-10, dHR@10 by BLEU tercile of the RLN-10 list (1667 / 1666 / 1667 rows):

| split, alpha | most diverse lists | middle | most homogeneous lists |
|---|---|---|---|
| valid, 0.7 | +0.0108 [+0.0030; +0.0192] | +0.0096 [+0.0024; +0.0168] | +0.0012 [-0.0060; +0.0084] |
| valid, 0.5 | +0.0108 [+0.0006; +0.0216] | +0.0144 [+0.0060; +0.0234] | +0.0012 [-0.0078; +0.0102] |
| test, 0.7 | +0.0084 [+0.0006; +0.0162] | +0.0000 [-0.0066; +0.0060] | +0.0006 [-0.0072; +0.0078] |
| test, 0.5 | +0.0096 [-0.0006; +0.0192] | -0.0024 [-0.0102; +0.0060] | +0.0042 [-0.0054; +0.0132] |

- Conclusion: DF-10 leaves BLEU and prefix entropy almost unchanged against RLN-10 on both splits, lowers category entropy and
  coverage and raises history repeats. Against RLN-50 top-10, LF-50 and DF-50 lower BLEU a little (valid 0.141 -> 0.128-0.139) but
  also lower category entropy (0.733 -> 0.658-0.707). DF-10's HR@10 gain is not concentrated on the most homogeneous RLN-10 lists:
  it is about 0 there on both splits.
- Caveats: our measures; diversity values without CIs; one dataset, one SASRec seed.
- Source: `DecodingMatters/reports/e6_games{,_test}_ce_{diversity,slices}.csv`.

## H3. Diverse beam search: what does forced diversity do to accuracy? (valid; two configurations 2026-10-09, five 2026-10-13)
- Question: if we force within-list diversity in the LLM's own decoding (no assistant), does HR@10 rise or fall?
- Why: the paper links homogeneity to lost accuracy. Forcing diversity directly tests whether diversity as such buys accuracy. The
  paper cites diverse beam search (DBS, Vijayakumar et al. 2016) but compares only temperature.
- Comparison: DBS G x lambda vs RLN-10 (G = 1 is RLN-10).
- Setup: HF group beam search on the RLN-decoded LLM (`--length_penalty 0.0`, no assistant), `num_beams=10` split into G groups. At
  each step the groups choose their tokens one after another; a token already chosen by an earlier group at this step gets lambda
  subtracted per earlier group (Hamming penalty). Each group keeps its own beam(s) to the end of the title (the title trie still
  applies); the 10 returned titles are sorted by the penalised score. lambda = 0 with 10 one-beam groups is degenerate (ten identical
  greedy paths). Code: `LogitProcesser.py` counts decoding steps per group (calls // groups), uses the group size as the row block and
  does not re-normalise the already penalised scores; `evaluate.py --num_beam_groups --diversity_penalty` (per-token
  `predict_seq_score` is not filled in this mode). Checked on 24 rows: 10 catalogue titles per row, regular path unchanged. Driver
  `e7_dbs.sh` (tag `dbs_g<groups>_l<lambda>`), the valid sample.
- Result (dHR@10 / dNDCG@10 vs RLN-10, paired bootstrap 95% CI):

| config (groups x beams per group) | HR@10 | NDCG@10 | dHR@10 vs RLN-10 | dNDCG@10 vs RLN-10 | bleu | prefix_entropy | distinct | cat_entropy | hist_repeat | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| RLN-10 (reference, no groups) | 0.1024 | 0.0639 | | | 0.166 | 2.068 | 10.000 | 0.772 | 0.103 | 0.334 |
| G=2 (2x5), lambda=0.5 | 0.0878 | 0.0422 | -0.0146 [-0.0190; -0.0104] | -0.0217 [-0.0249; -0.0184] | 0.186 | 1.885 | 9.259 | 0.844 | 0.097 | 0.330 |
| G=2 (2x5), lambda=1.0 | 0.0886 | 0.0520 | -0.0138 [-0.0186; -0.0090] | -0.0119 [-0.0146; -0.0094] | 0.142 | 2.016 | 9.951 | 0.923 | 0.084 | 0.358 |
| G=5 (5x2), lambda=0.5 | 0.0816 | 0.0375 | -0.0208 [-0.0268; -0.0154] | -0.0264 [-0.0303; -0.0225] | 0.147 | 1.964 | 9.136 | 0.872 | 0.095 | 0.314 |
| G=5 (5x2), lambda=1.0 | 0.0772 | 0.0440 | -0.0252 [-0.0314; -0.0192] | -0.0199 [-0.0238; -0.0162] | 0.105 | 2.097 | 9.864 | 0.973 | 0.072 | 0.307 |
| G=10 (10x1), lambda=0.5 | 0.0838 | 0.0324 | -0.0186 [-0.0240; -0.0134] | -0.0315 [-0.0357; -0.0276] | 0.160 | 1.948 | 8.276 | 0.813 | 0.112 | 0.270 |
| G=10 (10x1), lambda=1.0 | 0.0846 | 0.0378 | -0.0178 [-0.0240; -0.0118] | -0.0261 [-0.0303; -0.0221] | 0.088 | 2.201 | 9.577 | 0.950 | 0.086 | 0.285 |
| G=10 (10x1), lambda=2.0 | 0.0740 | 0.0400 | -0.0284 [-0.0352; -0.0218] | -0.0239 [-0.0281; -0.0197] | 0.055 | 2.286 | 9.938 | 1.069 | 0.063 | 0.282 |

![HR@10 against list diversity: diverse beam search, decoding fusion and late fusion](DecodingMatters/reports/figures/e7_games_dbs_hr_vs_diversity.png)

Figure 2. HR@10 against within-list BLEU (left, x axis reversed so that more diverse is to the right) and category entropy (right) for
the seven DBS configurations (purple; bars = paired-bootstrap 95% CI of the difference to RLN-10, drawn around RLN-10's HR@10), with
DF-10 and LF-50 (alpha 0.9 ... 0.3) and RLN-10 / RLN-50 top-10 as reference points. Games, valid, 5000 rows. In the legend "D3 (10 beams)"
= DF-10 and "rerank of the 50 LLM beams" = LF-50.

- Conclusion: no configuration gains accuracy: dHR@10 -0.0138 ... -0.0284 and dNDCG@10 -0.0119 ... -0.0315, all CIs below 0. Where
  the lists really become more diverse (G=2 lambda=1, G=5 lambda=1, G=10 lambda>=1: BLEU 0.142 / 0.105 / 0.088 / 0.055, category entropy
  0.92 ... 1.07), HR@10 falls by 0.014 ... 0.028. At the mild settings the measures do not improve consistently (G=2 lambda=0.5: BLEU 0.186
  and prefix entropy 1.885 are WORSE than RLN-10's, 0.74 duplicate titles per list), yet HR@10 still falls by 0.0146. That loss comes from
  the group structure (each group searches with 5 beams instead of 10, duplicates waste slots, the penalised order), not from diversity.
  HR@5 falls much more than HR@10 (G=10, lambda=0.5: 0.0292 vs 0.0762) because the titles are ordered across groups by the penalised
  score, so the LLM's best title is no longer ranked first.
- Caveats: valid only, one dataset, the LLM without assistant. A pure beam-width control (G=2, lambda=0: two identical 5-beam groups)
  was not run, so the loss is not split into width and diversity. Only the Hamming penalty of HF's group beam search was tried.
- Source: `DecodingMatters/reports/e7_games_ce_{accuracy,diversity}.csv`; analysis `code/analyze_e7_e8.py`, figure `code/plot_e7_e8.py`.

## H4. MMR over the LLM pool (idea, not run)
- Question: if the 10 titles are chosen from the RLN-50 pool by maximal marginal relevance (LLM score minus similarity to the titles
  already chosen), how does HR@10 change?
- Why: the candidates are the same as in LF-50, only diversity varies. This separates diversity from search width, which H3 cannot do.
  It needs no GPU run.

# Open questions (no conclusions yet)
- SASRec alone as a paired arm against LF and DF: does the combination beat the better of the two models? (CPU only; M3 shows both
  models have the same HR@10 on Games.)
- DF-LN-10 on test: completes S4 and S5 (4 runs).
- S4 with BCE-SASRec, the paper's assistant.
- DF - LF as a function of the beam width between 10 and 50, and the exact top-10 of F over the whole catalogue (M2).
- Beam-width control for DBS (H3); MMR (H4).
- Other datasets; several SASRec seeds.
- The items of "Not reproduced from the paper" (S).
- Is the assistant's gain an ensemble of two models or a decoding effect? The entries above answer parts of this question; no
  overall verdict is drawn here.
