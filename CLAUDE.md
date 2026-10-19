# Experiments workspace

Workspace for experiments on LLM-based recommendation (decoding, assistants, baselines). One folder per paper or
experiment; the first one is `DecodingMatters/` (the D3 paper, see its own `CLAUDE.md`). This file holds only stable
guidance. Results, status and plans live in `EXPERIMENTS.md`. The user writes in Russian: answer in Russian; repo docs
and commit messages are in English.

## Environment
- Python 3.11 venv in `.venv` (`source .venv/bin/activate`). Versions are pinned (torch 2.4.1, transformers 4.44.2,
  huggingface_hub<1, datasets==2.21.0; see each project's `requirements.txt`). Never run an unpinned `pip install`:
  `datasets` once pulled huggingface_hub 2.x and broke transformers.
- The default corporate pip index is unreachable; `.venv/pip.conf` points at pypi.org. An HTTP proxy is set.
  Downloads run at ~0.5-1 MB/s (2 GB ~ 1 h): run them in the background with `curl -C -`. The `huggingface_hub`
  downloader stalled on the xet CDN.
- 8x A100 80GB, **shared**: GPUs 4-7 belong to other people (66-70 GB, ~100% util). Use GPUs 0-3 only and check
  `nvidia-smi` first. Run long jobs in the background with a log in `logs/`.
- No `pdftoppm`: read PDFs with `pypdf` (installed in the venv).

## Git
- Git author identity is set in the repo-local config (a GitHub noreply address). Never put e-mail addresses
  or account names into tracked files or commit metadata.
- Work is on branch `baseline-setup` (`main` has no commits). The user asked to commit changes as we go. Do not push.

## Layout conventions
- One folder per paper/experiment, with its own `CLAUDE.md` for project-specific facts.
- Scripts, reports and figures are named by what they contain (e.g. `analyze_fusion.py`, `reports/fusion_games_ce_accuracy.csv`),
  never by log entry numbers, so renumbering the log renames nothing; the log's Source lines link entries to files. Run labels in
  csv files and figure legends use the log's notation (DF-10, LF-50, ...). Delete scripts and reports that no entry uses.
- Gitignored: `.venv/`, `data` (also as a symlink), `logs/`, `temp/`, `output_dir/`, `*.npy`, `*.pt`, per-config run dirs.
- Keep raw per-row model outputs (needed for paired tests and diversity analyses); commit only small summaries.
- `EXPERIMENTS.md`: log in blocks lettered in order: A = reproduction of the paper and the authors' repository only (nothing
  the paper does not have); B = checks of our pipeline; C, D, ... = our own questions, one block per topic. Entries are numbered
  A.1, A.2, ... (the dot keeps "D.3" apart from the paper's method D3). One entry = one question, written as Question / Why /
  Comparison (one component) / Setup / Result / Conclusion / Caveats / Source; conclusions only about the entry's own question,
  broader questions go to "Open questions" without a verdict. The log holds the current results only: no earlier entry names,
  commit references or run history (git keeps those). Logging scheme agreed with the
  user but not built yet: one JSON line per run in `results.jsonl` (git commit, config, input hashes, metrics) written by the
  evaluation scripts and a report script that builds the tables, so numbers are never copied by hand.

## Working rules for experiments
- Select hyperparameters on validation only; touch test once per final configuration.
- Control for each component: compare a new component against the baseline that differs from it in exactly that component
  (e.g. the variant without it), not against a baseline that differs in several things at once.
- Compare methods on the same rows with paired tests (bootstrap over rows); report the effect size next to its uncertainty.
- Check claims about a paper against the paper's own text (PDF via `pypdf`), not against summaries: summaries from
  web fetch tools were incomplete or wrong more than once here.
- State what was and was not verified; keep seeds, configs and versions in the run record.

## Reporting results
- Every result that matters for the paper's question (accuracy, diversity, ablations, controls, anything a conclusion
  rests on) is described in `EXPERIMENTS.md`: setup, the numbers (table), the reading and its caveats, the source file.
  Operational numbers (GPU load, run times, memory) do not belong there; they go into `CLAUDE.md`/`README.md` as
  compute facts when they matter for planning. A result that exists only in the chat or in a csv under `reports/` is not
  reported.
- Plots are welcome where they show a dependence at a glance (a metric against alpha, HR against diversity, a
  decomposition across a grid), next to the table that holds the same numbers. No plot for a single number or just
  because data exists. Each plot: labelled axes, the uncertainty (paired-bootstrap CI) where one exists, a caption with
  the rows/split/config. Save a small PNG in `<project>/reports/figures/` (committed), produced by a script under
  `code/` from the csv/npz in `reports/`, and embed it in `EXPERIMENTS.md` by relative path.
- matplotlib 3.10.3 is installed in `.venv` (pinned, listed in the project's `requirements.txt`); use the `Agg` backend.
