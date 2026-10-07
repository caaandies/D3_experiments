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
- Gitignored: `.venv/`, `data` (also as a symlink), `logs/`, `temp/`, `output_dir/`, `*.npy`, `*.pt`, per-config run dirs.
- Keep raw per-row model outputs (needed for paired tests and diversity analyses); commit only small summaries.
- `EXPERIMENTS.md`: narrative log (goal, setup, result, conclusion, source file per entry). Logging scheme agreed with the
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
