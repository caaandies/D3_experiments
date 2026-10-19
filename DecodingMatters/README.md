### DecodingMatters

This is the raw implementation of our paper **[Decoding Matters: Addressing Amplification Bias and Homogeneity Issue for LLM-based Recommendation](https://arxiv.org/abs/2406.14900)**

### Reproduce
To reproduce our results, you need to conduct the following pipeline.

```bash
# All commands run from this directory, with a Python env from requirements.txt active.
# Download + preprocess one category (the original datarepo.eng.ucsd.edu links are dead,
# prepare_data.sh uses the mcauleylab.ucsd.edu mirror and runs code/process.py)
bash prepare_data.sh Sports_and_Outdoors
# the paper's six datasets: Musical_Instruments, CDs_and_Vinyl, Video_Games, Toys_and_Games, Sports_and_Outdoors, Books.
# PARTS=8 downloads in 8 parallel byte ranges; Books needs SINCE=1451606400 (stream filter, see prepare_data.sh)
SINCE=1451606400 PARTS=8 bash prepare_data.sh Books
# Train (optional, released checkpoints can be put in ./output_dir/<category>/ instead)
BASE_MODEL=/path/to/Qwen2-0.5B CATEGORIES="Sports_and_Outdoors" bash run.sh
# Inference and Evaluate
CATEGORIES="Sports_and_Outdoors" bash evaluate.sh
# Decoding Matters Inference (Our Methods) and Evaluate
LOGITS_DIR=./sasrec_logits GUIDANCE_SCALE=0.5 CATEGORIES="Sports_and_Outdoors" bash evaluate2.sh
```

The repository does not contain the text-free assistant (SASRec). `sasrec/train_sasrec.py` provides one
(model adapted from pmixer/SASRec.pytorch, Apache-2.0); `evaluate2.sh` expects
`<LOGITS_DIR>/<category>_<split>.npy` of shape `[n_rows, n_items]`: row `i` holds the scores over all items
for row `i` of that split's csv, column `j` is `item_id == j` of the info file.

```bash
# SASRec: one process per grid point group, resumable (a config with a result json is skipped).
# --loss bce is the paper's loss (Sec. 6.1.4), --loss ce is full-softmax cross-entropy; grid = lr x weight decay.
python sasrec/train_sasrec.py --mode train --category Sports_and_Outdoors --loss bce --lrs 1e-3 --device cuda:0
# pick the best config on VALID NDCG@10 and export <out_dir>/<category>_{valid,test}.npy (default sasrec_logits/<tag>)
python sasrec/train_sasrec.py --mode select --category Sports_and_Outdoors --tag bce

# all grids (both losses) for several categories, then select + export; 2 processes per GPU by default
CATEGORIES="CDs_and_Vinyl Toys_and_Games" GPUS="0 1 2 3" bash sasrec/train_all.sh

# Tune alpha (and the LLM temperature) on a random subset of VALID, never on test ...
LOGITS_DIR=./sasrec_logits/bce ALPHAS="1.0 0.9 0.7 0.5 0.3" TEMPS="1.0" MAX_ROWS=3000 \
    CATEGORIES=Sports_and_Outdoors GPUS="0 0 0 1 1 1 2 2 2 3 3 3" bash sweep_alpha.sh
# ... then evaluate on test once with the chosen values
LOGITS_DIR=./sasrec_logits/bce GUIDANCE_SCALE=0.5 SPLIT=test CATEGORIES=Sports_and_Outdoors bash evaluate2.sh
```

### Results and Model
The results and the parameters of Qwen2-0.5B trained on five Amazon datasets are presented in the following table:


|Dataset|NDCG@10|HR@10|Link|
|----------------|----------------|----------------|----------------|
|CDs_and_Vinyl|0.077|0.109|[link](https://huggingface.co/USTCbaokq/BIGRec_CDs_and_Vinyl_0.5B)|
|Video_Games|0.052|0.085|[link](https://huggingface.co/USTCbaokq/BIGRec_Video_Games_0.5B)|
|Toys_and_Games|0.053|0.096|[link](https://huggingface.co/USTCbaokq/BIGRec_Toys_and_Games_0.5B)|
|Sports_and_Outdoors|0.099|0.120|[link](https://huggingface.co/USTCbaokq/BIGRec_Sports_and_Outdoors_0.5B)|
|Book|0.018|0.027|[link](https://huggingface.co/USTCbaokq/BIGRec_Books_0.5B)|

Reproduction note (this fork): these numbers match decoding with `--length_penalty 0.0` (RLN) and no assistant, not the
length-normalised `evaluate.sh` baseline, which is 3-7 standard errors lower on CDs and Games; see EXPERIMENTS.md (A.3).


If you're using this code in your research or applications, please cite our paper using this BibTeX:
```bibtex
@article{bao2024decoding,
  title={Decoding Matters: Addressing Amplification Bias and Homogeneity Issue for LLM-based Recommendation},
  author={Bao, Keqin and Zhang, Jizhi and Zhang, Yang and Huo, Xinyue and Chen, Chong and Feng, Fuli},
  journal={arXiv preprint arXiv:2406.14900},
  year={2024}
}
```
and
```bibtex
@article{bao2023bi,
  title={A bi-step grounding paradigm for large language models in recommendation systems},
  author={Bao, Keqin and Zhang, Jizhi and Wang, Wenjie and Zhang, Yang and Yang, Zhengyi and Luo, Yancheng and Chen, Chong and Feng, Fuli and Tian, Qi},
  journal={arXiv preprint arXiv:2308.08434},
  year={2023}
}
```


