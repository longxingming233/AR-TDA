# AR-TDA

Code and data for **AR-TDA**, a target-conditioned dual-level denoising framework for
multi-behavior recommendation (MBR).

> This repository accompanies a submission under anonymous review; author and citation
> information will be added later.

## 🔬 Overview

AR-TDA is a **model-agnostic plug-in** for multi-behavior backbones. **AEGD** computes a
target-conditioned uncertainty statistic for every node neighbourhood, filters unreliable edges
with a dynamic threshold and renormalises the retained weights, leaving the target behaviour
graph untouched. **REGA** aggregates behaviours with an entropy-gated attention mechanism that
is blended with the ungated aggregate through a residual connection. Two backbones are
included: **MULE** and **HGIB**.

## 🌟 Environment Setup

Python 3.10 and PyTorch 2.0.1 built for CUDA 11.8; the PyTorch Geometric wheels must match the
torch build, which is why they are pinned to a wheel index in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## 🌟 Datasets

Taobao, Tmall and JData are provided in `./data`, in the layout used by the
[MULE](https://github.com/geonwooko/MULE) and
[HGIB](https://github.com/zhanghengyu0323/HGIB) releases, which in turn gather Tmall and JData
from [CRGCN](https://github.com/MingshiYan/CRGCN) and Taobao from
[MBCGCN](https://github.com/SS-00-SS/MBCGCN). No preprocessing step is needed.

| Dataset | Users  | Items  | Views       | Collects | Carts         | Buys   |
|---------|-------:|-------:|------------:|---------:|--------------:|-------:|
| Taobao  | 15,449 | 11,953 | 873,954     | -        | 195,476       | 92,180 |
| Tmall   | 41,738 | 11,953 | 1,813,498   | 221,514  | 1,996         | 255,586|
| JData   | 93,334 | 24,624 | 1,681,430   | 45,613   | 49,891        | 321,883|

## 🚀 Getting Started

#### Run the paired main experiments

```bash
python ./src/main_experiment.py --model mule --dataset taobao --seed 2026121901 --device cuda:0
python ./src/main_experiment.py --model hgib --dataset taobao --seed 2026121901 --device cuda:0
```

Use `--dataset taobao`, `tmall` or `jdata` and repeat with seeds `2026121901`, `2026121902` and `2026121903`.
Each command runs both variants. Use `--variant baseline` or `--variant artda` for one run.
Validation NDCG@10 selects the checkpoint. The AR-TDA run applies the dataset-specific readout at test time.

## ❤️ Acknowledgement

This code is developed on top of the [MULE](https://github.com/geonwooko/MULE) and
[HGIB](https://github.com/zhanghengyu0323/HGIB) implementations.
