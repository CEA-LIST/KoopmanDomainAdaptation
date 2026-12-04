# DoDyn — Learning Transferable Representations Across Distributional Shifts via Koopman Operator and Optimal Transport

[![arXiv](https://img.shields.io/badge/arXiv-2611.40883-b31b1b.svg)](https://arxiv.org/abs/2611.40883)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

Official implementation of **DoDyn** (*Domain Dynamics*) for unsupervised domain adaptation.

> **NeurIPS 2026 Workshop** — *Geometric Distributional Deep Learning: Bridging Optimal Transport, Learning and Structured Data*. Paper: [arXiv:2611.40883](https://arxiv.org/abs/2611.40883).

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [The DoDyn-λ Extension](#the-dodyn-λ-extension)
- [Toy Example](#toy-example)
- [Baselines](#baselines)
- [Citation](#citation)

---

## Overview

The paper revisits optimal transport-driven domain adaptation through the lens of transfer operator theory. Each domain is modeled as a Gaussian mixture, and the two mixtures are coupled by **Gaussian-Mixture Optimal Transport (GMM-OT)**. A **Koopman operator** is defined on the coupled mixtures, and its slowest eigenmodes give the "domain-invariant" coordinates. These are classifier-regularized Koopman eigenfunctions learned jointly with a classifier, and because they are defined on the whole feature space, they extend directly to out-of-sample points without re-solving the transport problem again.

<p align="center">
  <img src="assets/f_evolution.gif" alt="Evolution of the DoDyn invariant coordinates" width="600">
</p>
<p align="center"><em>The learned invariant coordinates (eigenfunctions <code>f</code>) aligning source and target over training.</em></p>

## Repository Structure

```
.
├── main.py                 # single entry point for all benchmarks
├── ToyExample.ipynb        # 2D demonstration of the method
├── requirements.txt
├── src/                    # DoDyn core
│   ├── DataLoader.py       # per-benchmark loaders
│   ├── DomainDynamics.py   # DoDynIso, DoDynGMM
│   ├── models.py           # classifier backbone
│   ├── ot_solvers.py       # entropic OT solvers (POT + log-domain Sinkhorn)
│   └── utils.py            # seeding, sampling, logging
├── NeuralSPOT/             # proposed NeuralSPOT baseline implementation
├── Baselines/              # adapted baseline re-implementations
│   ├── DANN/
│   ├── DeepJDOT/
│   ├── GMMOT/              
│   └── SOT/                
├── data/                   # input features
├── logs/                   # run outputs
├── ablation/               # ablation script + results (plots/, dicts/)
└── assets/                 # f_evolution.gif, poster
```

## Requirements

Pinned in [`requirements.txt`](requirements.txt):

| Package | Version | | Package | Version |
|---|---|---|---|---|
| `torch` | 2.9.1 | | `scikit-learn` | 1.7.2 |
| `pytorch-lightning` | 2.6.1 | | `matplotlib` | 3.10.8 |
| `torchmetrics` | 1.8.2 | | `tabulate` | 0.9.0 |
| `numpy` | 2.2.6 | | `tqdm` | 4.67.1 |
| `POT` | 0.9.6 | | | |

`torch` was run with a `cu128` build — install it from the [PyTorch index](https://pytorch.org/get-started/locally/) for your CUDA version.

Install with:

```bash
pip install -r requirements.txt
```

## Usage

`main.py` is the entry point; `--algo` selects the method, `--benchmark` the dataset.

```bash
# MSD
python main.py --benchmark MSD --algo dodyn \
  --eps 1e-3 --sigma 0.1 --eta 0.1 \
  --n_component 2 --sampling 200 --iters 20000 --lr 1e-3
```

`--eps` entropic regularization, `--n_component` representation dimension *k*, `--sigma` isotropic lifting width, `--eta` task-loss regularization parameter, `--sampling` Monte-Carlo samples. `--algo dodyn` selects DoDynIso.

## The DoDyn-λ Extension

Eigenvalues are fixed by default (`--train_lambda False`). Add the flag to learn them:

```bash
python main.py --benchmark MSD --algo dodyn \
  --eps 1e-3 --sigma 0.1 --eta 0.1 \
  --n_component 2 --sampling 200 --iters 20000 --lr 1e-3 --train_lambda True
```

## Toy Example

`ToyExample.ipynb` is a self-contained 2D walkthrough for building intuition — it runs the full method and animates how the invariant coordinates and the learned λ evolve during training.

## Baselines

The baselines — **DANN**, **DeepJDOT**, **GMMOTDA**, and **Stochastic OT (SOT)** — are re-implementations adapted to this setup for a like-for-like comparison.

## Citation

```bibtex
@misc{saoud2026learningtransferablerepresentationsdistributional,
      title={Learning Transferable Representations Across Distributional Shifts via Koopman Operator and Optimal Transport}, 
      author={Abdel Djalil Sad Saoud and Fred Maurice Ngolè Mboula and Cédric Gouy-Pailler},
      year={2026},
      eprint={2611.40883},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.40883}, 
}
```