# Learning Transferable Representations Across Distributional Shifts via Koopman Operator and Optimal Transport

[![arXiv](https://img.shields.io/badge/arXiv-2611.40883-b31b1b.svg)](https://arxiv.org/abs/2611.40883)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6f42c1.svg?logo=data:image/png;base64,PASTE_BASE64)](https://neurips.cc/virtual/2026/loc/paris/159359)

<p align="center">
  <b>Abdel Djalil Sad Saoud</b>, <b>Fred Maurice Ngolè Mboula</b>, <b>Cédric Gouy-Pailler</b><br>
  Université Paris Saclay, CEA-LIST, F-91120, Palaiseau, France<br>
</p>

Official implementation of **[*Domain Dynamics* (DoDyn)](https://arxiv.org/pdf/2611.40883)** for unsupervised domain adaptation.

> **NeurIPS 2026** — *Workshop on Geometric Distributional Deep Learning: Bridging Optimal Transport, Learning and Structured Data*.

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

The paper revisits optimal transport-driven domain adaptation through the lens of transfer operator theory. Each domain is modeled as a Gaussian mixture, and the two mixtures are coupled by **Gaussian-Mixture Optimal Transport (GMM-OT)**. A **Koopman operator** is then defined on the coupled mixtures, and its slowest eigenmodes give the "domain-invariant" coordinates. These are classifier-regularized Koopman eigenfunctions learned jointly with a classifier, and because they are defined on the whole feature space, they extend directly to out-of-sample points without re-solving the transport problem again.

<p align="center">
  <img src="assets/original_distributions.png" alt="Source and target distributions" width="40%">
  <img src="assets/f_evolution.gif" alt="Learned eigenfunctions over training" width="40%">
</p>
<p align="center"><em>Left — source and target distributions.            Right — the learned DoDyn coordinates (eigenfunctions <code>f</code>).</em></p>

## Repository Structure

```
.
├── main.py                 # main to run experiments on some datasets
├── ToyExample.ipynb        # 2D demonstration of the method
├── requirements.txt
├── src/                    # DoDyn core
│   ├── DataLoader.py       # dataset loaders
│   ├── DomainDynamics.py   # main method: DoDynIso, DoDynGMM
│   ├── models.py           # classifiers
│   ├── ot_solvers.py       # entropic/GMM OT solvers 
│   └── utils.py            # seeding, sampling, logging...
├── NeuralSPOT/             # proposed NeuralSPOT baseline implementation
├── Baselines/              # adapted baseline re-implementations
│   ├── DANN/
│   ├── DeepJDOT/
│   ├── GMMOT/              
│   └── SOT/                
├── data/                   # input data
├── ablation/               # ablation script
└── assets/                 # figures, related documents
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

`ToyExample.ipynb` is a self-contained 2D walkthrough for building intuition: it runs the full method and visualize how the invariant coordinates and the learned λ evolve during training.

## Baselines

Some of the baselines ( **DANN**, **DeepJDOT**, **GMMOTDA**, and **Stochastic OT (SOT)**) are re-implementations adapted to this setup for a like-for-like comparison.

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