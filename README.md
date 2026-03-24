# FB-ACMCSP: Filter-Bank Adaptive Multi-Class Common Spatial Pattern

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Under%20Review-orange.svg)]()

> **Official implementation of:**
> *"FB-ACMCSP: A Filter-Bank Adaptive Multi-Class Common Spatial Pattern Framework
> for Cross-Subject Motor Imagery EEG Classification"*
> [Authors] — [Journal Name], Under Review, 2025.

---

## Overview

FB-ACMCSP addresses the cross-subject generalization problem in MI-EEG BCIs by
combining two complementary strategies:

1. **Filter-Bank decomposition** — 9 overlapping sub-bands (8–30 Hz) to capture
   subject-specific mu and beta oscillatory patterns
2. **Per-band Adaptive Covariance Fusion** — balances subject-specific and
   population-level covariance statistics per sub-band:
   `C_adapt = alpha * C_subject + (1-alpha) * C_population  (alpha = 0.5)`

Unlike Riemannian-based methods, FB-ACMCSP requires no manifold computation,
making it particularly lightweight and suitable for real-time embedded BCI deployment.

**Key results on BCI Competition IV Dataset 2a (cross-subject LOSO protocol):**

| Method | LOSO Accuracy | CV5 Accuracy | ITR (bits/min) |
|--------|:------------:|:------------:|:--------------:|
| CSP | 38.46% | 57.84% | 0.951 |
| ACMCSP [1] | 38.93% | 57.26% | 1.015 |
| RCSP | 38.89% | 62.69% | 1.010 |
| Riemannian MDM | 40.70% | 63.96% | 1.279 |
| **FB-ACMCSP (Proposed)** | **41.28%** | **69.64%** | **1.371** |

> FB-ACMCSP achieves both the highest LOSO and CV5 accuracy among all evaluated
> methods. The filter-bank extension provides +2.35 pp LOSO and +12.38 pp CV5
> improvement over single-band ACMCSP.

---

## Repository Structure

```
FB-ACMCSP/
├── README.md
├── requirements.txt
├── LICENSE
├── run_all.py                        # Run all experiments (LOSO + CV5)
│
├── data/
│   ├── loader.py                     # EEG data loader with EA preprocessing
│   └── README_data.md                # Dataset download instructions
│
├── features/
│   ├── csp.py                        # Standard CSP (baseline)
│   ├── acmcsp.py                     # Adaptive Multi-Class CSP (baseline) [1,2]
│   ├── rcsp.py                       # Regularized CSP — Ledoit-Wolf (baseline)
│   ├── riemann.py                    # Riemannian MDM (baseline)
│   └── fbacmcsp.py                   # FB-ACMCSP (proposed method)
│
├── experiments/
│   ├── run_csp_loso.py
│   ├── run_acmcsp_loso.py
│   ├── run_rcsp_loso.py
│   ├── run_mdm_loso.py
│   ├── run_fbacmcsp_loso.py          # Proposed method — LOSO
│   ├── run_csp_all_subjects.py
│   ├── run_acmcsp_all_subjects.py
│   ├── run_rcsp_all.py
│   ├── run_mdm_all.py
│   └── run_fbacmcsp_cv5.py           # Proposed method — CV5
│
├── results/
│   ├── fb_acmcsp_loso.csv            # LOSO results (all methods)
│   └── fb_acmcsp_cv5_metrics.csv     # CV5 results (all methods)
│
└── figures/
    └── reproduce_figures.py          # Reproduces all paper figures
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/fouadchouag/FB-ACMCSP.git
cd FB-ACMCSP

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt:**
```
mne>=1.6.0
pyriemann>=0.5
scikit-learn>=1.4.0
numpy>=1.24.0
scipy>=1.11.0
matplotlib>=3.7.0
```

---

## Dataset

The BCI Competition IV Dataset 2a is **not included** in this repository.
See [`data/README_data.md`](data/README_data.md) for complete download instructions.

---

## Reproducing Results

### Run all experiments (LOSO + CV5, all methods)

```bash
python run_all.py
```

### Run only FB-ACMCSP LOSO (proposed method)

```bash
python experiments/run_fbacmcsp_loso.py
```

**Expected output:**
```
Testing on A01 ... Accuracy: 0.6910
Testing on A02 ... Accuracy: 0.2361
Testing on A03 ... Accuracy: 0.6042
...
Mean LOSO: 0.4128   Std: 0.1693
```

### Reproduce all paper figures

```bash
python figures/reproduce_figures.py
```

---

## Key Implementation Details

| Parameter | Value |
|-----------|-------|
| EEG channels | 22 (EOG excluded) |
| Sampling frequency | 250 Hz |
| Epoch window | tmin = 0.5 s, tmax = 4.5 s (relative to cue) |
| Filter bank | 9 bands: 8–12, 10–14, 12–16, 14–18, 16–20, 18–22, 20–24, 22–26, 24–30 Hz |
| Fusion parameter | alpha = 0.5 (equal subject-population weighting) |
| Covariance normalization | Trace normalization before fusion |
| MCSP components | n_components = 6 per class per band (OVR) |
| Classifier | SVM (RBF kernel, C = 4, γ = 'scale') |
| Evaluation | Cross-subject LOSO (9 folds) + Within-subject CV5 |
| Preprocessing | Euclidean Alignment (EA) per subject |
| Random seed | 42 (fully deterministic) |

---

## Processing Pipeline

```
Raw EEG (22 ch, 250 Hz)
        ↓
Euclidean Alignment (EA) — per subject, no target data needed
        ↓
Filter Bank — 9 overlapping sub-bands (4th-order Butterworth, zero-phase)
        ↓  for each sub-band b
Compute subject covariance:
  C_subj^(b) = mean_i [ X_i^(b) * X_i^(b)^T / trace(...) ]
        ↓
Compute population covariance:
  C_pop^(b) = mean over all training subjects
        ↓
Adaptive fusion:
  C_adapt^(b) = alpha * C_subj^(b) + (1-alpha) * C_pop^(b)
  (alpha = 0.5 — equal weighting)
        ↓
Multi-Class CSP spatial filtering (6 filters/class, OVR)
        ↓
Log-variance features: f^(b) = log(var(W^T X^(b)))
        ↓  concatenate 9 bands
StandardScaler → SVM (RBF, C=4)
        ↓
Predicted MI class: {left hand, right hand, feet, tongue}

Online inference: ~35 ms per trial (CPU only, no GPU, no manifold computation)
```

---

## Comparison with Related Methods

| Method | Covariance Strategy | Spectral | Computation |
|--------|:------------------:|:--------:|:-----------:|
| CSP | Subject-specific | No | Very low |
| ACMCSP [1,2] | Adaptive fusion (full band) | No | Low |
| FBCSP | Subject-specific per band | Yes | Medium |
| FB-RCSP-RA [3] | LW + Riemannian alignment | Yes | Medium |
| **FB-ACMCSP (Ours)** | **Adaptive fusion per band** | **Yes** | **Low** |

FB-ACMCSP is the only method that combines per-band adaptive covariance fusion
with filter-bank decomposition without requiring manifold computation.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{[AuthorLastName]2025fbacmcsp,
  title     = {FB-ACMCSP: A Filter-Bank Adaptive Multi-Class Common Spatial
               Pattern Framework for Cross-Subject Motor Imagery EEG Classification},
  author    = {[Authors]},
  journal   = {[Journal Name]},
  year      = {2025},
  note      = {Under Review}
}
```

The ACMCSP baseline used in this work follows the adaptive covariance fusion
principle of:

```bibtex
@article{song2015improving,
  title   = {Improving brain-computer interface classification using adaptive
             common spatial patterns},
  author  = {Song, Xugang and Yoon, Seon-Chil},
  journal = {Computers in Biology and Medicine},
  volume  = {61},
  pages   = {150--160},
  year    = {2015},
  doi     = {10.1016/j.compbiomed.2015.03.023}
}

@article{kang2009composite,
  title   = {Composite common spatial pattern for subject-to-subject transfer},
  author  = {Kang, Hohyun and Nam, Yunjung and Choi, Seungjin},
  journal = {IEEE Signal Processing Letters},
  volume  = {16},
  number  = {8},
  pages   = {683--686},
  year    = {2009},
  doi     = {10.1109/LSP.2009.2022557}
}
```

---
## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for details.

---

## Contact

For questions or issues, please open a GitHub Issue or contact:
fouad.chouag@univ-setif.dz
