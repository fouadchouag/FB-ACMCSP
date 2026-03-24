# BCI Competition IV Dataset 2a — Download Instructions

The BCI Competition IV Dataset 2a is publicly available but must be
downloaded separately from this repository due to licensing restrictions.

---

## Download Steps

**1.** Visit the official competition website:
```
https://www.bbci.de/competition/iv/
```

**2.** Navigate to **"Data Sets"** → **"Dataset 2a"**

**3.** Download all **training session files** (9 subjects):
```
A01T.gdf    A02T.gdf    A03T.gdf
A04T.gdf    A05T.gdf    A06T.gdf
A07T.gdf    A08T.gdf    A09T.gdf
```

**4.** Place all `.gdf` files in the `data/bbci2a/` folder:

```
FB-ACMCSP/
└── data/
    └── bbci2a/
        ├── A01T.gdf
        ├── A02T.gdf
        ├── A03T.gdf
        ├── A04T.gdf
        ├── A05T.gdf
        ├── A06T.gdf
        ├── A07T.gdf
        ├── A08T.gdf
        └── A09T.gdf
```

> **Note:** Only training session files (`A0xT.gdf`) are used in this study.
> Evaluation files (`A0xE.gdf`) do not contain class labels and are not needed.

---

## Dataset Description

| Parameter | Value |
|-----------|-------|
| Subjects | 9 healthy subjects (A01–A09) |
| MI classes | 4: left hand (769), right hand (770), feet (771), tongue (772) |
| EEG channels | 22 Ag/AgCl electrodes (10-20 system) + 3 EOG channels |
| Sampling rate | 250 Hz |
| Hardware filter | 0.5–100 Hz bandpass + 50 Hz notch |
| Trials per subject | 288 (6 runs × 48 trials, 12 per class) |
| Epoch extraction | tmin = 0.5 s to tmax = 4.5 s relative to cue onset |
| Epoch length | 4.0 s (1001 samples at 250 Hz) |

---

## Trial Timing Structure

```
t = 0.0 s  — Fixation cross appears + acoustic beep
t = 2.0 s  — Visual cue (event marker 769/770/771/772)
t = 2.0 s  — Motor imagery execution begins
t = 2.5 s  — ★ Epoch start  (tmin = +0.5 s relative to cue)
t = 3.25 s — Visual cue disappears (shown for 1.25 s)
t = 6.0 s  — Motor imagery execution ends
t = 6.5 s  — ★ Epoch end    (tmax = +4.5 s relative to cue)
t = 7.5 s  — End of trial, short break
```

The epoch window `[tmin=0.5, tmax=4.5]` captures the full 4-second MI
execution window while avoiding the early visual-evoked potential (VEP).

---

## Preprocessing Applied in This Study

The `loader.py` script applies the following steps in order:

```python
# Step 1 — Channel selection (exclude EOG)
raw.pick(list(range(22)))           # exactly 22 EEG channels by index

# Step 2 — Unit conversion
raw.apply_function(lambda x: x * 1e6)   # Volts → microvolts

# Step 3 — Euclidean Alignment (EA) per subject
# Computed independently for each subject using all their trials
# R_mean = (1/N) * sum_i [ (X_i * X_i^T) / trace(X_i * X_i^T) ]
# W = R_mean^(-1/2)  (whitening matrix via eigendecomposition)
# X_aligned = W @ X_i  for each trial i
```

> **Important:** EA is applied **before** filter-bank decomposition and uses
> **no information from the test subject** — it is computed independently
> for each subject from their own trials only.

---

## How Adaptive Covariance Fusion Uses the Data

After EA and per-band filtering, FB-ACMCSP computes two covariance sources:

```python
# Subject-level covariance (per training subject s, per band b)
C_subj_s_b = mean_i [ X_s_i_b @ X_s_i_b.T / trace(...) ]

# Population-level covariance (across all N_train training trials, per band b)
C_pop_b = mean over all training subjects and trials

# Adaptive fusion with alpha = 0.5
C_adapt_s_b = 0.5 * C_subj_s_b + 0.5 * C_pop_b
```

Both covariance sources use trace-normalized matrices to ensure
amplitude-invariant covariance estimation.

---

## Verification

After placing the files correctly, verify the setup:

```bash
python data/loader.py --subject A01 --verify
```

Expected output:
```
Subject A01: 288 trials, 22 channels, 1001 samples
Classes: {769: 72, 770: 72, 771: 72, 772: 72}
EA applied: covariance trace ratio before/after = 1.00 (normalized)
OK
```

---

## Reference

If you use this dataset, please cite:

```
Brunner, C., Leeb, R., Müller-Putz, G.R., Schlögl, A., & Pfurtscheller, G. (2008).
BCI Competition 2008 — Graz data set A.
Institute for Knowledge Discovery, Graz University of Technology.
https://www.bbci.de/competition/iv/
```

---

## License

The BCI Competition IV Dataset 2a is provided by Graz University of Technology
under the terms specified at https://www.bbci.de/competition/iv/.
Please read and comply with their data usage terms before downloading.
