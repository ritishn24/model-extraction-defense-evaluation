# Empirical Evaluation of Model Extraction Attacks and Defences for CNN Image Classifiers under a Black-Box Threat Model

**MSc Dissertation Project** — School of Computer Science, University of Leeds

A controlled comparison of model extraction attacks against a CNN image classifier
and of the defences a provider can deploy against them, measured on one victim
model under a strict **black-box threat model**.

The contribution is not a new attack or a new defence: it is the like-for-like
comparison. Three attacks, two substitute architectures, two query budgets and
seven defence settings are evaluated on the same victim with the same metrics,
84 runs in total.

---

## Table of Contents

1. [Overview](#overview)
2. [Key results](#key-results)
3. [System Requirements](#system-requirements)
4. [Installation](#installation)
5. [Project Structure](#project-structure)
6. [How to Run](#how-to-run)
7. [Modules](#modules)
8. [Attacks](#attacks)
9. [Defenses](#defenses)
10. [Evaluation Metrics](#evaluation-metrics)
11. [Results & Charts](#results--charts)
12. [Reproducibility](#reproducibility)

---

## Overview

| Component | Details |
|-----------|---------|
| **Victim model** | ResNet-50, ImageNet-pretrained backbone frozen, new CIFAR-10 head trained. 82.65% top-1 on the CIFAR-10 test set |
| **Substitute models** | SmallCNN (~100k parameters), MobileNetV3-Small (~1.5M parameters) |
| **Dataset** | CIFAR-10 (60 000 images, 10 classes) |
| **Threat model** | Black-box only — the attacker submits images and reads probability vectors, never weights, gradients or architecture |
| **Attacks** | Random Query, Knockoff Nets, Active Learning |
| **Defenses** | Query throttling, Prediction poisoning, Adaptive noise |
| **Experiment matrix** | 3 attacks × 2 substitutes × 2 budgets (1 000 / 5 000) × 7 defence settings (none + 6) = **84 runs** |

---

## Key results

- Undefended, the strongest attacker reaches roughly **71% behavioural fidelity**
  from only 5 000 in-domain queries with the larger substitute
  (68.63% substitute accuracy against a victim at 82.65%).
- **Query volume matters more than query cleverness.** Active learning gives no
  meaningful advantage over Knockoff Nets at matched budgets; the random-query
  attack never leaves the ~10% chance floor at any budget.
- **Throttling is the strongest defence and also the cheapest.** Protection
  reaches 0.775–0.780 at the 250-query cap and 0.60 at the 1 000-query cap,
  while costing a normal low-volume client nothing measurable.
- **Prediction poisoning is not free.** It costs ordinary top-1 users about
  22 percentage points of accuracy at a 0.30 rate and 37 points at 0.50.
- **Adaptive noise is the weakest** of the three as configured, because noise
  applied without regard to the attack averages out during distillation.
- The full 5 000-query grid was re-run under a second, independent random seed
  and the ranking of defences was identical.

---

## System Requirements

| Item | Specification |
|------|--------------|
| Python | 3.9+ (developed under 3.9; also runs on 3.13) |
| Compute | Device-agnostic: CUDA GPU → Apple Silicon (MPS) → CPU |
| Notes | Originally targeted RTX 4070 / CUDA 12.1; results here produced on Apple MPS |

---

## Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# 2. Install PyTorch
#    CUDA machine:
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
#    macOS (Apple Silicon) / CPU: just `pip install torch torchvision`

# 3. Install remaining dependencies
pip install -r requirements.txt
```

> The interactive dashboard runs on **Streamlit** (`streamlit run dashboard.py`).

---

## Project Structure

```
project/
├── victim.py                 # Victim model training & black-box query API
├── threat_model.py           # Threat model, query budgets, knowledge levels
├── attack.py                 # 3 attack strategies + substitute architectures
├── defenses.py               # 3 defence mechanisms (6 active parameter variants)
├── evaluate.py               # Full evaluation pipeline, CSV, charts
├── dashboard.py              # Interactive Streamlit dashboard
├── data_loader.py            # CIFAR-10 data loading & transforms
├── utils.py                  # Device selection, seeding, mixed-precision config
│
├── check_accuracy.py         # Re-measures the victim checkpoint's test accuracy
├── measure_utility.py        # Re-measures each defence's true utility cost
├── run_seed_check.py         # Re-runs the 5 000-query grid under another seed
├── compare_seeds.py          # Compares the two seeds run for run
├── make_learning_curve.py    # Fidelity against number of queries
├── make_utility_figs.py      # Security/utility scatter + utility summary table
│
├── requirements.txt          # Pinned dependencies
├── README.md                 # This file
├── models/                   # Trained checkpoints (not in the repo, see below)
├── data/                     # CIFAR-10 (not in the repo, downloads on first use)
└── experiments/
    ├── results/              # CSV output files
    └── charts/               # Generated plots and diagram sources (.mmd)
```

---

## How to Run

> **What ships in this repository, and what does not.**
> The code, the result CSVs behind every table and figure, the charts and the
> diagram sources are all here. Two things are not, because of their size:
>
> | Not in the repo | How to get it | Cost |
> |---|---|---|
> | CIFAR-10 (`data/`, ~340MB) | downloads automatically on first use | a few minutes |
> | Trained checkpoints (`models/`, ~90MB each) | `python victim.py` | 15 epochs of training |
>
> **You do not need either of them to inspect the results.** Skip to
> [Step 4](#step-4--interactive-dashboard) and run the dashboard straight after
> installing: the Overview, Owner Settings, Defence Demonstration, Results
> Analysis and Visualisations pages all read the committed CSVs and work
> immediately. Only the Victim Model page and the live attack need a checkpoint,
> and they say so clearly if one is missing.

### Step 1 — Train victim model

*Only needed for the live attack and the Victim Model page.*

```bash
python victim.py
```

This trains a new classifier head on a frozen ImageNet-pretrained ResNet-50
backbone and saves checkpoints to `models/`. Fifteen epochs over CIFAR-10, so
expect this to take a while on CPU.

### Step 2 — Run full evaluation

```bash
python evaluate.py
```

This iterates over every **(attack × defense × budget × substitute)**
combination, computes metrics, saves CSVs to `experiments/results/`,
and generates charts in `experiments/charts/`.

### Step 3 — Individual modules (optional)

```bash
# Sanity-check data pipeline
python data_loader.py

# Print all threat configurations
python threat_model.py

# Quick attack demo
python attack.py

# Smoke-test all defenses
python defenses.py
```

### Step 4 — Interactive dashboard

```bash
streamlit run dashboard.py
```

Opens a local web UI at `http://localhost:8501` to explore the victim, the
attacks, the defences and the results. Seven pages:

| Page | Works from a fresh clone? |
|---|---|
| Overview | yes, headline figures read from the result CSVs |
| Victim Model | needs a checkpoint (Step 1) |
| Attack Demo | controls render; launching an attack needs a checkpoint |
| Owner Settings | yes |
| Defence Demo | yes, shows each defence transforming a probability vector |
| Results Analysis | yes, filters and scores the committed CSVs |
| Visualizations | yes, interactive charts over the committed CSVs |

Run it locally rather than exposing it. The Owner Settings page represents the
provider's side of the threat model and there is no authentication, so it is
intended for local use only.

### Step 5 — Follow-up analyses (optional, need a checkpoint)

```bash
python check_accuracy.py       # re-measure the victim's test accuracy
python measure_utility.py      # true utility cost of each defence
python make_learning_curve.py  # fidelity against number of queries
python make_utility_figs.py    # security/utility scatter + utility table
python run_seed_check.py       # repeat the 5 000-query grid under seed 43
python compare_seeds.py        # compare the two seeds run for run
```

---

## Modules

### `data_loader.py`
- Downloads CIFAR-10 automatically.
- Resizes images to 224×224 for ImageNet-pretrained backbones.
- Applies ImageNet normalisation and data augmentation.

### `victim.py`
- Builds ResNet-50 with a frozen backbone and a small trainable head
  (~20k of ~23.5M parameters are updated).
- Automatic mixed precision is enabled on CUDA only, so the runs reported here,
  produced on Apple MPS, executed in full precision.
- Exposes a `VictimModel.query()` method that returns only
  **probability vectors** — no weights, no gradients.

### `threat_model.py`
- Defines query budget tiers: 1 000 / 5 000 / 10 000 (the evaluation uses 1 000 and 5 000).
- Defines attacker knowledge levels (random vs. in-domain queries).
- `QueryGenerator` creates the right query data.
- `QueryExecutor` enforces the budget limit.

### `attack.py`
- **Random Query Attack** — random noise images.
- **Knockoff Nets Attack** — in-domain images + knowledge distillation.
- **Active Learning Attack** — entropy-based uncertainty sampling
  over multiple rounds.
- Two substitute architectures: `SmallCNN`, `MobileNetV3-Small`.

### `defenses.py`
- 3 defence classes, each callable: `defense_fn(probs) → probs`.
- Stateful defences (Throttling, Adaptive Noise) have `.reset()`.
- `get_all_defenses()` returns 7 named entries (baseline `none` + 6 active variants).

### `evaluate.py`
- Orchestrates the full experiment matrix.
- Computes 8 metrics per combination.
- Saves results to CSV and generates the five headline chart types.

### `utils.py`
- Device selection (CUDA → MPS → CPU), random seeding across Python, NumPy and
  PyTorch, and mixed-precision configuration, so all modules behave identically.

### Analysis scripts

| Script | What it does | Writes |
|---|---|---|
| `check_accuracy.py` | Re-measures the saved victim checkpoint on the test set | prints only |
| `measure_utility.py` | Replays each defence over the victim's clean outputs to get its real top-1 cost | `experiments/results/utility_recheck.csv` |
| `make_utility_figs.py` | Security/utility scatter and the utility summary table | `experiments/charts/security_utility_tradeoff.png`, `experiments/results/utility_table.csv` |
| `make_learning_curve.py` | Fidelity as a function of query count | `experiments/charts/learning_curve.png`, `experiments/results/learning_curve.csv` |
| `run_seed_check.py` | Repeats the 5 000-query grid under an independent seed | `experiments/results/seedcheck_<seed>.csv` |
| `compare_seeds.py` | Compares the two seeds run for run | `experiments/results/seed_comparison_42_vs_43.csv` |

---

## Attacks

| # | Attack | Strategy | Knowledge |
|---|--------|----------|-----------|
| 1 | Random Query | Query with random noise images | Level 1 |
| 2 | Knockoff Nets | Query with CIFAR-10 test images + distillation | Level 2 |
| 3 | Active Learning | Uncertainty sampling over multiple rounds | Level 2 |

---

## Defenses

| # | Defense | Parameters Tested |
|---|---------|-------------------|
| 1 | Throttling | max = 250, 500, 1 000 |
| 2 | Prediction Poisoning | rate = 0.30, 0.50 |
| 3 | Adaptive Noise | aggressive config (base σ = 0.02, ×10 escalation after 500 queries) |

> Weaker defenses (rounding, fixed Gaussian/Laplace noise, top-K, low-rate poisoning,
> mild adaptive noise) were trialled but removed after empirical testing — they reduced
> fidelity by ≤10 pp while the attacker still succeeded.

---

## Evaluation Metrics

| Metric | Formula / Description |
|--------|----------------------|
| `victim_accuracy` | Top-1 accuracy of the victim on CIFAR-10 test |
| `substitute_accuracy` | Top-1 accuracy of the substitute |
| `fidelity` | % agreement between victim and substitute predictions |
| `protection_score` | 1 − (substitute_acc / victim_acc) |
| `utility_cost` | Accuracy drop caused by the defense |
| `query_efficiency` | Fidelity per 1 000 queries |
| `attack_roi` | Substitute accuracy / query budget |
| `defense_latency_ms` | Wall-clock overhead of the defense (ms) |

---

## Results & Charts

### `experiments/results/`

| File | Contents |
|---|---|
| `results_no_defense.csv` | Undefended baseline, every attack × substitute × budget |
| `results_with_defense.csv` | The six active defences across the same grid |
| `results_no_defense_resnet50.csv` | Same baseline, victim-tagged filename used by the analysis scripts |
| `results_with_defense_resnet50.csv` | Same defended grid, victim-tagged |
| `utility_recheck.csv` | Each defence's real top-1 utility cost and vector distortion |
| `utility_table.csv` | Protection against utility cost, one row per defence |
| `learning_curve.csv` | Fidelity at increasing query counts |
| `seedcheck_43.csv` | The 5 000-query grid re-run under seed 43 |
| `seed_comparison_42_vs_43.csv` | The two seeds compared run for run |

### `experiments/charts/`

| File | Produced by |
|---|---|
| `fidelity_comparison.png` | `evaluate.py` |
| `protection_scores.png` | `evaluate.py` |
| `fidelity_vs_query_budget.png` | `evaluate.py` |
| `attack_defense_heatmap.png` | `evaluate.py` |
| `security_utility_tradeoff.png` | `make_utility_figs.py`, from the re-measured utility cost |
| `learning_curve.png` | `make_learning_curve.py` |
| `Architecture.png`, `architecture.mmd` | Pipeline diagram and its Mermaid source |
| `Black box .png`, `blackbox.mmd` | Threat-model diagram and its Mermaid source |
| `resnet50.png`, `resnet50.mmd` | Transfer-learning diagram and its Mermaid source |
| `overview.mmd`, `overview_fig21.png` | Study overview diagram and its Mermaid source |
| `cifar10_dataset.png` | Sample images from the dataset |

---

## Reproducibility

- Fixed random seed (`42`) across Python, NumPy, and PyTorch in every module,
  and deterministic data-loader worker seeding.
- Deterministic settings enabled (cuDNN deterministic on CUDA; device-agnostic elsewhere).
- Pinned library versions in `requirements.txt`.
- Results are exactly reproducible within one software environment. Re-running the
  saved checkpoint under a later PyTorch build returns 82.61% rather than 82.65%,
  a difference of four images in ten thousand, because a different backend flips a
  handful of predictions near the decision boundary.
- The conclusions do not rest on a single draw: `run_seed_check.py` and
  `compare_seeds.py` repeat the 5 000-query grid under an independent seed and the
  ranking of defences is unchanged.

---

## License

This project is for academic research purposes (MSc dissertation).
