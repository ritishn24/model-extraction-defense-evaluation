# Provenance of tables and figures

Every table and figure in the dissertation, mapped to the code and data that produced it.
All results use the ResNet-50 victim on CIFAR-10 unless stated otherwise.

## Tables

| Table | Produced by | Data file |
|---|---|---|
| 2.1  Comparison of the main defence families | Compiled from the cited literature, not from this code | none |
| 4.1  Victim test accuracy | `victim.py` (training), `check_accuracy.py` (measurement) | `models/victim_resnet50.pth` |
| 4.2  Attack baselines, no defence | `evaluate.py` | `experiments/results/results_no_defense_resnet50.csv` |
| 5.1  Random-query attack under every defence | `evaluate.py` | `experiments/results/results_with_defense_resnet50.csv` |
| 5.2  Defences on Knockoff Nets (MobileNetV3-Small) | `evaluate.py` | `results_no_defense_resnet50.csv` + `results_with_defense_resnet50.csv` |
| 5.3  Defences on Active Learning (MobileNetV3-Small) | `evaluate.py` | as above |
| 5.4  Defences on Knockoff Nets (SmallCNN) | `evaluate.py` | as above |
| 5.5  Defences on Active Learning (SmallCNN) | `evaluate.py` | as above |
| 5.6  Useful query volume left to the attacker | **Derived, not measured.** See note below. | none |
| 5.7  Measured utility cost of each defence | `measure_utility.py` | `experiments/results/utility_recheck.csv`, `utility_table.csv` |
| 5.8  Protection score across two independent seeds | `run_seed_check.py` then `compare_seeds.py` | `experiments/results/seedcheck_43.csv`, `seed_comparison_42_vs_43.csv` |

### Note on Table 5.6

This table is derived from each defence's parameters rather than separately measured:

- Throttle rows (1,000 / 500 / 250 useful responses of 5,000) are exact. The cap is enforced by
  the pipeline during the runs, so these are the response counts the attacker actually received.
- Poisoning rows (~3,500 and ~2,500) are expected values: 5,000 x 0.70 and 5,000 x 0.50. They are
  marked with tildes in the table for this reason.
- Adaptive noise (~5,000, all mildly noised) is definitional.

Its role is explanatory, supporting the Section 5.4 argument that throttling attacks query
*volume* while poisoning and noise attack response *quality*.

### Note on Table 5.7

`utility_recheck.csv` records the poisoning costs as 22.32 and 36.67 pp, computed against an
82.61% baseline. The report shows 22.4 and 36.7, rebased onto the 82.65% figure used throughout
for consistency. Section 5.5 states this arithmetic explicitly: 82.65 - 60.29 = 22.36 and
82.65 - 45.94 = 36.71.

### Note on 82.65% versus 82.61%

Two victim accuracies appear across the artefacts. Both come from the same weights file,
`models/victim_resnet50.pth`, and the same 10,000-image test split. They differ by 4 images.

| Value | Where it appears | When measured |
|---|---|---|
| 82.65% | `results_no_defense*.csv`, `results_with_defense*.csv` (96 rows), and every table in the report | March 2026, on the pinned environment |
| 82.61% | `seedcheck_43.csv`, `utility_recheck.csv`, and any live re-measurement | August 2026, on the upgraded environment |

The cause is the environment, not the pipeline. `requirements.txt` pins `torch==2.1.0` and
`torchvision==0.16.0`, which is what the experiments were run on. The machine now has torch 2.10.0
and torchvision 0.25.0. The Metal kernels changed between those versions, and the resulting
floating-point differences flip a small number of predictions that sit near a decision boundary.

This was tested rather than assumed. Mixed precision was the first suspect, and it is not the
cause: `AMP_ENABLED` is `False` in `victim.py`, and evaluating the full test set twice in one pass,
once in full precision and once under `autocast`, gives 82.61% both times with **zero** disagreeing
predictions out of 10,000. The gap is between library versions, not between precisions.

Consequence for the results: none. Every run behind the reported tables was executed in one
environment, so the reported numbers are internally consistent, and 82.65% is the correct baseline
for them. A re-run today would reproduce the rankings and the conclusions, with individual cells
shifted by a few hundredths of a percentage point.

Reproducibility note: the pinned versions in `requirements.txt` also specify a CUDA wheel index,
whereas the experiments were run on Apple Silicon through the MPS backend. The pins record the
library versions correctly but not the accelerator.

## Figures

| Figure | Produced by | Image file |
|---|---|---|
| 2.1  Overview of the study | Mermaid, source in `experiments/charts/overview.mmd` | `experiments/charts/overview_fig21.png` |
| 2.2  The black-box threat model | Mermaid, source in `experiments/charts/blackbox.mmd` | `experiments/charts/Black box .png` |
| 3.1  End-to-end experimental pipeline | Mermaid, source in `experiments/charts/architecture.mmd` | `experiments/charts/Architecture.png` |
| 3.2  The ResNet-50 victim via transfer learning | Mermaid, source in `experiments/charts/resnet50.mmd` | `experiments/charts/resnet50.png` |
| 3.3  Sample images from CIFAR-10 | image grid from the dataset | `experiments/charts/cifar10_dataset.png` |
| C.1  The Overview page | screenshot of `dashboard.py` | `dashboard_overview.png` |
| C.2  The Victim Model page | screenshot of `dashboard.py` | `dashboard_victim.png` |
| C.3  The Attack Demonstration page, Automatic Mode | screenshot of `dashboard.py` | `dashboard_attack.png` |
| C.4  The Attack Demonstration page, Manual Mode | screenshot of `dashboard.py` | `dashboard_attack_manual.png` |
| C.5  The Owner Settings page | screenshot of `dashboard.py` | `dashboard_owner_setting.png` |
| C.6  The Defence Demonstration page | screenshot of `dashboard.py` | `dashboard_defence.png` |
| C.7  The Results Analysis page | screenshot of `dashboard.py` | `dashboard_results.png` |

The seven Appendix C screenshots are not committed to this repository, because they are
report assets rather than pipeline outputs and every one of them can be regenerated by
running `streamlit run dashboard.py`. Five of the seven pages work from a fresh clone; the
Victim Model page and a live attack need a trained checkpoint.
| 5.1  Fidelity values by defence | `evaluate.py` (`generate_all_charts`) | `experiments/charts/fidelity_comparison.png` |
| 5.2  Protection-score ranking | `evaluate.py` (`generate_all_charts`) | `experiments/charts/protection_scores.png` |
| 5.3  Fidelity versus query budget | `evaluate.py` (`generate_all_charts`) | `experiments/charts/fidelity_vs_query_budget.png` |
| 5.4  Protection versus utility-cost trade-off | `make_utility_figs.py` (replaces the `evaluate.py` version) | `experiments/charts/security_utility_tradeoff.png` |
| 5.5  Fidelity heatmap | `evaluate.py` (`generate_all_charts`) | `experiments/charts/attack_defense_heatmap.png` |
| 5.6  Extraction fidelity versus number of queries | `make_learning_curve.py` | `experiments/charts/learning_curve.png` |

### Note on Figure 5.6

Two things a reader should know:

1. The Knockoff Nets values are held as literals in `make_learning_curve.py`
   (`KNOCKOFF = {250: 9.35, ..., 5000: 72.27}`). They were measured in an earlier budget sweep and
   are reused rather than recomputed, so the script replots them instead of regenerating them. The
   values match `experiments/results/learning_curve.csv` exactly.
2. The 5,000-query point reads 72.27% here, whereas Tables 4.2 and 5.2 report 71.24% for the same
   configuration. The learning-curve sweep was a separate execution from the main results matrix,
   which accounts for the roughly one-point difference.

### Every chart in the repository is used

`experiments/charts/` contains only the ten images that appear in the dissertation plus the
four Mermaid sources. Earlier drafts also produced restyled variants of Figures 5.1, 5.2,
5.3 and 5.5, and a set of conceptual diagrams that were later replaced by the versions in
the report. Neither those scripts nor their outputs are part of this repository, so there is
no chart here that the dissertation does not cite.

## Reproducing the results

```bash
python victim.py            # train the victim, writes models/victim_resnet50.pth
python evaluate.py          # full experiment matrix -> results_*.csv + Figures 5.1-5.3, 5.5
python measure_utility.py   # Table 5.7 data -> utility_recheck.csv
python make_utility_figs.py # Figure 5.4 + utility_table.csv
python make_learning_curve.py   # Figure 5.6

# Robustness check (Table 5.8). Roughly 3.5 hours per seed on CPU/MPS.
EXTRACTION_SEED=43 python run_seed_check.py   # -> seedcheck_43.csv
python compare_seeds.py                        # -> seed_comparison_42_vs_43.csv
```

The random seed defaults to 42 and is overridden with the `EXTRACTION_SEED` environment
variable (see `utils.py`), which is how the repeated-run check in Section 5.7 was produced.

## Mermaid figure sources

Four figures are Mermaid diagrams. Their sources live beside their outputs:

| Figure | Source | Output |
|---|---|---|
| 2.1  Overview of the study | `experiments/charts/overview.mmd` | `experiments/charts/overview_fig21.png` |
| 2.2  The black-box threat model | `experiments/charts/blackbox.mmd` | `experiments/charts/Black box .png` |
| 3.1  End-to-end experimental pipeline | `experiments/charts/architecture.mmd` | `experiments/charts/Architecture.png` |
| 3.2  The ResNet-50 victim via transfer learning | `experiments/charts/resnet50.mmd` | `experiments/charts/resnet50.png` |

Render at https://mermaid.live and export as PNG.

The 2.2 and 3.2 sources were reconstructed from their exported PNGs, because the
originals were not retained. They reproduce the boxes, text, arrows and colours of
the published figures, but Mermaid may lay them out slightly differently from the
version that produced the PNG currently in the report.

Figure 2.1 was previously an illustration for which no source existed, and it contained
several statements that did not match this project: an "Adversarial Examples" arrow (no
adversarial-example stage is implemented; the substitute is measured, never used to attack
the victim), a "Fine-tuned to CIFAR-10" label (the backbone is frozen and only the head is
trained), an unfilled "Query Count: [Dynamic Numbers]" placeholder, and a probability chart
with seven bars for a ten-class problem. It has been rebuilt from `overview.mmd`, where every
value in the diagram is annotated with the section or the line of code it comes from.

Figure 3.3 (`cifar10_dataset.png`) is not Mermaid; it is a grid of images taken straight from
the dataset.

`overview_fig21.png` was rendered at 2367 x 909 on a white background. If you re-export from
mermaid.live, note that its PNG download bakes in the site's canvas colour: with the site in
dark mode the background comes out near-black (2, 8, 23) rather than white. The `init` block at
the top of `overview.mmd` pins black label text, so the panel titles and edge labels survive
either way, but the background must be white for print.

One Mermaid quirk affects all four sources. Mermaid v11 does not strip a comment line that is
exactly `%%` with no text after it; it swallows the newline instead, so the bare markers pile up
onto the next line and parsing fails with `Parse error on line 1: %%%%flowchart`. Every separator
line in these sources is therefore written as `%% -`, never as a bare `%%`.
