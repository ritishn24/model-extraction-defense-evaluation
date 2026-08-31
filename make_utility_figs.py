"""
make_utility_figs.py
=====================
Builds the corrected utility table and regenerates the security-vs-utility
figure (Figure 5.4) using the *real* re-measured utility numbers, replacing
the old chart in which every point sat on utility_cost = 0 (a flat vertical
line caused by the utility-cost measurement artefact).

Utility cost is attack-independent (it depends only on how the defence mangles
the victim's clean output), so the per-defence values from utility_recheck.csv
are the correct utility numbers for every run. Protection scores are taken
from the main defended results (Knockoff Nets, MobileNetV3-Small, 5,000-query
budget — the headline scenario in Chapter 5).

Outputs:
  experiments/results/utility_table.csv
  experiments/charts/security_utility_tradeoff.png   (Figure 5.4, replaced)
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RECHECK = "experiments/results/utility_recheck.csv"
DEFENDED = "experiments/results/results_with_defense_resnet50.csv"
NODEF = "experiments/results/results_no_defense_resnet50.csv"
TABLE_OUT = "experiments/results/utility_table.csv"
FIG_OUT = "experiments/charts/security_utility_tradeoff.png"

# Real top-1 utility cost (pp) and vector L1 distortion per defence, from the
# read-only re-measurement (measure_utility.py). Throttling costs nothing for a
# normal low-volume user; poisoning imposes a large, real cost.
UTIL = {
    "none":                {"top1": 0.00, "l1": 0.000, "kl": 0.000},
    "throttle_250":        {"top1": 0.00, "l1": 0.000, "kl": 0.000},
    "throttle_500":        {"top1": 0.00, "l1": 0.000, "kl": 0.000},
    "throttle_1000":       {"top1": 0.00, "l1": 0.000, "kl": 0.000},
    "poison_0.30":         {"top1": 22.32, "l1": 0.512, "kl": 2.000},
    "poison_0.50":         {"top1": 36.67, "l1": 0.838, "kl": 3.262},
    "adaptive_aggressive": {"top1": 0.00, "l1": 0.131, "kl": 0.145},
}


def protection_scores():
    """Protection for the headline scenario: knockoff, mobilenetv3, 5000."""
    df = pd.concat([pd.read_csv(NODEF), pd.read_csv(DEFENDED)], ignore_index=True)
    sel = df[(df["attack"] == "knockoff_nets")
             & (df["substitute_arch"] == "mobilenetv3_small")
             & (df["budget"] == 5000)]
    return dict(zip(sel["defense"], sel["protection_score"]))


def main():
    prot = protection_scores()

    order = ["none", "adaptive_aggressive", "throttle_1000", "poison_0.30",
             "poison_0.50", "throttle_500", "throttle_250"]

    rows = []
    for d in order:
        rows.append({
            "defence": d,
            "protection_score": prot.get(d, float("nan")),
            "top1_utility_cost_pp": UTIL[d]["top1"],
            "vector_L1": UTIL[d]["l1"],
            "vector_KL": UTIL[d]["kl"],
        })
    with open(TABLE_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved ->", TABLE_OUT)

    # ---- Figure 5.4: bubble scatter -------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    colors = {
        "none": "#7f7f7f", "throttle_250": "#1b7837", "throttle_500": "#3aa757",
        "throttle_1000": "#7fbf7b", "poison_0.30": "#d6604d",
        "poison_0.50": "#b2182b", "adaptive_aggressive": "#f4a582",
    }
    for r in rows:
        d = r["defence"]
        x = r["top1_utility_cost_pp"]
        y = r["protection_score"]
        size = 200 + r["vector_L1"] * 900  # bubble size = vector distortion
        ax.scatter(x, y, s=size, color=colors[d], alpha=0.75,
                   edgecolor="black", linewidth=0.6, zorder=3)
        ax.annotate(d, xy=(x, y), xytext=(x + 0.7, y + 0.012),
                    fontsize=9, zorder=4)

    ax.set_title("Security vs Utility Trade-off\n"
                 "(protection vs top-1 cost; bubble size = probability-vector "
                 "distortion)", fontsize=12)
    ax.set_xlabel("Top-1 utility cost for a legitimate user (percentage points)")
    ax.set_ylabel("Protection score (vs strongest attacker)")
    ax.set_xlim(-2.5, 42)
    ax.set_ylim(0.1, 0.85)
    ax.grid(True, alpha=0.3, zorder=0)
    ax.annotate("ideal: high protection,\nzero cost",
                xy=(0.3, 0.80), fontsize=9, color="#1b7837")
    fig.savefig(FIG_OUT, dpi=150, bbox_inches="tight")
    print("Saved ->", FIG_OUT)


if __name__ == "__main__":
    main()
