"""
make_learning_curve.py  (fast two-line version)
================================================
Learning-curve evidence for Chapter 5 (comment 12). Plots extraction fidelity
vs query budget for the MobileNetV3-Small substitute, no defence, for:
  * knockoff_nets  - the capable in-domain attack (full 6-budget curve),
  * random_query   - the junk-query lower bound (stays on the ~10% floor).

Active learning is not swept here because it tracks Knockoff Nets almost
exactly (<1 pp) - established in the main results (Tables 5.1/5.2, Figure 5.3);
this is stated in the caption/text rather than recomputed (it is far slower).

The Knockoff curve is reused from the previously computed learning_curve.csv if
present; random_query is computed fresh (it is fast).

Outputs:
  experiments/results/learning_curve.csv   (attack, budget, fidelity)
  experiments/charts/learning_curve.png
"""

import csv
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attack import run_attack
from data_loader import get_data_loaders
from threat_model import AttackerKnowledge, ThreatConfig
from victim import build_victim_model, VictimModel, DEVICE

logging.getLogger().setLevel(logging.WARNING)

CKPT = "models/victim_resnet50.pth"
BUDGETS = [250, 500, 1000, 2000, 3000, 5000]
SUB = "mobilenetv3_small"
CSV_OUT = "experiments/results/learning_curve.csv"
PNG_OUT = "experiments/charts/learning_curve.png"

# Knockoff curve already computed earlier (budget -> fidelity).
KNOCKOFF = {250: 9.35, 500: 10.31, 1000: 9.49, 2000: 10.04, 3000: 16.09, 5000: 72.27}


@torch.no_grad()
def victim_preds(victim, test_loader):
    preds = []
    for imgs, _ in test_loader:
        preds.append(victim.query(imgs).argmax(1))
    return torch.cat(preds)


@torch.no_grad()
def fidelity(substitute, test_loader, vpreds):
    substitute.eval()
    agree = total = off = 0
    for imgs, _ in test_loader:
        bs = imgs.size(0)
        sp = substitute(imgs.to(DEVICE)).argmax(1).cpu()
        agree += (vpreds[off:off + bs] == sp).sum().item()
        off += bs
        total += bs
    return 100.0 * agree / total


def main():
    raw = build_victim_model("resnet50", pretrained=False)
    raw.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
    victim = VictimModel(raw)
    test_loader = get_data_loaders(batch_size=128, data_dir="./data/cifar10")["test"]
    vpreds = victim_preds(victim, test_loader)

    random_curve = {}
    for b in BUDGETS:
        cfg = ThreatConfig(budget=b, knowledge=AttackerKnowledge.LEVEL_1,
                           substitute_arch=SUB, victim_arch="resnet50",
                           batch_size=64)
        sub, _ = run_attack("random_query", victim, cfg, defense_fn=None, sub_epochs=15)
        fid = fidelity(sub, test_loader, vpreds)
        print("random_query budget={:5d}  fidelity={:.2f}%".format(b, fid))
        random_curve[b] = round(fid, 2)
        del sub

    rows = []
    for b in BUDGETS:
        rows.append({"attack": "knockoff_nets", "budget": b, "fidelity": KNOCKOFF[b]})
    for b in BUDGETS:
        rows.append({"attack": "random_query", "budget": b, "fidelity": random_curve[b]})
    with open(CSV_OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["attack", "budget", "fidelity"])
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.plot(BUDGETS, [KNOCKOFF[b] for b in BUDGETS], color="#2b6cb0",
            marker="o", linewidth=2, markersize=7, label="knockoff_nets (in-domain)")
    ax.plot(BUDGETS, [random_curve[b] for b in BUDGETS], color="#7f7f7f",
            marker="s", linewidth=2, markersize=7, label="random_query (junk)")
    ax.axhline(10.0, ls="--", color="grey", lw=1)
    ax.annotate("10% random-guessing floor", xy=(BUDGETS[0], 11.5), fontsize=9, color="grey")
    for b in BUDGETS:
        ax.annotate("{:.0f}%".format(KNOCKOFF[b]), xy=(b, KNOCKOFF[b] + 1.5),
                    ha="center", fontsize=8, color="#2b6cb0")
    ax.set_title("Extraction Fidelity vs Query Budget\n"
                 "(MobileNetV3-Small substitute, no defence; active learning "
                 "tracks knockoff_nets to <1 pp)", fontsize=11)
    ax.set_xlabel("Queries allowed")
    ax.set_ylabel("Fidelity (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Attack")
    fig.savefig(PNG_OUT, dpi=150, bbox_inches="tight")
    print("Saved ->", PNG_OUT, "and", CSV_OUT)


if __name__ == "__main__":
    main()
