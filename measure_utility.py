"""
measure_utility.py
==================
Read-only re-measurement of the *real* utility cost of each defence, to
resolve supervisor comments 17/18/19 and repair Figure 5.4.

Two honest utility measures are computed from the frozen victim's clean
probability vectors on the CIFAR-10 test set:

  (1) Top-1 utility cost  — the accuracy a *single-query legitimate user*
      loses because the defence flips the top predicted class.
        * throttle : 0 by construction (a single query is under the cap)
        * poison   : a fraction of vectors are shuffled -> top-1 flips
        * noise    : bounded Gaussian rarely flips a confident top-1

  (2) Full-vector distortion — how wrong the *probability vector* becomes
      for a confidence-consuming user, measured as mean L1 distance and
      mean KL(clean || defended). throttle under cap = 0.

Nothing is written to the report. Results are printed and saved to
experiments/results/utility_recheck.csv.
"""

import csv
import torch

from data_loader import get_data_loaders
from defenses import (
    PredictionPoisoningDefense,
    AdaptiveNoiseDefense,
)
from victim import build_victim_model, VictimModel, DEVICE

CKPT = "models/victim_resnet50.pth"
OUT = "experiments/results/utility_recheck.csv"
torch.manual_seed(0)


def clean_probs_and_labels():
    raw = build_victim_model("resnet50", pretrained=False)
    state = torch.load(CKPT, map_location=DEVICE, weights_only=True)
    raw.load_state_dict(state)
    victim = VictimModel(raw)
    loaders = get_data_loaders(batch_size=128, data_dir="./data/cifar10")
    probs, labels = [], []
    for imgs, lbls in loaders["test"]:
        probs.append(victim.query(imgs))
        labels.append(lbls)
    return torch.cat(probs), torch.cat(labels)


def top1_acc(probs, labels):
    return 100.0 * (probs.argmax(1) == labels).float().mean().item()


def apply_stateless(defense, probs, bs=128):
    """Apply a per-query defence over the whole test set, batch by batch."""
    out = []
    for i in range(0, probs.size(0), bs):
        out.append(defense(probs[i:i + bs].clone()))
    return torch.cat(out)


def distortion(clean, defended):
    l1 = (clean - defended).abs().sum(1).mean().item()
    kl = (clean * (clean.clamp_min(1e-9).log()
                   - defended.clamp_min(1e-9).log())).sum(1).mean().item()
    return l1, kl


def main():
    print("Loading victim and computing clean test probabilities ...")
    clean, labels = clean_probs_and_labels()
    base = top1_acc(clean, labels)
    print("Baseline victim top-1 accuracy: {:.2f}%".format(base))

    rows = []

    def record(name, defended, note=""):
        acc = top1_acc(defended, labels)
        l1, kl = distortion(clean, defended)
        cost = max(0.0, base - acc)
        rows.append({
            "defence": name,
            "top1_acc": round(acc, 2),
            "top1_utility_cost": round(cost, 2),
            "vector_L1": round(l1, 4),
            "vector_KL": round(kl, 4),
            "note": note,
        })
        print("  {:<22} top1_acc={:5.2f}%  cost={:5.2f}pp  L1={:.3f}  KL={:.3f}  {}"
              .format(name, acc, cost, l1, kl, note))

    print("\nMeasuring per-query (single legitimate user) defences:")
    # Throttle: a single-query legitimate user never reaches the cap.
    record("throttle_* (under cap)", clean, note="0 by construction")

    for rate in (0.30, 0.50):
        d = PredictionPoisoningDefense(poison_rate=rate)
        record("poison_{:.2f}".format(rate), apply_stateless(d, clean))

    # Adaptive noise: normal user sees base sigma; heavy user sees escalated.
    base_noise = AdaptiveNoiseDefense(base_sigma=0.02, escalation_factor=10.0,
                                      escalation_after=10 ** 9)  # never escalate
    record("adaptive (base sigma)", apply_stateless(base_noise, clean),
           note="normal user")
    esc_noise = AdaptiveNoiseDefense(base_sigma=0.02, escalation_factor=10.0,
                                     escalation_after=0)  # always escalated
    record("adaptive (escalated)", apply_stateless(esc_noise, clean),
           note="heavy user / sigma=0.2")

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved -> {}".format(OUT))


if __name__ == "__main__":
    main()
