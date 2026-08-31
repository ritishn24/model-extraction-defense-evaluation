"""Compare seed 42 (original tables) against seed 43 (repeat run).

Only the ResNet-50 / 5000-query / mobilenetv3_small grid is comparable,
since that is the scope run_seed_check.py reproduced.

Timing columns (query_time_s, train_time_s, defense_latency_ms) are NOT
compared: the two runs were executed on different hardware/load conditions,
so those numbers are not meaningfully comparable. Victim accuracy is also
excluded: the report standardises on 82.65% measured directly, whereas
evaluate.py re-measures through the query interface.
"""
import csv
from pathlib import Path

RESULTS = Path("experiments/results")
DEFENCE_ORDER = [
    "none",
    "adaptive_aggressive",
    "poison_0.30",
    "poison_0.50",
    "throttle_1000",
    "throttle_500",
    "throttle_250",
]
ATTACKS = ["knockoff_nets", "active_learning"]
METRICS = ["protection_score", "substitute_accuracy", "fidelity"]


def load(path, seed_col=False):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def key(r):
    return (r["attack"], r["defense"])


def collect_seed42():
    out = {}
    for fname in ("results_no_defense_resnet50.csv", "results_with_defense_resnet50.csv"):
        for r in load(RESULTS / fname):
            if (
                r["budget"] == "5000"
                and r["substitute_arch"] == "mobilenetv3_small"
                and r["victim_arch"] == "resnet50"
                and r["attack"] in ATTACKS
                and r["defense"] in DEFENCE_ORDER
            ):
                out[key(r)] = r
    return out


def collect_seed43():
    out = {}
    for r in load(RESULTS / "seedcheck_43.csv"):
        if r["attack"] in ATTACKS and r["defense"] in DEFENCE_ORDER:
            out[key(r)] = r
    return out


s42 = collect_seed42()
s43 = collect_seed43()

missing = [k for k in ((a, d) for a in ATTACKS for d in DEFENCE_ORDER) if k not in s42 or k not in s43]
if missing:
    print("!! MISSING ROWS:", missing)

out_rows = []
max_abs = {m: (0.0, None) for m in METRICS}

for attack in ATTACKS:
    print(f"\n{'='*78}\n{attack}\n{'='*78}")
    print(f"{'defence':22} {'prot42':>8} {'prot43':>8} {'diff':>8} "
          f"{'sub42':>7} {'sub43':>7} {'diff':>7}")
    for d in DEFENCE_ORDER:
        a, b = s42[(attack, d)], s43[(attack, d)]
        p42, p43 = float(a["protection_score"]), float(b["protection_score"])
        u42, u43 = float(a["substitute_accuracy"]), float(b["substitute_accuracy"])
        f42, f43 = float(a["fidelity"]), float(b["fidelity"])
        print(f"{d:22} {p42:8.4f} {p43:8.4f} {p43-p42:+8.4f} "
              f"{u42:7.2f} {u43:7.2f} {u43-u42:+7.2f}")
        for m, (v42, v43) in zip(METRICS, [(p42, p43), (u42, u43), (f42, f43)]):
            if abs(v43 - v42) > max_abs[m][0]:
                max_abs[m] = (abs(v43 - v42), f"{attack}/{d}")
        out_rows.append({
            "attack": attack, "defense": d,
            "protection_seed42": p42, "protection_seed43": p43,
            "protection_diff": round(p43 - p42, 4),
            "sub_acc_seed42": u42, "sub_acc_seed43": u43,
            "sub_acc_diff": round(u43 - u42, 2),
            "fidelity_seed42": f42, "fidelity_seed43": f43,
            "fidelity_diff": round(f43 - f42, 2),
        })

    # ranking check
    r42 = sorted(DEFENCE_ORDER, key=lambda d: float(s42[(attack, d)]["protection_score"]))
    r43 = sorted(DEFENCE_ORDER, key=lambda d: float(s43[(attack, d)]["protection_score"]))
    print(f"\n  ranking seed42: {' < '.join(r42)}")
    print(f"  ranking seed43: {' < '.join(r43)}")
    print(f"  RANKING IDENTICAL: {r42 == r43}")

print(f"\n{'='*78}\nLargest disagreements\n{'='*78}")
for m, (v, where) in max_abs.items():
    print(f"  {m:22} max |diff| = {v:.4f}   at {where}")

with open(RESULTS / "seed_comparison_42_vs_43.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f"\nwrote {RESULTS/'seed_comparison_42_vs_43.csv'}  ({len(out_rows)} rows)")
