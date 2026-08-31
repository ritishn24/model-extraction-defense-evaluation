# -*- coding: utf-8 -*-
"""
Run-to-run variability check.

Every result reported in the dissertation comes from a single run under seed 42. This
script repeats the headline experimental condition under additional seeds so that each
metric can be reported as a mean with a standard deviation, and so the defence ranking
can be shown to be stable rather than an artefact of one particular seed.

Scope (the condition all the headline claims are based on):
    victim      ResNet-50
    substitute  MobileNetV3-Small
    budget      5,000 queries
    attacks     knockoff_nets, active_learning
    defences    none + all six active configurations

Usage:
    EXTRACTION_SEED=43 python run_seed_check.py

Writes experiments/results/seedcheck_<seed>.csv, leaving the original
results_*_resnet50.csv files (seed 42) untouched.
"""
import os
import sys

SEED = int(os.environ.get("EXTRACTION_SEED", "42"))
OUT = "seedcheck_{0}.csv".format(SEED)
CKPT = "models/victim_resnet50.pth"


def main() -> int:
    # imported inside main so the DataLoader worker processes re-import cleanly
    from evaluate import run_full_evaluation
    from utils import SEED as ACTIVE_SEED

    if ACTIVE_SEED != SEED:
        print("ERROR: utils.SEED is {0} but EXTRACTION_SEED is {1}. "
              "The override is not taking effect.".format(ACTIVE_SEED, SEED))
        return 1

    if not os.path.isfile(CKPT):
        print("ERROR: victim checkpoint missing at {0}. Run: python victim.py".format(CKPT))
        return 1

    print("=" * 62)
    print("RUN-TO-RUN VARIABILITY CHECK   seed = {0}".format(SEED))
    print("  victim=resnet50  substitute=mobilenetv3_small  budget=5000")
    print("  attacks=knockoff_nets, active_learning")
    print("  output=experiments/results/{0}".format(OUT))
    print("=" * 62)

    run_full_evaluation(
        victim_arch="resnet50",
        victim_checkpoint=CKPT,
        substitute_archs=["mobilenetv3_small"],
        budgets=[5000],
        attack_names=["knockoff_nets", "active_learning"],
        defense_names=["none", "adaptive_aggressive", "poison_0.30", "poison_0.50",
                       "throttle_1000", "throttle_500", "throttle_250"],
        results_filename=OUT,
        skip_charts=True,
    )

    # tag the seed so rows stay identifiable once the files are merged
    path = os.path.join("experiments/results", OUT)
    try:
        import pandas as pd
        d = pd.read_csv(path)
        if "seed" not in d.columns:
            d.insert(0, "seed", SEED)
            d.to_csv(path, index=False)
        print("\ntagged {0} rows with seed={1}".format(len(d), SEED))
    except Exception as e:
        print("could not tag seed column:", e)

    print("\nDONE. wrote {0}".format(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
